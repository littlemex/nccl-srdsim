/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Device and host memory of the GPU stand-in.
 *
 * Device memory is a memfd. Its device address is in a PROT_NONE reservation, so host code that
 * dereferences a device pointer faults, as it would on a GPU whose memory the host cannot address; the
 * bytes are reached through a second, read-write mapping of the same memfd (the alias), which only the
 * stand-in's own copies and the device stand-in (through srdsim_gpu_contract_v1) use. A DMA-BUF handle
 * is a duplicate of the memfd. SRDSIM_GPU_DEVICE_MEMORY=host maps the device address read-write too, for
 * code that runs device code on the host.
 *
 * Host memory (cuMemHostAlloc, cuMemHostRegister) is ordinary memory whose device address is its host
 * address, as with unified addressing.
 */
#define _GNU_SOURCE
#include "gpu.h"
#include "profile.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static struct sg_range *ranges;
static unsigned long long next_id = 1;

struct sg_phys {
	int fd;
	size_t size;
	unsigned char *alias;
	int refs;			/* the handle, and each mapping */
	int dev;
	CUmemAllocationProp prop;
};

struct sg_reserve {
	uintptr_t base;
	size_t size;
	struct sg_reserve *next;
};
static struct sg_reserve *reserves;

/* What cuMemGetHandleForAddressRange gave out: a descriptor, the file behind it, and where it starts. */
struct sg_dmabuf {
	int fd;
	dev_t devno;
	ino_t ino;
	struct sg_range *range;
	uint64_t start;			/* offset of the handle's first byte in the range */
	struct sg_dmabuf *next;
};
static struct sg_dmabuf *dmabufs;

struct sg_range *sg_find(uintptr_t p, size_t len)
{
	struct sg_range *r;

	for (r = ranges; r; r = r->next)
		if (p >= r->base && p - r->base < r->size)
			return len <= r->size - (p - r->base) ? r : NULL;
	return NULL;
}

static struct sg_range *find_any(uintptr_t p)
{
	return sg_find(p, 1);
}

void *sg_host_view(uintptr_t p, size_t len, int *is_device)
{
	struct sg_range *r;
	void *v;

	pthread_mutex_lock(&sg.lock);
	r = find_any(p);
	if (is_device)
		*is_device = r && (r->kind == SG_DEVICE || r->kind == SG_VMM);
	if (!r)
		v = (void *)p;
	else if (len > r->size - (p - r->base))
		v = NULL;
	else
		v = r->alias + (p - r->base);
	pthread_mutex_unlock(&sg.lock);
	return v;
}

static void insert(struct sg_range *r)
{
	r->id = next_id++;
	r->next = ranges;
	ranges = r;
}

static void unlink_range(struct sg_range *r)
{
	struct sg_range **p;

	for (p = &ranges; *p; p = &(*p)->next)
		if (*p == r) {
			*p = r->next;
			return;
		}
}

/* A PROT_NONE reservation of size bytes aligned to align, or 0. */
static uintptr_t reserve_va(size_t size, size_t align)
{
	size_t total = size + align;
	unsigned char *p = mmap(NULL, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	uintptr_t a;

	if (p == MAP_FAILED)
		return 0;
	a = ((uintptr_t)p + align - 1) & ~(uintptr_t)(align - 1);
	if (a > (uintptr_t)p)
		munmap(p, a - (uintptr_t)p);
	if ((uintptr_t)p + total > a + size)
		munmap((void *)(a + size), (uintptr_t)p + total - (a + size));
	return a;
}

static size_t round_up(size_t n, size_t g)
{
	return (n + g - 1) / g * g;
}

/* Makes the device address of [base, base + size) of fd at off host-addressable, when asked to. */
static int expose(uintptr_t base, size_t size, int fd, uint64_t off)
{
	if (!sg.host_access)
		return 0;
	return mmap((void *)base, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, (off_t)off) == MAP_FAILED
		? -1 : 0;
}

static void hide(uintptr_t base, size_t size)
{
	if (sg.host_access)
		mmap((void *)base, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
}

EXPORT CUresult CUDAAPI cuMemAlloc(CUdeviceptr *dptr, size_t bytes)
{
	struct sg_ctx *ctx;
	struct sg_range *r;
	size_t size;
	CUresult res;

	SG_ENTER("cuMemAlloc");
	if (!dptr)
		return CUDA_ERROR_INVALID_VALUE;
	if ((res = sg_need_ctx(&ctx)))
		return res;
	if (!bytes)
		return CUDA_ERROR_INVALID_VALUE;
	size = round_up(bytes, (size_t)sysconf(_SC_PAGESIZE));
	r = calloc(1, sizeof(*r));
	if (!r)
		return CUDA_ERROR_OUT_OF_MEMORY;
	r->fd = memfd_create("srdsim-gpu", MFD_CLOEXEC);
	if (r->fd < 0 || ftruncate(r->fd, (off_t)size))
		goto oom;
	r->alias = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, r->fd, 0);
	if (r->alias == MAP_FAILED)
		goto oom;
	r->base = reserve_va(size, SG_GRANULARITY);
	if (!r->base || expose(r->base, size, r->fd, 0)) {
		munmap(r->alias, size);
		goto oom;
	}
	r->size = size;
	r->kind = SG_DEVICE;
	r->dev = ctx->dev;
	r->ctx = ctx;
	pthread_mutex_lock(&sg.lock);
	insert(r);
	pthread_mutex_unlock(&sg.lock);
	*dptr = (CUdeviceptr)r->base;
	glog("cuMemAlloc %zu on device %d -> 0x%llx", bytes, ctx->dev, (unsigned long long)r->base);
	return CUDA_SUCCESS;
oom:
	if (r->fd >= 0)
		close(r->fd);
	free(r);
	return CUDA_ERROR_OUT_OF_MEMORY;
}

static void release_range(struct sg_range *r)
{
	if (atomic_load(&r->pins)) {
		sg_log("device memory 0x%llx+%zu freed while %d registrations still pin it", (unsigned long long)r->base,
		       r->size, atomic_load(&r->pins));
		sg_event("freed_while_registered");
	}
	if (r->kind == SG_DEVICE) {
		munmap((void *)r->base, r->size);
		munmap(r->alias, r->size);
		close(r->fd);
	}
	free(r);
}

EXPORT CUresult CUDAAPI cuMemFree(CUdeviceptr dptr)
{
	struct sg_range *r;
	CUresult res;

	SG_ENTER("cuMemFree");
	if ((res = sg_need_init()))
		return res;
	if (!dptr)
		return CUDA_SUCCESS;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)dptr);
	if (!r || r->kind != SG_DEVICE || r->base != (uintptr_t)dptr) {
		pthread_mutex_unlock(&sg.lock);
		return CUDA_ERROR_INVALID_VALUE;
	}
	unlink_range(r);
	pthread_mutex_unlock(&sg.lock);
	release_range(r);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemGetAddressRange(CUdeviceptr *base, size_t *size, CUdeviceptr dptr)
{
	struct sg_range *r;
	CUresult res;

	SG_ENTER("cuMemGetAddressRange");
	if ((res = sg_need_init()))
		return res;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)dptr);
	if (r && (r->kind == SG_DEVICE || r->kind == SG_VMM)) {
		if (base)
			*base = (CUdeviceptr)r->base;
		if (size)
			*size = r->size;
	}
	pthread_mutex_unlock(&sg.lock);
	return r && (r->kind == SG_DEVICE || r->kind == SG_VMM) ? CUDA_SUCCESS : CUDA_ERROR_NOT_FOUND;
}

/* ---- copies: every stream runs in order on the calling thread (stream.c), so a copy is done now ---- */

/* Where host code reaches n bytes at p for a copy that requires (want) device memory or not (-1: either). */
static CUresult view(uintptr_t p, size_t n, int want, void **out)
{
	int dev;
	void *v = sg_host_view(p, n, &dev);

	if (!v || (want == 1 && !dev))
		return CUDA_ERROR_INVALID_VALUE;
	*out = v;
	return CUDA_SUCCESS;
}

static CUresult copy(uintptr_t dst, int dst_dev, uintptr_t src, int src_dev, size_t n)
{
	void *d, *s;
	CUresult r;

	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	if (!n)
		return CUDA_SUCCESS;
	if ((r = view(dst, n, dst_dev, &d)) || (r = view(src, n, src_dev, &s)))
		return r;
	memmove(d, s, n);
#ifdef SG_MUTATION_COPY_FROM_DEVICE
	/* A control (ci/gpu_ofi_nccl.sh): a copy out of device memory that changes the first byte. */
	if (src_dev == 1 || (src_dev == -1 && sg_host_view(src, 1, &src_dev) && src_dev))
		((unsigned char *)d)[0] ^= 0x5a;
#endif
	return CUDA_SUCCESS;
}

CUresult sg_check_stream(CUstream s);

EXPORT CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t n)
{
	SG_ENTER("cuMemcpy");
	return copy(dst, -1, src, -1, n);
}

EXPORT CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s)
{
	CUresult r;

	SG_ENTER("cuMemcpyAsync");
	return (r = sg_check_stream(s)) ? r : copy(dst, -1, src, -1, n);
}

EXPORT CUresult CUDAAPI cuMemcpyHtoD(CUdeviceptr dst, const void *src, size_t n)
{
	SG_ENTER("cuMemcpyHtoD");
	return copy(dst, 1, (uintptr_t)src, -1, n);
}

EXPORT CUresult CUDAAPI cuMemcpyDtoH(void *dst, CUdeviceptr src, size_t n)
{
	SG_ENTER("cuMemcpyDtoH");
	return copy((uintptr_t)dst, -1, src, 1, n);
}

EXPORT CUresult CUDAAPI cuMemcpyDtoD(CUdeviceptr dst, CUdeviceptr src, size_t n)
{
	SG_ENTER("cuMemcpyDtoD");
	return copy(dst, 1, src, 1, n);
}

EXPORT CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr dst, const void *src, size_t n, CUstream s)
{
	CUresult r;

	SG_ENTER("cuMemcpyHtoDAsync");
	return (r = sg_check_stream(s)) ? r : copy(dst, 1, (uintptr_t)src, -1, n);
}

EXPORT CUresult CUDAAPI cuMemcpyDtoHAsync(void *dst, CUdeviceptr src, size_t n, CUstream s)
{
	CUresult r;

	SG_ENTER("cuMemcpyDtoHAsync");
	return (r = sg_check_stream(s)) ? r : copy((uintptr_t)dst, -1, src, 1, n);
}

EXPORT CUresult CUDAAPI cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s)
{
	CUresult r;

	SG_ENTER("cuMemcpyDtoDAsync");
	return (r = sg_check_stream(s)) ? r : copy(dst, 1, src, 1, n);
}

static CUresult set8(CUdeviceptr dst, unsigned char v, size_t n)
{
	void *d;
	CUresult r;

	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	if (!n)
		return CUDA_SUCCESS;
	if ((r = view(dst, n, -1, &d)))
		return r;
	memset(d, v, n);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemsetD8(CUdeviceptr dst, unsigned char v, size_t n)
{
	SG_ENTER("cuMemsetD8");
	return set8(dst, v, n);
}

EXPORT CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr dst, unsigned char v, size_t n, CUstream s)
{
	CUresult r;

	SG_ENTER("cuMemsetD8Async");
	return (r = sg_check_stream(s)) ? r : set8(dst, v, n);
}

/* ---- host memory ---- */

static CUresult add_host(void *p, size_t size, enum sg_kind kind, unsigned flags)
{
	struct sg_ctx *ctx;
	struct sg_range *r;
	CUresult res;

	if ((res = sg_need_ctx(&ctx)))
		return res;
	r = calloc(1, sizeof(*r));
	if (!r)
		return CUDA_ERROR_OUT_OF_MEMORY;
	r->base = (uintptr_t)p;
	r->size = size;
	r->kind = kind;
	r->dev = ctx->dev;
	r->ctx = ctx;
	r->alias = p;
	r->fd = -1;
	r->flags = flags;
	pthread_mutex_lock(&sg.lock);
	if (find_any(r->base) || find_any(r->base + size - 1)) {
		pthread_mutex_unlock(&sg.lock);
		free(r);
		return CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
	}
	insert(r);
	pthread_mutex_unlock(&sg.lock);
	return CUDA_SUCCESS;
}

static CUresult remove_host(void *p, enum sg_kind kind)
{
	struct sg_range *r;

	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)p);
	if (!r || r->kind != kind || r->base != (uintptr_t)p) {
		pthread_mutex_unlock(&sg.lock);
		return kind == SG_HOST_REGISTERED ? CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED : CUDA_ERROR_INVALID_VALUE;
	}
	unlink_range(r);
	pthread_mutex_unlock(&sg.lock);
	if (kind == SG_HOST_ALLOC)
		munmap(p, r->size);
	release_range(r);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemHostAlloc(void **pp, size_t bytes, unsigned int flags)
{
	void *p;
	CUresult r;

	SG_ENTER("cuMemHostAlloc");
	if (!pp || !bytes)
		return CUDA_ERROR_INVALID_VALUE;
	bytes = round_up(bytes, (size_t)sysconf(_SC_PAGESIZE));
	p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED)
		return CUDA_ERROR_OUT_OF_MEMORY;
	if ((r = add_host(p, bytes, SG_HOST_ALLOC, flags))) {
		munmap(p, bytes);
		return r;
	}
	*pp = p;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemFreeHost(void *p)
{
	SG_ENTER("cuMemFreeHost");
	return remove_host(p, SG_HOST_ALLOC);
}

EXPORT CUresult CUDAAPI cuMemHostRegister(void *p, size_t bytes, unsigned int flags)
{
	SG_ENTER("cuMemHostRegister");
	if (!p || !bytes)
		return CUDA_ERROR_INVALID_VALUE;
	return add_host(p, bytes, SG_HOST_REGISTERED, flags);
}

EXPORT CUresult CUDAAPI cuMemHostUnregister(void *p)
{
	SG_ENTER("cuMemHostUnregister");
	return remove_host(p, SG_HOST_REGISTERED);
}

EXPORT CUresult CUDAAPI cuMemHostGetDevicePointer(CUdeviceptr *dptr, void *p, unsigned int flags)
{
	struct sg_range *r;
	CUresult res;

	SG_ENTER("cuMemHostGetDevicePointer");
	if (!dptr || flags)
		return CUDA_ERROR_INVALID_VALUE;
	if ((res = sg_need_init()))
		return res;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)p);
	res = r && (r->kind == SG_HOST_ALLOC || r->kind == SG_HOST_REGISTERED) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_unlock(&sg.lock);
	if (!res)
		*dptr = (CUdeviceptr)p;
	return res;
}

/* ---- pointer attributes ---- */

static int is_dev(const struct sg_range *r)
{
	return r && (r->kind == SG_DEVICE || r->kind == SG_VMM);
}

/* One attribute of the range r holds p in (r NULL: p is not CUDA memory). */
static CUresult attribute(void *data, CUpointer_attribute a, struct sg_range *r, uintptr_t p, int plural)
{
	switch (a) {
	case CU_POINTER_ATTRIBUTE_CONTEXT:
		*(CUcontext *)data = r ? (CUcontext)r->ctx : NULL;
		break;
	case CU_POINTER_ATTRIBUTE_MEMORY_TYPE:
		*(unsigned int *)data = !r ? 0 : is_dev(r) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
		break;
	case CU_POINTER_ATTRIBUTE_DEVICE_POINTER:
		if (!r && !plural)
			return CUDA_ERROR_INVALID_VALUE;
		*(CUdeviceptr *)data = r ? (CUdeviceptr)p : 0;
		break;
	case CU_POINTER_ATTRIBUTE_HOST_POINTER:
		if ((!r || is_dev(r)) && !plural)
			return CUDA_ERROR_INVALID_VALUE;
		*(void **)data = r && !is_dev(r) ? (void *)p : NULL;
		break;
	case CU_POINTER_ATTRIBUTE_SYNC_MEMOPS:
		*(int *)data = r ? r->sync_memops : 0;
		break;
	case CU_POINTER_ATTRIBUTE_BUFFER_ID:
		*(unsigned long long *)data = r ? r->id : 0;
		break;
	case CU_POINTER_ATTRIBUTE_IS_MANAGED:
		*(int *)data = 0;
		break;
	case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
		*(int *)data = r ? r->dev : -2;		/* assumed: the value for "no device" */
		break;
	case CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE:
		*(int *)data = r && r->kind == SG_DEVICE;
		break;
	case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR:
		*(void **)data = r ? (void *)r->base : NULL;
		break;
	case CU_POINTER_ATTRIBUTE_RANGE_SIZE:
		*(size_t *)data = r ? r->size : 0;
		break;
	case CU_POINTER_ATTRIBUTE_MAPPED:
		*(int *)data = r != NULL;
		break;
	case CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES:
		*(unsigned long long *)data = r && r->kind == SG_VMM ? CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR : 0;
		break;
	case CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE:
		*(int *)data = is_dev(r);
		break;
	case CU_POINTER_ATTRIBUTE_ACCESS_FLAGS:
		*(unsigned int *)data = r ? CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE : 0;
		break;
	case CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE:
		*(CUmemoryPool *)data = NULL;
		break;
	default:
		glog("pointer attribute %d is not modelled", (int)a);
		sg_event("unknown_pointer_attribute");
		return CUDA_ERROR_INVALID_VALUE;
	}
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuPointerGetAttribute(void *data, CUpointer_attribute a, CUdeviceptr p)
{
	struct sg_range *r;
	CUresult res;

	SG_ENTER("cuPointerGetAttribute");
	if (!data)
		return CUDA_ERROR_INVALID_VALUE;
	if ((res = sg_need_init()))
		return res;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)p);
	res = r ? attribute(data, a, r, (uintptr_t)p, 0) : CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_unlock(&sg.lock);
	return res;
}

/* Unlike the singular form, a pointer that is not CUDA memory gives null values and success. */
EXPORT CUresult CUDAAPI cuPointerGetAttributes(unsigned int n, CUpointer_attribute *a, void **data, CUdeviceptr p)
{
	struct sg_range *r;
	CUresult res = CUDA_SUCCESS;
	unsigned int i;

	SG_ENTER("cuPointerGetAttributes");
	if (!a || !data)
		return CUDA_ERROR_INVALID_VALUE;
	if ((res = sg_need_init()))
		return res;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)p);
	for (i = 0; i < n && !res; i++)
		res = attribute(data[i], a[i], r, (uintptr_t)p, 1);
	pthread_mutex_unlock(&sg.lock);
	return res;
}

EXPORT CUresult CUDAAPI cuPointerSetAttribute(const void *value, CUpointer_attribute a, CUdeviceptr p)
{
	struct sg_range *r;
	CUresult res;

	SG_ENTER("cuPointerSetAttribute");
	if (!value || a != CU_POINTER_ATTRIBUTE_SYNC_MEMOPS)
		return CUDA_ERROR_INVALID_VALUE;
	if ((res = sg_need_init()))
		return res;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)p);
	if (r)
		r->sync_memops = *(const int *)value != 0;
	pthread_mutex_unlock(&sg.lock);
	return r ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

/* ---- DMA-BUF ---- */

EXPORT CUresult CUDAAPI cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr, size_t size,
						     CUmemRangeHandleType type, unsigned long long flags)
{
	size_t page = (size_t)sysconf(_SC_PAGESIZE);
	struct sg_dmabuf *b;
	struct sg_range *r;
	struct stat st;
	CUresult res;
	int fd;

	SG_ENTER("cuMemGetHandleForAddressRange");
	if (!handle || type != CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD || flags || !size)
		return CUDA_ERROR_INVALID_VALUE;
	if ((res = sg_need_init()))
		return res;
	if (!sg.dmabuf)
		return CUDA_ERROR_NOT_SUPPORTED;
	/* documented: the range must be aligned to the host page size */
	if ((dptr | size) & (page - 1))
		return CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_lock(&sg.lock);
	r = sg_find((uintptr_t)dptr, size);
	if (!is_dev(r)) {
		pthread_mutex_unlock(&sg.lock);
		return CUDA_ERROR_INVALID_VALUE;
	}
	fd = fcntl(r->fd, F_DUPFD_CLOEXEC, 0);
	b = calloc(1, sizeof(*b));
	if (fd < 0 || !b || fstat(fd, &st)) {
		pthread_mutex_unlock(&sg.lock);
		if (fd >= 0)
			close(fd);
		free(b);
		return CUDA_ERROR_OUT_OF_MEMORY;
	}
	b->fd = fd;
	b->devno = st.st_dev;
	b->ino = st.st_ino;
	b->range = r;
	b->start = (uintptr_t)dptr - r->base;
	b->next = dmabufs;
	dmabufs = b;
	pthread_mutex_unlock(&sg.lock);
	*(int *)handle = fd;
	glog("dmabuf fd %d for 0x%llx+%zu", fd, (unsigned long long)dptr, size);
	return CUDA_SUCCESS;
}

/* ---- the contract with the device stand-in ---- */

int sg_pin_va(const void *addr, size_t len, void **host)
{
	struct sg_range *r;
	int ret;

	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)addr);
	if (!is_dev(r)) {
		ret = ENOENT;
	} else if (len > r->size - ((uintptr_t)addr - r->base)) {
		ret = EFAULT;
	} else {
		*host = r->alias + ((uintptr_t)addr - r->base);
		atomic_fetch_add(&r->pins, 1);
		ret = 0;
	}
	pthread_mutex_unlock(&sg.lock);
	if (!ret)
		sg_event("pin_va");
	return ret;
}

int sg_pin_dmabuf(int fd, uint64_t offset, size_t len, void **host)
{
	struct sg_dmabuf *b, *found = NULL;
	struct stat st;
	int ret = ENOENT;

	if (fstat(fd, &st))
		return ENOENT;
	pthread_mutex_lock(&sg.lock);
	/* the newest handle that had this descriptor number and is still the same file */
	for (b = dmabufs; b; b = b->next)
		if (b->fd == fd && b->devno == st.st_dev && b->ino == st.st_ino) {
			found = b;
			break;
		}
	if (found) {
		struct sg_range *r = found->range;

		if (offset > r->size - found->start || len > r->size - found->start - offset) {
			ret = EFAULT;
		} else {
			*host = r->alias + found->start + offset;
			atomic_fetch_add(&r->pins, 1);
			ret = 0;
		}
	}
	pthread_mutex_unlock(&sg.lock);
	if (!ret)
		sg_event("pin_dmabuf");
	return ret;
}

void sg_unpin(void *host)
{
	struct sg_range *r;

	pthread_mutex_lock(&sg.lock);
	for (r = ranges; r; r = r->next)
		if (is_dev(r) && (unsigned char *)host >= r->alias && (unsigned char *)host < r->alias + r->size) {
			atomic_fetch_sub(&r->pins, 1);
			break;
		}
	pthread_mutex_unlock(&sg.lock);
}

/* ---- virtual memory management ---- */

EXPORT CUresult CUDAAPI cuMemGetAllocationGranularity(size_t *g, const CUmemAllocationProp *prop,
						     CUmemAllocationGranularity_flags option)
{
	SG_ENTER("cuMemGetAllocationGranularity");
	(void)option;
	if (!g || !prop || prop->type != CU_MEM_ALLOCATION_TYPE_PINNED ||
	    prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE)
		return CUDA_ERROR_INVALID_VALUE;
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	*g = SG_GRANULARITY;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *prop,
				    unsigned long long flags)
{
	struct sg_phys *ph;
	CUresult r;

	SG_ENTER("cuMemCreate");
	if (!h || !prop || flags || !size || size % SG_GRANULARITY || prop->type != CU_MEM_ALLOCATION_TYPE_PINNED ||
	    prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = sg_need_init()))
		return r;
	if (prop->location.id < 0 || prop->location.id >= sg.ndev)
		return CUDA_ERROR_INVALID_DEVICE;
	ph = calloc(1, sizeof(*ph));
	if (!ph)
		return CUDA_ERROR_OUT_OF_MEMORY;
	ph->fd = memfd_create("srdsim-gpu-vmm", MFD_CLOEXEC);
	if (ph->fd < 0 || ftruncate(ph->fd, (off_t)size) ||
	    (ph->alias = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, ph->fd, 0)) == MAP_FAILED) {
		if (ph->fd >= 0)
			close(ph->fd);
		free(ph);
		return CUDA_ERROR_OUT_OF_MEMORY;
	}
	ph->size = size;
	ph->refs = 1;
	ph->dev = prop->location.id;
	ph->prop = *prop;
	*h = (CUmemGenericAllocationHandle)(uintptr_t)ph;
	return CUDA_SUCCESS;
}

static void phys_put_locked(struct sg_phys *ph)
{
	if (--ph->refs == 0) {
		munmap(ph->alias, ph->size);
		close(ph->fd);
		free(ph);
	}
}

EXPORT CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle h)
{
	SG_ENTER("cuMemRelease");
	if (!h)
		return CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_lock(&sg.lock);
	phys_put_locked((struct sg_phys *)(uintptr_t)h);
	pthread_mutex_unlock(&sg.lock);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t align, CUdeviceptr addr,
					    unsigned long long flags)
{
	struct sg_reserve *v;
	uintptr_t base;

	SG_ENTER("cuMemAddressReserve");
	if (!ptr || !size || size % SG_GRANULARITY || flags)
		return CUDA_ERROR_INVALID_VALUE;
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	(void)addr;	/* a hint, which the stand-in does not follow */
	base = reserve_va(size, align > SG_GRANULARITY ? align : SG_GRANULARITY);
	v = calloc(1, sizeof(*v));
	if (!base || !v) {
		if (base)
			munmap((void *)base, size);
		free(v);
		return CUDA_ERROR_OUT_OF_MEMORY;
	}
	v->base = base;
	v->size = size;
	pthread_mutex_lock(&sg.lock);
	v->next = reserves;
	reserves = v;
	pthread_mutex_unlock(&sg.lock);
	*ptr = (CUdeviceptr)base;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size)
{
	struct sg_reserve **p, *v = NULL;

	SG_ENTER("cuMemAddressFree");
	pthread_mutex_lock(&sg.lock);
	for (p = &reserves; *p; p = &(*p)->next)
		if ((*p)->base == (uintptr_t)ptr && (*p)->size == size) {
			v = *p;
			*p = v->next;
			break;
		}
	pthread_mutex_unlock(&sg.lock);
	if (!v)
		return CUDA_ERROR_INVALID_VALUE;
	munmap((void *)v->base, v->size);
	free(v);
	return CUDA_SUCCESS;
}

static int reserved_locked(uintptr_t p, size_t size)
{
	struct sg_reserve *v;

	for (v = reserves; v; v = v->next)
		if (p >= v->base && size <= v->size && p - v->base <= v->size - size)
			return 1;
	return 0;
}

EXPORT CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle h,
				 unsigned long long flags)
{
	struct sg_phys *ph = (struct sg_phys *)(uintptr_t)h;
	struct sg_range *r;

	SG_ENTER("cuMemMap");
	if (!ph || flags || !size || offset > ph->size || size > ph->size - offset)
		return CUDA_ERROR_INVALID_VALUE;
	r = calloc(1, sizeof(*r));
	if (!r)
		return CUDA_ERROR_OUT_OF_MEMORY;
	pthread_mutex_lock(&sg.lock);
	if (!reserved_locked((uintptr_t)ptr, size) || find_any((uintptr_t)ptr) || find_any((uintptr_t)ptr + size - 1) ||
	    expose((uintptr_t)ptr, size, ph->fd, offset)) {
		pthread_mutex_unlock(&sg.lock);
		free(r);
		return CUDA_ERROR_INVALID_VALUE;
	}
	r->base = (uintptr_t)ptr;
	r->size = size;
	r->kind = SG_VMM;
	r->dev = ph->dev;
	r->ctx = &sg.dev[ph->dev].primary;
	r->alias = ph->alias + offset;
	r->fd = ph->fd;
	r->fd_off = offset;
	r->phys = ph;
	ph->refs++;
	insert(r);
	pthread_mutex_unlock(&sg.lock);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size)
{
	struct sg_range *r;

	SG_ENTER("cuMemUnmap");
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)ptr);
	if (!r || r->kind != SG_VMM || r->base != (uintptr_t)ptr || r->size != size) {
		pthread_mutex_unlock(&sg.lock);
		return CUDA_ERROR_INVALID_VALUE;
	}
	unlink_range(r);
	hide(r->base, r->size);
	if (atomic_load(&r->pins)) {
		sg_log("VMM mapping 0x%llx+%zu unmapped while registrations pin it", (unsigned long long)r->base, r->size);
		sg_event("freed_while_registered");
	}
	phys_put_locked(r->phys);
	pthread_mutex_unlock(&sg.lock);
	free(r);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count)
{
	struct sg_range *r;
	size_t i;

	SG_ENTER("cuMemSetAccess");
	if (!desc || !count)
		return CUDA_ERROR_INVALID_VALUE;
	for (i = 0; i < count; i++)
		if (desc[i].location.type != CU_MEM_LOCATION_TYPE_DEVICE || desc[i].location.id < 0 ||
		    desc[i].location.id >= sg.ndev)
			return CUDA_ERROR_INVALID_DEVICE;
	pthread_mutex_lock(&sg.lock);
	r = sg_find((uintptr_t)ptr, size);
	pthread_mutex_unlock(&sg.lock);
	return r && r->kind == SG_VMM ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

EXPORT CUresult CUDAAPI cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *h, void *addr)
{
	struct sg_range *r;

	SG_ENTER("cuMemRetainAllocationHandle");
	if (!h)
		return CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_lock(&sg.lock);
	r = find_any((uintptr_t)addr);
	if (r && r->kind == SG_VMM) {
		r->phys->refs++;
		*h = (CUmemGenericAllocationHandle)(uintptr_t)r->phys;
	}
	pthread_mutex_unlock(&sg.lock);
	return r && r->kind == SG_VMM ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

EXPORT CUresult CUDAAPI cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *prop, CUmemGenericAllocationHandle h)
{
	SG_ENTER("cuMemGetAllocationPropertiesFromHandle");
	if (!prop || !h)
		return CUDA_ERROR_INVALID_VALUE;
	*prop = ((struct sg_phys *)(uintptr_t)h)->prop;
	return CUDA_SUCCESS;
}

/* Called at exit, before the statistics are written: what was still allocated. */
void sg_memory_atexit(void)
{
	struct sg_range *r;
	int n = 0;

	for (r = ranges; r; r = r->next)
		n += is_dev(r);
	if (n)
		glog("%d device allocations still live at exit", n);
}
