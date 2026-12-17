/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The GPU stand-in's libcuda.so.1: initialization, devices, contexts, errors, and the entry point table.
 *
 * Every entry point that cuGetProcAddress can be asked for comes from the toolkit's own cudaTypedefs.h
 * (gen/cuda-<CUDA_VERSION>.h, written by gen_tables.py). One the stand-in implements resolves to its
 * implementation, which is checked at compile time against the PFN typedef of the ABI version it claims
 * (SG_IMPLS below). Every other one, including the older ABIs of implemented calls, resolves to a stub
 * that says which entry point was called, from which library, and returns CUDA_ERROR_NOT_SUPPORTED;
 * under SRDSIM_GPU_STRICT=1 it aborts. Nothing here succeeds without doing what the call says.
 */
#define _GNU_SOURCE
#include "gpu.h"
#include "profile.h"
#include "srdsim_gpu_contract.h"

#include <cudaTypedefs.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SG_STR_(x) #x
#define SG_STR(x) SG_STR_(x)
#define SG_TABLES_FILE SG_STR(gen/cuda-CUDA_VERSION_NUMBER.h)
#include SG_TABLES_FILE
_Static_assert(SRDSIM_GPU_TABLES_CUDA_VERSION == CUDA_VERSION, "gen/ table is for another CUDA_VERSION");

struct sg_state sg = { .lock = PTHREAD_MUTEX_INITIALIZER };
int sg_log_on;
static __thread struct sg_ctx *ctx_stack[16];
static __thread int ctx_depth;

void sg_log(const char *fmt, ...)
{
	char buf[512];
	va_list ap;
	int n;

	va_start(ap, fmt);
	n = vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	if (n < 0)
		return;
	if ((size_t)n >= sizeof(buf))
		n = sizeof(buf) - 1;
	fprintf(stderr, "srdsim gpu[%d]: %.*s\n", (int)getpid(), n, buf);
}

/* ---- counters ---- */

static struct sg_counter *counters;
static pthread_mutex_t counters_lock = PTHREAD_MUTEX_INITIALIZER;

static const char *base_name(const char *p)
{
	const char *s = strrchr(p, '/');

	return s ? s + 1 : p;
}

void sg_count(struct sg_counter *c, const void *ret)
{
	Dl_info info;
	int i;

	atomic_fetch_add(&c->calls, 1);
	if (!atomic_load(&c->registered)) {
		pthread_mutex_lock(&counters_lock);
		if (!atomic_load(&c->registered)) {
			c->next = counters;
			counters = c;
			atomic_store(&c->registered, 1);
		}
		pthread_mutex_unlock(&counters_lock);
	}
	if (!ret || !dladdr(ret, &info) || !info.dli_fname)
		return;
	for (i = 0; i < 4; i++) {
		if (c->caller_base[i] == info.dli_fbase) {
			atomic_fetch_add(&c->caller_calls[i], 1);
			return;
		}
	}
	pthread_mutex_lock(&counters_lock);
	for (i = 0; i < 4; i++) {
		if (c->caller_base[i] == info.dli_fbase)
			break;
		if (!c->caller_base[i]) {
			snprintf(c->caller[i], sizeof(c->caller[i]), "%s", base_name(info.dli_fname));
			c->caller_base[i] = info.dli_fbase;
			break;
		}
	}
	if (i < 4)
		atomic_fetch_add(&c->caller_calls[i], 1);
	pthread_mutex_unlock(&counters_lock);
}

void sg_event(const char *what)
{
	struct sg_counter *c;

	pthread_mutex_lock(&counters_lock);
	for (c = counters; c; c = c->next)
		if (!strcmp(c->name, what))
			break;
	if (!c && (c = calloc(1, sizeof(*c)))) {
		c->name = strdup(what);
		c->next = counters;
		atomic_store(&c->registered, 1);
		counters = c;
	}
	if (c)
		atomic_fetch_add(&c->calls, 1);
	pthread_mutex_unlock(&counters_lock);
}

/* SRDSIM_GPU_STATS=PATH appends one JSON line per process at exit: every counted call and event. */
static void write_stats(void)
{
	const char *path = getenv("SRDSIM_GPU_STATS");
	struct sg_counter *c;
	FILE *f;
	int i, first = 1;

	sg_memory_atexit();
	if (!path || !*path || !(f = fopen(path, "a")))
		return;
	fprintf(f, "{\"pid\":%d,\"initialized\":%d,\"devices\":%d,\"calls\":{", (int)getpid(), sg.initialized, sg.ndev);
	pthread_mutex_lock(&counters_lock);
	for (c = counters; c; c = c->next) {
		fprintf(f, "%s\"%s\":{\"n\":%lu,\"from\":{", first ? "" : ",", c->name, atomic_load(&c->calls));
		for (i = 0; i < 4 && c->caller_base[i]; i++)
			fprintf(f, "%s\"%s\":%lu", i ? "," : "", c->caller[i], atomic_load(&c->caller_calls[i]));
		fprintf(f, "}}");
		first = 0;
	}
	pthread_mutex_unlock(&counters_lock);
	fprintf(f, "}}\n");
	fclose(f);
}

/* ---- the guard ---- */

static int env_int(const char *name, int dflt)
{
	const char *v = getenv(name);

	return v && *v ? atoi(v) : dflt;
}

static int field(const char *list, int i, char *out, size_t size)
{
	const char *p = list, *e;
	size_t n;

	while (i-- > 0) {
		p = strchr(p, ',');
		if (!p)
			return 0;
		p++;
	}
	e = strchr(p, ',');
	n = e ? (size_t)(e - p) : strlen(p);
	if (!n || n >= size)
		return 0;
	memcpy(out, p, n);
	out[n] = 0;
	return 1;
}

static int fields(const char *list)
{
	int n = 1;

	for (; *list; list++)
		n += *list == ',';
	return n;
}

__attribute__((constructor)) static void sg_load(void)
{
	sg_log_on = getenv("SRDSIM_GPU_LOG") != NULL;
	atexit(write_stats);
}

/*
 * cuInit succeeds only when SRDSIM_GPU=1 asks for the stand-in, and refuses on a host with an NVIDIA
 * driver unless SRDSIM_GPU_FORCE=1, so that a stray copy on a library path of a GPU machine reports no
 * device instead of standing in for a real one.
 */
static CUresult init_locked(void)
{
	const char *pci = getenv("SRDSIM_GPU_PCI");
	const char *mem = getenv("SRDSIM_GPU_DEVICE_MEMORY");
	int n, i;

	if (sg.initialized)
		return CUDA_SUCCESS;
	if (env_int("SRDSIM_GPU", 0) != 1) {
		sg_log("SRDSIM_GPU is not 1: this libcuda.so.1 is the srdsim GPU stand-in and reports no device");
		return CUDA_ERROR_NO_DEVICE;
	}
	if ((!access("/dev/nvidiactl", F_OK) || !access("/proc/driver/nvidia/version", F_OK)) &&
	    env_int("SRDSIM_GPU_FORCE", 0) != 1) {
		sg_log("this host has an NVIDIA driver; the GPU stand-in reports no device (SRDSIM_GPU_FORCE=1 overrides)");
		return CUDA_ERROR_NO_DEVICE;
	}
	if (pci && *pci) {
		n = fields(pci);
		if (n > SG_MAX_DEVICES)
			return CUDA_ERROR_INVALID_VALUE;
		for (i = 0; i < n; i++)
			if (!field(pci, i, sg.dev[i].pci, sizeof(sg.dev[i].pci))) {
				sg_log("SRDSIM_GPU_PCI field %d is not an address", i);
				return CUDA_ERROR_INVALID_VALUE;
			}
	} else {
		n = env_int("SRDSIM_GPU_COUNT", 1);
		if (n < 1 || n > SG_MAX_DEVICES)
			return CUDA_ERROR_INVALID_VALUE;
		for (i = 0; i < n; i++)
			snprintf(sg.dev[i].pci, sizeof(sg.dev[i].pci), "0000:%02x:00.0", 0x80 + i);
	}
	for (i = 0; i < n; i++) {
		sg.dev[i].primary.dev = i;
		sg.dev[i].primary.primary = 1;
		sg.dev[i].primary.magic = SG_CTX_MAGIC;
	}
	sg.ndev = n;
	sg.strict = env_int("SRDSIM_GPU_STRICT", 0) == 1;
	sg.dmabuf = env_int("SRDSIM_GPU_DMABUF", SG_DMA_BUF_SUPPORTED);
	sg.host_access = mem && !strcmp(mem, "host");
	sg.initialized = 1;
	glog("cuInit: %d devices, device memory %s, dmabuf %d, strict %d", n,
	     sg.host_access ? "host-addressable" : "not host-addressable", sg.dmabuf, sg.strict);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuInit(unsigned int flags)
{
	CUresult r;

	SG_ENTER("cuInit");
	if (flags)
		return CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_lock(&sg.lock);
	r = init_locked();
	pthread_mutex_unlock(&sg.lock);
	return r;
}

CUresult sg_need_init(void)
{
	return sg.initialized ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

EXPORT CUresult CUDAAPI cuDriverGetVersion(int *v)
{
	SG_ENTER("cuDriverGetVersion");
	if (!v)
		return CUDA_ERROR_INVALID_VALUE;
	int version = env_int("SRDSIM_GPU_DRIVER_VERSION", CUDA_VERSION);

	*v = version;
	return CUDA_SUCCESS;
}

/* ---- errors ---- */

EXPORT CUresult CUDAAPI cuGetErrorName(CUresult e, const char **s)
{
	SG_ENTER("cuGetErrorName");
	if (!s)
		return CUDA_ERROR_INVALID_VALUE;
	switch (e) {
#define X(n) case n: *s = #n; return CUDA_SUCCESS;
	SRDSIM_GPU_CU_ERRORS(X)
#undef X
	default:
		*s = NULL;
		return CUDA_ERROR_INVALID_VALUE;
	}
}

/* The stand-in's description of an error is its name: it has no text of NVIDIA's to give. */
EXPORT CUresult CUDAAPI cuGetErrorString(CUresult e, const char **s)
{
	SG_ENTER("cuGetErrorString");
	return cuGetErrorName(e, s);
}

/* ---- devices ---- */

static CUresult need_dev(CUdevice d)
{
	CUresult r = sg_need_init();

	if (r)
		return r;
	return d >= 0 && d < sg.ndev ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}

EXPORT CUresult CUDAAPI cuDeviceGetCount(int *n)
{
	SG_ENTER("cuDeviceGetCount");
	if (!n)
		return CUDA_ERROR_INVALID_VALUE;
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	*n = sg.ndev;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuDeviceGet(CUdevice *d, int ordinal)
{
	CUresult r;

	SG_ENTER("cuDeviceGet");
	if (!d)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(ordinal)))
		return r;
	*d = ordinal;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuDeviceGetName(char *name, int len, CUdevice d)
{
	CUresult r;

	SG_ENTER("cuDeviceGetName");
	if (!name || len <= 0)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	snprintf(name, (size_t)len, "%s", SG_NAME);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuDeviceTotalMem(size_t *bytes, CUdevice d)
{
	CUresult r;

	SG_ENTER("cuDeviceTotalMem");
	if (!bytes)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	*bytes = SG_TOTAL_MEM;
	return CUDA_SUCCESS;
}

/* A UUID that names the device and this host's stand-in: stable within a run, distinct per ordinal. */
EXPORT CUresult CUDAAPI cuDeviceGetUuid(CUuuid *u, CUdevice d)
{
	CUresult r;

	SG_ENTER("cuDeviceGetUuid");
	if (!u)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	memset(u, 0, sizeof(*u));
	memcpy(u->bytes, "srdsim-gpu", 10);
	u->bytes[15] = (char)d;
	return CUDA_SUCCESS;
}

static int pci_part(CUdevice d, int which)
{
	unsigned dom = 0, bus = 0, dev = 0, fn = 0;

	sscanf(sg.dev[d].pci, "%x:%x:%x.%x", &dom, &bus, &dev, &fn);
	return which == 0 ? (int)dom : which == 1 ? (int)bus : (int)dev;
}

EXPORT CUresult CUDAAPI cuDeviceGetPCIBusId(char *id, int len, CUdevice d)
{
	CUresult r;

	SG_ENTER("cuDeviceGetPCIBusId");
	if (!id || len <= 0)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	snprintf(id, (size_t)len, "%s", sg.dev[d].pci);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuDeviceGetByPCIBusId(CUdevice *d, const char *id)
{
	int i;

	SG_ENTER("cuDeviceGetByPCIBusId");
	if (!d || !id)
		return CUDA_ERROR_INVALID_VALUE;
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	for (i = 0; i < sg.ndev; i++)
		if (!strcasecmp(sg.dev[i].pci, id) || !strcasecmp(sg.dev[i].pci + 5, id)) {
			*d = i;
			return CUDA_SUCCESS;
		}
	return CUDA_ERROR_INVALID_DEVICE;
}

/* Peer access between two stand-in devices of one process: there is no NVLink to report. */
EXPORT CUresult CUDAAPI cuDeviceCanAccessPeer(int *can, CUdevice d, CUdevice peer)
{
	CUresult r;

	SG_ENTER("cuDeviceCanAccessPeer");
	if (!can)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)) || (r = need_dev(peer)))
		return r;
	*can = 0;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuDeviceGetAttribute(int *v, CUdevice_attribute a, CUdevice d)
{
	CUresult r;

	SG_ENTER("cuDeviceGetAttribute");
	if (!v)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	switch (a) {
	case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *v = SG_CC_MAJOR; break;
	case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *v = SG_CC_MINOR; break;
	case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *v = SG_SM_COUNT; break;
	case CU_DEVICE_ATTRIBUTE_WARP_SIZE: *v = SG_WARP_SIZE; break;
	case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *v = SG_MAX_THREADS_PER_BLOCK; break;
	case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *v = SG_SHARED_PER_BLOCK; break;
	case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: *v = SG_SHARED_PER_BLOCK_OPTIN; break;
	case CU_DEVICE_ATTRIBUTE_CLOCK_RATE: *v = SG_CLOCK_KHZ; break;
	case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: *v = SG_MEM_CLOCK_KHZ; break;
	case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: *v = SG_BUS_WIDTH; break;
	case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: *v = (int)SG_L2_BYTES; break;
	case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: *v = pci_part(d, 0); break;
	case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: *v = pci_part(d, 1); break;
	case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: *v = pci_part(d, 2); break;
	case CU_DEVICE_ATTRIBUTE_INTEGRATED: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_TCC_DRIVER: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: *v = 1; break;
	case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: *v = 1; break;
	case CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: *v = 1; break;
	case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: *v = 0; break;
	case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: *v = 1; break;
	case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED: *v = 1; break;
	case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED: *v = SG_GDR_SUPPORTED; break;
	case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS: *v = SG_GDR_FLUSH_OPTIONS; break;
	case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING: *v = SG_GDR_WRITES_ORDERING; break;
	case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED: *v = SG_GDR_WITH_VMM; break;
	case CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED: *v = sg.dmabuf; break;
	default:
		glog("cuDeviceGetAttribute: attribute %d is not in the profile", (int)a);
		sg_event("unknown_device_attribute");
		return CUDA_ERROR_INVALID_VALUE;
	}
	return CUDA_SUCCESS;
}

/* ---- contexts ---- */

struct sg_ctx *sg_current(void)
{
	return ctx_depth ? ctx_stack[ctx_depth - 1] : NULL;
}

int sg_valid_ctx(CUcontext c)
{
	return c && ((struct sg_ctx *)c)->magic == SG_CTX_MAGIC;
}

CUresult sg_need_ctx(struct sg_ctx **ctx)
{
	CUresult r = sg_need_init();

	if (r)
		return r;
	*ctx = sg_current();
	return *ctx ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

EXPORT CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d)
{
	CUresult r;

	SG_ENTER("cuDevicePrimaryCtxRetain");
	if (!c)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	pthread_mutex_lock(&sg.lock);
	sg.dev[d].primary.refs++;
	pthread_mutex_unlock(&sg.lock);
	*c = (CUcontext)&sg.dev[d].primary;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuDevicePrimaryCtxRelease(CUdevice d)
{
	CUresult r;

	SG_ENTER("cuDevicePrimaryCtxRelease");
	if ((r = need_dev(d)))
		return r;
	pthread_mutex_lock(&sg.lock);
	r = sg.dev[d].primary.refs > 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
	if (!r)
		sg.dev[d].primary.refs--;
	pthread_mutex_unlock(&sg.lock);
	return r;
}

EXPORT CUresult CUDAAPI cuDevicePrimaryCtxGetState(CUdevice d, unsigned int *flags, int *active)
{
	CUresult r;

	SG_ENTER("cuDevicePrimaryCtxGetState");
	if (!flags || !active)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	*flags = sg.dev[d].primary_flags;
	*active = sg.dev[d].primary.refs > 0;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuDevicePrimaryCtxSetFlags(CUdevice d, unsigned int flags)
{
	CUresult r;

	SG_ENTER("cuDevicePrimaryCtxSetFlags");
	if ((r = need_dev(d)))
		return r;
	sg.dev[d].primary_flags = flags;
	return CUDA_SUCCESS;
}

/* The CUDA 3.2 form libfabric loads by this name (hmem_cuda.c): a context of its own, made current. */
EXPORT CUresult CUDAAPI cuCtxCreate_v2(CUcontext *c, unsigned int flags, CUdevice d)
{
	struct sg_ctx *x;
	CUresult r;

	SG_ENTER("cuCtxCreate_v2");
	if (!c)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = need_dev(d)))
		return r;
	x = calloc(1, sizeof(*x));
	if (!x)
		return CUDA_ERROR_OUT_OF_MEMORY;
	x->dev = d;
	x->flags = flags;
	x->magic = SG_CTX_MAGIC;
	if (ctx_depth == (int)(sizeof(ctx_stack) / sizeof(ctx_stack[0]))) {
		free(x);
		return CUDA_ERROR_OUT_OF_MEMORY;
	}
	ctx_stack[ctx_depth++] = x;
	*c = (CUcontext)x;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuCtxDestroy(CUcontext c)
{
	struct sg_ctx *x = (struct sg_ctx *)c;
	int i, j;

	SG_ENTER("cuCtxDestroy");
	if (!sg_valid_ctx(c) || x->primary)
		return CUDA_ERROR_INVALID_CONTEXT;
	for (i = j = 0; i < ctx_depth; i++)
		if (ctx_stack[i] != x)
			ctx_stack[j++] = ctx_stack[i];
	ctx_depth = j;
	x->magic = 0;
	free(x);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuCtxGetCurrent(CUcontext *c)
{
	SG_ENTER("cuCtxGetCurrent");
	if (!c)
		return CUDA_ERROR_INVALID_VALUE;
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	*c = (CUcontext)sg_current();
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuCtxSetCurrent(CUcontext c)
{
	SG_ENTER("cuCtxSetCurrent");
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	if (!c) {
		if (ctx_depth)
			ctx_depth--;
		return CUDA_SUCCESS;
	}
	if (!sg_valid_ctx(c))
		return CUDA_ERROR_INVALID_CONTEXT;
	if (ctx_depth)
		ctx_stack[ctx_depth - 1] = (struct sg_ctx *)c;
	else
		ctx_stack[ctx_depth++] = (struct sg_ctx *)c;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuCtxPushCurrent(CUcontext c)
{
	SG_ENTER("cuCtxPushCurrent");
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	if (!sg_valid_ctx(c))
		return CUDA_ERROR_INVALID_CONTEXT;
	if (ctx_depth == (int)(sizeof(ctx_stack) / sizeof(ctx_stack[0])))
		return CUDA_ERROR_OUT_OF_MEMORY;
	ctx_stack[ctx_depth++] = (struct sg_ctx *)c;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuCtxPopCurrent(CUcontext *c)
{
	SG_ENTER("cuCtxPopCurrent");
	if (sg_need_init())
		return CUDA_ERROR_NOT_INITIALIZED;
	if (!ctx_depth)
		return CUDA_ERROR_INVALID_CONTEXT;
	ctx_depth--;
	if (c)
		*c = (CUcontext)ctx_stack[ctx_depth];
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuCtxGetDevice(CUdevice *d)
{
	struct sg_ctx *x;
	CUresult r;

	SG_ENTER("cuCtxGetDevice");
	if (!d)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = sg_need_ctx(&x)))
		return r;
	*d = x->dev;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuCtxGetFlags(unsigned int *flags)
{
	struct sg_ctx *x;
	CUresult r;

	SG_ENTER("cuCtxGetFlags");
	if (!flags)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = sg_need_ctx(&x)))
		return r;
	*flags = x->primary ? sg.dev[x->dev].primary_flags : x->flags;
	return CUDA_SUCCESS;
}

/* Stream capture is not modelled: nothing is ever being captured, so the mode only swaps. */
EXPORT CUresult CUDAAPI cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode *mode)
{
	static __thread CUstreamCaptureMode cur = CU_STREAM_CAPTURE_MODE_GLOBAL;
	CUstreamCaptureMode old;

	SG_ENTER("cuThreadExchangeStreamCaptureMode");
	if (!mode)
		return CUDA_ERROR_INVALID_VALUE;
	old = cur;
	cur = *mode;
	*mode = old;
	return CUDA_SUCCESS;
}

/*
 * NVIDIA's own cudart reaches the driver through private tables it asks for by UUID. They are not a
 * public interface and the stand-in does not have them, so NVIDIA's cudart does not run on it; the
 * stand-in's libcudart.so does. A caller that asks is named in the log.
 */
EXPORT CUresult CUDAAPI cuGetExportTable(const void **table, const CUuuid *id)
{
	char hex[33];
	int i;

	SG_ENTER("cuGetExportTable");
	if (table)
		*table = NULL;
	for (i = 0; id && i < 16; i++)
		snprintf(hex + 2 * i, 3, "%02x", (unsigned char)id->bytes[i]);
	sg_log("cuGetExportTable(%s): NVIDIA's private interface is not available in the GPU stand-in; "
	       "load the stand-in's libcudart.so, not NVIDIA's", id ? hex : "null");
	return CUDA_ERROR_NOT_SUPPORTED;
}

/* ---- the entry point table ---- */

static CUresult unimplemented(const char *name, int ver, int ptds, const void *ret)
{
	Dl_info info;
	const char *from = ret && dladdr(ret, &info) && info.dli_fname ? base_name(info.dli_fname) : "?";
	char what[128];

	snprintf(what, sizeof(what), "unimplemented:%s_v%d%s", name, ver, ptds ? "_ptds" : "");
	sg_event(what);
	sg_log("%s called from %s: not implemented by the GPU stand-in", what + 14, from);
	if (sg.strict)
		abort();
	return CUDA_ERROR_NOT_SUPPORTED;
}

#define X(n, v, p) static CUresult stub_##n##_##v##_##p(void) \
	{ return unimplemented(#n, v, p, __builtin_return_address(0)); }
SRDSIM_GPU_PROCS(X)
#undef X

struct proc {
	const char *name;
	int ver;
	int ptds;
	void *stub;
};
static const struct proc procs[] = {
#define X(n, v, p) { #n, v, p, (void *)stub_##n##_##v##_##p },
	SRDSIM_GPU_PROCS(X)
#undef X
};

/* Every implementation but these two is declared by cuda.h; they are defined below, and above. */
#include "impls.h"
CUresult CUDAAPI cuGetProcAddress_v1(const char *sym, void **pfn, int ver, cuuint64_t flags)
	__asm__("cuGetProcAddress");

/* Each implementation has exactly the type of the PFN typedef of the ABI version it is listed under. */
#define SG_CHECK(api, ver, fn) _Static_assert(__builtin_types_compatible_p(__typeof__(&fn), PFN_##api##_v##ver), \
	#fn " is not the type of PFN_" #api "_v" #ver);
SG_IMPLS(SG_CHECK)

struct impl {
	const char *name;
	int ver;
	void *fn;
};
static const struct impl impls[] = {
#define SG_ENTRY(api, ver, fn) { #api, ver, (void *)fn },
	SG_IMPLS(SG_ENTRY)
#undef SG_ENTRY
};

/*
 * The entry point of sym for a caller built for CUDA version ver: of the ABI versions cudaTypedefs.h has
 * for sym, the newest not newer than ver, its per-thread-default-stream variant when flags ask for one
 * and it has one. The stand-in runs every stream in order on the calling thread (stream.c), so the
 * per-thread and legacy default streams behave alike and share one implementation.
 */
static CUresult lookup(const char *sym, void **pfn, int ver, cuuint64_t flags, CUdriverProcAddressQueryResult *st)
{
	const struct proc *plain = NULL, *ptds = NULL, *best;
	int known = 0, want_ptds = (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) != 0;
	size_t i;

	for (i = 0; i < sizeof(procs) / sizeof(procs[0]); i++) {
		const struct proc *p = &procs[i];

		if (strcmp(p->name, sym))
			continue;
		known = 1;
		if (p->ver > ver)
			continue;
		if (p->ptds && (!ptds || p->ver > ptds->ver))
			ptds = p;
		if (!p->ptds && (!plain || p->ver > plain->ver))
			plain = p;
	}
	best = want_ptds && ptds ? ptds : plain;
	if (!best) {
		*pfn = NULL;
		if (st)
			*st = known ? CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT : CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
		glog("cuGetProcAddress %s v%d: %s", sym, ver, known ? "version not sufficient" : "no such symbol");
		return CUDA_ERROR_NOT_FOUND;
	}
	*pfn = best->stub;
	for (i = 0; plain && i < sizeof(impls) / sizeof(impls[0]); i++)
		if (impls[i].ver == plain->ver && !strcmp(impls[i].name, sym)) {
			*pfn = impls[i].fn;
			break;
		}
	if (st)
		*st = CU_GET_PROC_ADDRESS_SUCCESS;
	glog("cuGetProcAddress %s v%d flags %llu -> v%d%s %s", sym, ver, (unsigned long long)flags, best->ver,
	     best->ptds ? "_ptds" : "", *pfn == best->stub ? "stub" : "implemented");
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuGetProcAddress_v2(const char *sym, void **pfn, int ver, cuuint64_t flags,
					    CUdriverProcAddressQueryResult *st)
{
	SG_ENTER("cuGetProcAddress_v2");
	if (!sym || !pfn)
		return CUDA_ERROR_INVALID_VALUE;
	return lookup(sym, pfn, ver, flags, st);
}

/* The CUDA 11.3 form, which has no query result; exported under the name it had. */
EXPORT CUresult CUDAAPI cuGetProcAddress_v1(const char *sym, void **pfn, int ver, cuuint64_t flags)
{
	SG_ENTER("cuGetProcAddress");
	if (!sym || !pfn)
		return CUDA_ERROR_INVALID_VALUE;
	return lookup(sym, pfn, ver, flags, NULL);
}

/* ---- the contract with the device stand-in (memory.c fills it) ---- */
int sg_pin_va(const void *addr, size_t len, void **host);
int sg_pin_dmabuf(int fd, uint64_t offset, size_t len, void **host);
void sg_unpin(void *host);

EXPORT const struct srdsim_gpu_contract_v1 srdsim_gpu_contract_v1 = {
	.abi = SRDSIM_GPU_CONTRACT_ABI,
	.size = sizeof(struct srdsim_gpu_contract_v1),
	.pin_va = sg_pin_va,
	.pin_dmabuf = sg_pin_dmabuf,
	.unpin = sg_unpin,
};
