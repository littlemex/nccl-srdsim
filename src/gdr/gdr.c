/* SPDX-License-Identifier: Apache-2.0 */
/*
 * A GDRCopy stand-in: libgdrapi.so for the GPU stand-in (src/gpu).
 *
 * GDRCopy lets host code read and write GPU memory through a CPU mapping of the GPU's BAR: gdr_pin_buffer
 * pins a range of device memory, gdr_map maps it into the process, and gdr_copy_to_mapping and
 * gdr_copy_from_mapping copy through that mapping. On the GPU stand-in, device memory is a PROT_NONE
 * reservation at the device address, and the memory behind it is reached only through the stand-in's
 * contract (src/gpu/srdsim_gpu_contract.h). This library is that contract presented as GDRCopy's API: a
 * pin is a pin_va, a mapping is the host address pin_va returned.
 *
 * Every function is declared by the pinned GDRCopy release's own gdrapi.h (GDRCOPY_TAG in versions.env),
 * which this file includes, so a definition that no longer matches the header does not compile.
 *
 * It works only beside the GPU stand-in: gdr_open looks the contract up in an already loaded libcuda.so.1
 * and, without one (no GPU stand-in, or NVIDIA's driver), fails as GDRCopy does without its kernel module.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <gdrapi.h>

#include "../gpu/srdsim_gpu_contract.h"

#define EXPORT __attribute__((visibility("default")))
#define GDR_MAGIC 0x5352445347445231ULL	/* "SRDSGDR1" */
#define PIN_MAGIC 0x53524453474450ULL	/* "SRDSGDP" */

/* What the stand-in says gdrdrv is: the release its header comes from (assumed; no gdrdrv is read). */
#define STANDIN_DRIVER_MAJOR GDR_API_MAJOR_VERSION
#define STANDIN_DRIVER_MINOR GDR_API_MINOR_VERSION

struct pin {
	uint64_t magic;
	struct pin *next;
	unsigned long addr;	/* device address pinned */
	size_t size;
	unsigned char *host;	/* where the contract makes it reachable */
	int mapped;
};

struct gdr {
	uint64_t magic;
	pthread_mutex_t lock;
	struct pin *pins;
	const struct srdsim_gpu_contract_v1 *c;
};

static struct {
	pthread_mutex_t lock;
	unsigned long long opened, refused, pins, maps, to_gpu, from_gpu, bad_handle;
	int log;
} st = { .lock = PTHREAD_MUTEX_INITIALIZER, .log = -1 };

static void gdr_log(const char *fmt, ...)
{
	va_list ap;

	if (st.log < 0) {
		const char *v = getenv("SRDSIM_GDR_LOG");

		st.log = v && *v == '1';
	}
	if (!st.log)
		return;
	va_start(ap, fmt);
	fprintf(stderr, "[srdsim-gdr %d] ", (int)getpid());
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

static void count(unsigned long long *field, unsigned long long n)
{
	__atomic_add_fetch(field, n, __ATOMIC_RELAXED);
}

/* Written once per process at exit, to SRDSIM_GDR_STATS (appended), as one line. */
__attribute__((destructor)) static void write_stats(void)
{
	const char *path = getenv("SRDSIM_GDR_STATS");
	int fd;

	if (!path || !*path)
		return;
	fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	if (fd < 0)
		return;
	dprintf(fd, "{\"pid\":%d,\"opened\":%llu,\"refused\":%llu,\"pins\":%llu,\"maps\":%llu,"
		    "\"to_gpu\":%llu,\"from_gpu\":%llu,\"bad_handle\":%llu}\n", (int)getpid(), st.opened, st.refused,
		st.pins, st.maps, st.to_gpu, st.from_gpu, st.bad_handle);
	close(fd);
}

static const struct srdsim_gpu_contract_v1 *contract(void)
{
	const struct srdsim_gpu_contract_v1 *c;
	void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);

	if (!h)
		return NULL;
	c = dlsym(h, SRDSIM_GPU_CONTRACT_SYMBOL);
	dlclose(h);	/* the GPU stand-in is built -z nodelete; this does not unload it */
	if (c && (c->abi != SRDSIM_GPU_CONTRACT_ABI || c->size != sizeof(*c))) {
		gdr_log("the GPU stand-in's contract is ABI %u size %u, this needs ABI %u size %zu", c->abi, c->size,
			SRDSIM_GPU_CONTRACT_ABI, sizeof(*c));
		return NULL;
	}
	return c;
}

static int valid(gdr_t g)
{
	return g && g->magic == GDR_MAGIC;
}

/* The pin a handle names, if it is one of g's; with g->lock held. */
static struct pin *pin_of(gdr_t g, gdr_mh_t handle)
{
	struct pin *p;

	for (p = g->pins; p; p = p->next)
		if ((unsigned long)p == handle.h && p->magic == PIN_MAGIC)
			return p;
	count(&st.bad_handle, 1);
	return NULL;
}

EXPORT gdr_t gdr_open(void)
{
	const struct srdsim_gpu_contract_v1 *c = contract();
	struct gdr *g;

	if (!c) {
		count(&st.refused, 1);
		gdr_log("no GPU stand-in in this process: there is no device memory to map");
		errno = ENODEV;
		return NULL;
	}
	g = calloc(1, sizeof(*g));
	if (!g)
		return NULL;
	g->magic = GDR_MAGIC;
	g->c = c;
	pthread_mutex_init(&g->lock, NULL);
	count(&st.opened, 1);
	return g;
}

EXPORT int gdr_close(gdr_t g)
{
	struct pin *p, *n;

	if (!valid(g))
		return EINVAL;
	for (p = g->pins; p; p = n) {	/* GDRCopy unpins what is left when its driver handle closes */
		n = p->next;
		g->c->unpin(p->host);
		p->magic = 0;
		free(p);
	}
	g->magic = 0;
	pthread_mutex_destroy(&g->lock);
	free(g);
	return 0;
}

EXPORT int gdr_pin_buffer_v2(gdr_t g, unsigned long addr, size_t size, uint32_t flags, gdr_mh_t *handle)
{
	struct pin *p;
	void *host;
	int r;

	if (!valid(g) || !handle || !size)
		return EINVAL;
	/* FORCE_PCIE is for coherent (C2C) platforms; the GPU stand-in is a PCIe GPU */
	if (flags != GDR_PIN_FLAG_DEFAULT)
		return EINVAL;
	r = g->c->pin_va((const void *)addr, size, &host);
	if (r) {
		gdr_log("pin of %#lx+%zu refused: %s", addr, size, r == ENOENT ? "not GPU memory" : strerror(r));
		return EINVAL;
	}
	p = calloc(1, sizeof(*p));
	if (!p) {
		g->c->unpin(host);
		return ENOMEM;
	}
	*p = (struct pin){ .magic = PIN_MAGIC, .addr = addr, .size = size, .host = host };
	pthread_mutex_lock(&g->lock);
	p->next = g->pins;
	g->pins = p;
	pthread_mutex_unlock(&g->lock);
	handle->h = (unsigned long)p;
	count(&st.pins, 1);
	return 0;
}

EXPORT int gdr_pin_buffer(gdr_t g, unsigned long addr, size_t size, uint64_t p2p_token, uint32_t va_space,
			  gdr_mh_t *handle)
{
	return gdr_pin_buffer_v2(g, addr, size, GDR_PIN_FLAG_DEFAULT, handle);
}

EXPORT int gdr_unpin_buffer(gdr_t g, gdr_mh_t handle)
{
	struct pin **pp, *p = NULL;

	if (!valid(g))
		return EINVAL;
	pthread_mutex_lock(&g->lock);
	for (pp = &g->pins; *pp; pp = &(*pp)->next)
		if ((unsigned long)*pp == handle.h) {
			p = *pp;
			*pp = p->next;
			break;
		}
	pthread_mutex_unlock(&g->lock);
	if (!p) {
		count(&st.bad_handle, 1);
		return EINVAL;
	}
	g->c->unpin(p->host);
	p->magic = 0;
	free(p);
	return 0;
}

EXPORT int gdr_get_callback_flag(gdr_t g, gdr_mh_t handle, int *flag)
{
	int r = 0;

	if (!valid(g) || !flag)
		return EINVAL;
	pthread_mutex_lock(&g->lock);
	if (!pin_of(g, handle))
		r = EINVAL;
	pthread_mutex_unlock(&g->lock);
	if (!r)
		*flag = 0;	/* the GPU stand-in's pin keeps the allocation; it is never invalidated under one */
	return r;
}

EXPORT int gdr_get_info_v2(gdr_t g, gdr_mh_t handle, gdr_info_v2_t *info)
{
	struct pin *p;

	if (!valid(g) || !info)
		return EINVAL;
	pthread_mutex_lock(&g->lock);
	p = pin_of(g, handle);
	if (p)
		*info = (gdr_info_v2_t){ .va = p->addr, .mapped_size = p->size, .page_size = GPU_PAGE_SIZE,
					 .mapped = p->mapped, .wc_mapping = 1, .mapping_type = GDR_MAPPING_TYPE_WC };
	pthread_mutex_unlock(&g->lock);
	return p ? 0 : EINVAL;
}

/* The obsolete first version, which GDRCopy still exports for binaries built against it. */
struct gdr_info_v1 {
	uint64_t va;
	uint64_t mapped_size;
	uint32_t page_size;
	uint64_t tm_cycles;
	uint32_t cycles_per_ms;
	unsigned mapped:1;
	unsigned wc_mapping:1;
};
#undef gdr_get_info
EXPORT int gdr_get_info(gdr_t g, gdr_mh_t handle, struct gdr_info_v1 *info);
EXPORT int gdr_get_info(gdr_t g, gdr_mh_t handle, struct gdr_info_v1 *info)
{
	gdr_info_v2_t v2;
	int r;

	if (!info)
		return EINVAL;
	r = gdr_get_info_v2(g, handle, &v2);
	if (!r)
		*info = (struct gdr_info_v1){ .va = v2.va, .mapped_size = v2.mapped_size, .page_size = v2.page_size,
					      .mapped = v2.mapped, .wc_mapping = v2.wc_mapping };
	return r;
}

EXPORT int gdr_map_v2(gdr_t g, gdr_mh_t handle, void **ptr_va, size_t size, int flags)
{
	struct pin *p;
	int r = 0;

	if (!valid(g) || !ptr_va)
		return EINVAL;
	if (flags != GDR_MAP_FLAG_DEFAULT && flags != GDR_MAP_FLAG_REQ_WC_MAPPING)
		return EINVAL;	/* the mapping is write-combined, as GDRCopy's default */
	pthread_mutex_lock(&g->lock);
	p = pin_of(g, handle);
	if (!p || p->mapped || size > p->size)
		r = EINVAL;
	else {
		p->mapped = 1;
		*ptr_va = p->host;
	}
	pthread_mutex_unlock(&g->lock);
	if (!r)
		count(&st.maps, 1);
	return r;
}

EXPORT int gdr_map(gdr_t g, gdr_mh_t handle, void **va, size_t size)
{
	return gdr_map_v2(g, handle, va, size, GDR_MAP_FLAG_DEFAULT);
}

EXPORT int gdr_unmap(gdr_t g, gdr_mh_t handle, void *va, size_t size)
{
	struct pin *p;
	int r = 0;

	if (!valid(g))
		return EINVAL;
	pthread_mutex_lock(&g->lock);
	p = pin_of(g, handle);
	if (!p || !p->mapped || va != p->host || size > p->size)
		r = EINVAL;
	else
		p->mapped = 0;
	pthread_mutex_unlock(&g->lock);
	return r;
}

/*
 * The copies get no gdr_t, so the handle is trusted as GDRCopy trusts it; what is checked is that the
 * range lies inside the pin the handle names.
 */
static int in_mapping(gdr_mh_t handle, const void *map_d_ptr, size_t size)
{
	const struct pin *p = (const struct pin *)handle.h;
	const unsigned char *at = map_d_ptr;

	if (!p || p->magic != PIN_MAGIC || !p->mapped || at < p->host || size > p->size ||
	    (size_t)(at - p->host) > p->size - size) {
		count(&st.bad_handle, 1);
		return 0;
	}
	return 1;
}

EXPORT int gdr_copy_to_mapping(gdr_mh_t handle, void *map_d_ptr, const void *h_ptr, size_t size)
{
	if (!in_mapping(handle, map_d_ptr, size) || !h_ptr)
		return EINVAL;
#ifdef GDR_MUTATION_DROP_WRITES
	/* Wrong on purpose, for the CI's control: writes into GPU memory are counted but never made. */
	count(&st.to_gpu, size);
	return 0;
#endif
	memcpy(map_d_ptr, h_ptr, size);
	__atomic_thread_fence(__ATOMIC_SEQ_CST);	/* GDRCopy fences write-combined stores before returning */
	count(&st.to_gpu, size);
	return 0;
}

EXPORT int gdr_copy_from_mapping(gdr_mh_t handle, void *h_ptr, const void *map_d_ptr, size_t size)
{
	if (!in_mapping(handle, map_d_ptr, size) || !h_ptr)
		return EINVAL;
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	memcpy(h_ptr, map_d_ptr, size);
	count(&st.from_gpu, size);
	return 0;
}

EXPORT void gdr_runtime_get_version(int *major, int *minor)
{
	*major = GDR_API_MAJOR_VERSION;
	*minor = GDR_API_MINOR_VERSION;
}

EXPORT int gdr_driver_get_version(gdr_t g, int *major, int *minor)
{
	if (!valid(g) || !major || !minor)
		return EINVAL;
	*major = STANDIN_DRIVER_MAJOR;
	*minor = STANDIN_DRIVER_MINOR;
	return 0;
}

EXPORT int gdr_get_attribute(gdr_t g, gdr_attr_t attr, int *v)
{
	if (!valid(g) || !v)
		return EINVAL;
	switch (attr) {
	case GDR_ATTR_USE_PERSISTENT_MAPPING:
		*v = 1;	/* a mapping stays valid until unmapped, as with persistent mappings */
		return 0;
	case GDR_ATTR_SUPPORT_PIN_FLAG_FORCE_PCIE:
		*v = 0;
		return 0;
	default:
		return EINVAL;
	}
}

EXPORT int gdr_get_mapping_type_string(gdr_mapping_type_t mapping_type, const char **pstr)
{
	static const char *const names[] = { "NONE", "WC", "CACHING", "DEVICE" };

	if (!pstr || mapping_type < 0 || mapping_type >= GDR_MAPPING_TYPE_MAX)
		return EINVAL;
	*pstr = names[mapping_type];
	return 0;
}
