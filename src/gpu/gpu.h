/* SPDX-License-Identifier: Apache-2.0 */
/* State shared by the GPU stand-in's driver (driver.c, memory.c, stream.c). Not an interface. */
#ifndef SRDSIM_GPU_H
#define SRDSIM_GPU_H

#include <cuda.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define EXPORT __attribute__((visibility("default")))
#define SG_MAX_DEVICES 32

void sg_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
extern int sg_log_on;
#define glog(...) do { if (sg_log_on) sg_log(__VA_ARGS__); } while (0)

/*
 * One counter per implemented entry point, and which libraries called it: the evidence that a call
 * happened, and from whom. SG_ENTER() at the top of every entry point.
 */
struct sg_counter {
	const char *name;
	atomic_ulong calls;
	struct sg_counter *next;
	const void *caller_base[4];	/* the load addresses of the first four distinct callers */
	char caller[4][64];
	atomic_ulong caller_calls[4];
	atomic_int registered;
};
void sg_count(struct sg_counter *c, const void *ret);
#define SG_ENTER(n) do { static struct sg_counter c_ = { .name = n }; \
	sg_count(&c_, __builtin_return_address(0)); } while (0)
/* Counts something that is not a call: an unknown attribute, a host fault. */
void sg_event(const char *what);

struct sg_ctx {
	int dev;
	unsigned flags;
	int primary;
	int refs;			/* primary: cuDevicePrimaryCtxRetain count */
	uint64_t magic;
};
#define SG_CTX_MAGIC 0x5352445347505543ULL

struct sg_device {
	char pci[16];			/* dddd:bb:dd.f */
	struct sg_ctx primary;
	unsigned primary_flags;
};

struct sg_state {
	pthread_mutex_t lock;
	int initialized;		/* cuInit succeeded */
	int ndev;
	struct sg_device dev[SG_MAX_DEVICES];
	int strict;			/* SRDSIM_GPU_STRICT=1: a call to an unimplemented entry point aborts */
	int dmabuf;			/* SRDSIM_GPU_DMABUF, default 1 */
	int host_access;		/* SRDSIM_GPU_DEVICE_MEMORY=host: device memory is also host-addressable */
};
extern struct sg_state sg;

/* The current context of this thread: NULL when none. */
struct sg_ctx *sg_current(void);
/* CUDA_SUCCESS with *ctx the current context, or the error the driver gives for its absence. */
CUresult sg_need_ctx(struct sg_ctx **ctx);
CUresult sg_need_init(void);
int sg_valid_ctx(CUcontext c);

/* memory.c */
enum sg_kind { SG_DEVICE = 1, SG_HOST_ALLOC, SG_HOST_REGISTERED, SG_VMM };
struct sg_phys;
struct sg_range {
	uintptr_t base;
	size_t size;
	enum sg_kind kind;
	int dev;
	unsigned char *alias;		/* where host code reaches the bytes; == base for host memory */
	int fd;				/* memfd behind device memory, -1 for host memory */
	uint64_t fd_off;		/* offset of base in fd */
	struct sg_phys *phys;		/* SG_VMM: the physical allocation mapped */
	unsigned long long id;
	int sync_memops;
	unsigned flags;			/* cuMemHostAlloc / cuMemHostRegister flags */
	struct sg_ctx *ctx;
	atomic_int pins;
	struct sg_range *next;
};
/* Under sg.lock: the range holding [p, p + len), or NULL. */
struct sg_range *sg_find(uintptr_t p, size_t len);
/* Where host code reaches [p, p + len): the alias for device memory, p for host memory or unknown
 * addresses; NULL when the range is device memory only partly. */
void *sg_host_view(uintptr_t p, size_t len, int *is_device);
void sg_memory_atexit(void);

#endif
