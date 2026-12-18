/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The registration calls nvcc's generated host code makes from constructors before main (or before dlopen
 * returns): __cudaRegisterFatBinary, __cudaRegisterFunction, __cudaRegisterVar, __cudaRegisterFatBinaryEnd
 * and __cudaUnregisterFatBinary. The stand-in records what each registration hands over, so the engine can
 * read the device code of the very binary that is running; it executes nothing.
 *
 * The wrapper nvcc passes is { u32 magic, u32 version, image, filename_or_fatbins }. Version 1 points at one
 * fatbinary image. Version 2 is what the device-link stub (nvcc -dlink) registers once for all the
 * relocatable objects of a library: the image is the linked one, and filename_or_fatbins is a null-terminated
 * array of the objects' relocatable fatbinaries, filled by the objects' constructors before this call.
 *
 * With SRDSIM_GPU_REGISTRATIONS=FILE, each registration appends one block to FILE when it ends:
 *
 *   fatbin <n> pid <pid> version <v> image <bytes> <fnv64> modules <m> functions <f> vars <r>
 *   module <i> <bytes> <fnv64>                 (one per relocatable fatbinary of a version-2 wrapper)
 *   function <device name>                     (one per __cudaRegisterFunction)
 *
 * fnv64 is FNV-1a over the image's bytes, so a reader of the binary on disk can tell it found the same images.
 * Each block is one write() to FILE opened for appending, so the blocks of processes sharing FILE never
 * interleave. After __cudaUnregisterFatBinary (the library is being unloaded) the registration keeps its
 * counts and names but no longer points into the library: its image, module and host pointers are NULL, and
 * __cudaGetKernel no longer finds its functions.
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "register.h"

#define EXPORT __attribute__((visibility("default")))

#define SG_WRAPPER_MAGIC	0x466243B1u
#define SG_IMAGE_MAGIC		0xBA55ED50u
#define SG_MAX_MODULES		(1u << 16)	/* far above NCCL 2.32's 129; a larger count is a malformed array */

struct sg_wrapper {
	uint32_t magic;
	uint32_t version;
	const void *image;
	const void *filename_or_fatbins;
};

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct sg_registration *regs;
static unsigned nregs;

static size_t image_size(const void *p)
{
	const unsigned char *b = p;
	uint32_t magic;
	uint16_t hdr;
	uint64_t size;

	if (!p)
		return 0;
	memcpy(&magic, b, 4);
	memcpy(&hdr, b + 6, 2);
	memcpy(&size, b + 8, 8);
	if (magic != SG_IMAGE_MAGIC || hdr < 16 || size > (1ull << 40))
		return 0;
	return (size_t)(hdr + size);
}

static uint64_t fnv64(const void *p, size_t n)
{
	const unsigned char *b = p;
	uint64_t h = 1469598103934665603ull;

	for (size_t i = 0; i < n; i++) {
		h ^= b[i];
		h *= 1099511628211ull;
	}
	return h;
}

static void report(const struct sg_registration *r)
{
	const char *path = getenv("SRDSIM_GPU_REGISTRATIONS");
	char *buf = NULL;
	size_t len = 0;
	FILE *f;
	int fd;

	if (!path || !*path || !(f = open_memstream(&buf, &len)))
		return;
	fprintf(f, "fatbin %u pid %d version %u image %zu %016llx modules %u functions %u vars %u\n", r->index,
		(int)getpid(), r->version, r->image_size, (unsigned long long)fnv64(r->image, r->image_size),
		r->nmodules, r->nfunctions, r->nvars);
	for (unsigned i = 0; i < r->nmodules; i++)
		fprintf(f, "module %u %zu %016llx\n", i, r->module_size[i],
			(unsigned long long)fnv64(r->modules[i], r->module_size[i]));
	for (unsigned i = 0; i < r->nfunctions; i++)
		fprintf(f, "function %s\n", r->functions[i]);
	if (fclose(f))
		len = 0;
	fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
	if (fd >= 0) {
		if (len && write(fd, buf, len) != (ssize_t)len)
			fprintf(stderr, "srdsim gpu: %s: a short write of registration %u\n", path, r->index);
		close(fd);
	}
	free(buf);
}

EXPORT void **__cudaRegisterFatBinary(void *fatCubin)
{
	const struct sg_wrapper *w = fatCubin;
	struct sg_registration *r, *grown;
	unsigned n = 0;

	pthread_mutex_lock(&mu);
	grown = realloc(regs, (nregs + 1) * sizeof(*regs));
	if (!grown) {
		pthread_mutex_unlock(&mu);
		fprintf(stderr, "srdsim gpu: __cudaRegisterFatBinary: out of memory\n");
		abort();
	}
	regs = grown;
	r = calloc(1, sizeof(*r));
	if (!r)
		abort();
	r->index = nregs;
	if (!w || w->magic != SG_WRAPPER_MAGIC) {
		fprintf(stderr, "srdsim gpu: __cudaRegisterFatBinary: not a fatbinary wrapper (magic 0x%x)\n",
			w ? w->magic : 0);
	} else {
		r->version = w->version;
		r->image = w->image;
		r->image_size = image_size(w->image);
		if (w->version == 2 && w->filename_or_fatbins) {
			const void *const *a = w->filename_or_fatbins;

			while (n < SG_MAX_MODULES && a[n])
				n++;
			if (n == SG_MAX_MODULES && a[n])
				fprintf(stderr, "srdsim gpu: __cudaRegisterFatBinary: more than %u relocatable fatbinaries; "
					"the array is taken as malformed and only the first %u are recorded\n",
					SG_MAX_MODULES, SG_MAX_MODULES);
			r->modules = calloc(n ? n : 1, sizeof(*r->modules));
			r->module_size = calloc(n ? n : 1, sizeof(*r->module_size));
			if (!r->modules || !r->module_size)
				abort();
			for (unsigned i = 0; i < n; i++) {
				r->modules[i] = a[i];
				r->module_size[i] = image_size(a[i]);
				if (!r->module_size[i])
					fprintf(stderr, "srdsim gpu: __cudaRegisterFatBinary: relocatable fatbinary %u "
						"is not an image\n", i);
			}
			r->nmodules = n;
		}
	}
	memcpy(&regs[nregs], r, sizeof(*r));
	free(r);
	n = ++nregs;
	pthread_mutex_unlock(&mu);
	/* The handle is the registration's index plus one, stable when the array grows. */
	return (void **)(uintptr_t)n;
}

/* The registration a handle names; called with mu held. */
static struct sg_registration *of(void **h)
{
	uintptr_t i = (uintptr_t)h;

	return i >= 1 && i <= nregs ? &regs[i - 1] : NULL;
}

EXPORT void __cudaRegisterFatBinaryEnd(void **h)
{
	struct sg_registration *r;

	pthread_mutex_lock(&mu);
	r = of(h);
	if (r) {
		r->ended = 1;
		report(r);
	}
	pthread_mutex_unlock(&mu);
}

EXPORT void __cudaUnregisterFatBinary(void **h)
{
	struct sg_registration *r;

	pthread_mutex_lock(&mu);
	r = of(h);
	if (r && !r->unregistered) {
		r->unregistered = 1;
		r->image = NULL;
		for (unsigned i = 0; i < r->nmodules; i++)
			r->modules[i] = NULL;
		for (unsigned i = 0; i < r->nfunctions; i++)
			r->function_hosts[i] = NULL;
	}
	pthread_mutex_unlock(&mu);
}

static char *dup_or_die(const char *s)
{
	char *d = strdup(s ? s : "");

	if (!d)
		abort();
	return d;
}

EXPORT void __cudaRegisterFunction(void **h, const char *hostFun, char *deviceFun, const char *deviceName,
				   int thread_limit, void *tid, void *bid, void *bDim, void *gDim, int *wSize)
{
	struct sg_registration *r;

	(void)deviceFun; (void)thread_limit; (void)tid; (void)bid; (void)bDim; (void)gDim; (void)wSize;
	pthread_mutex_lock(&mu);
	r = of(h);
	if (r && !r->unregistered) {
		char **names = realloc(r->functions, (r->nfunctions + 1) * sizeof(*names));
		const void **hosts = realloc(r->function_hosts, (r->nfunctions + 1) * sizeof(*hosts));

		if (!names || !hosts)
			abort();
		r->functions = names;
		r->function_hosts = hosts;
		r->functions[r->nfunctions] = dup_or_die(deviceName);
		r->function_hosts[r->nfunctions] = hostFun;
		r->nfunctions++;
	}
	pthread_mutex_unlock(&mu);
}

EXPORT void __cudaRegisterVar(void **h, char *hostVar, char *deviceAddress, const char *deviceName, int ext,
			      size_t size, int constant, int global)
{
	struct sg_registration *r;

	(void)hostVar; (void)deviceAddress; (void)deviceName; (void)ext; (void)size; (void)constant; (void)global;
	pthread_mutex_lock(&mu);
	r = of(h);
	if (r && !r->unregistered)
		r->nvars++;
	pthread_mutex_unlock(&mu);
}

/*
 * The kernel handle of a registered host stub (CUDA 12.x and later host code asks for it). The handle is an
 * opaque token the stand-in can map back to the registration: (registration << 20 | function) + 1. A stub that
 * was never registered gets cudaErrorInvalidDeviceFunction (98), as the runtime answers.
 */
EXPORT int __cudaGetKernel(void **kernel, const void *hostFun)
{
	int rc = 98;

	pthread_mutex_lock(&mu);
	for (unsigned r = 0; r < nregs && rc; r++)
		for (unsigned f = 0; hostFun && !regs[r].unregistered && f < regs[r].nfunctions; f++)
			if (regs[r].function_hosts[f] == hostFun && f < (1u << 20)) {
				if (kernel)
					*kernel = (void *)(((uintptr_t)r << 20 | f) + 1);
				rc = 0;
				break;
			}
	pthread_mutex_unlock(&mu);
	return rc;
}

/* What host code generated for kernel<<<grid, block, shmem, stream>>> calls, in order: push, pop, launch. */
struct sg_dim3 { unsigned x, y, z; };
static __thread struct sg_config { struct sg_dim3 grid, block; size_t shmem; void *stream; int set; } config;

EXPORT unsigned __cudaPushCallConfiguration(struct sg_dim3 grid, struct sg_dim3 block, size_t shmem, void *stream)
{
	config = (struct sg_config){ grid, block, shmem, stream, 1 };
	return 0;
}

EXPORT int __cudaPopCallConfiguration(struct sg_dim3 *grid, struct sg_dim3 *block, size_t *shmem, void **stream)
{
	if (!config.set)
		return 1;	/* cudaErrorInvalidValue: a pop without a push */
	if (grid)
		*grid = config.grid;
	if (block)
		*block = config.block;
	if (shmem)
		*shmem = config.shmem;
	if (stream)
		*stream = config.stream;
	config.set = 0;
	return 0;
}

/* Called once per registration before its first launch; the stand-in has nothing to load. */
EXPORT char __cudaInitModule(void **h)
{
	(void)h;
	return 1;
}

/*
 * Running a kernel is the engine's (src/gpuexec), which the stand-in does not load yet: a launch is refused,
 * named, with cudaErrorNotSupported (801), never silently skipped.
 */
EXPORT int __cudaLaunchKernel(void *kernel, struct sg_dim3 grid, struct sg_dim3 block, void **args, size_t shmem,
			      void *stream)
{
	uintptr_t token = (uintptr_t)kernel - 1, r = token >> 20, f = token & ((1u << 20) - 1);
	const char *name = "an unregistered kernel";

	(void)grid; (void)block; (void)args; (void)shmem; (void)stream;
	pthread_mutex_lock(&mu);
	if (kernel && r < nregs && !regs[r].unregistered && f < regs[r].nfunctions)
		name = regs[r].functions[f];	/* owned by the registration */
	fprintf(stderr, "srdsim gpu: __cudaLaunchKernel %s: running a kernel needs the execution engine, not loaded\n",
		name);
	pthread_mutex_unlock(&mu);
	sg_rt_set_last_error(SG_ERROR_NOT_SUPPORTED);
	return SG_ERROR_NOT_SUPPORTED;
}
