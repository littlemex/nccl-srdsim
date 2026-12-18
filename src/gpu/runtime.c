/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The GPU stand-in's libcudart.so: the CUDA runtime calls that aws-ofi-nccl, libfabric and their tests
 * make, each done through the stand-in's driver (libcuda.so.1, which this library links), the way the
 * runtime is layered on the driver. NVIDIA's runtime cannot be used instead: it reaches the driver
 * through private tables (cuGetExportTable) that the stand-in does not have.
 *
 * Runtime calls bind the thread to its device's primary context on first use, as the runtime does;
 * driver calls do not. A runtime error code is the driver's with the same number: the codes the stand-in
 * returns have the same value in both enumerations (CUDA_ERROR_INVALID_VALUE and cudaErrorInvalidValue
 * are 1, ..._NOT_SUPPORTED 801, and so on). Any other runtime call is absent from this library, so a
 * program that needs one fails to load or to find it, naming it.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))
#define SG_STR_(x) #x
#define SG_STR(x) SG_STR_(x)
#define SG_TABLES_FILE SG_STR(gen/cuda-CUDA_VERSION_NUMBER.h)
#include SG_TABLES_FILE
#include "register.h"

static __thread int cur_dev;
static __thread int bound = -1;
static __thread cudaError_t last;

void sg_rt_set_last_error(int e)
{
	last = (cudaError_t)e;
}

static cudaError_t ret(CUresult r)
{
	cudaError_t e = (cudaError_t)r;

	if (e != cudaSuccess)
		last = e;
	return e;
}

/* cuInit once, then this thread's device's primary context current. */
static CUresult bind(void)
{
	CUcontext c;
	CUresult r;

	if (bound == cur_dev)
		return CUDA_SUCCESS;
	if ((r = cuInit(0)))
		return r;
	if ((r = cuDevicePrimaryCtxRetain(&c, cur_dev)) || (r = cuCtxSetCurrent(c)))
		return r;
	bound = cur_dev;
	return CUDA_SUCCESS;
}

#define BIND() do { CUresult r_ = bind(); if (r_) return ret(r_); } while (0)

EXPORT cudaError_t cudaRuntimeGetVersion(int *v)
{
	if (!v)
		return ret(CUDA_ERROR_INVALID_VALUE);
	*v = CUDART_VERSION;
	return cudaSuccess;
}

EXPORT cudaError_t cudaDriverGetVersion(int *v)
{
	return ret(cuDriverGetVersion(v));
}

EXPORT cudaError_t cudaGetDriverEntryPointByVersion(const char *symbol, void **fn, unsigned int version,
						    unsigned long long flags,
						    enum cudaDriverEntryPointQueryResult *status)
{
	CUdriverProcAddressQueryResult st = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
	CUresult r;

	if ((r = cuInit(0)))
		return ret(r);
	r = cuGetProcAddress(symbol, fn, (int)version, flags, &st);
	if (status)
		*status = (enum cudaDriverEntryPointQueryResult)st;
	/* The runtime reports a symbol it could not find through status, not as an error. */
	return r == CUDA_ERROR_NOT_FOUND ? cudaSuccess : ret(r);
}

EXPORT cudaError_t cudaGetDriverEntryPoint(const char *symbol, void **fn, unsigned long long flags,
					   enum cudaDriverEntryPointQueryResult *status)
{
	return cudaGetDriverEntryPointByVersion(symbol, fn, CUDART_VERSION, flags, status);
}

EXPORT const char *cudaGetErrorName(cudaError_t e)
{
	switch (e) {
#define X(n) case n: return #n;
	SRDSIM_GPU_RT_ERRORS(X)
#undef X
	default:
		return "cudaErrorUnknown";
	}
}

EXPORT const char *cudaGetErrorString(cudaError_t e)
{
	return cudaGetErrorName(e);
}

EXPORT cudaError_t cudaGetLastError(void)
{
	cudaError_t e = last;

	last = cudaSuccess;
	return e;
}

EXPORT cudaError_t cudaPeekAtLastError(void)
{
	return last;
}

EXPORT cudaError_t cudaGetDeviceCount(int *n)
{
	CUresult r;

	if ((r = cuInit(0)))
		return ret(r == CUDA_ERROR_NO_DEVICE ? CUDA_ERROR_NO_DEVICE : r);
	return ret(cuDeviceGetCount(n));
}

EXPORT cudaError_t cudaGetDevice(int *d)
{
	if (!d)
		return ret(CUDA_ERROR_INVALID_VALUE);
	*d = cur_dev;
	return cudaSuccess;
}

EXPORT cudaError_t cudaSetDevice(int d)
{
	int n;
	CUresult r;

	if ((r = cuInit(0)) || (r = cuDeviceGetCount(&n)))
		return ret(r);
	if (d < 0 || d >= n)
		return ret(CUDA_ERROR_INVALID_DEVICE);
	cur_dev = d;
	return ret(bind());
}

EXPORT cudaError_t cudaDeviceSynchronize(void)
{
	BIND();
	return ret(cuCtxSynchronize());
}

EXPORT cudaError_t cudaDeviceGetAttribute(int *v, enum cudaDeviceAttr a, int d)
{
	CUresult r;

	if ((r = cuInit(0)))
		return ret(r);
	/* cudaDeviceAttr and CUdevice_attribute share their values */
	return ret(cuDeviceGetAttribute(v, (CUdevice_attribute)a, d));
}

EXPORT cudaError_t cudaDeviceGetPCIBusId(char *id, int len, int d)
{
	CUresult r;

	if ((r = cuInit(0)))
		return ret(r);
	return ret(cuDeviceGetPCIBusId(id, len, d));
}

EXPORT cudaError_t cudaDeviceCanAccessPeer(int *can, int d, int peer)
{
	CUresult r;

	if ((r = cuInit(0)))
		return ret(r);
	return ret(cuDeviceCanAccessPeer(can, d, peer));
}

EXPORT cudaError_t cudaMalloc(void **p, size_t n)
{
	CUdeviceptr d = 0;
	CUresult r;

	if (!p)
		return ret(CUDA_ERROR_INVALID_VALUE);
	BIND();
	if (!n) {
		*p = NULL;
		return cudaSuccess;
	}
	r = cuMemAlloc(&d, n);
	*p = (void *)d;
	return ret(r);
}

EXPORT cudaError_t cudaFree(void *p)
{
	BIND();
	return ret(cuMemFree((CUdeviceptr)p));
}

static CUresult memcpy_kind(void *dst, const void *src, size_t n, enum cudaMemcpyKind kind, CUstream s, int async)
{
	CUdeviceptr d = (CUdeviceptr)dst, sp = (CUdeviceptr)src;

	switch (kind) {
	case cudaMemcpyHostToDevice:
		return async ? cuMemcpyHtoDAsync(d, src, n, s) : cuMemcpyHtoD(d, src, n);
	case cudaMemcpyDeviceToHost:
		return async ? cuMemcpyDtoHAsync(dst, sp, n, s) : cuMemcpyDtoH(dst, sp, n);
	case cudaMemcpyDeviceToDevice:
		return async ? cuMemcpyDtoDAsync(d, sp, n, s) : cuMemcpyDtoD(d, sp, n);
	case cudaMemcpyHostToHost:
	case cudaMemcpyDefault:
		return async ? cuMemcpyAsync(d, sp, n, s) : cuMemcpy(d, sp, n);
	default:
		return CUDA_ERROR_INVALID_VALUE;
	}
}

EXPORT cudaError_t cudaMemcpy(void *dst, const void *src, size_t n, enum cudaMemcpyKind kind)
{
	BIND();
	return ret(memcpy_kind(dst, src, n, kind, NULL, 0));
}

EXPORT cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t n, enum cudaMemcpyKind kind, cudaStream_t s)
{
	BIND();
	return ret(memcpy_kind(dst, src, n, kind, (CUstream)s, 1));
}

EXPORT cudaError_t cudaMemset(void *p, int v, size_t n)
{
	BIND();
	return ret(cuMemsetD8((CUdeviceptr)p, (unsigned char)v, n));
}

EXPORT cudaError_t cudaMemsetAsync(void *p, int v, size_t n, cudaStream_t s)
{
	BIND();
	return ret(cuMemsetD8Async((CUdeviceptr)p, (unsigned char)v, n, (CUstream)s));
}

EXPORT cudaError_t cudaHostAlloc(void **p, size_t n, unsigned int flags)
{
	BIND();
	return ret(cuMemHostAlloc(p, n, flags));
}

EXPORT cudaError_t cudaMallocHost(void **p, size_t n)
{
	return cudaHostAlloc(p, n, 0);
}

EXPORT cudaError_t cudaFreeHost(void *p)
{
	BIND();
	return ret(cuMemFreeHost(p));
}

EXPORT cudaError_t cudaHostRegister(void *p, size_t n, unsigned int flags)
{
	BIND();
	return ret(cuMemHostRegister(p, n, flags));
}

EXPORT cudaError_t cudaHostUnregister(void *p)
{
	BIND();
	return ret(cuMemHostUnregister(p));
}

EXPORT cudaError_t cudaHostGetDevicePointer(void **d, void *p, unsigned int flags)
{
	CUdeviceptr dp = 0;
	CUresult r;

	BIND();
	r = cuMemHostGetDevicePointer(&dp, p, flags);
	if (!r)
		*d = (void *)dp;
	return ret(r);
}

EXPORT cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *a, const void *p)
{
	CUpointer_attribute q[3] = { CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
				     CU_POINTER_ATTRIBUTE_DEVICE_POINTER };
	unsigned int type = 0;
	int dev = -2;
	CUdeviceptr dp = 0;
	void *data[3] = { &type, &dev, &dp };
	CUresult r;

	if (!a)
		return ret(CUDA_ERROR_INVALID_VALUE);
	BIND();
	if ((r = cuPointerGetAttributes(3, q, data, (CUdeviceptr)p)))
		return ret(r);
	memset(a, 0, sizeof(*a));
	a->type = type == CU_MEMORYTYPE_DEVICE ? cudaMemoryTypeDevice :
		  type == CU_MEMORYTYPE_HOST ? cudaMemoryTypeHost : cudaMemoryTypeUnregistered;
	a->device = type ? dev : -2;
	a->devicePointer = type ? (void *)dp : NULL;
	a->hostPointer = type == CU_MEMORYTYPE_HOST ? (void *)p : NULL;
	return cudaSuccess;
}

EXPORT cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned int flags)
{
	BIND();
	return ret(cuStreamCreate((CUstream *)s, flags));
}

EXPORT cudaError_t cudaStreamCreate(cudaStream_t *s)
{
	return cudaStreamCreateWithFlags(s, 0);
}

EXPORT cudaError_t cudaStreamDestroy(cudaStream_t s)
{
	BIND();
	return ret(cuStreamDestroy((CUstream)s));
}

EXPORT cudaError_t cudaStreamSynchronize(cudaStream_t s)
{
	BIND();
	return ret(cuStreamSynchronize((CUstream)s));
}

EXPORT cudaError_t cudaStreamQuery(cudaStream_t s)
{
	BIND();
	return ret(cuStreamQuery((CUstream)s));
}

EXPORT cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, unsigned int flags)
{
	BIND();
	return ret(cuEventCreate((CUevent *)e, flags));
}

EXPORT cudaError_t cudaEventCreate(cudaEvent_t *e)
{
	return cudaEventCreateWithFlags(e, 0);
}

EXPORT cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s)
{
	BIND();
	return ret(cuEventRecord((CUevent)e, (CUstream)s));
}

EXPORT cudaError_t cudaEventSynchronize(cudaEvent_t e)
{
	BIND();
	return ret(cuEventSynchronize((CUevent)e));
}

EXPORT cudaError_t cudaEventQuery(cudaEvent_t e)
{
	BIND();
	return ret(cuEventQuery((CUevent)e));
}

EXPORT cudaError_t cudaEventDestroy(cudaEvent_t e)
{
	BIND();
	return ret(cuEventDestroy((CUevent)e));
}

/* CUDA IPC needs a descriptor passed between processes; not modelled yet, and said so. */
static cudaError_t no_ipc(const char *what)
{
	fprintf(stderr, "srdsim gpu: %s: CUDA IPC is not modelled by the GPU stand-in\n", what);
	return ret(CUDA_ERROR_NOT_SUPPORTED);
}

EXPORT cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t *h, void *p)
{
	(void)h; (void)p;
	return no_ipc("cudaIpcGetMemHandle");
}

EXPORT cudaError_t cudaIpcOpenMemHandle(void **p, cudaIpcMemHandle_t h, unsigned int flags)
{
	(void)p; (void)h; (void)flags;
	return no_ipc("cudaIpcOpenMemHandle");
}

EXPORT cudaError_t cudaIpcCloseMemHandle(void *p)
{
	(void)p;
	return no_ipc("cudaIpcCloseMemHandle");
}
