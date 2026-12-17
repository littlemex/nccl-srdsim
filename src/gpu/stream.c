/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Streams, events and the GPUDirect RDMA flush of the GPU stand-in.
 *
 * Work enqueued on a stream is done when it is enqueued, on the calling thread. That is one order a
 * real GPU may also run it in, so code that is correct on a GPU is correct here; what it does not show
 * is code that forgets to wait, which the delayed modes planned in docs/gpu-stand-in.md are for. An
 * event is therefore complete when it is recorded.
 */
#define _GNU_SOURCE
#include "gpu.h"

#include <stdlib.h>

#define SG_STREAM_MAGIC 0x5352445353545245ULL
#define SG_EVENT_MAGIC 0x5352445345564e54ULL

struct sg_stream {
	uint64_t magic;
	struct sg_ctx *ctx;
	unsigned flags;
};

struct sg_event {
	uint64_t magic;
	unsigned flags;
	int recorded;
};

static atomic_ulong flushes;

/* NULL is the legacy default stream, 1 and 2 the legacy and per-thread handles of it. */
CUresult sg_check_stream(CUstream s)
{
	struct sg_ctx *ctx;
	CUresult r;

	if ((r = sg_need_ctx(&ctx)))
		return r;
	if ((uintptr_t)s <= 2)
		return CUDA_SUCCESS;
	return ((struct sg_stream *)s)->magic == SG_STREAM_MAGIC ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

EXPORT CUresult CUDAAPI cuStreamCreate(CUstream *s, unsigned int flags)
{
	struct sg_stream *x;
	struct sg_ctx *ctx;
	CUresult r;

	SG_ENTER("cuStreamCreate");
	if (!s)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = sg_need_ctx(&ctx)))
		return r;
	x = calloc(1, sizeof(*x));
	if (!x)
		return CUDA_ERROR_OUT_OF_MEMORY;
	x->magic = SG_STREAM_MAGIC;
	x->ctx = ctx;
	x->flags = flags;
	*s = (CUstream)x;
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuStreamDestroy(CUstream s)
{
	CUresult r;

	SG_ENTER("cuStreamDestroy");
	if ((uintptr_t)s <= 2)
		return CUDA_ERROR_INVALID_HANDLE;
	if ((r = sg_check_stream(s)))
		return r;
	((struct sg_stream *)s)->magic = 0;
	free(s);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuStreamSynchronize(CUstream s)
{
	SG_ENTER("cuStreamSynchronize");
	return sg_check_stream(s);
}

EXPORT CUresult CUDAAPI cuStreamQuery(CUstream s)
{
	SG_ENTER("cuStreamQuery");
	return sg_check_stream(s);
}

EXPORT CUresult CUDAAPI cuCtxSynchronize(void)
{
	struct sg_ctx *ctx;

	SG_ENTER("cuCtxSynchronize");
	return sg_need_ctx(&ctx);
}

EXPORT CUresult CUDAAPI cuEventCreate(CUevent *e, unsigned int flags)
{
	struct sg_event *x;
	struct sg_ctx *ctx;
	CUresult r;

	SG_ENTER("cuEventCreate");
	if (!e)
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = sg_need_ctx(&ctx)))
		return r;
	x = calloc(1, sizeof(*x));
	if (!x)
		return CUDA_ERROR_OUT_OF_MEMORY;
	x->magic = SG_EVENT_MAGIC;
	x->flags = flags;
	*e = (CUevent)x;
	return CUDA_SUCCESS;
}

static struct sg_event *event(CUevent e)
{
	struct sg_event *x = (struct sg_event *)e;

	return x && x->magic == SG_EVENT_MAGIC ? x : NULL;
}

EXPORT CUresult CUDAAPI cuEventDestroy(CUevent e)
{
	struct sg_event *x = event(e);

	SG_ENTER("cuEventDestroy");
	if (!x)
		return CUDA_ERROR_INVALID_HANDLE;
	x->magic = 0;
	free(x);
	return CUDA_SUCCESS;
}

EXPORT CUresult CUDAAPI cuEventRecord(CUevent e, CUstream s)
{
	struct sg_event *x = event(e);
	CUresult r;

	SG_ENTER("cuEventRecord");
	if (!x)
		return CUDA_ERROR_INVALID_HANDLE;
	if ((r = sg_check_stream(s)))
		return r;
	x->recorded = 1;
	return CUDA_SUCCESS;
}

/* An event never recorded is complete, as the driver API documents. */
EXPORT CUresult CUDAAPI cuEventSynchronize(CUevent e)
{
	SG_ENTER("cuEventSynchronize");
	return event(e) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

EXPORT CUresult CUDAAPI cuEventQuery(CUevent e)
{
	SG_ENTER("cuEventQuery");
	return event(e) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

/*
 * The device stand-in writes registered device memory through the alias with ordinary stores, which
 * are visible to the next reader of the alias once the agent has written them; the flush is therefore a
 * full fence, and is counted so a test can show the plugin issued it.
 */
EXPORT CUresult CUDAAPI cuFlushGPUDirectRDMAWrites(CUflushGPUDirectRDMAWritesTarget target,
						   CUflushGPUDirectRDMAWritesScope scope)
{
	struct sg_ctx *ctx;
	CUresult r;

	SG_ENTER("cuFlushGPUDirectRDMAWrites");
	if (target != CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX ||
	    (scope != CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER && scope != CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_ALL_DEVICES))
		return CUDA_ERROR_INVALID_VALUE;
	if ((r = sg_need_ctx(&ctx)))
		return r;
	atomic_thread_fence(memory_order_seq_cst);
	atomic_fetch_add(&flushes, 1);
	return CUDA_SUCCESS;
}
