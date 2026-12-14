// SPDX-License-Identifier: Apache-2.0
// One NCCL all_reduce between processes, timed and checked element by element: the job that compares a real EFA
// device with the libfabric provider (docs/libfabric-provider.md, "What it costs to run"). Each rank is a process on
// GPU 0 of the ones it can see; the caller picks which physical GPU that is with CUDA_VISIBLE_DEVICES, one rank per
// GPU, the same convention tests/gpu/gin_signal_order.cu and tests/gpu/gin_get.cu already use. On a single host with
// every GPU visible to every rank, run every rank with its own NCCL_HOSTID, so that NCCL treats them as separate
// hosts and goes through the network plugin (aws-ofi-nccl), which reaches the device or the provider through
// libfabric; across real hosts (tests/eks/jobs/6-nccl-2node.yaml) NCCL_HOSTID is not needed; the hosts are real.
//
//   all_reduce RANK NRANKS ID_FILE [BYTES] [ITERS]
//
// BYTES (default 8 MiB) of 32-bit unsigned integers, summed. Element i of rank r holds a value computed from r and i,
// so the expected sum is known and any element that is wrong, missing or misplaced is counted. ITERS (default 20)
// out-of-place all_reduces are timed one by one, each checked after it completes; one untimed warm-up comes first and
// is checked too. Rank 0 prints one line:
//
//   RESULT ranks=2 bytes=8388608 iters=20 wrong=0 min_ms=... median_ms=... max_ms=... busbw_gbs=...
//
// busbw_gbs is NCCL's bus bandwidth for all_reduce at the median, bytes * 2 (n-1) / n / time. Exit status: 0 with no
// wrong element on this rank, 1 with some, 2 for a failed call or bad arguments.
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

__host__ __device__ uint32_t value(uint32_t rank, uint32_t i) {
    return (rank + 1) * 0x9E3779B1u ^ i * 0x85EBCA6Bu;
}

__global__ void fill(uint32_t* p, size_t n, uint32_t rank) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = value(rank, uint32_t(i));
}

__global__ void check(const uint32_t* p, size_t n, uint32_t nranks, unsigned long long* wrong) {
    unsigned long long local = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t want = 0;
        for (uint32_t r = 0; r < nranks; ++r) want += value(r, uint32_t(i));
        local += p[i] != want;
    }
    if (local) atomicAdd(wrong, local);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s RANK NRANKS ID_FILE [BYTES] [ITERS]\n", argv[0]);
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int nranks = int(integer(argv[2], "NRANKS", 2));
    const int rank = int(integer(argv[1], "RANK", 0));
    if (rank >= nranks) { std::fprintf(stderr, "RANK must be less than NRANKS\n"); return 2; }
    const size_t bytes = argc > 4 ? size_t(integer(argv[4], "BYTES", 4)) : size_t(8) << 20;
    const int iters = argc > 5 ? int(integer(argv[5], "ITERS", 1)) : 20;
    const size_t n = bytes / sizeof(uint32_t);

    CHECK_CUDA(cudaSetDevice(0));
    ncclUniqueId id;
    exchange_id(rank, nranks, argv[3], &id);
    ncclComm_t comm;
    CHECK_NCCL(ncclCommInitRank(&comm, nranks, id, rank));

    uint32_t *send, *recv;
    unsigned long long* wrong;
    CHECK_CUDA(cudaMalloc(&send, n * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&recv, n * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&wrong, sizeof(*wrong)));
    CHECK_CUDA(cudaMemset(wrong, 0, sizeof(*wrong)));
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    fill<<<256, 256, 0, stream>>>(send, n, uint32_t(rank));
    CHECK_CUDA(cudaGetLastError());

    std::vector<float> ms;
    for (int it = -1; it < iters; ++it) {
        // A stale result must not pass for a fresh one: the output is cleared before every collective.
        CHECK_CUDA(cudaMemsetAsync(recv, 0xff, n * sizeof(uint32_t), stream));
        CHECK_CUDA(cudaEventRecord(start, stream));
        CHECK_NCCL(ncclAllReduce(send, recv, n, ncclUint32, ncclSum, comm, stream));
        CHECK_CUDA(cudaEventRecord(stop, stream));
        check<<<256, 256, 0, stream>>>(recv, n, uint32_t(nranks), wrong);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float t = 0;
        CHECK_CUDA(cudaEventElapsedTime(&t, start, stop));
        if (it >= 0) ms.push_back(t);
    }
    unsigned long long host_wrong = 0;
    CHECK_CUDA(cudaMemcpy(&host_wrong, wrong, sizeof(host_wrong), cudaMemcpyDeviceToHost));
    std::sort(ms.begin(), ms.end());
    const float median = ms[ms.size() / 2];
    const double busbw = double(n * sizeof(uint32_t)) * 2.0 * (nranks - 1) / nranks / (median * 1e-3) / 1e9;
    if (rank == 0 || host_wrong)
        std::printf("RESULT rank=%d ranks=%d bytes=%zu iters=%d wrong=%llu min_ms=%.3f median_ms=%.3f max_ms=%.3f "
                    "busbw_gbs=%.3f\n", rank, nranks, n * sizeof(uint32_t), iters, host_wrong, ms.front(), median,
                    ms.back(), busbw);
    CHECK_CUDA(cudaFree(send));
    CHECK_CUDA(cudaFree(recv));
    CHECK_CUDA(cudaFree(wrong));
    CHECK_NCCL(ncclCommFinalize(comm));
    CHECK_NCCL(ncclCommDestroy(comm));
    return host_wrong == 0 ? 0 : 1;
}
