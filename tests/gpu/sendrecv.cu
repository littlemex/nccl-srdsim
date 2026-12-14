// SPDX-License-Identifier: Apache-2.0
// One NCCL send/recv ring between processes, timed and checked element by element, the point-to-point counterpart of
// all_reduce.cu for the 2-node bandwidth measurement (docs/eks-validation.md, test 6). Rank r sends BYTES to rank
// (r+1) mod NRANKS and, in the same group, receives BYTES from rank (r-1+NRANKS) mod NRANKS: every rank both sends
// and receives on every iteration, which is what a ring all_reduce's point-to-point step actually does and what
// nccl-srdsim's device stand-in (docs/device-stand-in.md) is itself built to reorder.
//
// Each rank is a process on GPU 0 of the ones it can see; the caller picks which physical GPU that is with
// CUDA_VISIBLE_DEVICES, one rank per GPU (tests/gpu/all_reduce.cu's convention).
//
//   sendrecv RANK NRANKS ID_FILE [BYTES] [ITERS]
//
// BYTES (default 8 MiB) of 32-bit unsigned integers. Element i of what rank r sends holds value(r, i); the receiver
// checks it against the same function evaluated with the sender's rank, so a wrong, missing or misplaced element is
// counted on the receiving side. ITERS (default 20) rounds are timed one by one after one untimed warm-up. Rank 0
// prints one line:
//
//   RESULT rank=0 ranks=2 bytes=8388608 iters=20 wrong=0 min_ms=... median_ms=... max_ms=... bw_gbs=...
//
// bw_gbs is BYTES / time at the median: the one-directional send (equivalently receive) rate each rank sustains,
// not NCCL's all-reduce busbw convention (there is no collective here to normalize by). Exit status: 0 with no wrong
// element on this rank, 1 with some, 2 for a failed call or bad arguments.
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

__global__ void check(const uint32_t* p, size_t n, uint32_t from_rank, unsigned long long* wrong) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t want = value(from_rank, uint32_t(i));
        if (p[i] != want) atomicAdd(wrong, 1ull);
    }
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
    const int peer_send = (rank + 1) % nranks;
    const int peer_recv = (rank - 1 + nranks) % nranks;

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
        CHECK_CUDA(cudaMemsetAsync(recv, 0xff, n * sizeof(uint32_t), stream));
        CHECK_CUDA(cudaEventRecord(start, stream));
        CHECK_NCCL(ncclGroupStart());
        CHECK_NCCL(ncclSend(send, n, ncclUint32, peer_send, comm, stream));
        CHECK_NCCL(ncclRecv(recv, n, ncclUint32, peer_recv, comm, stream));
        CHECK_NCCL(ncclGroupEnd());
        CHECK_CUDA(cudaEventRecord(stop, stream));
        check<<<256, 256, 0, stream>>>(recv, n, uint32_t(peer_recv), wrong);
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
    const double bw = double(n * sizeof(uint32_t)) / (median * 1e-3) / 1e9;
    if (rank == 0 || host_wrong)
        std::printf("RESULT rank=%d ranks=%d bytes=%zu iters=%d wrong=%llu min_ms=%.3f median_ms=%.3f max_ms=%.3f "
                    "bw_gbs=%.3f\n", rank, nranks, n * sizeof(uint32_t), iters, host_wrong, ms.front(), median,
                    ms.back(), bw);
    CHECK_CUDA(cudaFree(send));
    CHECK_CUDA(cudaFree(recv));
    CHECK_CUDA(cudaFree(wrong));
    CHECK_NCCL(ncclCommFinalize(comm));
    CHECK_NCCL(ncclCommDestroy(comm));
    return host_wrong == 0 ? 0 : 1;
}
