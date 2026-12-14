// SPDX-License-Identifier: Apache-2.0
// One NCCL all-to-all between processes, timed and checked element by element, alongside all_reduce.cu and
// sendrecv.cu for the 2-node bandwidth measurement (docs/eks-validation.md, test 6). Every rank sends a distinct
// CHUNK_BYTES chunk to every rank including itself and receives one from every rank, all in one NCCL group so every
// pair is in flight together (what stresses every EFA rail NCCL has mapped to this rank at once, unlike sendrecv.cu's
// single peer in each direction). The self chunk is a cudaMemcpy, not a send to one's own rank.
//
// Each rank is a process on GPU 0 of the ones it can see; the caller picks which physical GPU that is with
// CUDA_VISIBLE_DEVICES, one rank per GPU (tests/gpu/all_reduce.cu's convention).
//
//   all_to_all RANK NRANKS ID_FILE [CHUNK_BYTES] [ITERS]
//
// CHUNK_BYTES (default 1 MiB) of 32-bit unsigned integers per destination. The chunk rank r sends to destination d
// holds value(r, d*chunk_elts + i) at element i; the receiver checks the chunk it got from source s at
// value(s, own_rank*chunk_elts + i), so a wrong, missing or misplaced element from any one source is counted. ITERS
// (default 20) rounds are timed one by one after one untimed warm-up. Rank 0 prints one line:
//
//   RESULT rank=0 ranks=2 chunk_bytes=1048576 iters=20 wrong=0 min_ms=... median_ms=... max_ms=... aggbw_gbs=...
//
// aggbw_gbs is (CHUNK_BYTES * NRANKS) / time at the median: the volume one rank hands to ncclGroupEnd (every
// destination's chunk together) divided by time, not NCCL's all-reduce busbw convention. Exit status: 0 with no
// wrong element on this rank, 1 with some, 2 for a failed call or bad arguments.
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

__host__ __device__ uint32_t value(uint32_t rank, uint32_t i) {
    return (rank + 1) * 0x9E3779B1u ^ i * 0x85EBCA6Bu;
}

// Fills the whole send buffer (every destination's chunk, concatenated) with value(rank, flat index).
__global__ void fill(uint32_t* p, size_t n, uint32_t rank) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = value(rank, uint32_t(i));
}

// Checks the whole recv buffer: element at flat index m = source * chunk_elts + i must equal
// value(source, my_rank * chunk_elts + i), the element that source's fill() put in the chunk addressed to my_rank.
__global__ void check(const uint32_t* p, size_t n, size_t chunk_elts, uint32_t my_rank, unsigned long long* wrong) {
    for (size_t m = blockIdx.x * size_t(blockDim.x) + threadIdx.x; m < n; m += size_t(gridDim.x) * blockDim.x) {
        const uint32_t source = uint32_t(m / chunk_elts);
        const uint32_t i = uint32_t(m % chunk_elts);
        const uint32_t want = value(source, my_rank * uint32_t(chunk_elts) + i);
        if (p[m] != want) atomicAdd(wrong, 1ull);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s RANK NRANKS ID_FILE [CHUNK_BYTES] [ITERS]\n", argv[0]);
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int nranks = int(integer(argv[2], "NRANKS", 2));
    const int rank = int(integer(argv[1], "RANK", 0));
    if (rank >= nranks) { std::fprintf(stderr, "RANK must be less than NRANKS\n"); return 2; }
    const size_t chunk_bytes = argc > 4 ? size_t(integer(argv[4], "CHUNK_BYTES", 4)) : size_t(1) << 20;
    const int iters = argc > 5 ? int(integer(argv[5], "ITERS", 1)) : 20;
    const size_t chunk_elts = chunk_bytes / sizeof(uint32_t);
    const size_t n = chunk_elts * size_t(nranks);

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
        for (int d = 0; d < nranks; ++d) {
            if (d == rank) {
                CHECK_CUDA(cudaMemcpyAsync(recv + size_t(d) * chunk_elts, send + size_t(d) * chunk_elts,
                                            chunk_elts * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream));
                continue;
            }
            CHECK_NCCL(ncclSend(send + size_t(d) * chunk_elts, chunk_elts, ncclUint32, d, comm, stream));
            CHECK_NCCL(ncclRecv(recv + size_t(d) * chunk_elts, chunk_elts, ncclUint32, d, comm, stream));
        }
        CHECK_NCCL(ncclGroupEnd());
        CHECK_CUDA(cudaEventRecord(stop, stream));
        check<<<256, 256, 0, stream>>>(recv, n, chunk_elts, uint32_t(rank), wrong);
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
    const double aggbw = double(chunk_bytes) * nranks / (median * 1e-3) / 1e9;
    if (rank == 0 || host_wrong)
        std::printf("RESULT rank=%d ranks=%d chunk_bytes=%zu iters=%d wrong=%llu min_ms=%.3f median_ms=%.3f "
                    "max_ms=%.3f aggbw_gbs=%.3f\n", rank, nranks, chunk_bytes, iters, host_wrong, ms.front(), median,
                    ms.back(), aggbw);
    CHECK_CUDA(cudaFree(send));
    CHECK_CUDA(cudaFree(recv));
    CHECK_CUDA(cudaFree(wrong));
    CHECK_NCCL(ncclCommFinalize(comm));
    CHECK_NCCL(ncclCommDestroy(comm));
    return host_wrong == 0 ? 0 : 1;
}
