// SPDX-License-Identifier: Apache-2.0
// Measurement only, not built by CMake: how fast the CPU can get bytes out of device memory, by the two ways the
// plugin's send side could use, with and without a kernel resident and spinning on the device the way DeepEP's
// forwarding kernels are.
//
//   gdr  CPU loads through the GDRCopy BAR mapping (gdr_copy_from_mapping), which is what the plugin does today.
//   d2h  a copy-engine DMA into pinned host memory (cudaMemcpyAsync on a non-blocking stream, then a wait).
//
// Every allocation, stream and pinned buffer is made before the spinning kernel is launched, as the plugin does
// from regMrSym, because page-locked allocation synchronises the context. A d2h copy that has not finished after
// SPIN_BLOCK_S seconds is reported as BLOCKED and the program exits, since such a copy cannot be cancelled.
//
// nvcc -O2 -std=c++17 -arch=sm_100 device_read_paths.cu -lgdrapi -lcuda -o device_read_paths
// ./device_read_paths [spin_blocks]   (default: one block per SM)
#include <cuda.h>
#include <cuda_runtime.h>
#include <gdrapi.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

__global__ void spin(volatile int* stop) {
    if (threadIdx.x == 0) while (*stop == 0) { }
}

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

constexpr size_t kRegion = 64u << 20;        // device bytes each configuration reads from, round robin
constexpr size_t kMaxThreads = 8;
constexpr size_t kMaxBytes = 1u << 20;
constexpr double kRunS = 1.0;                // per configuration
constexpr double kBlockS = 5.0;              // a single d2h copy slower than this is reported as blocked

int main(int argc, char** argv) {
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int spin_blocks = argc > 1 ? std::atoi(argv[1]) : sms;

    void* raw = nullptr;
    CK(cudaMalloc(&raw, kRegion + GPU_PAGE_SIZE));
    const uintptr_t dev = (reinterpret_cast<uintptr_t>(raw) + GPU_PAGE_SIZE - 1) & ~uintptr_t(GPU_PAGE_SIZE - 1);
    CK(cudaMemset(reinterpret_cast<void*>(dev), 0x5a, kRegion));
    unsigned flag = 1;
    if (cuPointerSetAttribute(&flag, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, dev) != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuPointerSetAttribute failed\n"); return 2;
    }

    gdr_t g = gdr_open();
    if (g == nullptr) { std::fprintf(stderr, "gdr_open failed (is gdrdrv loaded?)\n"); return 2; }
    gdr_mh_t mh;
    if (gdr_pin_buffer(g, dev, kRegion, 0, 0, &mh) != 0) { std::fprintf(stderr, "gdr_pin_buffer failed\n"); return 2; }
    void* bar = nullptr;
    if (gdr_map(g, mh, &bar, kRegion) != 0) { std::fprintf(stderr, "gdr_map failed\n"); return 2; }
    gdr_info_t info{};
    gdr_get_info(g, mh, &info);
    const char* mapped = static_cast<const char*>(bar) + (dev - info.va);

    std::vector<void*> host(kMaxThreads);
    std::vector<cudaStream_t> streams(kMaxThreads);
    for (size_t t = 0; t < kMaxThreads; ++ t) {
        CK(cudaHostAlloc(&host[t], kMaxBytes, cudaHostAllocDefault));
        CK(cudaStreamCreateWithFlags(&streams[t], cudaStreamNonBlocking));
    }
    int* stop = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&stop), sizeof(int), cudaHostAllocMapped));
    *stop = 0;
    int* stop_dev = nullptr;
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&stop_dev), stop, 0));
    cudaStream_t spin_stream;
    CK(cudaStreamCreateWithFlags(&spin_stream, cudaStreamNonBlocking));
    CK(cudaDeviceSynchronize());

    const size_t sizes[] = {8u << 10, 64u << 10, 1u << 20};
    const size_t threads[] = {1, 2, 4, 8};

    auto run = [&](const char* path, bool spinning, size_t bytes, size_t nthreads) {
        std::atomic<uint64_t> ops{0};
        std::atomic<bool> blocked{false};
        const auto start = Clock::now();
        std::vector<std::thread> pool;
        for (size_t t = 0; t < nthreads; ++ t)
            pool.emplace_back([&, t] {
                const size_t slots = kRegion / bytes;
                size_t i = t;
                while (secs(start, Clock::now()) < kRunS) {
                    const size_t off = (i % slots) * bytes;
                    i += nthreads;
                    if (path[0] == 'g') {
                        gdr_copy_from_mapping(mh, host[t], mapped + off, bytes);
                    } else {
                        const auto t0 = Clock::now();
                        CK(cudaMemcpyAsync(host[t], reinterpret_cast<void*>(dev + off), bytes, cudaMemcpyDeviceToHost,
                                           streams[t]));
                        while (cudaStreamQuery(streams[t]) == cudaErrorNotReady)
                            if (secs(t0, Clock::now()) > kBlockS) { blocked = true; return; }
                    }
                    ++ ops;
                }
            });
        for (auto& th : pool) th.join();
        const double s = secs(start, Clock::now());
        if (blocked) {
            std::printf("read path=%s spin=%d bytes=%zu threads=%zu BLOCKED (a copy did not finish in %.0f s)\n",
                        path, spinning ? spin_blocks : 0, bytes, nthreads, kBlockS);
            std::fflush(stdout);
            std::_Exit(3);
        }
        const double n = static_cast<double>(ops.load());
        std::printf("read path=%s spin=%d bytes=%zu threads=%zu GBps=%.3f us_per_op=%.2f\n", path,
                    spinning ? spin_blocks : 0, bytes, nthreads, n * bytes / s / 1e9, s * 1e6 * nthreads / n);
        std::fflush(stdout);
    };

    for (int phase = 0; phase < 2; ++ phase) {
        const bool spinning = phase == 1;
        if (spinning) {
            spin<<<spin_blocks, 32, 0, spin_stream>>>(stop_dev);
            CK(cudaGetLastError());
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        for (const char* path : {"gdr", "d2h"})
            for (size_t b : sizes)
                for (size_t n : threads) run(path, spinning, b, n);
        if (spinning) {
            *stop = 1;
            CK(cudaStreamSynchronize(spin_stream));
        }
    }
    std::printf("done\n");
    return 0;
}
