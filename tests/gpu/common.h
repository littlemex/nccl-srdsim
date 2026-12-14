// SPDX-License-Identifier: Apache-2.0
// What the GPU tests share: error checks, the exchange of NCCL's unique id, and argument parsing.
#pragma once

#include <cuda_runtime.h>
#include <nccl.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

#define CHECK_CUDA(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)
#define CHECK_NCCL(x) do { ncclResult_t r_ = (x); if (r_ != ncclSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, ncclGetErrorString(r_)); std::exit(2); } } while (0)

// Rank 0 makes NCCL's unique id reach the other `nranks - 1` ranks, within `timeout_s` (default 60).
//
// `where` is either a real address, "tcp://HOST:PORT", or (kept for tests/gpu/run.sh, where every rank
// really is a process of the one host that script runs on, with no network between them to use) a path
// in a directory all ranks can read. HOST is only the connecting side's business; rank 0 always listens
// on every interface, so one literal string works for a rank reached over loopback and one reached
// through a Kubernetes Service alike, which is what lets the same call serve a local sibling process and
// a process on the peer host without the caller telling the two apart.
static void exchange_id(int rank, int nranks, const std::string& where, ncclUniqueId* id,
                         int timeout_s = 60) {
    static const std::string tcp_prefix = "tcp://";
    if (where.compare(0, tcp_prefix.size(), tcp_prefix) != 0) {
        // The legacy, same-host form.
        if (rank == 0) {
            CHECK_NCCL(ncclGetUniqueId(id));
            const std::string tmp = where + ".tmp";
            std::ofstream(tmp, std::ios::binary).write(reinterpret_cast<const char*>(id), sizeof(*id));
            std::rename(tmp.c_str(), where.c_str());
            return;
        }
        for (int waited = 0; waited < timeout_s * 10; ++waited) {
            std::ifstream in(where, std::ios::binary);
            if (in.read(reinterpret_cast<char*>(id), sizeof(*id))) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::fprintf(stderr, "no unique id in %s after %d s\n", where.c_str(), timeout_s);
        std::exit(2);
    }

    const size_t colon = where.rfind(':');
    if (colon == std::string::npos || colon <= tcp_prefix.size()) {
        std::fprintf(stderr, "bad rendezvous address '%s', want tcp://HOST:PORT\n", where.c_str());
        std::exit(2);
    }
    const std::string host = where.substr(tcp_prefix.size(), colon - tcp_prefix.size());
    const std::string port = where.substr(colon + 1);

    if (rank == 0) {
        CHECK_NCCL(ncclGetUniqueId(id));
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_PASSIVE;
        addrinfo* res = nullptr;
        if (getaddrinfo(nullptr, port.c_str(), &hints, &res) != 0) {
            std::fprintf(stderr, "cannot resolve port %s to listen on\n", port.c_str());
            std::exit(2);
        }
        int lfd = -1;
        for (addrinfo* p = res; p; p = p->ai_next) {
            lfd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (lfd < 0) continue;
            const int one = 1;
            setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            if (bind(lfd, p->ai_addr, p->ai_addrlen) == 0) break;
            close(lfd);
            lfd = -1;
        }
        freeaddrinfo(res);
        if (lfd < 0 || listen(lfd, nranks > 0 ? nranks : 1) != 0) {
            std::fprintf(stderr, "cannot listen on port %s: %s\n", port.c_str(), std::strerror(errno));
            std::exit(2);
        }
        // Every other rank connects once, local sibling and peer-host rank alike; none of them is told
        // apart from any other, so this only needs to count them, not name them.
        for (int served = 0; served < nranks - 1;) {
            const int cfd = accept(lfd, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                std::fprintf(stderr, "accept on port %s: %s\n", port.c_str(), std::strerror(errno));
                std::exit(2);
            }
            size_t sent = 0;
            const char* buf = reinterpret_cast<const char*>(id);
            while (sent < sizeof(*id)) {
                const ssize_t n = send(cfd, buf + sent, sizeof(*id) - sent, 0);
                if (n <= 0) break;
                sent += static_cast<size_t>(n);
            }
            close(cfd);
            if (sent == sizeof(*id)) ++served;   // a short write leaves this one rank to try again
        }
        close(lfd);
        return;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    for (;;) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) == 0) {
            for (addrinfo* p = res; p; p = p->ai_next) {
                const int fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
                if (fd < 0) continue;
                if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
                    size_t got = 0;
                    char* buf = reinterpret_cast<char*>(id);
                    while (got < sizeof(*id)) {
                        const ssize_t n = recv(fd, buf + got, sizeof(*id) - got, 0);
                        if (n <= 0) break;
                        got += static_cast<size_t>(n);
                    }
                    close(fd);
                    if (got == sizeof(*id)) {
                        freeaddrinfo(res);
                        return;
                    }
                } else {
                    close(fd);
                }
            }
            freeaddrinfo(res);
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            std::fprintf(stderr, "could not fetch the unique id from %s after %d s\n", where.c_str(), timeout_s);
            std::exit(2);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

static long integer(const char* s, const char* what, long least) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < least) {
        std::fprintf(stderr, "%s must be an integer of at least %ld, got '%s'\n", what, least, s);
        std::exit(2);
    }
    return v;
}
