/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Two real NIXL agents, two real processes (separate address spaces -- a transfer that only checks
 * its own process's view of memory would pass even if the layer underneath ignored the remote key
 * entirely and just memcpy'd locally), moving host memory through NIXL's LIBFABRIC backend.
 *
 *   two_agent_transfer ROLE RENDEZVOUS_DIR SIZE OP SEED
 *
 * ROLE is "initiator" or "target". RENDEZVOUS_DIR holds each side's metadata blob (getLocalMD),
 * exchanged by writing to a temp file and renaming into place -- no listener thread, no port, no
 * ordering race between the two sides starting (Fable 5.2's design review, round 2: sendLocalMD/
 * fetchRemoteMD's listen thread needs a port, which two agents on one CI runner can collide on, and
 * races if the initiator reaches the target before its listener is up). SIZE is the transfer size in
 * bytes. OP is "WRITE" or "READ".
 *
 * The initiator's buffer is filled with a position-dependent pattern bracketed by canary words before
 * and after it, and the target's buffer is pre-filled with the complement of that pattern (never the
 * same bytes the transfer is supposed to produce), so a transfer that silently did nothing, or that
 * only moved part of the range, is caught by the exact content check -- not just an exit code.
 *
 * SEED folds into the pattern each side both fills its own buffer with and checks the transfer's result
 * against; it does not need to be shared with the peer. When both sides are given the same SEED (the
 * ordinary case), each side's check is checking the bytes the peer actually produced, because the peer
 * used that same SEED. ci/nixl_two_agent.sh's "corrupt" mode gives the two sides different SEEDs on
 * purpose, as a negative control: each side still checks against its own SEED, so the checked and the
 * actual bytes now disagree, and the content check must fail -- proving it is not vacuous.
 */
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "nixl.h"
#include "nixl_descriptors.h"
#include "nixl_params.h"

namespace {

constexpr uint32_t kCanary = 0xC0FFEE42u;
constexpr int kCanaryWords = 4; // words before and after the payload, each side's own allocation

[[noreturn]] void
die(const std::string &where, nixl_status_t st) {
    std::cerr << "FAIL " << where << " nixl_status_t=" << st << "\n";
    std::exit(1);
}

void
check(bool ok, const std::string &what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        std::exit(1);
    }
}

// Position-dependent so a transfer that landed shifted, truncated, or byte-swapped is caught, not
// just one that did nothing. seed==0 reproduces the original, unseeded stream exactly. The seed is
// folded in AFTER the hash, not before: XOR-then-hash would throw seed's low bits away, making two
// different small seeds produce identical bytes at every position -- ci/nixl_two_agent.sh's "corrupt"
// mode found this on real CI (run 49722620902: both sides still passed with seed_initiator=1 vs
// seed_target=0, the check never failing).
//
// Depends on all of i's bits, not just the low ones: taking the TOP byte of a 64-bit multiplicative
// hash (not a right-shift-by-3 of a 32-bit one) means a segment displaced by any multiple of a power of
// two up to 2^56 still changes the byte at every position (fable-5.2 review of this PR, round 2: the
// previous (i*2654435761u)>>3 construction's output bits [3..10] of the product depend only on i's bits
// [0..10] -- carries only ever propagate upward through a multiply -- so i and i+2048 produced
// identical bytes at every position; a segment landing displaced by any multiple of 2 KiB, or two such
// segments swapped, passed the content check undetected).
uint8_t
patternByte(size_t i, uint32_t seed) {
    uint64_t h = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
    return static_cast<uint8_t>((h >> 56) ^ seed);
}

// Writes str to path atomically from this process's point of view: a reader that opens `path` either
// does not find it yet, or finds the whole content (rename is atomic on the same filesystem).
void
atomicWrite(const std::string &path, const std::string &content) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        check(static_cast<bool>(f), "open " + tmp + " for write");
        f.write(content.data(), static_cast<std::streamsize>(content.size()));
        check(static_cast<bool>(f), "write " + tmp);
    }
    check(::rename(tmp.c_str(), path.c_str()) == 0, "rename " + tmp + " -> " + path);
}

std::string
waitAndRead(const std::string &path, int timeoutS) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeoutS);
    for (;;) {
        std::ifstream f(path, std::ios::binary);
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            return ss.str();
        }
        check(std::chrono::steady_clock::now() < deadline, "timed out waiting for " + path);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

struct Buffer {
    std::unique_ptr<uint8_t[]> mem;
    uint8_t *payload; // kCanaryWords*4 bytes in from mem.get()
    size_t size;

    explicit Buffer(size_t n) : size(n) {
        size_t total = n + 2 * kCanaryWords * sizeof(uint32_t);
        mem = std::make_unique<uint8_t[]>(total);
        payload = mem.get() + kCanaryWords * sizeof(uint32_t);
    }

    size_t
    total() const {
        return size + 2 * kCanaryWords * sizeof(uint32_t);
    }

    // front sits at mem.get(), always 4-byte aligned (kCanaryWords*4 bytes in from an allocation
    // operator new[] already aligns for any fundamental type). back sits at payload+size, which is
    // NOT guaranteed 4-byte aligned for an odd size (every size this file's own test matrix uses but
    // 4194304 is odd mod 4), so both canaries go through memcpy rather than a uint32_t* cast: casting
    // a misaligned pointer to uint32_t* and dereferencing it is undefined behaviour in C++ even though
    // x86 tolerates it at runtime (fable-5.2 review of this PR, 2026-12-16).
    void
    markCanaries() {
        for (int i = 0; i < kCanaryWords; i++) {
            std::memcpy(mem.get() + i * sizeof(uint32_t), &kCanary, sizeof(uint32_t));
            std::memcpy(payload + size + i * sizeof(uint32_t), &kCanary, sizeof(uint32_t));
        }
    }

    void
    checkCanaries(const std::string &who) const {
        for (int i = 0; i < kCanaryWords; i++) {
            uint32_t front, back;
            std::memcpy(&front, mem.get() + i * sizeof(uint32_t), sizeof(uint32_t));
            std::memcpy(&back, payload + size + i * sizeof(uint32_t), sizeof(uint32_t));
            check(front == kCanary, who + " front canary " + std::to_string(i) + " was overwritten");
            check(back == kCanary, who + " back canary " + std::to_string(i) + " was overwritten");
        }
    }
};

} // namespace

int
main(int argc, char **argv) {
    if (argc != 6) {
        std::cerr << "usage: " << argv[0] << " initiator|target RENDEZVOUS_DIR SIZE WRITE|READ SEED\n";
        return 2;
    }
    std::cout.setf(std::ios::unitbuf); // flushed line by line: a log killed by a timeout still shows
                                        // whatever ran before it, instead of losing it in a stdio buffer.
    const std::string role = argv[1];
    const std::string dir = argv[2];
    const size_t size = std::stoul(argv[3]);
    const std::string op_name = argv[4];
    const uint32_t seed = static_cast<uint32_t>(std::stoul(argv[5]));
    // An unrecognized role silently became "target" (anything that isn't literally "initiator"), and
    // an unrecognized op_name silently became WRITE below -- a typo in either argument would run a
    // real transfer under the wrong label instead of failing loudly (fable-5.2 review of this PR,
    // round 2). Every caller (ci/nixl_two_agent.sh) already only ever passes exactly these four
    // strings; this only catches a future caller's typo, not anything currently happening.
    if (role != "initiator" && role != "target") {
        std::cerr << "usage: " << argv[0] << " initiator|target RENDEZVOUS_DIR SIZE WRITE|READ SEED\n";
        return 2;
    }
    if (op_name != "WRITE" && op_name != "READ") {
        std::cerr << "usage: " << argv[0] << " initiator|target RENDEZVOUS_DIR SIZE WRITE|READ SEED\n";
        return 2;
    }
    const bool initiator = (role == "initiator");
    const std::string self_name = initiator ? "initiator" : "target";
    const std::string peer_name = initiator ? "target" : "initiator";

    nixlAgentConfig cfg(/*useProgThread=*/true);
    nixlAgent agent(self_name, cfg);

    nixl_b_params_t params;
    nixl_mem_list_t mems;
    nixl_status_t st = agent.getPluginParams("LIBFABRIC", mems, params);
    if (st != NIXL_SUCCESS) {
        // The no-standin control's expected failure: with the device stand-in's libibverbs/libefa
        // removed, the real efa provider sees no EFA devices, and the plugin that depends on finding
        // one refuses to come up. Printed for the orchestrator to grep on a stable, numeric signal
        // rather than a log string that may read differently release to release.
        die("getPluginParams", st);
    }
    nixlBackendH *backend = nullptr;
    st = agent.createBackend("LIBFABRIC", params, backend);
    if (st != NIXL_SUCCESS) {
        die("createBackend", st);
    }
    std::cout << self_name << ": createBackend LIBFABRIC nixl_status_t=" << st << " (NIXL_SUCCESS)\n";

    nixl_opt_args_t extra;
    extra.backends.push_back(backend);

    Buffer buf(size);
    if (initiator) {
        for (size_t i = 0; i < size; i++) buf.payload[i] = patternByte(i, seed);
    } else {
        for (size_t i = 0; i < size; i++) buf.payload[i] = static_cast<uint8_t>(~patternByte(i, seed));
    }
    buf.markCanaries();

    nixl_reg_dlist_t reg(DRAM_SEG);
    reg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(buf.mem.get()), buf.total(), 0, ""));
    check(agent.registerMem(reg, &extra) == NIXL_SUCCESS, self_name + " registerMem");

    // Metadata exchange: both sides write their own, then wait for and load the peer's. No ordering
    // requirement between the two processes starting.
    nixl_blob_t local_md;
    check(agent.getLocalMD(local_md) == NIXL_SUCCESS, self_name + " getLocalMD");
    atomicWrite(dir + "/" + self_name + ".md", local_md);
    nixl_blob_t remote_md = waitAndRead(dir + "/" + peer_name + ".md", 120);
    std::string remote_agent;
    check(agent.loadRemoteMD(remote_md, remote_agent) == NIXL_SUCCESS, self_name + " loadRemoteMD");

    // loadRemoteMD only loads the peer's backend connection info, not its buffer's address: that is a
    // separate, ordinary fact (the peer's own virtual address, meaningless to resolve without the MD
    // above, but still just a number) that each side also exchanges through the rendezvous directory,
    // the same way nixl_test.cpp's two-thread test gets it from the notification it has the target send.
    // This is the payload address, not mem.get(): the registration above covers the whole allocation
    // (canaries included, so the one MR also protects them), but the transfer descriptors below name
    // only the payload range. nixlDescList::trim() just strips a dlist's metadata to plain nixlBasicDesc
    // -- it does not narrow addr/len -- so building local_side/remote_side from reg.trim() the way an
    // earlier version of this file did would hand NIXL buf.total() (payload + 2*kCanaryWords*4 bytes on
    // each end) as the transfer length on both sides. Every transfer then moved the canaries too, and
    // since both sides mark theirs with the same kCanary value, that just overwrote the destination's
    // canaries with the bytes already there: checkCanaries() could never have caught a real overrun, and
    // the sizes actually exercised were SIZE+32, not the literal 1/32767/32769/4194304 the size matrix
    // names (fable-5.2 review of this PR, 2026-12-16; confirmed by reading nixlDescList::trim()'s own
    // doc comment in the pinned NIXL commit before changing this).
    atomicWrite(dir + "/" + self_name + ".addr", std::to_string(reinterpret_cast<uintptr_t>(buf.payload)));
    uintptr_t remote_payload = std::stoull(waitAndRead(dir + "/" + peer_name + ".addr", 120));

    nixl_xfer_op_t op = (op_name == "READ") ? NIXL_READ : NIXL_WRITE;
    // One side drives the transfer: WRITE is driven by the initiator (it pushes its pattern into the
    // target), READ is also driven by the initiator (it pulls the target's buffer into its own), so
    // the initiator always calls createXferReq/postXferReq and the target only waits.
    nixl_xfer_dlist_t local_side(DRAM_SEG);
    local_side.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(buf.payload), size, 0));

    // The remote side's descriptor names the peer's actual payload address (from remote_payload, not
    // this process's own pointer); NIXL resolves it against remote_agent's loaded metadata to find the
    // registration (the peer's whole buffer, canaries included) that covers this narrower range, and
    // that registration's rkey.
    nixl_xfer_dlist_t remote_side(DRAM_SEG);
    remote_side.addDesc(nixlBasicDesc(remote_payload, size, 0));

    if (initiator) {
        nixlXferReqH *req = nullptr;
        nixl_status_t rc;
        do {
            rc = agent.createXferReq(op, local_side, remote_side, remote_agent, req, &extra);
        } while (rc == NIXL_ERR_NOT_FOUND);
        if (rc != NIXL_SUCCESS) die("createXferReq", rc);
        rc = agent.postXferReq(req);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (rc != NIXL_SUCCESS) {
            rc = agent.getXferStatus(req);
            if (rc < 0) die("getXferStatus", rc);
            check(std::chrono::steady_clock::now() < deadline, "transfer timed out");
        }
        agent.releaseXferReq(req);
        // Signal done.initiator now, before this side's own content check: the data motion NIXL
        // promised (postXferReq/getXferStatus) is already complete at this point, and the peer's
        // own wait for this file is a wait for "the transfer happened", not "the transfer was
        // content-correct". A content mismatch below calls check() -> exit(1); if that exit happened
        // first, the peer (which never reads this process's memory, just this file) would block on
        // waitAndRead for its own full internal deadline with no way to learn the process is gone,
        // and only the two_agent_transfer's outer `timeout` wrapper would eventually kill it -- this
        // is exactly what made every corrupt-mode WRITE case take the full 60s instead of failing
        // immediately once run_pair stopped failing earlier, at createBackend, for every mode
        // (nccl-srdsim#90, ci run 49736929636: all four corrupt-mode WRITE pairs hit rc=124).
        atomicWrite(dir + "/done." + self_name, "1");
        if (op == NIXL_READ) {
            // The initiator's own buffer now holds what it pulled; check it after signaling done, so
            // a mismatch here can never strand the target waiting on this file.
            for (size_t i = 0; i < size; i++)
                check(buf.payload[i] == static_cast<uint8_t>(~patternByte(i, seed)), "initiator READ payload mismatch");
        }
        buf.checkCanaries(self_name);
        waitAndRead(dir + "/done." + peer_name, 120);
    } else {
        // The target only waits: for WRITE, the payload lands here; for READ, nothing changes here.
        waitAndRead(dir + "/done." + peer_name, 120); // wait for initiator to post+complete first
        // Signal done.target immediately, before this side's own content check, for the same reason
        // as above: the initiator's last step is a wait on this exact file, and a WRITE content
        // mismatch below must not be able to make it wait the full 60s for an ack that a failed
        // check() -> exit(1) would otherwise never send.
        atomicWrite(dir + "/done." + self_name, "1");
        if (op == NIXL_WRITE) {
            for (size_t i = 0; i < size; i++)
                check(buf.payload[i] == patternByte(i, seed), "target WRITE payload mismatch");
        }
        buf.checkCanaries(self_name);
    }

    agent.deregisterMem(reg, &extra);
    std::cout << self_name << ": PASS size=" << size << " op=" << op_name << "\n";
    return 0;
}
