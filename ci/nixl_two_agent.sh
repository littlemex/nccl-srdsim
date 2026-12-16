#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# NIXL's own LIBFABRIC backend, two real processes, on top of the device stand-in -- the unmodified
# efa provider's upper-layer consumer that docs/libfabric-provider.md's manual NIXL success was never
# actually exercised against (that one replaced the efa provider itself; this one keeps it, per
# docs/device-stand-in.md). Reuses the libfabric and device stand-in ci/efa_build.sh already built.
#
#   ci/nixl_two_agent.sh LIBFABRIC_PREFIX WORK MODE
#
# MODE is one of:
#   pass        the ordinary case: device stand-in present, SHM transfer disabled, correct data, both
#               directions (WRITE and READ), several sizes.
#   no-standin  LIBFABRIC_PREFIX's efa provider is asked to come up without the device stand-in on
#               LD_LIBRARY_PATH: real rdma-core is expected to still be absent on this runner (CI
#               installs none), confirmed with fi_info -p efa. NIXL's own createBackend was found (on
#               real CI, not by reading its source) to still return NIXL_SUCCESS with zero devices
#               visible, so backend construction is not the negative control; the full two-agent
#               transfer not completing is. Exits 0 when the pair does not both succeed (an explicit
#               failure or a timeout), 1 when they do.
#   escape      SHM transfer is explicitly enabled, matching its default (the real misconfiguration
#               this guards against is forgetting to disable it, not someone explicitly turning it on):
#               the transfer is still expected to succeed, but only because the data never crossed the
#               device stand-in's QPs. See docs/device-stand-in.md: two processes of one host that
#               share a real local GID would reach the device stand-in's QPs anyway (it has no concept
#               of distinguishing "my host" from another), so this mode cannot catch *that*; what it
#               catches is NIXL's own two-process control path taking the SHM shortcut in the libfabric
#               layer instead, which the route check then flags as zero device-stand-in traffic for a
#               write that moved real bytes.
#   corrupt     the initiator's pattern uses a different seed than the target expects: proves the
#               content check in two_agent_transfer.cpp is not vacuous (it must fail here).
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: $0 LIBFABRIC_PREFIX WORK MODE" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
. "$ROOT/versions.env"
LF=$(cd "$1" && pwd)
mkdir -p "$2"; WORK=$(cd "$2" && pwd)
MODE=$3
case "$MODE" in pass|no-standin|escape|corrupt) ;; *) echo "unknown mode: $MODE" >&2; exit 2;; esac

# The device stand-in ci/efa_build.sh already built, as this file's header says -- not a fresh one of
# this script's own: ci/efa_build.sh builds libfabric and the stand-in as siblings (WORK/libfabric,
# WORK/device), and LIBFABRIC_PREFIX ($1) is that WORK/libfabric, so the stand-in is its parent's
# device/. Every mode but no-standin needs this; getting it wrong was never visible as "file not found"
# because DEVICE_LD below just silently fell through to whatever real libibverbs/libefa the apt
# packages installed, zero devices and all -- which happens to fail with exactly the same "No network
# devices found" that a missing profile would, so two unrelated fixes (b732ad2's hwloc layout, this
# file's numa_preload.so) chased that symptom for two CI rounds (runs 49731995592, 49733654226) before
# a diagnostic round (49735559428, now removed) caught `ldd` answering libibverbs.so.1/libefa.so.1 from
# /lib/x86_64-linux-gnu instead of $DEVICE/device, and `find "$WORK/device"` saying no such directory.
DEVICE="$(dirname "$LF")/device"
[ -d "$DEVICE" ] || { echo "FAIL no device stand-in at $DEVICE (expected a sibling of LIBFABRIC_PREFIX, built by ci/efa_build.sh)"; exit 1; }

NIXL_SRC="$WORK/nixl-src"
NIXL_PREFIX="$WORK/nixl-install"
if [ ! -d "$NIXL_SRC" ]; then
    # The first of versions.env's NIXL_COMMITS: this check is about the LIBFABRIC backend's behaviour
    # on top of the device stand-in, not about NIXL's own compatibility range (ci/nixl_topology.sh
    # already builds against all three).
    commit=$(set -- $NIXL_COMMITS; echo "$1")
    git init -q "$NIXL_SRC"
    git -C "$NIXL_SRC" fetch -q --depth 1 https://github.com/ai-dynamo/nixl.git "$commit"
    git -C "$NIXL_SRC" checkout -q FETCH_HEAD
fi

if [ ! -f "$NIXL_PREFIX/.built" ]; then
    rm -rf "$WORK/nixl-build"
    meson setup "$WORK/nixl-build" "$NIXL_SRC" --prefix="$NIXL_PREFIX" \
        -Denable_plugins=LIBFABRIC -Dlibfabric_path="$LF" \
        -Dbuild_tests=false -Dbuild_examples=false -Dbuild_docs=false -Drust=false \
        > "$WORK/nixl-configure.log" 2>&1 || { tail -60 "$WORK/nixl-configure.log"; exit 1; }
    ninja -C "$WORK/nixl-build" install > "$WORK/nixl-build.log" 2>&1 \
        || { grep -B2 -A6 -iE 'error' "$WORK/nixl-build.log" | head -60; exit 1; }
    touch "$NIXL_PREFIX/.built"
fi
PLUGIN_DIR=$(find "$NIXL_PREFIX" -name 'libplugin_LIBFABRIC.so' -exec dirname {} \; | head -1)
[ -n "$PLUGIN_DIR" ] || { echo "FAIL no libplugin_LIBFABRIC.so under $NIXL_PREFIX"; exit 1; }

# Where meson actually put the installed .so files: Debian/Ubuntu's multiarch layout puts most of them
# under lib/<triplet>/ rather than plain lib/ or lib64/ (confirmed on ubuntu-24.04's x86_64-linux-gnu), and
# a couple (libcore.so, libpull.so) stay directly under lib/ -- so every directory holding a .so, not a
# guessed pair of names, is what both the link line and the run-time rpath need.
LIBDIRS=$(find "$NIXL_PREFIX" -name '*.so*' -exec dirname {} \; | sort -u)
[ -n "$LIBDIRS" ] || { echo "FAIL no .so files installed under $NIXL_PREFIX"; exit 1; }
LFLAGS=""
for d in $LIBDIRS; do LFLAGS="$LFLAGS -L$d -Wl,-rpath,$d"; done
# The same directories the link line above found, colon-joined for LD_LIBRARY_PATH: DEVICE_LD and
# NOSTANDIN_LD below used to guess "$NIXL_PREFIX/lib:$NIXL_PREFIX/lib64" instead of using this, the exact
# guessed pair of names the comment just above LIBDIRS already rejects for the link line itself
# (fable-5.2 review of this PR, round 2).
NIXL_LD=$(echo "$LIBDIRS" | tr '\n' ':' | sed 's/:$//')

# shellcheck disable=SC2086
g++ -std=c++20 -O1 -Wall \
    -I"$NIXL_PREFIX/include" \
    "$ROOT/tests/nixl/two_agent_transfer.cpp" \
    $LFLAGS \
    -lnixl -lnixl_build -lserdes -lnixl_common -lfile_utils -lstream \
    -o "$WORK/two_agent_transfer" > "$WORK/harness-build.log" 2>&1 \
    || { echo "FAIL building the harness; installed libs under $NIXL_PREFIX:"; \
         find "$NIXL_PREFIX" -name '*.so*' -o -name '*.a'; tail -60 "$WORK/harness-build.log"; exit 1; }

# The harness above is linked the ordinary way (meson-built NIXL, dynamically linked against the real
# libnuma.so.1), unlike ci/nixl_topology.sh's standalone harnesses which link numa_profile.cpp in with
# -Wl,--wrap=. There is no link step of ours left to add --wrap to here, so the same answer-from-the-
# profile behaviour is reached by interposition at load time instead: numa_preload.so exports the same
# symbol names libnuma.so.1 does and is loaded ahead of it via LD_PRELOAD, below, only for the modes that
# need topology discovery to actually succeed.
cc -O1 -fPIC -shared -o "$WORK/numa_preload.so" "$ROOT/tests/nixl/numa_preload.c" \
    > "$WORK/numa-preload-build.log" 2>&1 \
    || { echo "FAIL building numa_preload.so"; cat "$WORK/numa-preload-build.log"; exit 1; }

DEVICE_LD="$DEVICE:$LF/lib:$NIXL_LD"

# $DEVICE existing (checked above) is necessary but not sufficient for the harness to actually load the
# stand-in's libibverbs.so.1/libefa.so.1 (ci/efa_build.sh builds them at exactly those sonames, see
# src/device/Makefile) instead of whatever apt installed system-wide: an empty $DEVICE, or one with a
# wrong soname, would pass that check and still silently fall through, exactly how this file's header
# comment says the real bug hid for two CI rounds before a temporary ldd diagnostic caught it. Promote
# that diagnostic into a standing assertion instead of leaving it as a directory-existence check alone.
# Every mode but no-standin wants these two libraries to resolve under $DEVICE; no-standin's whole point
# is that they resolve somewhere else (checked separately, in that branch, below).
#
# ldd on $WORK/two_agent_transfer itself cannot see this: NIXL's LIBFABRIC plugin dlopen()s libfabric.so
# at runtime (that is what NIXL_PLUGIN_DIR is for), so libfabric.so -- the thing that actually links
# libibverbs.so.1/libefa.so.1 -- never appears in the harness binary's own ELF NEEDED entries, only in
# whatever it dlopen()s after the process has already started. ldd has to run on $LF/lib/libfabric.so
# itself (confirmed first by running this against the harness binary and getting a false FAIL that
# listed libnixl.so and friends but no libfabric.so at all, then against libfabric.so and seeing the
# real resolution; ci/device_symbols.sh already uses this same $LF/lib/libfabric.so path).
if [ "$MODE" != no-standin ]; then
    resolved=$(LD_LIBRARY_PATH="$DEVICE_LD" ldd "$LF/lib/libfabric.so")
    for lib in libibverbs.so.1 libefa.so.1; do
        echo "$resolved" | grep -qE "^[[:space:]]*$lib => $DEVICE/" \
            || { echo "FAIL $lib did not resolve under $DEVICE with LD_LIBRARY_PATH=$DEVICE_LD:"; echo "$resolved"; exit 1; }
    done
fi

RENDEZVOUS="$WORK/rendezvous-$MODE"
rm -rf "$RENDEZVOUS"; mkdir -p "$RENDEZVOUS"

# NIXL's createBackend needs more than a device to be visible: it discovers the machine's layout through
# hwloc, and on a GitHub Actions runner (no GPUs, no real EFA) that discovery fails outright ("Failed to
# discover system topology") even with the device stand-in up, which was mistaken for a provider problem
# before this was added (real CI, run 49730637053: two_agent_transfer_pass itself failed at createBackend
# with FI_PROVIDER=efa forced, for this reason). ci/nixl_topology.sh already solves this the same way: a
# synthetic hwloc XML built from a profile (tools/hwloc_xml.py) under HWLOC_XMLFILE, and the device
# stand-in told to answer at that profile's PCI addresses and names via SRDSIM_DEVICE_PCI/_NAMES, so hwloc
# and the stand-in agree on a layout that has EFA devices in it at all. That alone is not enough for this
# script's harness specifically (unlike ci/nixl_topology.sh's standalone one): it also needs numa_preload.so
# on LD_PRELOAD below, or the NUMA node each EFA device sits under comes from the real host (1 node on a
# GitHub Actions runner) instead of the profile (2), which disagrees with hwloc/the device stand-in and
# fails createBackend the same "Failed to discover system topology" way -- see tests/nixl/numa_preload.c.
# This block used to run only for modes other than no-standin, with no-standin building its own, smaller
# NOSTANDIN_LD and skipping HWLOC_XMLFILE/SRDSIM_*/LD_PRELOAD entirely: that left no-standin running in a
# different environment from every other mode in five ways at once, not the one difference (the device
# stand-in on LD_LIBRARY_PATH) it is supposed to isolate, and matched this file's own prior comment that
# createBackend fails with "Failed to discover system topology" in exactly that under-configured shape
# even with the stand-in present -- meaning this half of the control could never have gone red on CI for
# the stated reason. Moved up here, unconditional on MODE, so no-standin reuses the same hwloc/NUMA setup
# as pass/escape/corrupt and differs from them only in what DEVICE_LD vs NOSTANDIN_LD below resolve
# libibverbs.so.1/libefa.so.1 against (fable-5.2 review of this PR, round 2).
PROFILE="$ROOT/profiles/g7.48xlarge.toml"
hx() { python3 "$ROOT/tools/hwloc_xml.py" "$@"; }
hx "$PROFILE" > "$WORK/topology.xml"
export HWLOC_XMLFILE="$WORK/topology.xml"
export SRDSIM_NUMA_NODES SRDSIM_DEVICE_PCI SRDSIM_DEVICE_NAMES
SRDSIM_NUMA_NODES=$(hx --numa-nodes "$PROFILE")
SRDSIM_DEVICE_PCI=$(hx --device-pci "$PROFILE")
SRDSIM_DEVICE_NAMES=$(hx --device-names "$PROFILE")

if [ "$MODE" = no-standin ]; then
    # No device stand-in on LD_LIBRARY_PATH: just LF's own libfabric and NIXL's install (same NIXL_LD
    # every other mode's DEVICE_LD also uses) -- everything else (HWLOC_XMLFILE, SRDSIM_*, numa_preload.so
    # on LD_PRELOAD) is identical to pass/escape/corrupt, set unconditionally above. CI installs no real
    # rdma-core, so fi_info confirms zero EFA devices are visible this way (cheap sanity check, kept as a
    # hard precondition below).
    NOSTANDIN_LD="$LF/lib:$NIXL_LD"
    # fi_info is expected to exit non-zero here (ENODATA, no EFA devices without the stand-in): under
    # this script's set -e, a standalone command left to fail would abort the whole script right here,
    # silently, before fi_rc=$? is ever reached or anything is echoed -- exactly what happened on real
    # CI (run 49774071548: two_agent_transfer_no_standin failed in 1.62s with no output at all). The
    # original form avoided this by making fi_info the left side of an && list, which set -e does not
    # trigger on; set +e/set -e around the single command keeps that same immunity while still capturing
    # $? for the two checks below (fable-5.2 review of this PR, round 2 -- introduced by this round's own
    # B1 fix, caught by actually running it rather than only reading it).
    set +e
    LD_LIBRARY_PATH="$NOSTANDIN_LD" NIXL_PLUGIN_DIR="$PLUGIN_DIR" \
        FI_PROVIDER=efa "$LF/bin/fi_info" -p efa > "$WORK/no-standin-fi_info.log" 2>&1
    fi_rc=$?
    set -e
    # "fi_info exited non-zero" alone does not distinguish "no EFA devices found" (ENODATA, the expected
    # signal -- this investigation's own real-EFA runs reproduced exactly this shape, fi_getinfo() ret=-61
    # "No data available", for a genuinely missing/mismatched provider) from a loader error (a decoy or
    # missing libfabric.so on this LD_LIBRARY_PATH), which would also exit non-zero but prove nothing about
    # devices at all (fable-5.2 review of this PR, round 2).
    if [ "$fi_rc" -eq 0 ] || grep -qiE 'error while loading shared librar|cannot open shared object' "$WORK/no-standin-fi_info.log"; then
        echo "FAIL fi_info -p efa precondition did not fail the expected way (rc=$fi_rc, no EFA devices expected, not a loader error):"
        cat "$WORK/no-standin-fi_info.log"
        exit 1
    fi
    # NIXL's own createBackend was found, on real CI (ap-south-2/runs/49717670239), to return NIXL_SUCCESS
    # even with zero EFA devices visible to fi_info -p efa: the backend handle itself does not require a
    # device up front, so a single target process just hangs waiting for a peer instead of failing fast.
    # The control that actually distinguishes "the stand-in is doing something" from "nothing checked
    # here" is whether a full two-agent transfer completes without it, not whether construction fails;
    # a timeout (rc=124) is as valid a "did not come up" signal as an explicit error, just slower.
    # FI_PROVIDER=efa on the harness itself, not only on the fi_info sanity check above: without it,
    # NIXL's own fi_getinfo call is free to return (and actually did return, on real CI: run
    # 49722620902, both roles PASS with no device and no real EFA hardware) libfabric's unrelated
    # built-in "shm" provider for same-host communication, which has nothing to do with efa and makes
    # this control pass for the wrong reason. The sanity check above already proved the efa provider
    # itself finds nothing without the stand-in; this forces NIXL to be restricted to that same efa
    # provider instead of silently falling through to a different one.
    rdv="$RENDEZVOUS/probe"; mkdir -p "$rdv"
    set +e
    LD_LIBRARY_PATH="$NOSTANDIN_LD" LD_PRELOAD="$WORK/numa_preload.so" NIXL_PLUGIN_DIR="$PLUGIN_DIR" FI_PROVIDER=efa \
        FI_EFA_ENABLE_SHM_TRANSFER=0 timeout 20 "$WORK/two_agent_transfer" target "$rdv" 65536 WRITE 0 \
        > "$WORK/no-standin-target.log" 2>&1 &
    tpid=$!
    LD_LIBRARY_PATH="$NOSTANDIN_LD" LD_PRELOAD="$WORK/numa_preload.so" NIXL_PLUGIN_DIR="$PLUGIN_DIR" FI_PROVIDER=efa \
        FI_EFA_ENABLE_SHM_TRANSFER=0 timeout 20 "$WORK/two_agent_transfer" initiator "$rdv" 65536 WRITE 0 \
        > "$WORK/no-standin-initiator.log" 2>&1
    irc=$?
    wait "$tpid"; trc=$?
    set -e
    if [ "$irc" -eq 0 ] && [ "$trc" -eq 0 ]; then
        echo "FAIL no-standin: the transfer completed with no device stand-in and no real EFA hardware (initiator rc=$irc target rc=$trc)"
        cat "$WORK/no-standin-initiator.log" "$WORK/no-standin-target.log"
        exit 1
    fi
    # "not both zero" used to be the whole check -- exactly the looseness that let this PR's real
    # corrupt-mode bug (every pair failing at createBackend) read as "the control worked" for two CI
    # rounds, just for a different mode. Each side that did not time out must show the specific failure
    # two_agent_transfer.cpp's die() prints for getPluginParams or createBackend (the two calls that can
    # fail before any device is touched); a timeout (rc=124) is accepted on its own, per the comment
    # above, as the slower form of the same "did not come up" signal (fable-5.2 review of this PR, round 2).
    for pair in "initiator:$irc:$WORK/no-standin-initiator.log" "target:$trc:$WORK/no-standin-target.log"; do
        role="${pair%%:*}"; rest="${pair#*:}"; rc="${rest%%:*}"; log="${rest#*:}"
        [ "$rc" -eq 124 ] && continue
        grep -qE 'FAIL (getPluginParams|createBackend)' "$log" \
            || { echo "FAIL no-standin: $role exited $rc without either the expected die() signature or a timeout -- some other failure, not proof the device is the reason:"; cat "$log"; exit 1; }
    done
    echo "PASS no-standin: the transfer did not complete without a device, for the expected reason (initiator rc=$irc target rc=$trc)"
    exit 0
fi

SHM=0
[ "$MODE" = escape ] && SHM=1

# The route check (nccl-srdsim#90): each pair below already writes SRDSIM_DEVICE_TRACE, but nothing ever
# read it back. tools/trace_check.py replays a trace through models/device/SrdDevice.tla and needs both
# sides of a transfer in the *same* file (src/device/trace.c opens it O_APPEND specifically so several
# processes can share one path without interleaving lines) -- target and initiator below are given the
# same path for that reason, where ci/device_trace.sh's "traced()" already does the same for its pair of
# fabtests processes. The model does not represent RDMA READ (tools/trace_check.py sets reads aside, same
# as ci/device_trace.sh only ever traces write/send): that model replay below is skipped for op=READ, but
# the cheaper, model-independent half of this check -- did a trace file reach a simulated QP at all, or
# (for escape) correctly not -- is not read-specific and applies to both ops. Skipping the whole route
# check for READ, as this used to, meant op=READ's 12 ctest cases (2 modes x 2 sizes x ... see run_pair)
# never looked at SRDSIM_DEVICE_TRACE at all: a READ that silently bypassed the device stand-in entirely,
# on any mode, would still read PASS (fable-5.2 review of this PR, round 2).
JAR=$("$ROOT/ci/tla2tools.sh" "$WORK/tla")
route_check() {
    local trace=$1 op=$2
    # src/device/trace.c only opens/writes the file from inside trace(), itself only called from the
    # data-path actions the docstring lists (post/place/match/ack/rx/tx): when escape's SHM shortcut means
    # none of those ever happen for this transfer, the file is not merely empty, it was never created at
    # all, and tools/trace_check.py's parse() would raise on open() rather than print anything to grep for.
    # A trace that does not exist is exactly escape's expected signal, so it is handled here directly
    # instead of asking trace_check.py to explain the absence of its own input.
    if [ "$MODE" = escape ] && [ ! -s "$trace" ]; then
        echo "PASS route check: escape's device stand-in saw no traffic at all for this $op (the SHM shortcut was taken, not the device)"
        return 0
    fi
    if [ ! -s "$trace" ]; then
        echo "FAIL route check: $MODE's device trace is empty or missing -- this $op never reached a simulated QP at all"
        return 1
    fi
    if [ "$op" = READ ]; then
        # Presence is as far as this goes for READ: SrdDevice.tla has no READ actions to replay a trace
        # against (same scope trace_check.py and device_trace.sh already carve out, per the comment
        # above), and escape's non-empty-trace-is-already-wrong case for READ was just handled above the
        # same way as WRITE's. A non-empty trace on pass/corrupt is the one fact available for READ: the
        # device stand-in was on this transfer's path, not bypassed.
        echo "PASS route check: $MODE's READ reached the device stand-in (model replay does not apply to READ)"
        return 0
    fi
    python3 "$ROOT/tools/trace_check.py" "$trace" "$JAR" --require write > "$trace.check" 2>&1
    local st=$?
    if [ "$MODE" = escape ]; then
        # escape's whole point is that FI_EFA_ENABLE_SHM_TRANSFER=1 lets libfabric's efa provider take a
        # same-host shortcut around the device stand-in entirely: the write still completes, but none of
        # its packets reach a simulated QP, so a non-empty trace here already means something unexpected
        # touched the device; neither an outright PASS (full, valid device traffic despite SHM being
        # enabled -- escape did not take the shortcut it exists to catch) nor any other kind of FAIL is the
        # signal this mode is for.
        if [ "$st" -eq 0 ]; then
            echo "FAIL route check: escape's write went through the device stand-in after all (SHM_TRANSFER=1 did not take the shortcut this mode exists to catch)"
            cat "$trace.check"
            return 1
        fi
        echo "FAIL route check: escape's device trace is non-empty but not a clean device bypass either"
        cat "$trace.check"
        return 1
    fi
    # pass and corrupt: the wire behaviour must be a complete, valid behaviour of the model regardless of
    # whether the bytes it carried were the ones the target expected -- the device stand-in moves bits,
    # it does not read them.
    if [ "$st" -eq 0 ]; then
        tail -1 "$trace.check"
        echo "PASS route check: $MODE's write is a behaviour of the device model"
        return 0
    fi
    cat "$trace.check"
    echo "FAIL route check: $MODE's device trace is not a behaviour of the model, or proves nothing"
    return 1
}

run_pair() {
    local size=$1 op=$2 rdv=$3
    local seed_target=0 seed_initiator=0
    local trace="$WORK/trace-$MODE-$size-$op"
    rm -f "$trace"
    [ "$MODE" = corrupt ] && seed_initiator=1
    # FI_PROVIDER=efa: without it, NIXL's fi_getinfo is free to return libfabric's unrelated, always-
    # available "shm" provider for this same-host pair instead of efa (confirmed happening in
    # two_agent_transfer_no_standin on real CI, run 49722620902, before this was added there too) --
    # which would make this whole suite pass without ever exercising the device stand-in at all.
    # Both sides get the same 60s outer timeout: the done-file reorder in two_agent_transfer.cpp (the
    # corrupt-mode WRITE hang this PR also fixed) only bounds how long a peer waits for a done signal
    # that a check() failure used to withhold; a process that dies or hangs before it ever reaches that
    # signal (registerMem, the metadata exchange, createXferReq) is a different failure with no done
    # file at all, and only the target side had no outer bound against that until now.
    SRDSIM_DEVICE_TRACE="$trace" LD_PRELOAD="$WORK/numa_preload.so" \
        LD_LIBRARY_PATH="$DEVICE_LD" NIXL_PLUGIN_DIR="$PLUGIN_DIR" FI_PROVIDER=efa FI_EFA_ENABLE_SHM_TRANSFER=$SHM \
        timeout 60 "$WORK/two_agent_transfer" target "$rdv" "$size" "$op" "$seed_target" > "$WORK/target-$size-$op.log" 2>&1 &
    local tpid=$!
    SRDSIM_DEVICE_TRACE="$trace" LD_PRELOAD="$WORK/numa_preload.so" \
        LD_LIBRARY_PATH="$DEVICE_LD" NIXL_PLUGIN_DIR="$PLUGIN_DIR" FI_PROVIDER=efa FI_EFA_ENABLE_SHM_TRANSFER=$SHM \
        timeout 60 "$WORK/two_agent_transfer" initiator "$rdv" "$size" "$op" "$seed_initiator" > "$WORK/initiator-$size-$op.log" 2>&1
    local irc=$?
    wait "$tpid"; local trc=$?
    if [ "$MODE" = corrupt ]; then
        # "not both zero" let a createBackend failure on every pair (this PR's actual bug) read as
        # "content mismatch was caught" for two CI rounds -- the exact failure this negative control
        # exists to catch, hiding behind an assertion loose enough to accept any other failure too.
        # The side that performs the content check differs by op (WRITE checks on the target, which
        # receives the write; READ checks on the initiator, which pulled the bytes), so the expected
        # outcome is the OTHER side succeeding (rc=0) and the checking side exiting 1 with exactly the
        # message two_agent_transfer.cpp's check() prints for a real mismatch -- not a crash, a timeout,
        # or a load failure, any of which also ends with a non-zero code.
        local checker_log other_rc checker_rc want
        if [ "$op" = WRITE ]; then
            checker_log="$WORK/target-$size-$op.log"; checker_rc=$trc; other_rc=$irc
            want="target WRITE payload mismatch"
        else
            checker_log="$WORK/initiator-$size-$op.log"; checker_rc=$irc; other_rc=$trc
            want="initiator READ payload mismatch"
        fi
        # checker_rc -eq 1, not -ne 0: two_agent_transfer.cpp's check()/die() both exit(1) exactly, so
        # a timeout (rc=124) or a crash (rc=139 etc.) is not a form of "the content check caught the
        # corruption" either, even though grep below could still find a stray "FAIL ..." line left by a
        # previous run's log reuse -- tightened together with the grep, not instead of it (fable-5.2
        # review of this PR, round 2).
        if [ "$other_rc" -eq 0 ] && [ "$checker_rc" -eq 1 ] && grep -qF "FAIL $want" "$checker_log"; then
            echo "PASS corrupt: $want (initiator rc=$irc target rc=$trc)"
            route_check "$trace" "$op" || return 1
            return 0
        fi
        if [ "$irc" -eq 0 ] && [ "$trc" -eq 0 ]; then
            echo "FAIL corrupt: both sides passed, the content check is vacuous"; cat "$checker_log"; return 1
        fi
        echo "FAIL corrupt: failed, but not with '$want' on the checking side (initiator rc=$irc target rc=$trc)"
        cat "$WORK/initiator-$size-$op.log" "$WORK/target-$size-$op.log"
        return 1
    fi
    if [ $irc -ne 0 ] || [ $trc -ne 0 ]; then
        echo "FAIL $MODE size=$size op=$op initiator rc=$irc target rc=$trc"
        cat "$WORK/initiator-$size-$op.log" "$WORK/target-$size-$op.log"
        return 1
    fi
    echo "PASS $MODE size=$size op=$op"
    route_check "$trace" "$op" || return 1
}

fail=0
for sz in 1 32767 32769 4194304; do
    for op in WRITE READ; do
        rdv="$RENDEZVOUS/$sz-$op"; mkdir -p "$rdv"
        run_pair "$sz" "$op" "$rdv" || fail=1
    done
done
exit $fail
