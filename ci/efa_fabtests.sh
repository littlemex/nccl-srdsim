#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs libfabric's fabtests between two processes on one host with no EFA device, through an unmodified
# efa provider on the device stand-in in src/device, with every transfer's data checked (-v). Then checks
# that messages arrive in the order sent (tests/device/msg_order.c, EFA-MSG-001) while the stand-in
# reorders them as SRD may, and, as the mutation control, that a provider built not to restore the order
# fails that check on the stand-in and passes it when the stand-in keeps the order: a fake that never
# reorders would hide this bug.
#
#   ci/efa_fabtests.sh LIBFABRIC_SRC WORK
#
# LIBFABRIC_SRC is a clone of libfabric at the pinned commit, not configured yet: a build configured for
# the efa unit tests replaces the provider's data path with stubs, so this one is configured without
# them. WORK receives the stand-in, the installed libfabric and fabtests, and the logs.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 LIBFABRIC_SRC WORK" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC=$(cd "$1" && pwd)
mkdir -p "$2"; WORK=$(cd "$2" && pwd)

cd "$SRC"
[ -x configure ] || ./autogen.sh > "$WORK/autogen.log" 2>&1
./configure --quiet --prefix="$WORK/libfabric" --enable-efa=yes \
    --disable-psm3 --disable-opx --disable-verbs --disable-usnic --disable-lpp > "$WORK/configure.log" 2>&1 \
    || { tail -30 "$WORK/configure.log"; exit 1; }
make -j"$(nproc)" install > "$WORK/make.log" 2>&1 || { grep -B2 -A6 -iE 'error' "$WORK/make.log" | head -40; exit 1; }
cd fabtests
[ -x configure ] || ./autogen.sh > "$WORK/fabtests-autogen.log" 2>&1
./configure --quiet --with-libfabric="$WORK/libfabric" --prefix="$WORK/fabtests" > "$WORK/fabtests-configure.log" 2>&1 \
    || { tail -30 "$WORK/fabtests-configure.log"; exit 1; }
make -j"$(nproc)" install > "$WORK/fabtests-make.log" 2>&1 || { grep -B2 -A6 -iE 'error' "$WORK/fabtests-make.log" | head -40; exit 1; }

make -C "$ROOT/src/device" OUT="$WORK/device" > "$WORK/device-build.log" 2>&1 || { cat "$WORK/device-build.log"; exit 1; }
"$ROOT/ci/device_symbols.sh" "$WORK/libfabric/lib/libfabric.so" "$WORK/device"

export LD_LIBRARY_PATH="$WORK/device:$WORK/libfabric/lib"
# Two processes on one host share a GID; without this the provider would send between them through shm.
export FI_EFA_ENABLE_SHM_TRANSFER=0
FT=$WORK/fabtests/bin
fail=0
n=0
run() {
    local name=$1 log
    shift
    n=$((n + 1))
    log="$WORK/fabtest-$n"
    timeout 300 "$FT/$name" "$@" -E > "$log.server" 2>&1 & local server=$!
    sleep 1
    local c=0 s=0
    timeout 300 "$FT/$name" "$@" -E 127.0.0.1 > "$log.client" 2>&1 || c=$?
    wait "$server" || s=$?
    if [ "$c" -eq 0 ] && [ "$s" -eq 0 ]; then
        echo "PASS $name $*"
    else
        echo "FAIL $name $* (server $s, client $c)"
        tail -5 "$log.client" "$log.server"
        fail=1
    fi
}
run fi_rdm_pingpong -p efa -f efa-direct -I 50 -S all -v
run fi_rdm_pingpong -p efa -f efa -I 50 -S all -v
run fi_rdm_tagged_pingpong -p efa -f efa -I 50 -S all -v
run fi_rdm_tagged_bw -p efa -f efa -I 50 -S all -v
run fi_rma_bw -p efa -f efa -e rdm -o write -I 50 -S all -v
run fi_rma_bw -p efa -f efa -e rdm -o read -I 50 -S all -v
run fi_rma_bw -p efa -f efa -e rdm -o writedata -I 50 -S all -v
run fi_rma_bw -p efa -f efa-direct -e rdm -o write -I 50 -S all -v
run fi_rma_bw -p efa -f efa-direct -e rdm -o read -I 50 -S all -v

cc -O2 -Wall -Wextra -Werror -I"$WORK/libfabric/include" "$ROOT/tests/device/msg_order.c" \
    -L"$WORK/libfabric/lib" -lfabric -o "$WORK/msg_order"
# order MODE LIBRARY_DIR: the exit status of msg_order with the stand-in in MODE below that libfabric
order() {
    local st=0
    rm -f "$WORK/stats-$1"
    SRDSIM_MODE=$1 SRDSIM_DEVICE_STATS="$WORK/stats-$1" LD_LIBRARY_PATH="$WORK/device:$2" \
        timeout 300 "$WORK/msg_order" 2000 > "$WORK/order-$1.log" 2>&1 || st=$?
    tail -2 "$WORK/order-$1.log"
    return "$st"
}
if order srd "$WORK/libfabric/lib"; then
    reordered=$(awk '{r += $10} END {print r + 0}' "$WORK/stats-srd" 2>/dev/null || echo 0)
    if [ "$reordered" -gt 0 ]; then
        echo "PASS messages arrive in order while the stand-in reorders them ($reordered frames reordered)"
    else
        echo "FAIL the stand-in reordered nothing, so the order check proved nothing"; fail=1
    fi
else
    echo "FAIL messages out of order"; fail=1
fi

# The mutation: the provider takes every message as the one it expects next, so it never holds one back. It is
# made in LIBFABRIC_SRC's own build tree (which the installed copy above does not use), and undone on any exit,
# so a failed build does not leave it behind; a file with edits of its own is refused rather than reset.
cd "$SRC"
peer=prov/efa/src/rdm/efa_rdm_peer.c
git diff --quiet -- "$peer" || { echo "$SRC/$peer has local edits; not mutating it"; exit 1; }
trap 'git -C "$SRC" checkout -q -- "$peer"' EXIT
sed -i 's/if (ofi_recvwin_is_exp(robuf, msg_id))/if (1 || ofi_recvwin_is_exp(robuf, msg_id))/' "$peer"
grep -q '1 || ofi_recvwin_is_exp' "$peer" || { echo "the mutation did not apply"; exit 1; }
make -j"$(nproc)" > "$WORK/make-mutated.log" 2>&1 || { tail -20 "$WORK/make-mutated.log"; exit 1; }
git checkout -q -- "$peer"
trap - EXIT
st=0
order srd "$SRC/src/.libs" || st=$?
if [ "$st" -eq 1 ]; then
    echo "PASS the order check catches a provider that does not restore the order"
elif [ "$st" -eq 0 ]; then
    echo "FAIL the order check passed against a provider that does not restore the order"; fail=1
else
    echo "FAIL the order check against that provider failed for another reason (exit $st), not an inversion"; fail=1
fi
if order inorder "$SRC/src/.libs"; then
    echo "PASS that provider passes when the stand-in keeps the order, so only reordering exposes it"
else
    echo "FAIL that provider failed even in order; the control does not isolate reordering"; fail=1
fi
# Trace validation: what the stand-in did, written to a trace, must be a behaviour of the model of the device
# (models/device/SrdDevice.tla), with every operation checked finished. Two transfers are traced and checked; both
# processes must succeed, and the operations each is about must be among those checked. Then, as mutation
# controls, a trace edited so that one write is acknowledged before its last packet lands, and the trace of a
# stand-in built to acknowledge a write when its first packet lands, must both be rejected at the step that is
# wrong: that write's acknowledgement, and an acknowledgement.
JAR=$("$ROOT/ci/tla2tools.sh" "$WORK/tla")
# traced TRACE DEVICE TEST ARGS...: runs a fabtest pair with the stand-in in DEVICE writing TRACE; fails unless
# both processes succeed.
traced() {
    local trace=$1 device=$2 s=0 c=0
    shift 2
    rm -f "$trace"
    SRDSIM_DEVICE_TRACE=$trace LD_LIBRARY_PATH="$device:$WORK/libfabric/lib" timeout 120 "$FT/$1" "${@:2}" -E \
        > "$trace.server" 2>&1 & local server=$!
    sleep 1
    SRDSIM_DEVICE_TRACE=$trace LD_LIBRARY_PATH="$device:$WORK/libfabric/lib" timeout 120 "$FT/$1" "${@:2}" -E 127.0.0.1 \
        > "$trace.client" 2>&1 || c=$?
    wait "$server" || s=$?
    [ "$s" -eq 0 ] && [ "$c" -eq 0 ] || { echo "the traced $1 failed (server $s, client $c)"; tail -3 "$trace.client"; return 1; }
}
check_trace() {
    local name=$1 kind=$2
    shift 2
    if ! traced "$WORK/trace" "$WORK/device" "$@"; then
        echo "FAIL the traced $name did not run"; fail=1
    elif python3 "$ROOT/tools/trace_check.py" "$WORK/trace" "$JAR" --require "$kind" > "$WORK/trace.log"; then
        tail -1 "$WORK/trace.log"
        echo "PASS the trace of $name is a behaviour of the device model"
    else
        cat "$WORK/trace.log"
        echo "FAIL the trace of $name is not a behaviour of the device model, or proves nothing"; fail=1
    fi
}
check_trace "fi_rma_bw write" write fi_rma_bw -p efa -f efa -e rdm -o write -I 5 -S 200000
check_trace "fi_rdm_tagged_pingpong" send fi_rdm_tagged_pingpong -p efa -f efa -I 5 -S 4096
check_trace "fi_rma_bw writedata" write fi_rma_bw -p efa -f efa -e rdm -o writedata -I 5 -S 200000
traced "$WORK/trace" "$WORK/device" fi_rma_bw -p efa -f efa -e rdm -o write -I 5 -S 200000 || fail=1
# The edit: the acknowledgement of the first write posted that travels as several packets, moved to just before
# its last placement (its transmit completion stays after the acknowledgement, so only the acknowledgement is
# out of place). Prints that write's pair and operation, which the rejection must name.
edited=$(python3 - "$WORK/trace" "$WORK/trace-edited" <<'PY'
import sys
lines = open(sys.argv[1]).read().splitlines()
f = [l.split() for l in lines]
key = next(tuple(x[1:4]) for x in f if x[0] == "post" and x[4] == "write" and int(x[5]) > 1)
ack = next(i for i, x in enumerate(f) if x[0] == "ack" and tuple(x[1:4]) == key)
last = max(i for i, x in enumerate(f) if x[0] == "place" and tuple(x[1:4]) == key)
lines.insert(last, lines.pop(ack))
open(sys.argv[2], "w").write("\n".join(lines) + "\n")
print(f"{key[0]} -> {key[1]}: .*stuck at event [0-9]*: ack of operation {key[2]}$")
PY
)
python3 "$ROOT/tools/trace_check.py" "$WORK/trace-edited" "$JAR" --explain > "$WORK/trace-edited.log" || true
if grep -q "^FAIL $edited" "$WORK/trace-edited.log"; then
    echo "PASS a trace that acknowledges a write before its data landed is rejected at that acknowledgement"
else
    echo "FAIL a trace that acknowledges a write before its data landed was not rejected there"; cat "$WORK/trace-edited.log"; fail=1
fi
make -C "$ROOT/src/device" OUT="$WORK/device-early-ack" MUTATION=-DSD_MUTATION_EARLY_ACK > "$WORK/device-early-ack.log" 2>&1 \
    || { cat "$WORK/device-early-ack.log"; exit 1; }
traced "$WORK/trace-early-ack" "$WORK/device-early-ack" fi_rma_bw -p efa -f efa -e rdm -o write -I 5 -S 200000 \
    || echo "(the early-acknowledging stand-in's run failed; its trace is checked all the same)"
python3 "$ROOT/tools/trace_check.py" "$WORK/trace-early-ack" "$JAR" --explain > "$WORK/trace-early-ack.log" || true
if grep -q "^FAIL .*stuck at event [0-9]*: ack of operation" "$WORK/trace-early-ack.log"; then
    echo "PASS the trace of a stand-in that acknowledges writes early is rejected at an acknowledgement"
else
    echo "FAIL the trace of a stand-in that acknowledges writes early was not rejected at an acknowledgement"
    cat "$WORK/trace-early-ack.log"; fail=1
fi

# The chunks of one RDMA write arrive out of order, as SRD allows (EFA-RMA-001), and the data still checks: the
# stand-in counts the chunks it sent out of order. As the control, a stand-in that places each chunk where the
# next one in order would go, as a device that assumed in-order packets would, must corrupt the data under srd
# and not under inorder: so it is the chunk order the data check sees, not something else.
chunks() {
    local mode=$1 device=$2 s=0 c=0
    rm -f "$WORK/stats-chunks"
    SRDSIM_MODE=$mode SRDSIM_DEVICE_STATS="$WORK/stats-chunks" LD_LIBRARY_PATH="$device:$WORK/libfabric/lib" \
        timeout 120 "$FT/fi_rma_bw" -p efa -f efa -e rdm -o write -I 5 -S 1048576 -v -E > "$WORK/chunks.server" 2>&1 & local server=$!
    sleep 1
    SRDSIM_MODE=$mode SRDSIM_DEVICE_STATS="$WORK/stats-chunks" LD_LIBRARY_PATH="$device:$WORK/libfabric/lib" \
        timeout 120 "$FT/fi_rma_bw" -p efa -f efa -e rdm -o write -I 5 -S 1048576 -v -E 127.0.0.1 > "$WORK/chunks.client" 2>&1 || c=$?
    wait "$server" || s=$?
    [ "$s" -eq 0 ] && [ "$c" -eq 0 ]
}
if chunks srd "$WORK/device"; then
    r=$(awk '{for (i = 1; i < NF; i++) if ($i == "chunks_reordered") r += $(i + 1)} END {print r + 0}' "$WORK/stats-chunks")
    if [ "$r" -gt 0 ]; then
        echo "PASS 1 MiB writes check while their chunks arrive out of order ($r chunks sent out of order)"
    else
        echo "FAIL no chunk was sent out of order, so the write check proved nothing about chunk order"; fail=1
    fi
else
    echo "FAIL 1 MiB writes with their chunks out of order did not check"; tail -3 "$WORK/chunks.client"; fail=1
fi
make -C "$ROOT/src/device" OUT="$WORK/device-chunk-order" MUTATION=-DSD_MUTATION_CHUNKS_IN_ORDER \
    > "$WORK/device-chunk-order.log" 2>&1 || { cat "$WORK/device-chunk-order.log"; exit 1; }
if chunks srd "$WORK/device-chunk-order"; then
    echo "FAIL a target that assumes in-order chunks passed the write check with chunks out of order"; fail=1
elif chunks inorder "$WORK/device-chunk-order"; then
    echo "PASS a target that assumes in-order chunks fails only when chunks arrive out of order"
else
    echo "FAIL a target that assumes in-order chunks failed even in order; the control does not isolate chunk order"; fail=1
fi

# Another user cannot reach this user's QPs: their sockets live in a directory only this user can enter. A client
# run as nobody and pointed at that directory (SRDSIM_RUN_DIR) must be refused before it creates a QP, and the
# pingpong must not complete. Needs passwordless sudo, as GitHub's runners have.
if sudo -n true 2> /dev/null; then
    chmod -R a+rX "$WORK/device" "$WORK/libfabric" "$WORK/fabtests"
    mine="/tmp/srdsim-$(id -u)"
    timeout 30 "$FT/fi_rdm_pingpong" -p efa -f efa -I 5 -S 64 -E > "$WORK/foreign.server" 2>&1 & server=$!
    sleep 1
    # shellcheck disable=SC2024 # the client's output is this user's file on purpose
    if sudo -n -u nobody env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" FI_EFA_ENABLE_SHM_TRANSFER=0 SRDSIM_DEVICE_LOG=1 \
        SRDSIM_RUN_DIR="$mine" TMPDIR=/tmp timeout 20 "$FT/fi_rdm_pingpong" -p efa -f efa -I 5 -S 64 -E 127.0.0.1 \
        > "$WORK/foreign.client" 2>&1; then
        echo "FAIL a client running as another user completed a pingpong with this user's server"; fail=1
    fi
    kill "$server" 2> /dev/null || true
    wait "$server" 2> /dev/null || true
    if grep -q "$mine is not a directory of this user's that only it can enter; refused" "$WORK/foreign.client" \
        && [ "$(stat -c %a "$mine")" = 700 ]; then
        echo "PASS another user's client cannot use this user's QP directory ($mine, mode 700)"
    else
        echo "FAIL another user's client did not fail for the reason checked"; tail -5 "$WORK/foreign.client"; fail=1
    fi
else
    echo "SKIP the check that another user cannot reach this user's QPs needs passwordless sudo"
fi

# This project's own fi tests, against the efa provider on the stand-in instead of this project's provider.
# Not run here, each for a reason that is about the test, not the stand-in: directsend, closewrite, inorder128,
# test_fi_provider and test_fi_wire check behaviour of this project's provider itself; unreachable expects the
# status a device gives for a QP nobody listens on, and closeinject expects an inject posted just before its
# endpoint closes to arrive, neither yet seen on hardware (#81); test_fi_cq_threads checks that both of
# its reading threads got a completion, which depends on scheduling, not on the provider (so does the domain
# variant); test_fi_close_while_reading
# closes endpoints while another thread reads their CQ, which FI_THREAD_COMPLETION leaves to the application to
# serialize (EFA-THR-002).
export PKG_CONFIG_PATH="$WORK/libfabric/lib/pkgconfig"
cmake -S "$ROOT" -B "$WORK/fi-build" -DSRDSIM_BUILD_TESTS=OFF -DSRDSIM_BUILD_FI_TEST=ON -DCMAKE_CXX_FLAGS=-Werror \
    -DSRDSIM_FI_PROVIDER=/nonexistent/none.so > "$WORK/fi-cmake.log" 2>&1 \
    || { tail -20 "$WORK/fi-cmake.log"; exit 1; }
cmake --build "$WORK/fi-build" -j \
    --target test_fi_transfer test_fi_multipeer > "$WORK/fi-build.log" 2>&1 \
    || { grep -m5 -B2 -A5 error "$WORK/fi-build.log"; exit 1; }
fi_test() {
    local st=0 log="$WORK/fi-$n.log"
    n=$((n + 1))
    timeout 120 "$WORK/fi-build/$1" /nonexistent/none.so "${@:2}" > "$log" 2>&1 || st=$?
    if [ "$st" -eq 0 ]; then
        echo "PASS $*"
    else
        echo "FAIL $* (exit $st)"; grep -E 'FAIL' "$log" | head -3; fail=1
    fi
}
for s in sendrecv tagged inject truncate read badkey writedata reorder; do
    fi_test test_fi_transfer "$s"
done
fi_test test_fi_multipeer
# NIXL's choice of EFA devices for each GPU, on recorded machine layouts.
"$ROOT/ci/nixl_topology.sh" "$WORK/libfabric" "$WORK/nixl" || fail=1
exit "$fail"
