#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Trace validation of the stand-in against models/device/SrdDevice.tla (tools/trace_check.py).
#
#   ci/device_trace.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"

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
# The edit (tools/trace_check.py --ack-early): one write's acknowledgement moved before its last placement. It
# prints the rejection the check must report for that write.
edited=$(python3 "$ROOT/tools/trace_check.py" --ack-early "$WORK/trace" "$WORK/trace-edited")
python3 "$ROOT/tools/trace_check.py" "$WORK/trace-edited" "$JAR" --explain > "$WORK/trace-edited.log" || true
if grep -q "$edited" "$WORK/trace-edited.log"; then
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
exit "$fail"
