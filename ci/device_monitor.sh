#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The device contract (tools/device_monitor.py) on the stand-in's event log, and the controls that show the
# monitor sees a broken stand-in. Three workloads: tests/device/msg_order.c, whose messages each raise a
# receive completion; tests/device/destroy_queued.c, which destroys a QP while writes are queued at it; and
# tests/device/destroy_acked.c, which destroys a QP while a write's acknowledgement is on its way, run on a
# stand-in built with -DSD_TEST_ACK_QUEUED_AT_DESTROY so that the acknowledgement is queued on the QP's socket
# when the destroy begins. Each runs RUNS times (default 5) and the monitor must pass every run. As controls, a
# stand-in that acknowledges only after the receive completion must fail the monitor on every msg_order run,
# one that throws queued writes away at a destroy must fail it on every destroy_queued run, one that logs a
# destroy before handling the frames already queued on its socket must fail it on every destroy_acked run,
# each for its own reason, and an empty log must fail.
#
#   ci/device_monitor.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"
RUNS=${RUNS:-5}
TIMEOUT=${TIMEOUT:-120}
MON="python3 $ROOT/tools/device_monitor.py"

for t in msg_order destroy_queued destroy_acked; do
    cc -O2 -Wall -Wextra -Werror -I"$WORK/libfabric/include" "$ROOT/tests/device/$t.c" \
        -L"$WORK/libfabric/lib" -lfabric -o "$WORK/$t"
done
# build NAME FLAGS: a stand-in in WORK/NAME built with FLAGS
build() {
    make -C "$ROOT/src/device" OUT="$WORK/$1" MUTATION="$2" > "$WORK/$1.log" 2>&1 || { cat "$WORK/$1.log"; exit 1; }
}
# runs DEVICE WORKLOAD EXPECT SIGNATURE [MONITOR_FLAG]: RUNS runs of WORKLOAD on DEVICE, each checked by the
# monitor on the log it wrote, whether or not the workload finished: the stand-in writes each event as it
# happens, so a run cut short by the timeout leaves the events up to that point. EXPECT pass means every run
# must finish and pass; fail means the monitor must find, in every run, a violation matching SIGNATURE. A run
# that times out or fails without that violation counts against the control: a stall is not a detection.
runs() {
    local device=$1 w=$2 expect=$3 sig=$4 flag=${5:-} vt=draw i ok=0 bad=0 st mst log ev why
    for i in $(seq 1 "$RUNS"); do
        ev="$WORK/events-$device-$w-$i.ndjson"; log="$WORK/monitor-$device-$w-$i.log"; rm -f "$ev"
        case $w in
            msg_order) args=(200) ;;
            destroy_queued) args=(64); flag="--require-queued-destroy" ;;
            # The verb wait is off here: during destroy_qp's wait the device would send the queued writes and read
            # their acknowledgement, which the test build holds back so that it is still queued when the destroy
            # begins.
            destroy_acked) args=(20); flag="--require-drained-destroy"; vt=off ;;
        esac
        st=0
        SRDSIM_VERB_TIME=$vt SRDSIM_DEVICE_EVENTS="$ev" LD_LIBRARY_PATH="$WORK/$device:$WORK/libfabric/lib" \
            timeout -k 5 "$TIMEOUT" "$WORK/$w" "${args[@]}" > "$WORK/$w-$device-$i.out" 2>&1 || st=$?
        mst=0
        # shellcheck disable=SC2086
        $MON $flag "$ev" > "$log" 2>&1 || mst=$?
        why=""
        if [ "$expect" = pass ]; then
            [ "$st" -eq 0 ] || why="$w exited $st"
            [ "$mst" -eq 0 ] || why="${why:+$why; }monitor exited $mst"
        elif [ "$mst" -ne 1 ] || ! grep -qE -- "$sig" "$log"; then
            why="no violation matching '$sig' (monitor exited $mst, $w exited $st)"
        fi
        if [ -z "$why" ]; then ok=$((ok + 1)); continue; fi
        # Only the first wrong run is shown; the count says how many there were.
        if [ "$bad" -eq 0 ]; then
            echo "  run $i: $why:"; tail -3 "$WORK/$w-$device-$i.out"; head -4 "$log"
        fi
        bad=$((bad + 1))
    done
    echo "$ok of $RUNS runs of $w on $device as expected ($expect): $(head -1 "$log" | cut -c1-200)"
    [ "$ok" -eq "$RUNS" ]
}
build device-monitor ""
build device-monitor-ack-after-completion -DSD_MUTATION_ACK_AFTER_COMPLETION
build device-monitor-drop-on-destroy -DSD_MUTATION_DROP_ON_DESTROY
build device-monitor-acked -DSD_TEST_ACK_QUEUED_AT_DESTROY
build device-monitor-acked-mark-first "-DSD_TEST_ACK_QUEUED_AT_DESTROY -DSD_MUTATION_DESTROY_MARK_FIRST"

if runs device-monitor msg_order pass "" --require-ack && runs device-monitor destroy_queued pass "" &&
   runs device-monitor-acked destroy_acked pass ""; then
    echo "PASS the device contract holds on every run of the three workloads, an acknowledgement queued at every destroy_acked destroy"
else
    echo "FAIL the device contract does not hold"; fail=1
fi
if runs device-monitor-ack-after-completion msg_order fail "before it acknowledged it" --require-ack; then
    echo "PASS the monitor catches a stand-in that acknowledges after the receive completion, on every run"
else
    echo "FAIL the monitor missed a stand-in that acknowledges after the receive completion"; fail=1
fi
if runs device-monitor-drop-on-destroy destroy_queued fail "never ended"; then
    echo "PASS the monitor catches a stand-in that throws queued writes away at a destroy, on every run"
else
    echo "FAIL the monitor missed a stand-in that throws queued writes away at a destroy"; fail=1
fi
if runs device-monitor-acked-mark-first destroy_acked fail "after that QP's destroy"; then
    echo "PASS the monitor catches a stand-in that logs a destroy before the frames already on its socket, on every run"
else
    echo "FAIL the monitor missed a stand-in that logs a destroy before the frames already on its socket"; fail=1
fi
: > "$WORK/events-empty.ndjson"
if $MON "$WORK/events-empty.ndjson" > "$WORK/monitor-empty.log" 2>&1; then
    echo "FAIL the monitor passed an empty log"; fail=1
else
    echo "PASS the monitor fails an empty log: $(head -1 "$WORK/monitor-empty.log")"
fi
exit "$fail"
