#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The device contract (tools/device_monitor.py) on the stand-in's event log, and the controls that show the
# monitor sees a broken stand-in. Two workloads: tests/device/msg_order.c, whose messages each raise a receive
# completion, and tests/device/destroy_queued.c, which destroys a QP while writes are queued at it. Each runs
# RUNS times (default 5) and the monitor must pass every run. As controls, a stand-in that acknowledges only
# after the receive completion must fail the monitor on every msg_order run, one that throws queued writes away
# at a destroy must fail it on every destroy_queued run, each for its own reason, and an empty log must fail.
#
#   ci/device_monitor.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"
RUNS=${RUNS:-5}
MON="python3 $ROOT/tools/device_monitor.py"

for t in msg_order destroy_queued; do
    cc -O2 -Wall -Wextra -Werror -I"$WORK/libfabric/include" "$ROOT/tests/device/$t.c" \
        -L"$WORK/libfabric/lib" -lfabric -o "$WORK/$t"
done
# build NAME FLAGS: a stand-in in WORK/NAME built with FLAGS
build() {
    make -C "$ROOT/src/device" OUT="$WORK/$1" MUTATION="$2" > "$WORK/$1.log" 2>&1 || { cat "$WORK/$1.log"; exit 1; }
}
# runs DEVICE WORKLOAD EXPECT SIGNATURE [MONITOR_FLAG]: RUNS runs of WORKLOAD on DEVICE, each checked by the
# monitor; EXPECT pass means every run must pass, fail that every run must fail with a line matching SIGNATURE.
runs() {
    local device=$1 w=$2 expect=$3 sig=$4 flag=${5:-} i ok=0 bad=0 st log ev
    for i in $(seq 1 "$RUNS"); do
        ev="$WORK/events-$device-$w-$i.ndjson"; log="$WORK/monitor-$device-$w-$i.log"; rm -f "$ev"
        case $w in
            msg_order) args=(200) ;;
            destroy_queued) args=(64); flag="--require-queued-destroy" ;;
        esac
        st=0
        SRDSIM_DEVICE_EVENTS="$ev" LD_LIBRARY_PATH="$WORK/$device:$WORK/libfabric/lib" \
            timeout 120 "$WORK/$w" "${args[@]}" > "$WORK/$w-$device-$i.out" 2>&1 || st=$?
        if [ "$st" -ne 0 ]; then
            # Only the first failing run is shown; the count says how many there were.
            [ "$bad" -gt 0 ] || { echo "  run $i: $w on $device exited $st:"; tail -5 "$WORK/$w-$device-$i.out"; }
            bad=$((bad + 1)); continue
        fi
        st=0
        # shellcheck disable=SC2086
        $MON $flag "$ev" > "$log" 2>&1 || st=$?
        if [ "$expect" = pass ] && [ "$st" -eq 0 ]; then ok=$((ok + 1))
        elif [ "$expect" = fail ] && [ "$st" -eq 1 ] && grep -qE -- "$sig" "$log"; then ok=$((ok + 1))
        else [ "$bad" -gt 0 ] || { echo "  run $i: monitor exited $st:"; head -4 "$log"; }; bad=$((bad + 1)); fi
    done
    echo "$ok of $RUNS runs of $w on $device as expected ($expect): $(head -1 "$log" | cut -c1-200)"
    [ "$ok" -eq "$RUNS" ]
}
build device-mon ""
build device-ack-after-completion -DSD_MUTATION_ACK_AFTER_COMPLETION
build device-drop-on-destroy -DSD_MUTATION_DROP_ON_DESTROY

if runs device-mon msg_order pass "" --require-ack && runs device-mon destroy_queued pass ""; then
    echo "PASS the device contract holds on every run of both workloads"
else
    echo "FAIL the device contract does not hold"; fail=1
fi
if runs device-ack-after-completion msg_order fail "before it acknowledged it" --require-ack; then
    echo "PASS the monitor catches a stand-in that acknowledges after the receive completion, on every run"
else
    echo "FAIL the monitor missed a stand-in that acknowledges after the receive completion"; fail=1
fi
if runs device-drop-on-destroy destroy_queued fail "never ended"; then
    echo "PASS the monitor catches a stand-in that throws queued writes away at a destroy, on every run"
else
    echo "FAIL the monitor missed a stand-in that throws queued writes away at a destroy"; fail=1
fi
: > "$WORK/events-empty.ndjson"
if $MON "$WORK/events-empty.ndjson" > "$WORK/monitor-empty.log" 2>&1; then
    echo "FAIL the monitor passed an empty log"; fail=1
else
    echo "PASS the monitor fails an empty log: $(head -1 "$WORK/monitor-empty.log")"
fi
exit "$fail"
