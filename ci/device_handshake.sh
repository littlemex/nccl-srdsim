#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The order in which a handshake trigger is lost (tests/device/trigger_lost.c), made on purpose rather than left
# to timing. A write to a peer that has sent no handshake makes the sender's provider send a trigger once and queue
# the write until the handshake comes back. When the peer's endpoint closes after its device took the trigger and
# before its provider read it, the closing endpoint releases the trigger unanswered, and the write neither
# completes nor fails. This is libfabric's behaviour, not the stand-in's: the suite checks that the stand-in
# delivers the trigger, so the order can be made, and that the write completes when the peer reads its CQ. Each
# run's device event log (tools/trigger_witness.py) must show the order was the one meant: in close, the trigger
# reached the peer's receive queue before the peer's QP was destroyed, and the peer sent nothing.
#  - close: the peer closes with the trigger unread. Every run must end with the write neither completed nor
#    failed. If a libfabric release answers or resends the trigger, or fails the write, this changes, and the
#    suite fails so the record (Issue #125) is revisited.
#  - read: the control. The peer keeps reading its CQ, so it answers the trigger; every run must complete the
#    write, which shows that the close, and not the stand-in, is what loses it.
#
#   ci/device_handshake.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"
RUNS=${RUNS:-5}
WAIT_MS=${WAIT_MS:-3000}

cc -O2 -Wall -Wextra -Werror -I"$WORK/libfabric/include" "$ROOT/tests/device/trigger_lost.c" \
    -L"$WORK/libfabric/lib" -lfabric -o "$WORK/trigger_lost"
# check MODE EXPECT: RUNS runs of trigger_lost MODE, each of which must end with the write EXPECT
check() {
    local mode=$1 expect=$2 i st ok=0 out
    for i in $(seq 1 "$RUNS"); do
        out="$WORK/trigger-lost-$mode-$i.out"; ev="$WORK/trigger-lost-$mode-$i.ndjson"; st=0; rm -f "$ev"
        SRDSIM_DEVICE_EVENTS="$ev" timeout 60 "$WORK/trigger_lost" "$mode" "$WAIT_MS" > "$out" 2>&1 || st=$?
        read -r _ _ sp _ tp < <(grep '^pids ' "$out" || echo "pids sender 0 target 0")
        wst=0; witness=$(python3 "$ROOT/tools/trigger_witness.py" "$mode" "$ev" "$sp" "$tp" 2>&1) || wst=$?
        if [ "$st" -eq 0 ] && grep -q "the write $expect\$" "$out" && [ "$wst" -eq 0 ]; then ok=$((ok + 1))
        else echo "  run $i (exit $st, device: $witness): $(tail -3 "$out" | tr '\n' ' ' | cut -c1-300)"; fi
    done
    if [ "$ok" -eq "$RUNS" ]; then echo "PASS $mode: in $RUNS of $RUNS runs the write $expect, and the device shows $witness"
    else echo "FAIL $mode: in $ok of $RUNS runs the write $expect"; fail=1; fi
}
check close "neither completed nor failed"
check read "completed"
# The witness's own control: the log of a run in which the trigger was answered must not pass as a lost trigger.
read -r _ _ sp _ tp < <(grep '^pids ' "$WORK/trigger-lost-read-1.out")
if python3 "$ROOT/tools/trigger_witness.py" close "$WORK/trigger-lost-read-1.ndjson" "$sp" "$tp" > "$WORK/witness-control.out" 2>&1; then
    echo "FAIL the witness passed a run in which the target answered the trigger as a lost trigger"; fail=1
else echo "PASS the witness rejects a run in which the target answered the trigger: $(cat "$WORK/witness-control.out")"; fi
exit "$fail"
