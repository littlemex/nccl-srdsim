#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The device acknowledges a message without waiting for the receive's completion (tests/device/ack_first.c).
# The check runs on a stand-in in which pushing a receive's completion takes DELAY_MS, as it does when the push
# wakes a thread that then keeps the CPU from the agent; a send must still complete in under half of that. As
# the mutation control, a stand-in that queues the acknowledgement behind the completion fails the check.
#
#   ci/device_ack.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"
DELAY_MS=300

cc -O2 -Wall -Wextra -Werror -I"$WORK/libfabric/include" "$ROOT/tests/device/ack_first.c" \
    -L"$WORK/libfabric/lib" -lfabric -o "$WORK/ack_first"
# build NAME FLAGS: a stand-in in WORK/NAME built with FLAGS
build() {
    make -C "$ROOT/src/device" OUT="$WORK/$1" MUTATION="$2" > "$WORK/$1.log" 2>&1 || { cat "$WORK/$1.log"; exit 1; }
}
# ack DEVICE: the exit status of ack_first below DEVICE
ack() {
    local st=0
    SRDSIM_DEVICE_COUNT=2 LD_LIBRARY_PATH="$WORK/$1:$WORK/libfabric/lib" \
        timeout 120 "$WORK/ack_first" "$DELAY_MS" > "$WORK/ack-$1.log" 2>&1 || st=$?
    tail -1 "$WORK/ack-$1.log"
    return "$st"
}
build device-slow-completion "-DSD_TEST_SLOW_RECEIVE_COMPLETION=$DELAY_MS"
if ack device-slow-completion; then
    echo "PASS sends complete while the receive's completion is slow to reach the target's CQ"
else
    echo "FAIL a send waited for the receive's completion"; cat "$WORK/ack-device-slow-completion.log"; fail=1
fi
build device-ack-after-completion "-DSD_TEST_SLOW_RECEIVE_COMPLETION=$DELAY_MS -DSD_MUTATION_ACK_AFTER_COMPLETION"
st=0
ack device-ack-after-completion || st=$?
if [ "$st" -eq 1 ]; then
    echo "PASS the check catches a stand-in that acknowledges only after the receive's completion"
else
    echo "FAIL the check against a stand-in that acknowledges after the completion exited $st, not 1"
    cat "$WORK/ack-device-ack-after-completion.log"; fail=1
fi
exit "$fail"
