#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# A send that finds no receive is held, and when the sender's rnr_retry is limited it is answered with RNR after
# the time the device's own resends take (tests/device/rnr_answer.c, tests/device/rnr_time.c).
#  - The receiver's provider is given few receive buffers and is not polled for a while, so most messages find
#    none. With the provider's default rnr_retry (3) the device must answer some with RNR and every message must
#    still arrive once, through the provider's own backoff and resend; with 7 it must answer none with RNR. As the
#    mutation control, a stand-in that holds every such message whatever the rnr_retry fails the first check.
#  - The time to an RNR answer, with resource management off so the provider reports it, is compared with the
#    record of real EFA: a median of 0.084 to 0.113 ms on p6-b200 (#81). The stand-in's must be under RNR_MAX_MS.
#    The first send to the peer, which real EFA answered in 33.1 to 40.2 ms (#81), must take from FIRST_MIN_MS
#    (the hold cannot end early) to FIRST_MAX_MS (a loaded runner may answer late).
#
#   ci/device_rnr.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"
COUNT=256
IDLE_MS=500
RNR_MAX_MS=1
FIRST_MIN_MS=33
FIRST_MAX_MS=80

for t in rnr_answer rnr_time; do
    cc -O2 -Wall -Wextra -Werror -I"$WORK/libfabric/include" "$ROOT/tests/device/$t.c" \
        -L"$WORK/libfabric/lib" -lfabric -o "$WORK/$t"
done
make -C "$ROOT/src/device" OUT="$WORK/device-rnr-hold" MUTATION=-DSD_MUTATION_RNR_HOLD \
    > "$WORK/device-rnr-hold.log" 2>&1 || { cat "$WORK/device-rnr-hold.log"; exit 1; }
# run DEVICE RNR_RETRY: runs rnr_answer below DEVICE; prints its last line and leaves the RNR answers in $rnr
run() {
    local st=0 stats="$WORK/rnr-$1-$2.stats" log="$WORK/rnr-$1-$2.log"
    rm -f "$stats"
    SRDSIM_DEVICE_COUNT=2 SRDSIM_DEVICE_STATS="$stats" FI_EFA_RX_SIZE=16 \
        LD_LIBRARY_PATH="$WORK/$1:$WORK/libfabric/lib" \
        timeout 120 "$WORK/rnr_answer" "$2" "$COUNT" "$IDLE_MS" > "$log" 2>&1 || st=$?
    rnr=$(awk '{for (i = 1; i < NF; i++) if ($i == "rnr") s += $(i + 1)} END {print s + 0}' "$stats" 2>/dev/null || echo 0)
    echo "  $1 rnr_retry $2: exit $st, $rnr answered with RNR: $(tail -1 "$log")"
    return "$st"
}
if run device -1 && [ "$rnr" -gt 0 ]; then
    echo "PASS with the provider's default rnr_retry the device answered $rnr messages with RNR and all arrived"
else
    echo "FAIL with the provider's default rnr_retry: exit or RNR count wrong"; cat "$WORK/rnr-device--1.log"; fail=1
fi
if run device 7 && [ "$rnr" -eq 0 ]; then
    echo "PASS with rnr_retry 7 the device held every message and all arrived"
else
    echo "FAIL with rnr_retry 7: exit or RNR count wrong"; cat "$WORK/rnr-device-7.log"; fail=1
fi
st=0
run device-rnr-hold -1 || st=$?
if [ "$st" -eq 0 ] && [ "$rnr" -eq 0 ]; then
    echo "PASS the check catches a stand-in that holds the message whatever the rnr_retry (no RNR answered)"
else
    echo "FAIL the stand-in built with SD_MUTATION_RNR_HOLD exited $st and answered $rnr with RNR, not 0 and 0"
    fail=1
fi
st=0
SRDSIM_DEVICE_COUNT=2 timeout 120 "$WORK/rnr_time" 3 10 > "$WORK/rnr-time.log" 2>&1 || st=$?
median=$(awk '/median/ {print $5}' "$WORK/rnr-time.log")
if [ "$st" -eq 0 ] && awk -v m="${median:-x}" -v max="$RNR_MAX_MS" 'BEGIN {exit !(m + 0 == m && m < max)}'; then
    echo "PASS a send to a peer with no receive is answered with RNR in a median of $median ms (real EFA 0.084 to 0.113)"
else
    echo "FAIL rnr_time exited $st with a median of ${median:-none} ms, not under $RNR_MAX_MS"; cat "$WORK/rnr-time.log"; fail=1
fi
first=$(awk '/^round 1:/ {print $3}' "$WORK/rnr-time.log")
if awk -v m="${first:-x}" -v lo="$FIRST_MIN_MS" -v hi="$FIRST_MAX_MS" 'BEGIN {exit !(m + 0 == m && m >= lo && m < hi)}'; then
    echo "PASS the first send to the peer is answered with RNR in $first ms (real EFA 33.1 to 40.2)"
else
    echo "FAIL the first send to the peer took ${first:-none} ms, not $FIRST_MIN_MS to $FIRST_MAX_MS"; cat "$WORK/rnr-time.log"; fail=1
fi
exit "$fail"
