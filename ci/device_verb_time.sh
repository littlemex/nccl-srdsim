#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Each control verb takes the time real EFA takes (SD_VERB_TIME_US in src/device/profile.h, recorded with
# tests/device/verb_time.c on p6-b200), so the control path of a provider on the stand-in is no faster than on
# the device.
#  - By default the stand-in draws each verb's time from the recorded quantiles: over ROUNDS rounds, the median of
#    each verb must lie between the recorded p10 and p90.
#  - With SRDSIM_VERB_TIME=median each verb waits the recorded median: its median must be at least that and at most
#    SLACK_US above it.
#  - As the control, with SRDSIM_VERB_TIME=off every median must be under OFF_MAX_US, so the two checks above see
#    the stand-in's wait and not something else that is slow.
#
#   ci/device_verb_time.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"
ROUNDS=100
SLACK_US=40
OFF_MAX_US=60

cc -O2 -Wall -Wextra -Werror "$ROOT/tests/device/verb_time.c" -L"$WORK/device" -libverbs -lefa -o "$WORK/verb_time"
# verb name in verb_time's output, and its row in SD_VERB_TIME_US
rows="create_cq_ex:CREATE_CQ create_qp(srd):CREATE_QP INIT:MODIFY_QP_INIT RTR:MODIFY_QP_RTR RTS:MODIFY_QP_RTS
reg_mr:REG_MR dereg_mr:DEREG_MR destroy_qp:DESTROY_QP destroy_cq:DESTROY_CQ"
recorded() {
    sed -n "s/.*\[SD_VERB_$1\][[:space:]]*= { \([0-9.]*\), \([0-9.]*\), \([0-9.]*\) }.*/\1 \2 \3/p" "$ROOT/src/device/profile.h"
}
# run MODE: runs verb_time with SRDSIM_VERB_TIME=MODE and leaves its output in $WORK/verb-time-MODE.log
run() {
    SRDSIM_DEVICE_COUNT=1 SRDSIM_VERB_TIME=$1 SRDSIM_SEED=1 timeout 300 "$WORK/verb_time" 0 "$ROUNDS" 1048576 \
        > "$WORK/verb-time-$1.log" 2>&1 || { echo "FAIL verb_time with SRDSIM_VERB_TIME=$1"; cat "$WORK/verb-time-$1.log"; exit 1; }
}
# median MODE NAME: the median verb_time printed for the verb NAME
median() {
    awk -v name="$2" '$1 == name || ($1 == "modify" && $2 == name) || ($1 == name && $2 == "host") {
        for (i = 1; i < NF; i++) if ($i == "med") print $(i + 1)}' "$WORK/verb-time-$1.log" | head -1
}
for mode in draw median off; do run "$mode"; done
for r in $rows; do
    name=${r%%:*} row=${r##*:}
    read -r p10 med p90 <<< "$(recorded "$row")"
    [ -n "$p90" ] || { echo "FAIL no recorded time for SD_VERB_$row in profile.h"; fail=1; continue; }
    d=$(median draw "$name") m=$(median median "$name") o=$(median off "$name")
    if awk -v x="${d:-x}" -v lo="$p10" -v hi="$p90" 'BEGIN {exit !(x + 0 == x && x >= lo && x <= hi)}'; then
        echo "PASS $name drawn: median $d us, recorded p10 $p10 to p90 $p90"
    else
        echo "FAIL $name drawn: median ${d:-none} us, not between the recorded p10 $p10 and p90 $p90"; fail=1
    fi
    if awk -v x="${m:-x}" -v lo="$med" -v s="$SLACK_US" 'BEGIN {exit !(x + 0 == x && x >= lo && x <= lo + s)}'; then
        echo "PASS $name at the median: $m us, recorded median $med"
    else
        echo "FAIL $name at the median: ${m:-none} us, not $med to $med + $SLACK_US"; fail=1
    fi
    if awk -v x="${o:-x}" -v hi="$OFF_MAX_US" 'BEGIN {exit !(x + 0 == x && x < hi)}'; then
        echo "PASS $name with the wait off: median $o us, under $OFF_MAX_US"
    else
        echo "FAIL $name with the wait off: median ${o:-none} us, not under $OFF_MAX_US"; fail=1
    fi
done
exit "$fail"
