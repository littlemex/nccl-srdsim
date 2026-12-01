#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# libfabric's fabtests between two processes on one host with no EFA device, through the unmodified efa provider
# on the device stand-in, with every transfer's data checked (-v).
#
#   ci/efa_fabtests.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"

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
# A device list that cannot be read whole gives no device and says why, rather than the devices before the fault.
for bad in "SRDSIM_DEVICE_PCI=0000:53:00.0,,0000:b0:00.0" "SRDSIM_DEVICE_PCI=0000:53:00.0,0000:b0:00.0 SRDSIM_DEVICE_NAMES=one"; do
    # shellcheck disable=SC2086
    out=$(env $bad "$WORK/libfabric/bin/fi_info" -p efa 2>&1 || true)
    if grep -q "srdsim device:" <<< "$out" && ! grep -q "domain:" <<< "$out"; then
        echo "PASS $bad gives no device and says why"
    else
        echo "FAIL $bad was not refused"; head -5 <<< "$out"; fail=1
    fi
done
exit "$fail"
