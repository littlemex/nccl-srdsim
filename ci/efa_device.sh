#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Everything the device stand-in is checked with, in one call: ci/efa_build.sh, then each suite, each run whatever
# the ones before it did, then NIXL's EFA device choice. CI runs the same scripts as separate steps.
#
#   ci/efa_device.sh LIBFABRIC_SRC WORK
#
# Exits 0 only when the build and every suite passed; the last lines say which did not.
set -uo pipefail
[ $# -eq 2 ] || { echo "usage: $0 LIBFABRIC_SRC WORK" >&2; exit 2; }
CI="$(cd "$(dirname "$0")" && pwd)"
"$CI/efa_build.sh" "$1" "$2" || { echo "FAIL the build; no suite was run"; exit 1; }
failed=()
for s in "efa_fabtests.sh $2" "device_order.sh $1 $2" "device_trace.sh $2" "device_ack.sh $2" "device_rnr.sh $2" "device_handshake.sh $2" "device_verb_time.sh $2" "device_monitor.sh $2" "device_peer_errors.sh $2" "device_isolation.sh $2" \
    "fi_on_device.sh $2" "nixl_topology.sh $2/libfabric $2/nixl"; do
    # shellcheck disable=SC2086
    "$CI"/$s || failed+=("${s%% *}")
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "FAIL suites: ${failed[*]}"
    exit 1
fi
echo "PASS every device suite"
