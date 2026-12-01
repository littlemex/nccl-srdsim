#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Order on the stand-in. Messages arrive in the order sent (tests/device/msg_order.c, EFA-MSG-001) while the
# stand-in reorders them as SRD may; as the mutation control, a provider built not to restore the order fails that
# check under srd and passes it when the stand-in keeps the order. Then the chunks of one RDMA write arrive out of
# order and the data still checks; as the control, a target that assumes in-order chunks fails only under srd.
#
# LIBFABRIC_SRC is the tree ci/efa_build.sh built from: the provider mutation is built in it.
#
#   ci/device_order.sh LIBFABRIC_SRC WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 LIBFABRIC_SRC WORK" >&2; exit 2; }
SRC=$(cd "$1" && pwd)
shift
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"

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
exit "$fail"
