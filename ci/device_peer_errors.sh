#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# How a write to a peer that has closed, or to a peer that does not know the sender, completes on the stand-in,
# compared with what real EFA returned for the same program (tests/device/write_to_closed.c). For each case the
# sender writes once before the target closes and COUNT times after; the case passes when every write ends with
# the error real EFA gave, in order. As a control, a stand-in that lets RDMA from any sender land must fail the
# cases in which the target does not know the sender.
#
#   ci/device_peer_errors.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"
COUNT=4
TIMEOUT=${TIMEOUT:-120}

cc -O2 -Wall -Wextra -Werror -I"$WORK/libfabric/include" "$ROOT/tests/device/write_to_closed.c" \
    -L"$WORK/libfabric/lib" -lfabric -o "$WORK/write_to_closed"
build() {
    make -C "$ROOT/src/device" OUT="$WORK/$1" MUTATION="$2" > "$WORK/$1.log" 2>&1 || { cat "$WORK/$1.log"; exit 1; }
}
build device-peer-errors ""
build device-peer-errors-any-sender -DSD_MUTATION_ANY_SENDER

# FABRIC WHAT PEER, then the outcome of the write before the close and of each write after it: ok, or err/prov_errno.
# Real EFA (libfabric 2.7.0amzn4.0, EFA installer 1.52.0, two processes on one host) gave these.
# PENDING-HARDWARE: the efa-direct known rows and the efa unknown rows have not been run on real EFA yet.
cases=(
    "efa ep known ok 107/9"
    "efa mr known ok 22/7"
    "efa-direct ep unknown 107/14 107/9"
    "efa-direct mr unknown 107/14 107/14"
    "efa-direct ep known ok 107/9"
    "efa-direct mr known ok 22/7"
    "efa ep unknown ok 107/9"
    "efa mr unknown ok 22/7"
)
# outcomes FILE: the outcome of each write the program printed, separated by spaces
outcomes() {
    sed -nE 's/^write [0-9]+: (ok) after.*/\1/p; s/^write [0-9]+: error after [0-9]+ us: err ([0-9]+) .*prov_errno ([0-9]+) .*/\1\/\2/p; s/^write [0-9]+: (no completion|post failed|fi_cq_read failed).*/none/p' "$1" | tr '\n' ' ' | sed 's/ $//'
}
# check DEVICE EXPECT: every case on DEVICE; EXPECT pass means each must match, fail means the efa-direct
# unknown-sender cases must not (on the efa fabric the provider's handshake makes the sender known)
fail=0
check() {
    local device=$1 expect=$2 c f w p first after want got st out matched=0 missed=0
    for c in "${cases[@]}"; do
        read -r f w p first after <<<"$c"
        want="$first$(printf " $after%.0s" $(seq 1 $COUNT))"
        out="$WORK/peer-$device-$f-$w-$p.out"; st=0
        LD_LIBRARY_PATH="$WORK/$device:$WORK/libfabric/lib" timeout -k 5 "$TIMEOUT" \
            "$WORK/write_to_closed" "$f" "$COUNT" "$w" "$p" > "$out" 2>&1 || st=$?
        got=$(outcomes "$out")
        if [ "$expect" = pass ]; then
            if [ "$st" -eq 0 ] && [ "$got" = "$want" ]; then
                echo "  $device $f $w $p: $got"
            else
                echo "  $device $f $w $p: got '$got' (exit $st), want '$want'"; tail -3 "$out"; fail=1
            fi
        elif [ "$f" = efa-direct ] && [ "$p" = unknown ]; then
            if [ "$got" = "$want" ]; then missed=$((missed + 1)); else matched=$((matched + 1)); fi
        fi
    done
    if [ "$expect" = fail ]; then
        echo "  $device: the unknown-sender cases differ from real EFA in $matched of $((matched + missed))"
        [ "$missed" -eq 0 ] && [ "$matched" -gt 0 ] || fail=1
    fi
}
echo "== writes to a closed peer and from an unknown sender, against what real EFA returned"
check device-peer-errors pass
echo "== control: a stand-in that lets RDMA from any sender land"
check device-peer-errors-any-sender fail
exit $fail
