#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Model-checks every configuration in models/*/ with TLC and fails unless each ends as its first line says:
# "\* expect: holds" (no invariant is violated) or "\* expect: violated" (the invariant, a Witness_ for a
# "permits" record, is violated, so the permitted behaviour is reachable). Then, as mutation controls, checks
# that models broken on purpose violate the invariant each break should: an invariant that a broken model
# still satisfies checks nothing.
#
#   ci/models.sh [CACHE_DIR]
#
# tla2tools.jar is fetched once into CACHE_DIR (default ~/.cache/srdsim) at the version and checksum
# versions.env pins. Needs java 11 or later.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JAR=$("$ROOT/ci/tla2tools.sh" "${1:-$HOME/.cache/srdsim}")
fail=0
for cfg in "$ROOT"/models/*/*.cfg; do
    dir=$(dirname "$cfg")
    expect=$(sed -n '1s/^\\\* expect: //p' "$cfg")
    case "$expect" in holds|violated) ;; *) echo "$cfg: the first line must be '\\* expect: holds' or '\\* expect: violated'"; fail=1; continue ;; esac
    module=$(ls "$dir"/MC_*.tla)
    log=$(mktemp)
    (cd "$dir" && java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -deadlock -metadir "$(mktemp -d)" \
        -config "$(basename "$cfg")" "$(basename "$module" .tla)") > "$log" 2>&1 || true
    if grep -q 'Model checking completed. No error has been found.' "$log"; then got=holds
    elif grep -q 'is violated' "$log"; then got=violated
    else got=error; fi
    states=$(grep -oE '[0-9,]+ distinct states found' "$log" | tail -1 | cut -d' ' -f1 || true)
    name="${cfg#"$ROOT"/}"
    if [ "$got" = "$expect" ]; then
        echo "PASS $name: $got as expected (${states:-?} distinct states)"
    else
        echo "FAIL $name: expected $expect, got $got"; tail -30 "$log"; fail=1
    fi
    rm -f "$log"
done
# mutate DIR CFG PROPERTY SED WHAT: the model in DIR changed by SED must violate PROPERTY (an invariant, or a
# temporal property) under CFG.
mutate() {
    local dir=$1 cfg=$2 prop=$3 expr=$4 tmp log mc
    tmp=$(mktemp -d)
    cp "$ROOT/models/$dir"/*.tla "$ROOT/models/$dir/$cfg" "$tmp/"
    sed -i "$expr" "$tmp"/*.tla
    if [ "$(cat "$tmp"/*.tla | sha256sum)" = "$(cat "$ROOT/models/$dir"/*.tla | sha256sum)" ]; then
        echo "FAIL mutation '$expr' changed nothing"; fail=1; rm -rf "$tmp"; return
    fi
    mc=$(basename "$(ls "$tmp"/MC_*.tla)" .tla)
    log="$tmp/log"
    (cd "$tmp" && java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -deadlock -metadir "$tmp/meta" \
        -config "$cfg" "$mc") > "$log" 2>&1 || true
    if grep -qE "Invariant $prop is violated|Temporal properties were violated" "$log" \
        && { grep -q "Invariant $prop is violated" "$log" || ! grep -q "Invariant .* is violated" "$log"; }; then
        echo "PASS mutation caught: $prop violated when $5"
    else
        echo "FAIL mutation not caught: $prop still holds when $5"; tail -20 "$log"; fail=1
    fi
    rm -rf "$tmp"
}
mutate device forbids.cfg EFA_CQD_001 '/^RxComplete(o) ==/,/^$/{/AllPlaced(o)/d}' \
    "a write's remote completion may come before its data has landed"
mutate device forbids.cfg EFA_RMA_002 '/^Ack(o) ==/,/^$/{/AllPlaced(o)/d}' \
    "the target may acknowledge an operation before it took the whole of it in"
mutate provider small.cfg EFA_MSG_001 's/^        IF id = exp THEN$/        IF TRUE THEN/' \
    "the receiver hands a message up as soon as it arrives"
mutate provider small.cfg AllDelivered 's/^    IF e % W = 0 THEN/    IF FALSE THEN/' \
    "the overflow list is never moved back into the window"
mutate provider wrap.cfg NeverAlready 's/^Signed(d) == .*/Signed(d) == d % M/' \
    "msg_ids are compared as unsigned numbers, so the ones after the wrap read as processed"
exit "$fail"
