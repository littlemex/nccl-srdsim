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
# shellcheck disable=SC1091
. "$ROOT/versions.env"
CACHE=${1:-$HOME/.cache/srdsim}
JAR=$CACHE/tla2tools-$TLA2TOOLS_VERSION.jar
mkdir -p "$CACHE"
if ! echo "$TLA2TOOLS_SHA256  $JAR" | sha256sum -c --status 2>/dev/null; then
    curl -sfL -o "$JAR.part" "https://github.com/tlaplus/tlaplus/releases/download/$TLA2TOOLS_VERSION/tla2tools.jar"
    echo "$TLA2TOOLS_SHA256  $JAR.part" | sha256sum -c --status || { echo "tla2tools.jar does not match TLA2TOOLS_SHA256"; exit 1; }
    mv "$JAR.part" "$JAR"
fi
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
# mutate DIR CFG INVARIANT SED: the model in DIR changed by SED must violate INVARIANT under CFG.
mutate() {
    local dir=$1 cfg=$2 inv=$3 expr=$4 tmp log
    tmp=$(mktemp -d)
    cp "$ROOT/models/$dir"/*.tla "$ROOT/models/$dir/$cfg" "$tmp/"
    sed -i "$expr" "$tmp"/*.tla
    if cmp -s "$tmp/SrdDevice.tla" "$ROOT/models/$dir/SrdDevice.tla"; then
        echo "FAIL mutation '$expr' changed nothing"; fail=1; return
    fi
    log="$tmp/log"
    (cd "$tmp" && java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -deadlock -metadir "$tmp/meta" \
        -config "$cfg" MC_SrdDevice) > "$log" 2>&1 || true
    if grep -q "Invariant $inv is violated" "$log"; then
        echo "PASS mutation caught: $inv violated when $5"
    else
        echo "FAIL mutation not caught: $inv still holds when $5"; tail -20 "$log"; fail=1
    fi
    rm -rf "$tmp"
}
mutate device forbids.cfg EFA_CQD_001 '/^RxComplete(o) ==/,/^$/{/AllPlaced(o)/d}' \
    "a write's remote completion may come before its data has landed"
mutate device forbids.cfg EFA_RMA_002 '/^TxComplete(o) ==/,/^$/{/AllPlaced(o)/d}' \
    "a transmit completion may come before the target took the operation in"
exit "$fail"
