#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Model-checks every configuration in models/*/ with TLC and fails unless each ends as its first line says:
# "\* expect: holds" (no invariant or property is violated) or "\* expect: violated" (the one invariant the
# configuration names, a Witness_ for a "permits" record, is violated, so the permitted behaviour is reachable;
# another invariant breaking does not count). Then, as mutation controls, checks that models broken on purpose
# violate the property each break should, checked alone so that no other property can take the credit: a
# property that a broken model still satisfies checks nothing.
#
# A directory with one MC_*.tla needs nothing more. A directory with several (several base modules sharing it,
# such as models/device/'s SrdDevice and SrdDeviceDestroy) names its module on each .cfg's second line,
# "\* module: MC_Name"; every .cfg in such a directory must have one, or module lookup is ambiguous.
#
#   ci/models.sh [CACHE_DIR]
#
# tla2tools.jar is fetched once into CACHE_DIR (default ~/.cache/srdsim) at the version and checksum
# versions.env pins. Needs java 11 or later.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JAR=$("$ROOT/ci/tla2tools.sh" "${1:-$HOME/.cache/srdsim}")
fail=0
# cfg_module DIR CFG: the MC_*.tla module (without .tla) that CFG is checked against, from its own
# "\* module: " second line, or DIR's single MC_*.tla when it does not have one and there is only one to pick:
# with several and no "\* module: " line, which one CFG means is ambiguous, and this fails rather than guessing.
cfg_module() {
    local dir=$1 cfg=$2 named; local -a mcs
    named=$(sed -n '2s/^\\\* module: //p' "$cfg")
    if [ -z "$named" ]; then
        mcs=("$dir"/MC_*.tla)
        [ "${#mcs[@]}" -eq 1 ] || { echo "$cfg: ${#mcs[@]} MC_*.tla in $dir; its second line must be '\\* module: MC_Name'" >&2; return 1; }
        named=$(basename "${mcs[0]}" .tla)
    fi
    [ -f "$dir/$named.tla" ] || { echo "$cfg: no $dir/$named.tla" >&2; return 1; }
    echo "$named"
}
for cfg in "$ROOT"/models/*/*.cfg; do
    dir=$(dirname "$cfg")
    expect=$(sed -n '1s/^\\\* expect: //p' "$cfg")
    case "$expect" in holds|violated) ;; *) echo "$cfg: the first line must be '\\* expect: holds' or '\\* expect: violated'"; fail=1; continue ;; esac
    module=$(cfg_module "$dir" "$cfg") || { fail=1; continue; }
    log=$(mktemp)
    (cd "$dir" && java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -deadlock -metadir "$(mktemp -d)" \
        -config "$(basename "$cfg")" "$module") > "$log" 2>&1 || true
    invariants=$(sed -n 's/^INVARIANT //p' "$cfg")
    if grep -q 'Model checking completed. No error has been found.' "$log"; then got=holds
    elif [ "$expect" = violated ] && [ "$(wc -w <<< "$invariants")" -eq 1 ] \
        && ! grep -q '^PROPERTY' "$cfg" && grep -q "Invariant $invariants is violated" "$log"; then got=violated
    elif grep -qE 'is violated|properties were violated' "$log"; then got="a violation other than the one expected"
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
# temporal property, as CFG names it) when CFG's constants are checked with PROPERTY alone.
mutate() {
    local dir=$1 cfg=$2 prop=$3 expr=$4 tmp log mc want
    tmp=$(mktemp -d)
    cp "$ROOT/models/$dir"/*.tla "$tmp/"
    sed -i "$expr" "$tmp"/*.tla
    if [ "$(cat "$tmp"/*.tla | sha256sum)" = "$(cat "$ROOT/models/$dir"/*.tla | sha256sum)" ]; then
        echo "FAIL mutation '$expr' changed nothing"; fail=1; rm -rf "$tmp"; return
    fi
    grep -vE '^(INVARIANT|PROPERTY) ' "$ROOT/models/$dir/$cfg" > "$tmp/$cfg"
    if grep -qE "^PROPERTY .*\\b$prop\\b" "$ROOT/models/$dir/$cfg"; then
        echo "PROPERTY $prop" >> "$tmp/$cfg"; want="Temporal properties were violated"
    elif grep -qE "^INVARIANT .*\\b$prop\\b" "$ROOT/models/$dir/$cfg"; then
        echo "INVARIANT $prop" >> "$tmp/$cfg"; want="Invariant $prop is violated"
    else
        echo "FAIL $cfg does not check $prop"; fail=1; rm -rf "$tmp"; return
    fi
    mc=$(cfg_module "$ROOT/models/$dir" "$ROOT/models/$dir/$cfg") || { fail=1; rm -rf "$tmp"; return; }
    log="$tmp/log"
    (cd "$tmp" && java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers 1 -deadlock -metadir "$tmp/meta" \
        -config "$cfg" "$mc") > "$log" 2>&1 || true
    if grep -q "$want" "$log"; then
        echo "PASS mutation caught: $prop violated when $5"
    else
        echo "FAIL mutation not caught: $prop still holds when $5"; tail -20 "$log"; fail=1
    fi
    rm -rf "$tmp"
}
mutate device forbids.cfg EFA_CQD_001 '/^RxComplete(o) ==/,/^$/{/AllPlaced(o)/d}' \
    "a write's remote completion may come before its data has landed"
mutate device forbids.cfg AckAfterPlaced '/^Ack(o) ==/,/^$/{/AllPlaced(o)/d}' \
    "the target may acknowledge an operation before it took the whole of it in"
mutate device forbids.cfg EFA_RMA_002 '/^Ack(o) ==/,/^$/{/AllPlaced(o)/d}' \
    "the target may acknowledge an operation before it took the whole of it in, so a later one can land first"
mutate device destroy.cfg NoSilentDrop 's/^RecordDestroyedOps == TRUE$/RecordDestroyedOps == FALSE/' \
    "a destroy no longer records the operations it meets, so they vanish with no terminal record at all"
mutate device destroy.cfg Accounted 's/^RecordDestroyedOps == TRUE$/RecordDestroyedOps == FALSE/' \
    "the same drop also breaks Accounted's per-state bookkeeping (pending xor terminal)"
mutate device destroy.cfg Accounted 's/^ClearsPendingOnComplete == TRUE$/ClearsPendingOnComplete == FALSE/' \
    "a normal completion no longer clears its operation from pending, so it is pending and terminal at once the instant it completes"
mutate device destroy.cfg OneTerminal 's/^ClearsPendingOnComplete == TRUE$/ClearsPendingOnComplete == FALSE/' \
    "a normal completion left in pending is later swept into txerr by a destroy too, recording it twice"
mutate device destroy.cfg OneTerminal 's/THEN pending ELSE/THEN (1..posted) ELSE/' \
    "a destroy also records every operation that had already completed normally, not only the ones still pending"
mutate provider small.cfg EFA_MSG_001 's/^        IF id = exp THEN$/        IF TRUE THEN/' \
    "the receiver hands a message up as soon as it arrives"
mutate provider small.cfg AllDelivered 's/^    IF e % W = 0 THEN/    IF FALSE THEN/' \
    "the overflow list is never moved back into the window"
mutate provider wrap.cfg NeverAlready 's/^Gt(x, y) == .*/Gt(x, y) == x > y/; s/^Ge(x, y) == .*/Ge(x, y) == x >= y/' \
    "msg_ids are compared as unsigned numbers, so the ones after the wrap read as processed"
# The same mutation where msg_ids do not wrap must not be caught: what is caught above is the wrap.
unwrapped() {
    local tmp
    tmp=$(mktemp -d)
    cp "$ROOT/models/provider"/*.tla "$tmp/"
    sed -i 's/^Gt(x, y) == .*/Gt(x, y) == x > y/; s/^Ge(x, y) == .*/Ge(x, y) == x >= y/' "$tmp"/ReorderBuffer.tla
    grep -vE '^(INVARIANT|PROPERTY) ' "$ROOT/models/provider/small.cfg" > "$tmp/small.cfg"
    echo "INVARIANT NeverAlready" >> "$tmp/small.cfg"
    (cd "$tmp" && java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers 1 -deadlock -metadir "$tmp/meta" \
        -config small.cfg MC_ReorderBuffer) > "$tmp/log" 2>&1 || true
    if grep -q 'No error has been found' "$tmp/log"; then
        echo "PASS unsigned comparison is harmless while msg_ids do not wrap, so the wrap is what the mutation tests"
    else
        echo "FAIL unsigned comparison breaks NeverAlready even without a wrap"; tail -20 "$tmp/log"; fail=1
    fi
    rm -rf "$tmp"
}
unwrapped
exit "$fail"
