#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Checks the table of instruction forms the engine knows (src/gpuexec/forms.tsv) against the grammar of
# tools/gx_forms.py and against the census of NCCL's code.
#  - Every row is what the grammar decodes its form string to, and every form CENSUS names has a row. CENSUS is
#    gx-index's census of every ncclDevFuncTable entry, so a new NCCL version that uses a form the table lacks
#    fails here with the form named (exit 6, GX_E_UNKNOWN_FORM).
#  - Controls: a form with a modifier the grammar does not know is refused (exit 4); a table without one of
#    CENSUS's forms fails with that form named (exit 6); a row whose attributes differ from its form string's
#    fails (exit 1).
#
#   tests/gpuexec/forms_check.sh CENSUS
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 CENSUS" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TABLE=$ROOT/src/gpuexec/forms.tsv
TOOL=$ROOT/tools/gx_forms.py
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
fail=0
# expect STATUS WHAT COMMAND...: runs COMMAND, which must exit STATUS
expect() {
    local want=$1 what=$2 st=0; shift 2
    "$@" > "$W/out" 2>&1 || st=$?
    if [ "$st" -eq "$want" ]; then
        echo "PASS $what: $(tail -1 "$W/out")"
    else
        echo "FAIL $what: exit $st, not $want"; cat "$W/out"; fail=1
    fi
}
expect 0 "the table matches the grammar and covers the census" python3 "$TOOL" check "$TABLE" "$1"
expect 4 "a modifier the grammar does not know is refused" python3 "$TOOL" decode ld.global.nosuch.b32
form=$(awk '/^form /{print $2; exit}' "$1")
grep -v -P "^\Q$form\E\t" "$TABLE" > "$W/less.tsv"
expect 6 "a table without $form fails" python3 "$TOOL" check "$W/less.tsv" "$1"
awk -F'\t' -v f="$form" 'BEGIN {OFS = FS} $1 == f {$3 = "nosuch"} {print}' "$TABLE" > "$W/wrong.tsv"
expect 1 "a row whose opcode differs from its form string fails" python3 "$TOOL" check "$W/wrong.tsv" "$1"
exit "$fail"
