#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The exit statuses of gx-check, on PTX modules written here: a module that decodes passes (0), an instruction
# whose form has no row fails with that instruction named (6, GX_E_UNKNOWN_FORM), and anything else the decoder
# cannot read fails (4, GX_E_PTX), also when it is mixed with a missing form in another module or after one in
# the same function.
#
#   tests/gpuexec/gx_check_controls.sh GX_CHECK
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 GX_CHECK" >&2; exit 2; }
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
fail=0
head='.version 9.0
.target sm_90
.address_size 64'
module() {	# module NAME BODY: a module with one function NAME whose body is BODY
    printf '%s\n.visible .func %s()\n{\n\t.reg .b32 %%r<2>;\n%s\n\tret;\n}\n' "$head" "$1" "$2" > "$W/$1.ptx"
}
module good $'\tmov.u32 %r1, 1;'
module noform $'\tadd.s99 %r1, %r1, 1;'
module noreg $'\tmov.u32 %r9, 1;'
module both $'\tadd.s99 %r1, %r1, 1;\n\tmov.u32 %r9, 1;'
expect() {	# expect STATUS WHAT LINE MODULE...: gx-check exits STATUS, and prints LINE (a fixed string)
    local want=$1 what=$2 line=$3 st=0; shift 3
    "$GX" "$@" > "$W/out" 2>&1 || st=$?
    if [ "$st" -eq "$want" ] && grep -qF -- "$line" "$W/out"; then
        echo "PASS $what: $(grep -F -- "$line" "$W/out" | head -1 | cut -c1-160)"
    else
        echo "FAIL $what: exit $st, not $want, or no line with: $line"; cat "$W/out"; fail=1
    fi
}
GX=$1
expect 0 "a module that decodes passes" "checked modules 1 functions 1 instructions 2 operands 2 registers 2 exec 0 trap 0 decode-only 2" "$W/good.ptx"
expect 6 "a form with no row fails with the instruction named" "GX_E_UNKNOWN_FORM: an instruction whose form has no row in the form table (module 0 line 7 in noform): add.s99 %r1, %r1, 1;" "$W/noform.ptx"
expect 4 "an undeclared register fails as GX_E_PTX" "GX_E_PTX: a register that is not declared" "$W/noreg.ptx"
expect 4 "GX_E_PTX wins over a missing form in another module" "GX_E_PTX: a register that is not declared in scope (module 1 line 7 in noreg)" "$W/noform.ptx" "$W/noreg.ptx"
expect 4 "GX_E_PTX after a missing form in the same function is not hidden" "GX_E_PTX: a register that is not declared in scope (module 0 line 8 in both)" "$W/both.ptx"
exit "$fail"
