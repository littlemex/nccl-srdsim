#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Checks the PTX index (src/gpuexec gx-index) and the registration record of the GPU stand-in's runtime
# (src/gpu register.c) against what the CUDA toolkit and the binary itself say:
#
#   1. The index's own rules, on PTX written by hand (test-ptxindex).
#   2. A device-linked program of two translation units (nvcc -rdc): gx-index finds both relocatable modules in
#      __nv_relfatbin, their PTX is byte-identical to cuobjdump's, and the closure of the kernel crosses into the
#      second unit and resolves every name. The census (instruction count and forms) equals the one
#      ptx_census.py counts independently, and building with -lineinfo (which adds .loc lines) changes nothing
#      in the closure or the census.
#   3. The same program run against the stand-in's libcudart.so: the version-2 registration lists the same
#      modules, in the same order and with the same bytes, that gx-index read from the file, and its kernel
#      launch is refused by name with cudaErrorNotSupported, recorded as the last error.
#   4. Each LIBRARY given (NCCL's libnccl.so): every module's PTX identical to cuobjdump's, the module count,
#      and the closure of NCCL_ENTRY through ncclDevFuncTable kept to NCCL_FUNCS resolving every name, with
#      the census ptx_census.py counts, and equal to NCCL_CENSUS when that file is given; then every function
#      of the table at once, which is what "the index resolves every symbol" means.
#   5. Controls: a binary without __nv_relfatbin (exit 2), a damaged image (exit 3), a closure using a name
#      nothing defines (exit 5, in test-ptxindex), a second strong definition (GX_E_LINK, in test-ptxindex).
#
#   tests/gpuexec/index_check.sh WORKDIR CUDA_INCLUDE [LIBRARY...]
#
# Needs nvcc, cuobjdump, objcopy, python3, sha256sum and the headers of liblz4 and libzstd.
# NCCL_ENTRY and NCCL_FUNCS (an extended regular expression) select the closure checked in each LIBRARY;
# NCCL_CENSUS, when set, is the expected census of the first LIBRARY: its index summary (the modules line), the
# closure kept to NCCL_FUNCS (closure, function, variable, form, special and builtin lines) and the closure line
# of every table function; WORKDIR/<library>.census is what was found.
set -euo pipefail
W=${1:?usage: index_check.sh WORKDIR CUDA_INCLUDE [LIBRARY...]}; CUDA_INCLUDE=${2:?}; shift 2
NCCL_ENTRY=${NCCL_ENTRY:-ncclDevKernel_AllReduce_f32_RING}
NCCL_FUNCS=${NCCL_FUNCS:-^_Z[0-9]+ncclDevFunc_AllReduce_Sum_f32_RING_(LL|SIMPLE)v$}
SRC=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$W"; W=$(cd "$W" && pwd)
make -s -C "$SRC/src/gpuexec" OUT="$W/bin" all "$W/bin/test-ptxindex"
make -s -C "$SRC/src/gpu" OUT="$W/gpu" CUDA_INCLUDE="$CUDA_INCLUDE"
GX=$W/bin/gx-index
fails=0
pass() { echo "PASS $*"; }
census_of() { grep -E '^(closure|function|variable|form|special|builtin) ' "$1"; }
# The census gx-index printed in CLOSURE equals the one ptx_census.py counts in the PTX of MODDIR.
same_census() {	# tag moddir closure
    if cmp -s <(python3 "$SRC/tests/gpuexec/ptx_census.py" "$2" "$3") \
              <(sed -n 's/^closure .* instructions \([0-9]*\) .*/instructions \1/p; /^form /p' "$3"); then
        pass "$1: the census equals an independent count ($(sed -n 's/^closure .*\(instructions [0-9]*\).*/\1/p' "$3"))"
    else
        fail "$1: the census differs from an independent count"
        diff <(python3 "$SRC/tests/gpuexec/ptx_census.py" "$2" "$3") \
             <(sed -n 's/^closure .* instructions \([0-9]*\) .*/instructions \1/p; /^form /p' "$3") | head -20 || true
    fi
}
fail() { echo "FAIL $*"; fails=$((fails + 1)); }

# 1. The index's own rules.
if "$W/bin/test-ptxindex"; then pass "test-ptxindex"; else fail "test-ptxindex"; fi

# The PTX of every module, from both readers: sorted digests must match, and there must be some.
same_ptx() {	# tag binary
    local a=$W/$1.ours b=$W/$1.cuobjdump n m
    rm -rf "$a" "$b"; mkdir -p "$a" "$b"
    objcopy -O binary --only-section=__nv_relfatbin "$2" "$b/rel.fatbin"
    (cd "$b" && cuobjdump -xptx all rel.fatbin > /dev/null && rm rel.fatbin)
    "$GX" -m -x "$a" "$2" > "$W/$1.modules"
    n=$(find "$a" -name '*.ptx' | wc -l); m=$(find "$b" -name '*.ptx' | wc -l)
    if [ "$n" -gt 0 ] && [ "$n" -eq "$m" ] && cmp -s <(cd "$a" && sha256sum -- *.ptx | cut -d' ' -f1 | sort) \
                                               <(cd "$b" && sha256sum -- *.ptx | cut -d' ' -f1 | sort); then
        pass "$1: $n modules, PTX identical to cuobjdump"
    else
        fail "$1: gx-index $n modules, cuobjdump $m, or their contents differ"
    fi
}

# 2. A device-linked program of two translation units.
cat > "$W/a.cu" <<'CU'
extern __device__ int far(int);
template <typename T> __device__ __noinline__ T twice(T x) { return x + x; }
__device__ __noinline__ void kept(int *p) { p[0] = 1; }
__device__ __noinline__ void dropped(int *p) { p[0] = 2; }
typedef void (*fn_t)(int *);
__device__ fn_t table[2] = { kept, dropped };
extern __shared__ int dyn[];
__global__ void kern(int *p, int which)
{
    dyn[threadIdx.x] = p[threadIdx.x];
    __syncthreads();
    p[threadIdx.x] = far(twice(dyn[threadIdx.x]));
    table[which](p);
}
__global__ void other(int *p) { p[0] = 3; }
#include <cstdio>
int main()
{
    kern<<<1, 32, 32 * sizeof(int)>>>(nullptr, 0);
    cudaError_t e = cudaGetLastError();
    other<<<1, 1>>>(nullptr);
    cudaError_t f = cudaGetLastError();
    std::printf("launch %s %s\n", cudaGetErrorName(e), cudaGetErrorName(f));
    return e == cudaErrorNotSupported && f == cudaErrorNotSupported && cudaGetLastError() == cudaSuccess ? 0 : 1;
}
CU
cat > "$W/b.cu" <<'CU'
template <typename T> __device__ __noinline__ T twice(T x) { return x + x; }
__device__ int far(int x) { return twice(x) + 1; }
CU
ARCH="-gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_90,code=compute_90"
nvcc -rdc=true -cudart shared $ARCH -o "$W/prog" "$W/a.cu" "$W/b.cu"
nvcc -rdc=true -cudart shared -lineinfo $ARCH -o "$W/prog.li" "$W/a.cu" "$W/b.cu"
same_ptx prog "$W/prog"
same_ptx prog.li "$W/prog.li"
rc=0; "$GX" -e kern -t table -f '^_Z4keptPi$' "$W/prog" > "$W/prog.closure" 2>&1 || rc=$?
if [ "$rc" -eq 0 ] && grep -q '^modules 2 ' "$W/prog.closure" &&
   grep -q '^closure .* unresolved 0$' "$W/prog.closure" && grep -q '^function func module 1 .*far' "$W/prog.closure" &&
   grep -q '_Z4keptPi$' "$W/prog.closure" && ! grep -q '_Z7droppedPi$' "$W/prog.closure" &&
   grep -q 'table-entries 2 table-kept 1' "$W/prog.closure"; then
    pass "prog: the closure of kern crosses into b.cu, follows only the kept table entry, and resolves every name"
else
    fail "prog: closure (exit $rc)"; cat "$W/prog.closure"
fi
same_census prog "$W/prog.ours" "$W/prog.closure"
rc=0; "$GX" -e kern -t table -f '^_Z4keptPi$' "$W/prog.li" > "$W/prog.li.closure" 2>&1 || rc=$?
if [ "$rc" -eq 0 ] && grep -q '^\.loc' "$W"/prog.li.ours/*.ptx && ! grep -q '^\.loc' "$W"/prog.ours/*.ptx &&
   cmp -s <(census_of "$W/prog.closure") <(census_of "$W/prog.li.closure"); then
    pass "prog: built with -lineinfo, the PTX has .loc lines and the closure and census are unchanged"
else
    fail "prog: -lineinfo changes the closure (exit $rc)"; diff <(census_of "$W/prog.closure") <(census_of "$W/prog.li.closure") | head -20 || true
fi
same_census prog.li "$W/prog.li.ours" "$W/prog.li.closure"

# 3. The registration the program makes against the stand-in's runtime.
rm -f "$W/prog.reg"
if ! readelf -d "$W/prog" | grep -q 'NEEDED.*libcudart.so'; then
    fail "prog does not link the shared CUDA runtime"
elif SRDSIM_GPU_REGISTRATIONS="$W/prog.reg" LD_LIBRARY_PATH="$W/gpu" "$W/prog" > "$W/prog.stdout" 2> "$W/prog.stderr"; then
    if cmp -s <(awk '/^module / { print $3, $4 }' "$W/prog.reg") <(awk '/^module / { print $3, $4 }' "$W/prog.modules") &&
       grep -q '^fatbin [0-9]* pid [0-9]* version 2 .* modules 2 functions 2 ' "$W/prog.reg" &&
       grep -qx 'function _Z4kernPii' "$W/prog.reg" && grep -qx 'function _Z5otherPi' "$W/prog.reg"; then
        pass "prog: the version-2 registration lists the modules gx-index read from the file, bytes and order"
    else
        fail "prog: the registration and the file disagree"; cat "$W/prog.reg" "$W/prog.modules"
    fi
    if grep -qx 'launch cudaErrorNotSupported cudaErrorNotSupported' "$W/prog.stdout" &&
       grep -q '__cudaLaunchKernel _Z4kernPii: running a kernel needs the execution engine' "$W/prog.stderr" &&
       grep -q '__cudaLaunchKernel _Z5otherPi: running a kernel needs the execution engine' "$W/prog.stderr"; then
        pass "prog: each of its two launches is refused, naming its kernel, and cudaGetLastError returns cudaErrorNotSupported once for each"
    else
        fail "prog: the launch was not refused as expected"; cat "$W/prog.stdout" "$W/prog.stderr"
    fi
else
    fail "prog did not run against the stand-in's runtime, or its launch was not refused"; cat "$W/prog.stdout" "$W/prog.stderr"
    echo "runtime symbols prog imports:"; nm -D --undefined-only "$W/prog" | grep -E ' (__)?cuda' || true
fi

# 4. Libraries.
first=1
for lib in "$@"; do
    t=$(basename "$lib")
    same_ptx "$t" "$lib"
    rc=0; "$GX" -e "$NCCL_ENTRY" -t ncclDevFuncTable -f "$NCCL_FUNCS" "$lib" > "$W/$t.closure" 2> "$W/$t.err" || rc=$?
    if [ "$rc" -eq 0 ] && grep -q '^closure .* unresolved 0$' "$W/$t.closure" && grep -q 'table-kept 2 ' "$W/$t.closure"; then
        pass "$t: $(head -1 "$W/$t.closure")"
        pass "$t: $(grep '^closure ' "$W/$t.closure")"
    else
        fail "$t: closure of $NCCL_ENTRY (exit $rc)"; head -3 "$W/$t.closure"; head -20 "$W/$t.err"
    fi
    same_census "$t" "$W/$t.ours" "$W/$t.closure"
    rc=0; "$GX" -e "$NCCL_ENTRY" -t ncclDevFuncTable -f . "$lib" > "$W/$t.all" 2> "$W/$t.allerr" || rc=$?
    if [ "$rc" -eq 0 ] && grep -q '^closure .* unresolved 0$' "$W/$t.all"; then
        pass "$t: every function of the table: $(grep '^closure ' "$W/$t.all")"
    else
        fail "$t: every function of the table (exit $rc)"; head -20 "$W/$t.allerr"
    fi
    same_census "$t, every function of the table" "$W/$t.ours" "$W/$t.all"
    # The pinned census: the index's summary, the closure kept to NCCL_FUNCS in full, and the summary of the
    # closure of every table function.
    { head -1 "$W/$t.closure"; census_of "$W/$t.closure"; grep '^closure ' "$W/$t.all" | sed 's/^/every-table-function /' || true; } > "$W/$t.census"
    if [ "$first" = 1 ] && [ -n "${NCCL_CENSUS:-}" ]; then
        if cmp -s "$NCCL_CENSUS" "$W/$t.census"; then
            pass "$t: the closure and census equal $(basename "$NCCL_CENSUS")"
        else
            fail "$t: the closure or census differs from $(basename "$NCCL_CENSUS")"; diff "$NCCL_CENSUS" "$W/$t.census" | head -40 || true
        fi
    fi
    first=0
done

# 5. Controls.
printf '__global__ void k() {}\nint main() { return 0; }\n' > "$W/plain.cu"
nvcc $ARCH -o "$W/plain" "$W/plain.cu"
rc=0; "$GX" "$W/plain" > /dev/null 2>&1 || rc=$?
if [ "$rc" -eq 2 ]; then pass "a binary without __nv_relfatbin: exit 2"; else fail "a binary without __nv_relfatbin: exit $rc"; fi
cp "$W/prog" "$W/prog.bad"
python3 - "$W/prog.bad" <<'PY'
import subprocess, sys
p = sys.argv[1]
out = subprocess.run(["readelf", "-SW", p], capture_output=True, text=True).stdout
for line in out.splitlines():
    if "__nv_relfatbin" in line:
        f = line.split("]", 1)[1].split()
        off = int(f[3], 16)
        break
with open(p, "r+b") as fh:
    fh.seek(off + 16)
    fh.write(b"\xff\xff")   # the first entry's kind
PY
rc=0; "$GX" "$W/prog.bad" > /dev/null 2>&1 || rc=$?
if [ "$rc" -eq 3 ]; then pass "a damaged image: exit 3"; else fail "a damaged image: exit $rc"; fi

echo "$([ $fails -eq 0 ] && echo PASS || echo FAIL): index_check, $fails failures"
[ "$fails" -eq 0 ]
