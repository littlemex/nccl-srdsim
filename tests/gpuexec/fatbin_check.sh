#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Checks gx-fatbin (src/gpuexec) against the CUDA toolkit's own reader, cuobjdump: for binaries nvcc builds with
# each fatbin compression, the PTX gx-fatbin extracts must be byte-identical to what cuobjdump extracts, and the
# compression gx-fatbin reports must be the one asked for. Then the controls: inputs it must refuse, with the
# exit status that names why.
#
#   tests/gpuexec/fatbin_check.sh WORKDIR [LIBRARY...]
#
# Needs nvcc, cuobjdump, objcopy, python3, and the headers of liblz4 and libzstd. Each LIBRARY (for example a
# libnccl.so built with PTX) is compared the same way. Exit status 0 when every check passes.
set -euo pipefail
W=${1:?usage: fatbin_check.sh WORKDIR [LIBRARY...]}; shift
SRC=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$W"; W=$(cd "$W" && pwd)
make -s -C "$SRC/src/gpuexec" OUT="$W/bin"
GX=$W/bin/gx-fatbin
fails=0
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; fails=$((fails + 1)); }

# Same PTX from both readers: the sorted digests of the extracted files must match, and there must be some.
same_ptx() {	# tag binary
    local a=$W/$1.ours b=$W/$1.cuobjdump n
    rm -rf "$a" "$b"; mkdir -p "$a" "$b"
    "$GX" -x "$a" "$2" > /dev/null
    (cd "$b" && cuobjdump -xptx all "$2" > /dev/null)
    n=$(find "$a" -type f | wc -l)
    if [ "$n" -gt 0 ] && cmp -s <(cd "$a" && sha256sum -- * | cut -d' ' -f1 | sort) \
                                <(cd "$b" && sha256sum -- * | cut -d' ' -f1 | sort); then
        pass "$1: $n PTX entries identical to cuobjdump"
    else
        fail "$1: ours $n, cuobjdump $(find "$b" -type f | wc -l), or their contents differ"
    fi
}

# Exit status of gx-fatbin on a binary, and whether it is the expected one.
status_is() {	# tag expected binary
    local rc=0
    "$GX" "$3" > "$W/$1.out" 2>&1 || rc=$?
    if [ "$rc" -eq "$2" ]; then pass "$1: exit $rc ($(tail -1 "$W/$1.out"))"; else fail "$1: exit $rc, expected $2"; fi
}

# A kernel with enough code that the compressors have something to compress.
cat > "$W/k.cu" <<'CU'
__global__ void k(float *p, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = p[i];
#pragma unroll
    for (int j = 0; j < 64; j++) x = x * 1.0001f + __sinf(x + j);
    if (i < n) p[i] = x;
}
int main() { return 0; }
CU
BOTH="-gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_90,code=compute_90"
MODES="none default size speed balance"
for mode in $MODES; do
    nvcc $BOTH -Xfatbin -compress-all --compress-mode=$mode -o "$W/k-$mode" "$W/k.cu"
    same_ptx "compress-mode=$mode" "$W/k-$mode"
done
# What each mode is stored as. nvcc picks the codec for each mode, and the mapping is its own to change, so this
# does not pin it; it requires that, among the modes, real nvcc output exercises every codec gx-fatbin reads.
codecs=
for mode in $MODES; do
    got=$("$GX" "$W/k-$mode" | awk '$5 == "ptx" { print $10 }' | sort -u | paste -sd,)
    echo "compress-mode=$mode stores PTX as $got"
    codecs="$codecs $got"
done
for want in none lz4 zstd; do
    if echo "$codecs" | tr ' ,' '\n\n' | grep -qx "$want"; then pass "some mode stores PTX as $want"; else fail "no mode stores PTX as $want"; fi
done
nvcc -gencode=arch=compute_90,code=compute_90 -gencode=arch=compute_100,code=compute_100 -o "$W/k-two" "$W/k.cu"
same_ptx "two architectures" "$W/k-two"
archs=$("$GX" "$W/k-two" | awk '$5 == "ptx" { print $7 }' | sort -u | paste -sd,)
if [ "$archs" = "100,90" ]; then pass "two architectures: arch $archs"; else fail "two architectures: arch '$archs'"; fi

for lib in "$@"; do same_ptx "$(basename "$lib")" "$lib"; done

# Controls: each must be refused, with the status that names the reason.
nvcc -gencode=arch=compute_90,code=sm_90 -o "$W/k-sass" "$W/k.cu"
status_is "SASS only (no PTX)" 2 "$W/k-sass"
cc -x c -o "$W/host" - <<<'int main(void) { return 0; }'
status_is "no .nv_fatbin section" 2 "$W/host"
# An entry whose kind is neither PTX nor ELF, and an entry whose stored size runs past its image.
for c in kind:0 size:1; do
    what=${c%%:*}
    objcopy --dump-section .nv_fatbin="$W/sec.bin" "$W/k-default" "$W/scratch"
    python3 - "$W/sec.bin" "$what" <<'PY'
import struct, sys
path, what = sys.argv[1], sys.argv[2]
b = bytearray(open(path, 'rb').read())
hdr = struct.unpack_from('<H', b, 6)[0]          # image header size; the first entry follows it
e = hdr
if what == 'kind':
    struct.pack_into('<H', b, e, 7)              # entry kind: 1 is PTX, 2 is ELF
else:
    struct.pack_into('<Q', b, e + 8, 1 << 40)    # the entry's padded size, far past the image
open(path, 'wb').write(b)
PY
    objcopy --update-section .nv_fatbin="$W/sec.bin" "$W/k-default" "$W/k-bad-$what"
    status_is "corrupt entry $what" 3 "$W/k-bad-$what"
done

echo "fatbin checks: $fails failed"
[ "$fails" -eq 0 ]
