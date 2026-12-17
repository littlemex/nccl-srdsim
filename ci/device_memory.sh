#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# GPU memory the stand-in cannot reach. With NVIDIA's driver loaded instead of the GPU stand-in (here a libcuda.so.1
# with only cuPointerGetAttribute, tests/device/fake_nvidia_cuda.c), registering the driver's device memory is
# refused with EFAULT and host memory still registers (tests/device/nvidia_memory.c). As the mutation control, a
# stand-in built to accept that memory, as it did before, must fail the check.
#
#   ci/device_memory.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"

mkdir -p "$WORK/fake-nvidia"
cc -O2 -Wall -Wextra -Werror -shared -fPIC -fvisibility=hidden -Wl,-soname,libcuda.so.1 \
    "$ROOT/tests/device/fake_nvidia_cuda.c" \
    -o "$WORK/fake-nvidia/libcuda.so.1"
cc -O2 -Wall -Wextra -Werror "$ROOT/tests/device/nvidia_memory.c" -L"$WORK/device" -l:libibverbs.so.1 -ldl \
    -o "$WORK/nvidia_memory"
# memory DEVICE_DIR [FAKE_LIBCUDA]: the exit status of nvidia_memory on the stand-in in DEVICE_DIR
memory() {
    local st=0
    LD_LIBRARY_PATH="$1:$WORK/libfabric/lib" timeout 60 "$WORK/nvidia_memory" ${2:+"$2"} || st=$?
    return "$st"
}
memory "$WORK/device" "$WORK/fake-nvidia/libcuda.so.1" || fail=1
memory "$WORK/device" || fail=1

make -C "$ROOT/src/device" OUT="$WORK/device-accepts-nvidia" MUTATION=-DSD_MUTATION_ACCEPT_NVIDIA_MEMORY \
    > "$WORK/device-accepts-nvidia.log" 2>&1 || { cat "$WORK/device-accepts-nvidia.log"; exit 1; }
# The control must fail on the refusal check alone, so the stand-in's own run above has to have passed it.
st=0
memory "$WORK/device-accepts-nvidia" "$WORK/fake-nvidia/libcuda.so.1" > "$WORK/accepts-nvidia.log" || st=$?
if [ "$st" -eq 1 ] && grep -q "^FAIL device memory of NVIDIA's driver is refused" "$WORK/accepts-nvidia.log"; then
    echo "PASS the check catches a stand-in that accepts device memory it cannot reach"
else
    echo "FAIL a stand-in that accepts device memory it cannot reach exited $st, not 1"; cat "$WORK/accepts-nvidia.log"; fail=1
fi
exit "$fail"
