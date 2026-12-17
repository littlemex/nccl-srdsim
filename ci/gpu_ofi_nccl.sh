#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# aws-ofi-nccl as AWS ships it, on a host with no GPU and no EFA device: the EFA installer's own
# libnccl-net.so, unmodified, runs its own release's functional tests on GPU memory of the GPU stand-in
# (src/gpu), through the efa provider of upstream libfabric (built here with CUDA support) on the device
# stand-in (src/device), on the host topology of a profile (src/topo, tools/sysfs_tree.py, tools/hwloc_xml.py).
#
#   ci/gpu_ofi_nccl.sh LIBFABRIC_SRC OFI_NCCL_SRC INSTALLER_DIR WORK
#
# LIBFABRIC_SRC is libfabric at LIBFABRIC_COMMIT, not configured; OFI_NCCL_SRC aws-ofi-nccl at
# AWS_OFI_NCCL_TESTS_COMMIT; INSTALLER_DIR the unpacked EFA installer of EFA_INSTALLER_VERSION. The
# installer's aws-ofi-nccl and Open MPI packages are unpacked into / (their paths are built in), so this
# needs root, as in a container. Each test runs twice, as two MPI ranks on this host: once with the
# device stand-in's DMA-BUF registration off (the provider registers GPU memory by address) and once on.
#
# What a run must show besides the test's exit status, and the controls that must fail, are below with the
# code that checks them, and in docs/emulation.md.
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: $0 LIBFABRIC_SRC OFI_NCCL_SRC INSTALLER_DIR WORK" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=versions.env
. "$ROOT/versions.env"
LF_SRC=$(cd "$1" && pwd); OFI_SRC=$(cd "$2" && pwd); INST=$(cd "$3" && pwd)
mkdir -p "$4"; WORK=$(cd "$4" && pwd)
CUDA_VERSION_NUMBER=${GPU_CUDA_VERSIONS%% *}
log() { echo "[gpu_ofi_nccl] $*"; }

# ---- build ----
"$ROOT/ci/gpu_headers.sh" "$CUDA_VERSION_NUMBER" "$WORK/cuda"
python3 "$ROOT/src/gpu/gen_tables.py" --check "$WORK/cuda/include"
make -s -C "$ROOT/src/gpu" OUT="$WORK/gpu" CUDA_INCLUDE="$WORK/cuda/include"
# A CUDA "installation" whose headers are NVIDIA's and whose libraries are the GPU stand-in's, for the
# configure scripts of libfabric and aws-ofi-nccl.
ln -sfn "$WORK/gpu" "$WORK/cuda/lib64"

if [ ! -f "$WORK/libfabric/.built" ]; then
    ( cd "$LF_SRC"
      [ -x configure ] || ./autogen.sh > "$WORK/lf-autogen.log" 2>&1
      ./configure --quiet --prefix="$WORK/libfabric" --enable-efa=yes --with-cuda="$WORK/cuda" --enable-cuda-dlopen \
          --disable-psm3 --disable-opx --disable-verbs --disable-usnic --disable-lpp > "$WORK/lf-configure.log" 2>&1 \
          || { tail -30 "$WORK/lf-configure.log"; exit 1; }
      make -j"$(nproc)" install > "$WORK/lf-make.log" 2>&1 || { grep -B2 -A6 -iE 'error' "$WORK/lf-make.log" | head -40; exit 1; } )
    touch "$WORK/libfabric/.built"
fi
grep -q 'HAVE_CUDA 1' "$LF_SRC/config.h" || { echo "libfabric was configured without CUDA" >&2; exit 1; }
make -s -C "$ROOT/src/device" OUT="$WORK/device"
# built wrong on purpose, for the controls below
make -s -C "$ROOT/src/device" OUT="$WORK/device-corrupt-gpu" MUTATION=-DSD_MUTATION_CORRUPT_GPU_WRITES
make -s -C "$ROOT/src/device" OUT="$WORK/device-no-contract" MUTATION=-DSD_MUTATION_NO_GPU_CONTRACT
make -s -C "$ROOT/src/topo" OUT="$WORK/topo"
"$ROOT/ci/device_symbols.sh" "$WORK/libfabric/lib/libfabric.so" "$WORK/device"

# The installer's aws-ofi-nccl and Open MPI, unpacked, not installed: no post-install script runs.
debs=$(find "$INST/DEBS/UBUNTU2404/x86_64" -maxdepth 1 \( -name 'libnccl-ofi_*.deb' -o -name 'openmpi50-aws_*.deb' \
    -o -name 'prrte-aws_*.deb' -o -name 'libpmix-aws_*.deb' \))
[ "$(echo "$debs" | wc -l)" -eq 4 ] || { echo "expected 4 installer packages, found: $debs" >&2; exit 1; }
for d in $debs; do dpkg-deb -x "$d" /; done
PLUGIN=/opt/amazon/ofi-nccl/lib/libnccl-net.so
MPI=/opt/amazon/openmpi5
got=$(dpkg-deb -f "$(echo "$debs" | grep libnccl-ofi_)" Version)
[ "${got%%-*}" = "$EFA_INSTALLER_OFI_NCCL" ] || { echo "installer ships aws-ofi-nccl $got, versions.env says $EFA_INSTALLER_OFI_NCCL" >&2; exit 1; }
sha256sum "$PLUGIN" | tee "$WORK/plugin.sha256"

if [ ! -f "$WORK/ofi-tests/.built" ]; then
    ( cd "$OFI_SRC"
      [ -x configure ] || ./autogen.sh > "$WORK/ofi-autogen.log" 2>&1
      ./configure --quiet --with-libfabric="$WORK/libfabric" --with-cuda="$WORK/cuda" --with-mpi="$MPI" --enable-cudart-dynamic \
          --with-nvcc=no > "$WORK/ofi-configure.log" 2>&1 \
          || { tail -30 "$WORK/ofi-configure.log"; grep -B5 -A30 'cudaGetDriverEntryPoint' config.log | tail -60; exit 1; }
      make -j"$(nproc)" -C tests/functional > "$WORK/ofi-make.log" 2>&1 \
          || { grep -B2 -A6 -iE 'error' "$WORK/ofi-make.log" | head -40; exit 1; } )
    mkdir -p "$WORK/ofi-tests"
    for t in nccl_connection nccl_message_transfer ring inflight_close reuse_listen_comm grouped_recv eager_multirecv \
             rma rma_duplicate_mr; do
        cp "$OFI_SRC/tests/functional/.libs/$t" "$WORK/ofi-tests/" 2>/dev/null || cp "$OFI_SRC/tests/functional/$t" "$WORK/ofi-tests/"
    done
    touch "$WORK/ofi-tests/.built"
fi
# The tests must reach CUDA only through the GPU stand-in's runtime.
for t in "$WORK"/ofi-tests/*; do
    [ -x "$t" ] || continue
    readelf -d "$t" | grep -q 'NEEDED.*libcudart.so.13' || { echo "$t does not link libcudart.so.13" >&2; exit 1; }
done

# The machine the ranks see: GPUs, EFA devices, PCIe tree and instance type, all from one profile, so the
# GPU stand-in's PCI addresses, the device stand-in's, the hwloc topology and /sys agree.
#
# GPU_OFI_PAIRS GPUs and EFA devices of it (default 2 of the 8). Each open EFA device costs every rank the
# packet pools of libfabric's efa endpoints, so the memory a rank needs grows with the pairs (measured peak
# resident memory of one rank: 2.8-3.8 GB with 2 pairs, 11.2-14.8 GB with 8), and two ranks of 8 pairs do
# not fit a 16 GB runner. GPU_OFI_PAIRS=8 runs the whole machine on a host with more memory.
PROFILE="${GPU_OFI_PROFILE:-$ROOT/profiles/p6-b200.48xlarge.toml}"
PAIRS="--pairs=${GPU_OFI_PAIRS:-2}"
hx() { python3 "$ROOT/tools/hwloc_xml.py" "$PAIRS" "$@"; }
hx "$PROFILE" > "$WORK/topology.xml"
rm -rf "$WORK/host-sysfs"; python3 "$ROOT/tools/sysfs_tree.py" "$PAIRS" "$PROFILE" "$WORK/host-sysfs"
GPU_PCI=$(hx --gpus "$PROFILE" | tr ' ' ',')
DEVICE_PCI=$(hx --device-pci "$PROFILE"); DEVICE_NAMES=$(hx --device-names "$PROFILE")
log "profile $(basename "$PROFILE"): GPUs $GPU_PCI, EFA devices $DEVICE_NAMES"

# ---- run ----
# One test, two ranks. $1: the test, $2: the GPU stand-in directory, then extra environment (NAME=VALUE ...).
run() {
    local t=$1 gpu=$2 device=$3; shift 3
    local out="$WORK/runs/$t.$RUN_TAG.log"
    mkdir -p "$WORK/runs"
    local -a envs=(LD_LIBRARY_PATH="$gpu:$device:$WORK/libfabric/lib:/opt/amazon/ofi-nccl/lib:$MPI/lib"
                   FI_PROVIDER=efa FI_EFA_ENABLE_SHM_TRANSFER=0 FI_EFA_USE_DEVICE_RDMA=1
                   SRDSIM_RUN_DIR="$WORK/run-$RUN_TAG" SRDSIM_GPU_PCI="$GPU_PCI" SRDSIM_GPU_STRICT=1
                   SRDSIM_DEVICE_PCI="$DEVICE_PCI" SRDSIM_DEVICE_NAMES="$DEVICE_NAMES" HWLOC_XMLFILE="$WORK/topology.xml"
                   SRDSIM_SYSFS_ROOT="$WORK/host-sysfs" SRDSIM_SYSFS_STATS="$WORK/runs/$t.$RUN_TAG.sysfs"
                   SRDSIM_GPU_STATS="$WORK/runs/$t.$RUN_TAG.stats" SRDSIM_DEVICE_STATS="$WORK/runs/$t.$RUN_TAG.device"
                   NCCL_DEBUG=INFO ${PROTO:+OFI_NCCL_PROTOCOL=$PROTO} "$@")
    local -a xs=()
    local e
    for e in "${envs[@]}"; do xs+=(-x "$e"); done
    # the host topology stand-in on the ranks only: mpirun itself reads the real /sys
    xs+=(-x LD_PRELOAD="$WORK/topo/libsrdsim-sysfs.so")
    rm -f "$WORK/runs/$t.$RUN_TAG".{stats,sysfs,device}
    # memory while it runs: a rank the kernel kills for memory leaves no message of its own
    ( while :; do echo "--- $(date +%T)"; free -m | sed -n 2p
        ps -eo pid,rss,comm --sort=-rss | sed -n 2,4p
        # the largest resident mappings of the largest rank, by what is mapped
        p=$(ps -eo pid,rss --sort=-rss | awk 'NR == 2 {print $1}')
        [ -n "$p" ] && awk '/^[0-9a-f]+-[0-9a-f]+ /{n=$6; if (n == "") n = "[anon]"} /^Rss:/{r[n] += $2}
            END {for (k in r) print r[k], k}' "/proc/$p/smaps" 2>/dev/null | sort -rn | head -6
        sleep 1; done ) > "$WORK/runs/$t.$RUN_TAG.mem" 2>&1 &
    local sampler=$! rc=0
    # the stand-ins reach the ranks only, through -x; mpirun itself runs on the host as it is
    timeout 600 env LD_LIBRARY_PATH="$MPI/lib" "$MPI/bin/mpirun" --allow-run-as-root --oversubscribe -np 2 \
        --mca pml ob1 --mca btl self,tcp --mca accelerator null --mca mtl ^ofi "${xs[@]}" "$WORK/ofi-tests/$t" \
        > "$out" 2>&1 || rc=$?
    kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null || true
    return $rc
}

# What a run must show, beyond the test's own exit status, for it to count: each check names what it proves.
#   both ranks reached the GPU stand-in (one stats line each, initialised) and called nothing it lacks;
#   the plugin ran on it: the CUDA versions line, the efa provider with the profile's NIC count, and each rank's
#     "Results: N/N passed";
#   GPU memory was registered with the device stand-in, by address with DMA-BUF off and by DMA-BUF with it on;
#   the device stand-in moved payload out of and into GPU memory itself (gpu_out, gpu_in), for every test
#     that sends data;
#   /sys was answered from the profile's tree and nothing under the shown prefixes was missing;
#   neither rank logged a warning (a missing fact, such as a device's PCI path, is a warning, not an error).
# A miss is printed with the reason, and fails the run.
NEFA=$(hx --efa-count "$PROFILE")
NO_DATA="nccl_connection reuse_listen_comm"	# tests that open and close connections without moving data
sum() { grep -o "\"$1\":{\"n\":[0-9]*" "$2" 2>/dev/null | awk -F: '{s += $NF} END {print s + 0}'; }
dev_sum() { awk -v k="$1" '{for (i = 1; i < NF; i++) if ($i == k) s += $(i + 1)} END {print s + 0}' "$2" 2>/dev/null || echo 0; }
check() {
    local t=$1 dmabuf=$2 base="$WORK/runs/$1.$RUN_TAG" why=()
    local log="$base.log" n pv pd un out in miss
    n=$(grep -c '"initialized":1' "$base.stats" 2>/dev/null || true)
    [ "${n:-0}" -eq 2 ] || why+=("GPU stand-in initialised in ${n:-0} of 2 ranks")
    un=$(grep -o '"unimplemented:[^"]*"' "$base.stats" 2>/dev/null | sort -u | paste -sd, || true)
    [ -z "$un" ] || why+=("unimplemented entry points called: $un")
    [ "$(grep -c 'Using CUDA driver version 13000 with runtime 13000' "$log")" -ge 2 ] || why+=("no CUDA versions line from both ranks")
    [ "$(grep -c "Selected provider is efa, fabric is efa (found $NEFA nics)" "$log")" -ge 2 ] || why+=("efa provider with $NEFA NICs not selected by both ranks")
    # tests built on the harness's TestSuite report a count; the others (ring, ...) have only their exit status
    if grep -q 'TestSuite' "$OFI_SRC/tests/functional/$t.cpp"; then
        [ "$(grep -Ec 'Results: ([0-9]+)/\1 passed' "$log")" -eq 2 ] || why+=("no 'Results: N/N passed' from both ranks")
    fi
    pv=$(sum pin_va "$base.stats"); pd=$(sum pin_dmabuf "$base.stats")
    if [ "$dmabuf" = 1 ]; then [ "$pd" -gt 0 ] || why+=("no GPU memory registered by DMA-BUF")
    else [ "$pv" -gt 0 ] && [ "$pd" -eq 0 ] || why+=("GPU memory registered by address $pv, by DMA-BUF $pd times"); fi
    out=$(dev_sum gpu_out "$base.device"); in=$(dev_sum gpu_in "$base.device")
    case " $NO_DATA " in *" $t "*) ;; *) [ "$out" -gt 0 ] && [ "$in" -gt 0 ] || why+=("device moved $out bytes out of and $in into GPU memory");; esac
    n=$(grep -c '^WARN' "$log" || true)
    [ "${n:-0}" -eq 0 ] || why+=("$n warnings, the first: $(grep -m1 '^WARN' "$log" | cut -c1-200)")
    miss=$(grep -o '"missing":"[^"]*"' "$base.sysfs" 2>/dev/null | sort -u | paste -sd, || true)
    [ -z "$miss" ] || why+=("/sys paths missing from the tree: $miss")
    printf '%-24s dmabuf=%s %s pins-by-address=%s pins-by-dmabuf=%s gpu-bytes-out=%s gpu-bytes-in=%s\n' "$t" "$dmabuf" \
        "$([ ${#why[@]} -eq 0 ] && echo PASS || echo FAIL)" "$pv" "$pd" "$out" "$in" | tee -a "$results"
    local w; for w in "${why[@]}"; do echo "    $w" | tee -a "$results"; done
    [ ${#why[@]} -eq 0 ]
}

# A control passes only when the run fails, and for the reason it is there for (a line its log must have).
control() {
    local name=$1 t=$2 gpu=$3 device=$4 signature=$5; shift 5
    RUN_TAG="control-$name"
    if run "$t" "$gpu" "$device" "$@"; then
        echo "control $name FAILED: $t passed" | tee -a "$results"; fail=1
    elif grep -qE -- "$signature" "$WORK/runs/$t.$RUN_TAG.log"; then
        echo "control $name ok: $t fails with: $(grep -oE -m1 -- "$signature" "$WORK/runs/$t.$RUN_TAG.log")" | tee -a "$results"
    else
        echo "control $name FAILED: $t failed, but not with /$signature/" | tee -a "$results"; fail=1
        tail -25 "$WORK/runs/$t.$RUN_TAG.log"
    fi
}

# The tests that pass here. The plugin's other functional tests do not yet, for the reasons in
# docs/emulation.md; GPU_OFI_TESTS runs any of them.
TESTS="${GPU_OFI_TESTS:-nccl_connection nccl_message_transfer ring reuse_listen_comm grouped_recv}"
fail=0
results="$WORK/results.txt"; : > "$results"
# DMA-BUF off is a platform without it, on both sides: the GPU stand-in reports no DMA-BUF support and
# the device stand-in refuses ibv_reg_dmabuf_mr. Turning off only the device side leaves the plugin free
# to pass DMA-BUF file descriptors (it does so only on Linux 5.12 or later), so the result would depend
# on the host's kernel.
echo "kernel $(uname -r)" | tee -a "$results"
for dmabuf in 0 1; do
    for t in $TESTS; do
        RUN_TAG="dmabuf$dmabuf"
        rc=0; run "$t" "$WORK/gpu" "$WORK/device" SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=$dmabuf SRDSIM_DEVICE_DMABUF=$dmabuf || rc=$?
        if [ $rc -ne 0 ]; then
            echo "$t dmabuf=$dmabuf FAIL: exit $rc" | tee -a "$results"; fail=1; tail -25 "$WORK/runs/$t.$RUN_TAG.log"
        fi
        check "$t" "$dmabuf" || fail=1
    done
done

# Controls, each of which must fail, and for its own reason.
control no-gpu nccl_message_transfer "$WORK/gpu" "$WORK/device" 'cudaErrorNoDevice'
control no-contract nccl_message_transfer "$WORK/gpu" "$WORK/device-no-contract" 'Segmentation fault|signal 11' SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=0
control corrupt-gpu-writes ring "$WORK/gpu" "$WORK/device-corrupt-gpu" 'Data validation failed' SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=0
exit $fail
