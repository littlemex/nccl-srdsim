#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# aws-ofi-nccl as AWS ships it, on a host with no GPU and no EFA device: the EFA installer's own
# libnccl-net.so, unmodified, runs its own release's functional tests on GPU memory of the GPU stand-in
# (src/gpu), through the efa provider of upstream libfabric (built here with CUDA support) on the device
# stand-in (src/device), on the host topology of a profile (src/topo, tools/sysfs_tree.py, tools/hwloc_xml.py).
#
#   ci/gpu_ofi_nccl.sh LIBFABRIC_SRC OFI_NCCL_SRC INSTALLER_DIR GDRCOPY_SRC WORK
#   [RDMA_CORE=efa-installer|distribution] [EXCLUDE_TESTS="T ..." EXCLUDE_FEATURE=EFADV_...] [EXTRA_TESTS="T ..."]
#   [KNOWN_WARNING_TESTS="T ..." KNOWN_WARNING="text" KNOWN_WARNING_UPSTREAM=aws-ofi-nccl-release KNOWN_WARNING_EVIDENCE="..."]
#
# LIBFABRIC_SRC is libfabric at LIBFABRIC_COMMIT, not configured; OFI_NCCL_SRC aws-ofi-nccl at
# AWS_OFI_NCCL_TESTS_COMMIT; INSTALLER_DIR the unpacked EFA installer of EFA_INSTALLER_VERSION; GDRCOPY_SRC
# GDRCopy at GDRCOPY_COMMIT, whose header and library source the GDRCopy stand-in (src/gdr) is built and
# checked against. The
# installer's aws-ofi-nccl and Open MPI packages are unpacked into / (their paths are built in), so this
# needs root, as in a container. Each test runs twice, as two MPI ranks on this host: once with the
# device stand-in's DMA-BUF registration off (the provider registers GPU memory by address) and once on.
#
# What a run must show besides the test's exit status, and the controls that must fail, are below with the
# code that checks them, and in docs/emulation.md.
set -euo pipefail
[ $# -eq 5 ] || { echo "usage: $0 LIBFABRIC_SRC OFI_NCCL_SRC INSTALLER_DIR GDRCOPY_SRC WORK" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=versions.env
. "$ROOT/versions.env"
LF_SRC=$(cd "$1" && pwd); OFI_SRC=$(cd "$2" && pwd); INST=$(cd "$3" && pwd); GDR_SRC=$(cd "$4" && pwd)
mkdir -p "$5"; WORK=$(cd "$5" && pwd)
[ "$(git -C "$GDR_SRC" rev-parse HEAD)" = "$GDRCOPY_COMMIT" ] || { echo "$GDR_SRC is not GDRCopy at $GDRCOPY_COMMIT" >&2; exit 1; }
CUDA_VERSION_NUMBER=${GPU_CUDA_VERSIONS%% *}
log() { echo "[gpu_ofi_nccl] $*"; }

# ---- build ----
"$ROOT/ci/gpu_headers.sh" "$CUDA_VERSION_NUMBER" "$WORK/cuda"
python3 "$ROOT/src/gpu/gen_tables.py" --check "$WORK/cuda/include"
make -s -C "$ROOT/src/gpu" OUT="$WORK/gpu" CUDA_INCLUDE="$WORK/cuda/include"
# A CUDA "installation" whose headers are NVIDIA's and whose libraries are the GPU stand-in's, for the
# configure scripts of libfabric and aws-ofi-nccl.
ln -sfn "$WORK/gpu" "$WORK/cuda/lib64"

# The rdma-core headers the provider and the device stand-in are compiled against, a row of the CI's matrix:
# RDMA_CORE=efa-installer (the default) takes those of the rdma-core the installer ships, as on a host it set up;
# RDMA_CORE=distribution those of the build host (libibverbs-dev). Which efadv calls the provider makes, and which
# features it gives up when a header lacks them, follow from these. The libraries the provider links against are
# the device stand-in's, at link time too (-rpath-link, for the programs linked against libfabric here, its own and
# aws-ofi-nccl's tests), so a call the stand-in lacks fails the link check below.
case "${RDMA_CORE:-efa-installer}" in
efa-installer)
    rdma_dev=$(find "$INST/DEBS/UBUNTU2404/x86_64" -name 'libibverbs-dev_*.deb')
    [ "$(echo "$rdma_dev" | wc -l)" -eq 1 ] || { echo "expected 1 libibverbs-dev package in the installer, found: $rdma_dev" >&2; exit 1; }
    rdma_ver=$(dpkg-deb -f "$rdma_dev" Version)
    [ "${rdma_ver%%-*}" = "$EFA_INSTALLER_RDMA_CORE" ] \
        || { echo "installer ships rdma-core $rdma_ver, versions.env says $EFA_INSTALLER_RDMA_CORE" >&2; exit 1; }
    rm -rf "$WORK/rdma-core"; dpkg-deb -x "$rdma_dev" "$WORK/rdma-core"
    RDMA_INC="$WORK/rdma-core/usr/include" ;;
distribution)
    rdma_ver=$(dpkg-query -W -f='${Version}' libibverbs-dev)
    RDMA_INC=/usr/include ;;
*) echo "RDMA_CORE is efa-installer or distribution, not $RDMA_CORE" >&2; exit 2 ;;
esac
echo "rdma-core ${RDMA_CORE:-efa-installer} $rdma_ver"
# A row may leave out tests only by naming the efadv feature they need (EXCLUDE_TESTS, EXCLUDE_FEATURE); it is
# checked to be absent from these headers, and the provider below to be built without it, so that a row cannot
# leave out a test its rdma-core could run. The tests left out are run once each as controls that must fail for
# that reason.
if [ -n "${EXCLUDE_TESTS:-}" ]; then
    [ -n "${EXCLUDE_FEATURE:-}" ] || { echo "EXCLUDE_TESTS needs EXCLUDE_FEATURE, the efadv feature those tests need" >&2; exit 2; }
    ! grep -qw "$EXCLUDE_FEATURE" "$RDMA_INC/infiniband/efadv.h" \
        || { echo "rdma-core $rdma_ver defines $EXCLUDE_FEATURE: $EXCLUDE_TESTS must run, not be left out" >&2; exit 1; }
fi
# GIN (rma, rma_duplicate_mr) needs efa-direct, which the provider offers with RDMA only when it is built with
# EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV.
GIN_FEATURE=EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV
make -s -C "$ROOT/src/device" OUT="$WORK/device" CPPFLAGS="-I$RDMA_INC"
# built wrong on purpose, for the controls below
make -s -C "$ROOT/src/device" OUT="$WORK/device-corrupt-gpu" CPPFLAGS="-I$RDMA_INC" MUTATION=-DSD_MUTATION_CORRUPT_GPU_WRITES
make -s -C "$ROOT/src/device" OUT="$WORK/device-no-contract" CPPFLAGS="-I$RDMA_INC" MUTATION=-DSD_MUTATION_NO_GPU_CONTRACT
mkdir -p "$WORK/rdma-lib"
ln -sfn "$WORK/device/libibverbs.so.1" "$WORK/rdma-lib/libibverbs.so"
ln -sfn "$WORK/device/libefa.so.1" "$WORK/rdma-lib/libefa.so"

if [ "$(cat "$WORK/libfabric/.built" 2>/dev/null)" != "rdma-core $RDMA_INC $rdma_ver" ]; then
    ( cd "$LF_SRC"
      [ -x configure ] || ./autogen.sh > "$WORK/lf-autogen.log" 2>&1
      ./configure --quiet --prefix="$WORK/libfabric" --enable-efa=yes --with-cuda="$WORK/cuda" --enable-cuda-dlopen \
          --disable-psm3 --disable-opx --disable-verbs --disable-usnic --disable-lpp \
          CPPFLAGS="-I$RDMA_INC" LDFLAGS="-L$WORK/rdma-lib -Wl,-rpath-link,$WORK/device" > "$WORK/lf-configure.log" 2>&1 \
          || { tail -30 "$WORK/lf-configure.log"; exit 1; }
      make -j"$(nproc)" install > "$WORK/lf-make.log" 2>&1 || { grep -B2 -A6 -iE 'error' "$WORK/lf-make.log" | head -40; exit 1; } )
    echo "rdma-core $RDMA_INC $rdma_ver" > "$WORK/libfabric/.built"
fi
grep -q 'HAVE_CUDA 1' "$LF_SRC/config.h" || { echo "libfabric was configured without CUDA" >&2; exit 1; }
# What the headers decide must be what the provider was built with.
if grep -qw "$GIN_FEATURE" "$RDMA_INC/infiniband/efadv.h"; then want_gin=1; else want_gin=0; fi
grep -q "HAVE_CAPS_UNSOLICITED_WRITE_RECV $want_gin" "$LF_SRC/config.h" \
    || { echo "libfabric's HAVE_CAPS_UNSOLICITED_WRITE_RECV is not $want_gin, as rdma-core $rdma_ver's headers decide" >&2; exit 1; }
# The fabric the plugin selects follows: efa-direct, as on an EFA host (whose logs read "fabric is efa-direct"),
# when the provider can offer it; the efa fabric otherwise.
if [ "$want_gin" = 1 ]; then FABRIC=efa-direct; else FABRIC=efa; fi
make -s -C "$ROOT/src/topo" OUT="$WORK/topo"
make -s -C "$ROOT/src/gdr" OUT="$WORK/gdr" GDRCOPY_SRC="$GDR_SRC" check
make -s -C "$ROOT/src/gdr" OUT="$WORK/gdr-drop-writes" GDRCOPY_SRC="$GDR_SRC" MUTATION=-DGDR_MUTATION_DROP_WRITES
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
          --with-nvcc=no LDFLAGS="-Wl,-rpath-link,$WORK/device" > "$WORK/ofi-configure.log" 2>&1 \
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
# One test, two ranks. $1: the test, $2: the GPU stand-in directory, $3: the device stand-in directory, then
# extra environment (NAME=VALUE ...). GDR names the GDRCopy stand-in directory (default $WORK/gdr), RUN_TIMEOUT
# the seconds a run may take (default 600); a run that takes longer is stopped and says so in its log.
run() {
    local t=$1 gpu=$2 device=$3; shift 3
    local out="$WORK/runs/$t.$RUN_TAG.log"
    mkdir -p "$WORK/runs"
    local -a envs=(LD_LIBRARY_PATH="$gpu:$device:${GDR:-$WORK/gdr}:$WORK/libfabric/lib:/opt/amazon/ofi-nccl/lib:$MPI/lib"
                   FI_PROVIDER=efa FI_EFA_ENABLE_SHM_TRANSFER=0 FI_EFA_USE_DEVICE_RDMA=1
                   SRDSIM_RUN_DIR="$WORK/run-$RUN_TAG" SRDSIM_GPU_PCI="$GPU_PCI" SRDSIM_GPU_STRICT=1
                   SRDSIM_DEVICE_PCI="$DEVICE_PCI" SRDSIM_DEVICE_NAMES="$DEVICE_NAMES" HWLOC_XMLFILE="$WORK/topology.xml"
                   SRDSIM_SYSFS_ROOT="$WORK/host-sysfs" SRDSIM_SYSFS_STATS="$WORK/runs/$t.$RUN_TAG.sysfs"
                   SRDSIM_GPU_STATS="$WORK/runs/$t.$RUN_TAG.stats" SRDSIM_DEVICE_STATS="$WORK/runs/$t.$RUN_TAG.device"
                   SRDSIM_GDR_STATS="$WORK/runs/$t.$RUN_TAG.gdr"
                   NCCL_DEBUG=INFO ${PROTO:+OFI_NCCL_PROTOCOL=$PROTO}
                   ${SRDSIM_DEVICE_EVENTS:+SRDSIM_DEVICE_EVENTS=$SRDSIM_DEVICE_EVENTS.$t.$RUN_TAG} ${RUN_EXTRA_ENV:-} "$@")
    local -a xs=()
    local e
    for e in "${envs[@]}"; do xs+=(-x "$e"); done
    # the host topology stand-in on the ranks only: mpirun itself reads the real /sys
    xs+=(-x LD_PRELOAD="$WORK/topo/libsrdsim-sysfs.so")
    rm -f "$WORK/runs/$t.$RUN_TAG".{stats,sysfs,device,gdr}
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
    timeout "${RUN_TIMEOUT:-600}" env LD_LIBRARY_PATH="$MPI/lib" "$MPI/bin/mpirun" --allow-run-as-root --oversubscribe -np 2 \
        --mca pml ob1 --mca btl self,tcp --mca accelerator null --mca mtl ^ofi "${xs[@]}" "$WORK/ofi-tests/$t" \
        > "$out" 2>&1 || rc=$?
    [ "$rc" -ne 124 ] || echo "[gpu_ofi_nccl] the run timed out after ${RUN_TIMEOUT:-600} s" >> "$out"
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
#   for the tests that use the plugin's GIN (RMA) path, both ranks opened the GDRCopy stand-in and the plugin
#     wrote into GPU memory through it (its signal updates);
#   neither rank logged a warning (a missing fact, such as a device's PCI path, is a warning, not an error), but
#     for a known upstream warning: in the tests of KNOWN_WARNING_TESTS, at most one line of a run that contains
#     KNOWN_WARNING, which aws-ofi-nccl itself prints on a real GPU and EFA; and for a test whose purpose is
#     to make the plugin warn (INTENDED_WARNING_TESTS), only the warnings that purpose produces, bounded by it.
# A miss is printed with the reason, and fails the run.
NEFA=$(hx --efa-count "$PROFILE")
NO_DATA="nccl_connection reuse_listen_comm"	# tests that open and close connections without moving data
HOST_TESTS="eager_multirecv"		# tests whose buffers are host memory (NCCL_PTR_HOST)
GIN_TESTS="rma rma_duplicate_mr"	# tests of the plugin's GIN (RMA) path, which opens GDRCopy
GIN_SIGNAL_TESTS="rma"			# those that put with a signal, which the plugin writes through GDRCopy
# Tests that close communicators with requests still in flight, which is their purpose. aws-ofi-nccl warns for each
# such close, and the communicator's freelists then warn of the entries the requests still hold. Those warnings
# are the test working, and only those: any other warning fails it, a run with no such close did not test what it
# is for, and a freelist warns at most once per such close, because it is freed with the communicator.
INTENDED_WARNING_TESTS="inflight_close"
INTENDED_CLOSE='with inflight requests. Invalidating domain'
INTENDED_FREELIST='freelist: there are [0-9]+ in-use entries that are not released'
gdr_sum() { grep -o "\"$1\":[0-9]*" "$2" 2>/dev/null | awk -F: '{s += $NF} END {print s + 0}'; }
sum() { grep -o "\"$1\":{\"n\":[0-9]*" "$2" 2>/dev/null | awk -F: '{s += $NF} END {print s + 0}'; }
dev_sum() { awk -v k="$1" '{for (i = 1; i < NF; i++) if ($i == k) s += $(i + 1)} END {print s + 0}' "$2" 2>/dev/null || echo 0; }
check() {
    local t=$1 dmabuf=$2 base="$WORK/runs/$1.$RUN_TAG" why=()
    local log="$base.log" n pv pd un out in miss gto gfrom fr
    n=$(grep -c '"initialized":1' "$base.stats" 2>/dev/null || true)
    [ "${n:-0}" -eq 2 ] || why+=("GPU stand-in initialised in ${n:-0} of 2 ranks")
    un=$(grep -o '"unimplemented:[^"]*"' "$base.stats" 2>/dev/null | sort -u | paste -sd, || true)
    [ -z "$un" ] || why+=("unimplemented entry points called: $un")
    [ "$(grep -c 'Using CUDA driver version 13000 with runtime 13000' "$log")" -ge 2 ] || why+=("no CUDA versions line from both ranks")
    [ "$(grep -c "Selected provider is efa, fabric is $FABRIC (found $NEFA nics)" "$log")" -ge 2 ] || why+=("efa provider, $FABRIC fabric, with $NEFA NICs not selected by both ranks")
    # tests built on the harness's TestSuite report a count; the others (ring, ...) have only their exit status
    if grep -q 'TestSuite' "$OFI_SRC/tests/functional/$t.cpp"; then
        [ "$(grep -Ec 'Results: ([0-9]+)/\1 passed' "$log")" -eq 2 ] || why+=("no 'Results: N/N passed' from both ranks")
    fi
    pv=$(sum pin_va "$base.stats"); pd=$(sum pin_dmabuf "$base.stats")
    if [ "$dmabuf" = 1 ]; then [ "$pd" -gt 0 ] || why+=("no GPU memory registered by DMA-BUF")
    else [ "$pv" -gt 0 ] && [ "$pd" -eq 0 ] || why+=("GPU memory registered by address $pv, by DMA-BUF $pd times"); fi
    out=$(dev_sum gpu_out "$base.device"); in=$(dev_sum gpu_in "$base.device")
    if [[ " $NO_DATA " == *" $t "* ]]; then :
    elif [[ " $HOST_TESTS " == *" $t "* ]]; then
        # the device carried the messages, and none of their bytes came from or went to GPU memory
        fr=$(dev_sum frames "$base.device")
        [ "$fr" -gt 0 ] && [ "$out" -eq 0 ] && [ "$in" -eq 0 ] \
            || why+=("host-buffer test: the device carried $fr frames, moved $out bytes out of and $in into GPU memory")
    else
        [ "$out" -gt 0 ] && [ "$in" -gt 0 ] || why+=("device moved $out bytes out of and $in into GPU memory")
    fi
    gto=$(gdr_sum to_gpu "$base.gdr"); gfrom=$(gdr_sum from_gpu "$base.gdr")
    case " $GIN_TESTS " in *" $t "*)
        n=$(grep -c '"opened":[1-9]' "$base.gdr" 2>/dev/null || true)
        [ "${n:-0}" -eq 2 ] || why+=("GDRCopy stand-in opened in ${n:-0} of 2 ranks");;
    esac
    case " $GIN_SIGNAL_TESTS " in *" $t "*)
        [ "$gto" -gt 0 ] || why+=("nothing written into GPU memory through the GDRCopy stand-in");;
    esac
    known=0
    case " ${KNOWN_WARNING_TESTS:-} " in *" $t "*)
        known=$(grep '^WARN' "$log" | grep -cF -- "$KNOWN_WARNING" || true)
        [ "${known:-0}" -le 1 ] || why+=("the known upstream warning $known times, at most once is allowed: $KNOWN_WARNING");;
    esac
    local warns="$base.warns" closes=0 name per
    grep '^WARN' "$log" | grep -vF -- "${KNOWN_WARNING:-\001}" > "$warns" || true
    [ "$known" -gt 0 ] || grep '^WARN' "$log" > "$warns" || true
    case " $INTENDED_WARNING_TESTS " in *" $t "*)
        closes=$(grep -cF -- "$INTENDED_CLOSE" "$warns" || true)
        [ "${closes:-0}" -gt 0 ] || why+=("no communicator was closed with requests in flight, which is what $t tests")
        while read -r per name; do
            [ "$per" -le "$closes" ] || why+=("the $name freelist warned $per times after $closes closes with requests in flight")
        done < <(grep -oE -- "NET/OFI .* $INTENDED_FREELIST" "$warns" | sed -E 's/^NET\/OFI (.*) freelist: .*/\1/' | sort | uniq -c)
        grep -vF -- "$INTENDED_CLOSE" "$warns" | grep -vE -- "$INTENDED_FREELIST" > "$warns.other" || true
        mv "$warns.other" "$warns";;
    esac
    n=$(wc -l < "$warns")
    [ "${n:-0}" -eq 0 ] || why+=("$n warnings, the first: $(head -1 "$warns" | cut -c1-200)")
    miss=$(grep -o '"missing":"[^"]*"' "$base.sysfs" 2>/dev/null | sort -u | paste -sd, || true)
    [ -z "$miss" ] || why+=("/sys paths missing from the tree: $miss")
    printf '%-24s dmabuf=%s %s pins-by-address=%s pins-by-dmabuf=%s gpu-bytes-out=%s gpu-bytes-in=%s gdr-bytes-to=%s gdr-bytes-from=%s%s\n' \
        "$t" "$dmabuf" "$([ ${#why[@]} -eq 0 ] && echo PASS || echo FAIL)" "$pv" "$pd" "$out" "$in" "$gto" "$gfrom" \
        "$([ "$known" -eq 0 ] || echo " known-upstream-warning=$known")$([ "$closes" -eq 0 ] || echo " closes-with-requests-in-flight=$closes")" | tee -a "$results"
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
TESTS="${GPU_OFI_TESTS:-nccl_connection nccl_message_transfer ring reuse_listen_comm grouped_recv rma rma_duplicate_mr}"
# EXTRA_TESTS: tests a row adds, which pass only with its rdma-core (docs/emulation.md says why the others do not).
TESTS="$TESTS ${EXTRA_TESTS:-}"
# KNOWN_WARNING_TESTS: tests in which the warning KNOWN_WARNING, which aws-ofi-nccl prints on a real GPU and EFA too,
# is allowed once per run and not more. KNOWN_WARNING_EVIDENCE says where it was seen, KNOWN_WARNING_UPSTREAM the
# aws-ofi-nccl release that printed it: when EFA_INSTALLER_OFI_NCCL moves to another release, the job stops until
# the warning is checked on a real GPU and EFA again and the row names the new release.
if [ -n "${KNOWN_WARNING_TESTS:-}" ]; then
    [ -n "${KNOWN_WARNING:-}" ] && [ -n "${KNOWN_WARNING_EVIDENCE:-}" ] \
        || { echo "KNOWN_WARNING_TESTS needs KNOWN_WARNING and KNOWN_WARNING_EVIDENCE" >&2; exit 2; }
    [ "${KNOWN_WARNING_UPSTREAM:-}" = "$EFA_INSTALLER_OFI_NCCL" ] || {
        echo "the known warning was seen with aws-ofi-nccl ${KNOWN_WARNING_UPSTREAM:-(none named)}, and the installer ships" \
             "$EFA_INSTALLER_OFI_NCCL: check it on a real GPU and EFA with that release, then update the row" >&2; exit 2; }
    for x in $KNOWN_WARNING_TESTS; do
        case " $TESTS " in *" $x "*) ;; *) echo "KNOWN_WARNING_TESTS names $x, which is not run here" >&2; exit 2 ;; esac
    done
fi
for x in ${EXCLUDE_TESTS:-}; do
    case " $TESTS " in *" $x "*) TESTS=$(echo " $TESTS " | sed "s/ $x / /; s/^ *//; s/ *$//") ;;
        *) echo "EXCLUDE_TESTS names $x, which is not run here" >&2; exit 2 ;; esac
done
fail=0
results="$WORK/results.txt"; : > "$results"
# DMA-BUF off is a platform without it, on both sides: the GPU stand-in reports no DMA-BUF support and
# the device stand-in refuses ibv_reg_dmabuf_mr. Turning off only the device side leaves the plugin free
# to pass DMA-BUF file descriptors (it does so only on Linux 5.12 or later), so the result would depend
# on the host's kernel.
echo "kernel $(uname -r)" | tee -a "$results"
echo "rdma-core ${RDMA_CORE:-efa-installer} $rdma_ver${EXCLUDE_TESTS:+, left out: $EXCLUDE_TESTS (no $EXCLUDE_FEATURE)}" | tee -a "$results"
[ -z "${KNOWN_WARNING_TESTS:-}" ] || echo "known upstream warning in $KNOWN_WARNING_TESTS, at most once per run: $KNOWN_WARNING ($KNOWN_WARNING_EVIDENCE)" | tee -a "$results"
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

[ -z "${STOP_AFTER_TESTS:-}" ] || exit $fail
# Controls, each of which must fail, and for its own reason.
# The allowance for the known warning holds only for it, once: a passing run's records with the warning twice, or
# with another count in its text, must fail the check.
for x in ${KNOWN_WARNING_TESTS:-}; do
    for mut in twice other-count; do
        src="$WORK/runs/$x.dmabuf0" RUN_TAG="control-known-warning-$mut"; dst="$WORK/runs/$x.$RUN_TAG"
        for f in "$src".*; do cp "$f" "$dst.${f##*.}"; done
        line="WARN: injected by the control: $KNOWN_WARNING"
        if [ $mut = twice ]; then printf '%s\n%s\n' "$line" "$line" >> "$dst.log"
        else grep -vF -- "$KNOWN_WARNING" "$src.log" > "$dst.log"; echo "${line/there are 1 /there are 2 }" >> "$dst.log"; fi
        if results=/dev/null check "$x" 0 > "$dst.check" 2>&1; then
            echo "control known-warning-$mut FAILED: $x passed the check" | tee -a "$results"; fail=1
        else
            echo "control known-warning-$mut ok: $(grep -m1 -E 'known upstream warning [0-9]+ times|[0-9]+ warnings' "$dst.check" | sed 's/^ *//')" | tee -a "$results"
        fi
    done
done
# The allowance for a test's intended warnings holds only for them, and only as far as its closes go: a passing
# run's records with another warning, with a freelist warning more often than there were closes, or with no close
# at all, must fail the check.
for x in $INTENDED_WARNING_TESTS; do
    case " $TESTS " in *" $x "*) ;; *) continue ;; esac
    for mut in other-warning extra-freelist no-close; do
        src="$WORK/runs/$x.dmabuf0" RUN_TAG="control-intended-warning-$mut"; dst="$WORK/runs/$x.$RUN_TAG"
        for f in "$src".*; do cp "$f" "$dst.${f##*.}"; done
        case $mut in
        other-warning) echo "WARN: injected by the control: NET/OFI something else went wrong" >> "$dst.log" ;;
        extra-freelist) n=$(grep '^WARN' "$src.log" | grep -cF -- "$INTENDED_CLOSE")
            for _ in $(seq 0 "$n"); do echo "WARN: injected by the control: NET/OFI Scheduler freelist: there are 1 in-use entries that are not released"; done >> "$dst.log" ;;
        no-close) grep -vF -- "$INTENDED_CLOSE" "$src.log" > "$dst.log" ;;
        esac
        if results=/dev/null check "$x" 0 > "$dst.check" 2>&1; then
            echo "control intended-warning-$mut FAILED: $x passed the check" | tee -a "$results"; fail=1
        else
            echo "control intended-warning-$mut ok: $(grep -m1 -E '[0-9]+ warnings|freelist warned|no communicator was closed' "$dst.check" | sed 's/^ *//')" | tee -a "$results"
        fi
    done
done
control no-gpu nccl_message_transfer "$WORK/gpu" "$WORK/device" 'cudaErrorNoDevice'
control no-contract nccl_message_transfer "$WORK/gpu" "$WORK/device-no-contract" 'Segmentation fault|signal 11' SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=0
control corrupt-gpu-writes ring "$WORK/gpu" "$WORK/device-corrupt-gpu" 'Data validation failed' SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=0
# A test left out fails here, and for the reason the row gives: without the feature, the provider offers GIN no
# fabric with the completion data it needs.
for x in ${EXCLUDE_TESTS:-}; do
    control "left-out-$x" "$x" "$WORK/gpu" "$WORK/device" 'Provider does not support FI_RX_CQ_DATA' SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=0
done
[ "$want_gin" = 1 ] || exit $fail
# the GIN path needs GDRCopy at all: with no libgdrapi.so on the path, the plugin's GIN does not start
GDR="$WORK/no-gdr" control no-gdr rma "$WORK/gpu" "$WORK/device" 'Failed to initialize GDRCopy' SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=0
# and its signals reach GPU memory only through it: with writes dropped, rma waits for a signal that never comes
GDR="$WORK/gdr-drop-writes" RUN_TIMEOUT=120 control gdr-drop-writes rma "$WORK/gpu" "$WORK/device" 'the run timed out' \
    SRDSIM_GPU=1 SRDSIM_GPU_DMABUF=0
exit $fail
