set -uo pipefail
. ./.emu-docker.sh; mkdir -p /tmp/out
cat > .in.sh <<'IN'
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null
apt-get install -y -q curl ca-certificates git build-essential autoconf automake libtool pkg-config python3 \
  libhwloc-dev libibverbs-dev libnl-3-dev libnl-route-3-dev libevent-dev binutils procps gdb >/dev/null
cd /src; . ./versions.env; T=/tmp/rt; mkdir -p $T
git clone --quiet --depth 1 --branch "$LIBFABRIC_TAG" https://github.com/ofiwg/libfabric.git $T/libfabric-src
git clone --quiet --depth 1 --branch "$AWS_OFI_NCCL_TESTS_TAG" https://github.com/aws/aws-ofi-nccl.git $T/ofi-src
git clone --quiet --depth 1 --branch "$GDRCOPY_TAG" https://github.com/NVIDIA/gdrcopy.git $T/gdrcopy
( cd $T && curl -fsSLO "https://efa-installer.amazonaws.com/aws-efa-installer-$EFA_INSTALLER_VERSION.tar.gz" && tar xzf aws-efa-installer-$EFA_INSTALLER_VERSION.tar.gz )
for i in 1 2 3; do
  rm -rf $T/work/runs; echo "=== attempt $i"
  RDMA_CORE=distribution EXCLUDE_TESTS="" GPU_OFI_TESTS=inflight_close STOP_AFTER_TESTS=1 RUN_TIMEOUT=240 \
    SRDSIM_DEVICE_EVENTS=/tmp/ev ./ci/gpu_ofi_nccl.sh $T/libfabric-src $T/ofi-src $T/aws-efa-installer $T/gdrcopy $T/work > /tmp/g.log 2>&1
  echo "exit $?"; grep -E "FAIL|timed out|PASS" /tmp/g.log | head -5
  for f in /tmp/ev.inflight_close.*; do
    echo "--- $f: $(wc -l < $f) events"
    python3 tools/device_monitor.py $f 2>&1 | head -30 | cut -c1-400
  done
  if grep -q "timed out" /tmp/g.log; then cp /tmp/ev.inflight_close.* /out/ 2>/dev/null; break; fi
  rm -f /tmp/ev.*
done
IN
emu_run ubuntu:24.04 /src/.in.sh
