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
  ( sleep 400; for p in $(pgrep -f ofi-tests/inflight_close); do echo "--- stacks of $p"; gdb -p $p -batch -ex "thread apply all bt 14" 2>/dev/null | grep -E "^Thread|^#" | grep -vE "epoll_wait|__futex|pthread_cond|nanosleep|poll \(" | head -80; done ) > /tmp/stacks.txt 2>&1 &
  RDMA_CORE=distribution EXCLUDE_TESTS="" GPU_OFI_TESTS=inflight_close STOP_AFTER_TESTS=1 RUN_TIMEOUT=600 \
    SRDSIM_DEVICE_EVENTS=/tmp/ev ./ci/gpu_ofi_nccl.sh $T/libfabric-src $T/ofi-src $T/aws-efa-installer $T/gdrcopy $T/work > /tmp/g.log 2>&1
  echo "exit $?"; grep -E "FAIL|timed out|PASS" /tmp/g.log | head -5
  for f in /tmp/ev.inflight_close.*; do
    echo "--- $f: $(wc -l < $f) events"
    python3 tools/device_monitor.py $f 2>&1 | head -45 | cut -c1-400
  done
  echo "--- stacks"; cat /tmp/stacks.txt | head -160 | cut -c1-220
  if grep -q "timed out" /tmp/g.log; then cp /tmp/ev.inflight_close.* /out/ 2>/dev/null; break; fi
  rm -f /tmp/ev.*
done
IN
emu_run ubuntu:24.04 /src/.in.sh
