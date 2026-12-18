set -uo pipefail
. ./.emu-docker.sh; mkdir -p /tmp/out
cat > .in.sh <<'IN'
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git build-essential autoconf automake libtool pkg-config python3 libibverbs-dev libnuma-dev libhwloc-dev ca-certificates >/dev/null
. /src/versions.env
git clone -q --depth 1 --branch $LIBFABRIC_TAG https://github.com/ofiwg/libfabric.git /tmp/lf
cd /src; ./ci/efa_build.sh /tmp/lf /tmp/w > /tmp/b.log 2>&1 || { tail -20 /tmp/b.log; exit 1; }
cc -O2 -Wall -Wextra -Werror -I/tmp/w/libfabric/include tests/device/write_to_closed.c -L/tmp/w/libfabric/lib -lfabric -o /tmp/w/wtc || exit 1
export LD_LIBRARY_PATH=/tmp/w/device:/tmp/w/libfabric/lib FI_EFA_ENABLE_SHM_TRANSFER=0
for f in efa efa-direct; do for w in ep mr; do echo "== $f $w"; timeout 200 /tmp/w/wtc $f 4 $w; echo "exit $?"; done; done
IN
emu_run ubuntu:24.04 /src/.in.sh
