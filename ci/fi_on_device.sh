#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# This project's own fi tests, run on the efa provider over the stand-in.
#
#   ci/fi_on_device.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"

# This project's own fi tests, against the efa provider on the stand-in instead of this project's provider.
# Not run here, each for a reason that is about the test, not the stand-in: directsend, closewrite, inorder128,
# test_fi_provider and test_fi_wire check behaviour of this project's provider itself; unreachable expects the
# status a device gives for a QP nobody listens on, and closeinject expects an inject posted just before its
# endpoint closes to arrive, neither yet seen on hardware (#81); test_fi_cq_threads checks that both of
# its reading threads got a completion, which depends on scheduling, not on the provider (so does the domain
# variant); test_fi_close_while_reading
# closes endpoints while another thread reads their CQ, which FI_THREAD_COMPLETION leaves to the application to
# serialize (EFA-THR-002).
export PKG_CONFIG_PATH="$WORK/libfabric/lib/pkgconfig"
cmake -S "$ROOT" -B "$WORK/fi-build" -DSRDSIM_BUILD_TESTS=OFF -DSRDSIM_BUILD_FI_TEST=ON -DCMAKE_CXX_FLAGS=-Werror \
    -DSRDSIM_FI_PROVIDER=/nonexistent/none.so > "$WORK/fi-cmake.log" 2>&1 \
    || { tail -20 "$WORK/fi-cmake.log"; exit 1; }
cmake --build "$WORK/fi-build" -j \
    --target test_fi_transfer test_fi_multipeer > "$WORK/fi-build.log" 2>&1 \
    || { grep -m5 -B2 -A5 error "$WORK/fi-build.log"; exit 1; }
fi_test() {
    local st=0 log="$WORK/fi-$n.log"
    n=$((n + 1))
    timeout 120 "$WORK/fi-build/$1" /nonexistent/none.so "${@:2}" > "$log" 2>&1 || st=$?
    if [ "$st" -eq 0 ]; then
        echo "PASS $*"
    else
        echo "FAIL $* (exit $st)"; grep -E 'FAIL' "$log" | head -3; fail=1
    fi
}
for s in sendrecv tagged inject truncate read badkey writedata reorder; do
    fi_test test_fi_transfer "$s"
done
fi_test test_fi_multipeer
exit "$fail"
