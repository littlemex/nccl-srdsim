#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Isolation between users on one host.
#
#   ci/device_isolation.sh WORK
#
# WORK is what ci/efa_build.sh built.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
# shellcheck source=ci/efa_device_env.sh
. "$(dirname "$0")/efa_device_env.sh" "$1"

# Another user cannot reach this user's QPs: their sockets live in a directory only this user can enter. A client
# run as nobody and pointed at that directory (SRDSIM_RUN_DIR) must be refused before it creates a QP, and the
# pingpong must not complete. Needs passwordless sudo, as GitHub's runners have -- and, deliberately, needs to
# actually be running there: the fix below opens search permission on $HOME, which a developer machine that
# happens to have passwordless sudo configured should never have done to it just for running this script.
if [ "${GITHUB_ACTIONS:-}" = true ] && sudo -n true 2> /dev/null; then
    chmod -R a+rX "$WORK/device" "$WORK/libfabric" "$WORK/fabtests"
    # The chmod above only reaches inside those three directories. exec() checks search (x) permission on
    # every directory component of the path, so "nobody" also needs to traverse WORK itself and everything
    # above it up to $HOME ($RUNNER_TEMP and its own parent on GitHub's runners): without that, sudo's
    # "nobody" never reaches fi_rdm_pingpong at all and fails with a plain EACCES ("Permission denied") from
    # timeout(1) itself, before srdsim's own directory-isolation check ever runs (nccl-srdsim#90, ci run
    # 49736929636). This job's WORK lives entirely under $RUNNER_TEMP, a per-job scratch tree with nothing in
    # it this check is trying to keep secret from another local user, so opening search-only permission on its
    # ancestors up to $HOME is the same scope of exposure this check already accepts for the three directories
    # above. Walked as a loop rather than a fixed count of dirname calls, so it is correct regardless of how
    # many levels actually separate WORK from $HOME, and stops without touching anything above $HOME (or
    # above / if WORK somehow is not under $HOME at all, which this job's own layout never does).
    d="$WORK"
    while :; do
        chmod o+x "$d"
        [ "$d" = "$HOME" ] && break
        [ "$d" = / ] && break
        d="$(dirname "$d")"
    done
    mine="/tmp/srdsim-$(id -u)"
    timeout 30 "$FT/fi_rdm_pingpong" -p efa -f efa -I 5 -S 64 -E > "$WORK/foreign.server" 2>&1 & server=$!
    sleep 1
    # shellcheck disable=SC2024 # the client's output is this user's file on purpose
    if sudo -n -u nobody env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" FI_EFA_ENABLE_SHM_TRANSFER=0 SRDSIM_DEVICE_LOG=1 \
        SRDSIM_RUN_DIR="$mine" TMPDIR=/tmp timeout 20 "$FT/fi_rdm_pingpong" -p efa -f efa -I 5 -S 64 -E 127.0.0.1 \
        > "$WORK/foreign.client" 2>&1; then
        echo "FAIL a client running as another user completed a pingpong with this user's server"; fail=1
    fi
    kill "$server" 2> /dev/null || true
    wait "$server" 2> /dev/null || true
    if grep -q "$mine is not a directory of this user's that only it can enter; refused" "$WORK/foreign.client" \
        && [ "$(stat -c %a "$mine")" = 700 ]; then
        echo "PASS another user's client cannot use this user's QP directory ($mine, mode 700)"
    else
        echo "FAIL another user's client did not fail for the reason checked"; tail -5 "$WORK/foreign.client"; fail=1
    fi
else
    echo "SKIP the check that another user cannot reach this user's QPs needs GitHub Actions and passwordless sudo"
fi
exit "$fail"
