#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetches rdma-core at the commit versions.env pins and checks the device stand-in's copies of libefa's
# completion statuses and their mapping against it (tools/libefa_contract.py).
#
#   ci/libefa_contract.sh WORK
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 WORK" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
. "$ROOT/versions.env"
mkdir -p "$1"; src=$(cd "$1" && pwd)/rdma-core
[ -d "$src/.git" ] || git -c advice.detachedHead=false clone -q --depth 1 --branch "$RDMA_CORE_TAG" https://github.com/linux-rdma/rdma-core.git "$src"
[ "$(git -C "$src" rev-parse HEAD)" = "$RDMA_CORE_COMMIT" ] \
    || { echo "rdma-core $RDMA_CORE_TAG is not at $RDMA_CORE_COMMIT"; exit 1; }
python3 "$ROOT/tools/libefa_contract.py" "$src"
# The control: the same check against an rdma-core whose mapping differs in one status must fail.
mut=$(mktemp -d); trap 'rm -rf "$mut"' EXIT
mkdir -p "$mut/providers/efa"
cp "$src/providers/efa/efa_io_defs.h" "$mut/providers/efa/"
sed 's/return IBV_WC_LOC_PROT_ERR;/return IBV_WC_GENERAL_ERR;/' "$src/providers/efa/verbs.c" > "$mut/providers/efa/verbs.c"
if python3 "$ROOT/tools/libefa_contract.py" "$mut" > "$mut/log"; then
    echo "FAIL the check passed against a libefa whose mapping was changed"; exit 1
elif grep -q 'to_ibv_status(LOCAL_INVALID_LKEY)' "$mut/log"; then
    echo "PASS a libefa whose mapping differs in one status is caught at that status"
else
    echo "FAIL the changed mapping was not reported for the status changed"; cat "$mut/log"; exit 1
fi
