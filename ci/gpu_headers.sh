#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Downloads the CUDA header packages versions.env pins for one CUDA_VERSION, checks them, and unpacks their
# headers into DIR/include. Nothing is installed: no library of these packages is put on any library path.
#
#   ci/gpu_headers.sh CUDA_VERSION DIR
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 CUDA_VERSION DIR" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=versions.env
. "$ROOT/versions.env"
var="GPU_CUDA_HEADERS_$1"
[ -n "${!var:-}" ] || { echo "versions.env pins no headers for CUDA_VERSION $1" >&2; exit 2; }
mkdir -p "$2"; DIR=$(cd "$2" && pwd)
REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
for pkg in ${!var}; do
    deb="${pkg%%:*}_amd64.deb"
    curl -fsSL -o "$TMP/$deb" "$REPO/$deb"
    echo "${pkg##*:}  $TMP/$deb" | sha256sum -c --quiet
    dpkg-deb -x "$TMP/$deb" "$TMP/x"
done
inc=$(find "$TMP/x" -path '*/targets/x86_64-linux/include' -type d | head -1)
[ -f "$inc/cuda.h" ] && [ -f "$inc/cudaTypedefs.h" ] && [ -f "$inc/cuda_runtime_api.h" ] || { echo "headers missing" >&2; exit 1; }
rm -rf "$DIR/include"; cp -a "$inc" "$DIR/include"
got=$(printf '#include <cuda.h>\nCUDA_VERSION\n' | cc -E -P -I"$DIR/include" -x c - | tail -1)
[ "$got" = "$1" ] || { echo "the headers are CUDA_VERSION $got, not $1" >&2; exit 1; }
echo "$DIR/include: CUDA_VERSION $got"
