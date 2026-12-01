#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Prints the path of tla2tools.jar in CACHE_DIR, fetching it first at the version and checksum versions.env
# pins when it is not there yet.
#
#   ci/tla2tools.sh [CACHE_DIR]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
. "$ROOT/versions.env"
CACHE=${1:-$HOME/.cache/srdsim}
JAR=$CACHE/tla2tools-$TLA2TOOLS_VERSION.jar
mkdir -p "$CACHE"
if ! echo "$TLA2TOOLS_SHA256  $JAR" | sha256sum -c --status 2>/dev/null; then
    curl -sfL --retry 5 --retry-all-errors --retry-delay 5 -o "$JAR.part" "https://github.com/tlaplus/tlaplus/releases/download/$TLA2TOOLS_VERSION/tla2tools.jar"
    echo "$TLA2TOOLS_SHA256  $JAR.part" | sha256sum -c --status || { echo "tla2tools.jar does not match TLA2TOOLS_SHA256" >&2; exit 1; }
    mv "$JAR.part" "$JAR"
fi
echo "$JAR"
