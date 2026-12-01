#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Builds what the device suites run: libfabric with the efa provider and its fabtests, installed under WORK, and
# the device stand-in in src/device, and checks the stand-in defines every verbs and efadv symbol that libfabric
# links against.
#
#   ci/efa_build.sh LIBFABRIC_SRC WORK
#
# LIBFABRIC_SRC is a clone of libfabric at the pinned commit, not configured yet: a build configured for the efa
# unit tests replaces the provider's data path with stubs, so this one is configured without them.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 LIBFABRIC_SRC WORK" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC=$(cd "$1" && pwd)
mkdir -p "$2"; WORK=$(cd "$2" && pwd)
rm -f "$WORK/.built"

cd "$SRC"
[ -x configure ] || ./autogen.sh > "$WORK/autogen.log" 2>&1
./configure --quiet --prefix="$WORK/libfabric" --enable-efa=yes \
    --disable-psm3 --disable-opx --disable-verbs --disable-usnic --disable-lpp > "$WORK/configure.log" 2>&1 \
    || { tail -30 "$WORK/configure.log"; exit 1; }
make -j"$(nproc)" install > "$WORK/make.log" 2>&1 || { grep -B2 -A6 -iE 'error' "$WORK/make.log" | head -40; exit 1; }
cd fabtests
[ -x configure ] || ./autogen.sh > "$WORK/fabtests-autogen.log" 2>&1
./configure --quiet --with-libfabric="$WORK/libfabric" --prefix="$WORK/fabtests" > "$WORK/fabtests-configure.log" 2>&1 \
    || { tail -30 "$WORK/fabtests-configure.log"; exit 1; }
make -j"$(nproc)" install > "$WORK/fabtests-make.log" 2>&1 || { grep -B2 -A6 -iE 'error' "$WORK/fabtests-make.log" | head -40; exit 1; }

make -C "$ROOT/src/device" OUT="$WORK/device" > "$WORK/device-build.log" 2>&1 || { cat "$WORK/device-build.log"; exit 1; }
"$ROOT/ci/device_symbols.sh" "$WORK/libfabric/lib/libfabric.so" "$WORK/device"
touch "$WORK/.built"
