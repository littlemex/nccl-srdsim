#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sourced by the device suites: the environment that puts the stand-in WORK holds (built by ci/efa_build.sh)
# below that libfabric, and the counters every suite reports through.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK=$(cd "$1" && pwd)
[ -f "$WORK/.built" ] || { echo "$WORK was not built by ci/efa_build.sh"; exit 2; }
export LD_LIBRARY_PATH="$WORK/device:$WORK/libfabric/lib"
# Two processes on one host share a GID; without this the provider would send between them through shm.
export FI_EFA_ENABLE_SHM_TRANSFER=0
FT=$WORK/fabtests/bin
fail=0
n=0
