#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fails unless the device stand-in defines every libibverbs and libefa symbol a libfabric links against,
# with the same symbol version. A missing one is not seen at load time, because the dynamic linker binds
# functions when first called, and fails only when the provider takes the path that calls it.
#
#   ci/device_symbols.sh LIBFABRIC_SO DEVICE_DIR
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 LIBFABRIC_SO DEVICE_DIR" >&2; exit 2; }
# rdma-core names some calls with a leading underscore (_ibv_query_comp_cntr_caps).
# objdump -T gives an undefined symbol without a binding column, so *UND* is matched anywhere in the line.
want=$(nm -D --undefined-only "$1" | awk '{print $NF}' | grep -E '^_?(ibv_|efadv_)' | sort -u)
have=$(for l in "$2/libibverbs.so.1" "$2/libefa.so.1"; do
    objdump -T "$l" | awk '!/\*UND\*/ && $NF ~ /^_?(ibv_|efadv_)/ {print $NF "@" $(NF-1)}'
done | sort -u)
missing=$(comm -23 <(echo "$want") <(echo "$have"))
if [ -n "$missing" ]; then
    echo "the stand-in does not define what $1 links against:"
    echo "$missing"
    exit 1
fi
# libefa.so.1 must only pass efadv calls on to libibverbs.so.1: a definition there of any of the stand-in's own
# functions or data, exported or not, would be a second copy of the device's state. The symbol table is read, not
# the exports, since a hidden copy is the one that splits the state; the stand-in is built with it.
nm "$2/libefa.so.1" > /dev/null 2>&1 && [ -n "$(nm "$2/libefa.so.1" | grep -m1 ' efadv_')" ] \
    || { echo "libefa.so.1 has no symbol table to check"; exit 1; }
extra=$(nm --defined-only "$2/libefa.so.1" | awk '$3 ~ /^(_?ibv_|sd_|create_|cq_|qp_|agent_|trace|devices|ids$)/ {print $3}')
if [ -n "$extra" ]; then
    echo "libefa.so.1 defines more than the efadv calls:"
    echo "$extra"
    exit 1
fi
echo "the stand-in defines all $(echo "$want" | wc -l) libibverbs and libefa symbols $1 links against"
