#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Which EFA devices NIXL's libfabric topology gives each GPU, on the machines in profiles/ that say what to
# expect ([expect.nixl]), at every NIXL commit versions.env names, on a host that has neither GPU nor EFA.
#
#   ci/nixl_topology.sh LIBFABRIC_PREFIX WORK
#
# The machine's layout reaches NIXL from both of its sources: hwloc reads the profile as XML
# (HWLOC_XMLFILE, written by tools/hwloc_xml.py), and the efa provider of the libfabric in LIBFABRIC_PREFIX
# reports the device stand-in's EFA devices at the profile's PCI addresses and names. libnuma is answered
# from the profile too (tests/nixl/numa_profile.cpp), as NIXL's own topology test does. NIXL's topology
# code is compiled alone, with its logging replaced by tests/nixl/shim. Needs g++, libhwloc-dev and
# libnuma-dev.
#
# As a control, each profile is also run with its EFA devices' NUMA nodes exchanged, and the assignment must
# follow: a harness whose answer does not move with the layout checks nothing.
#
# It also builds NIXL's rail manager (tests/nixl/rails_harness.cpp) and checks how many rails it creates
# (nccl-srdsim#74, X4). NIXL makes one rail per fi_getinfo entry, without removing duplicates, so a device the
# efa provider offers under both the efa and the efa-direct fabric gets two. Whether efa-direct is offered for
# NIXL's hints depends on the efadv headers libfabric was built against: without unsolicited write recv,
# efa-direct refuses hints that ask for FI_RMA without FI_RX_CQ_DATA, as NIXL's do (mode FI_CONTEXT only).
# The expected count comes from libfabric (tests/nixl/fabric_probe.c, NIXL's hints), not from NIXL.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 LIBFABRIC_PREFIX WORK" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
. "$ROOT/versions.env"
LF=$(cd "$1" && pwd)
mkdir -p "$2"; WORK=$(cd "$2" && pwd)
make -s -C "$ROOT/src/device" OUT="$WORK/device" > "$WORK/device-build.log" 2>&1 || { cat "$WORK/device-build.log"; exit 1; }
fail=0
checked=0
rails_checked=0

for commit in $NIXL_COMMITS; do
    src=$WORK/nixl-${commit:0:12}
    dmabuf=""
    if [ ! -d "$src" ]; then
        git init -q "$src"
        git -C "$src" fetch -q --depth 1 https://github.com/ai-dynamo/nixl.git "$commit"
        git -C "$src" checkout -q FETCH_HEAD
    fi
    s=$src/src
    g++ -std=c++20 -O1 -I"$ROOT/tests/nixl/shim" -I"$s/utils" -I"$s/api/cpp" -I"$s/infra" -I"$s/core" -I"$LF/include" \
        "$s/utils/libfabric/libfabric_topology.cpp" "$s/utils/libfabric/libfabric_common.cpp" \
        "$ROOT/tests/nixl/topology_harness.cpp" "$ROOT/tests/nixl/numa_profile.cpp" \
        -Wl,--wrap=numa_max_node,--wrap=numa_num_configured_nodes,--wrap=numa_distance \
        -L"$LF/lib" -lfabric -lhwloc -lnuma -o "$WORK/topology-${commit:0:12}" > "$WORK/build-${commit:0:12}.log" 2>&1 \
        || { echo "FAIL building NIXL ${commit:0:12}'s topology"; grep -m5 error "$WORK/build-${commit:0:12}.log"; fail=1; }
    [ -f "$s/utils/libfabric/libfabric_cuda_dmabuf.cpp" ] && dmabuf=$s/utils/libfabric/libfabric_cuda_dmabuf.cpp
    # shellcheck disable=SC2046,SC2086
    g++ -std=c++20 -O1 -I"$ROOT/tests/nixl/shim" -I"$s/utils" -I"$s/utils/serdes" -I"$s/api/cpp" -I"$s/api/cpp/backend" \
        -I"$s/infra" -I"$s/core" -I"$s" -I"$LF/include" $(find "$s/utils/serdes" -name '*.cpp') \
        "$s/utils/libfabric/libfabric_topology.cpp" "$s/utils/libfabric/libfabric_common.cpp" \
        "$s/utils/libfabric/libfabric_rail_manager.cpp" "$s/utils/libfabric/libfabric_rail.cpp" $dmabuf \
        "$ROOT/tests/nixl/rails_harness.cpp" "$ROOT/tests/nixl/numa_profile.cpp" \
        -Wl,--wrap=numa_max_node,--wrap=numa_num_configured_nodes,--wrap=numa_distance \
        -L"$LF/lib" -lfabric -lhwloc -lnuma -lpthread -o "$WORK/rails-${commit:0:12}" > "$WORK/build-rails-${commit:0:12}.log" 2>&1 \
        || { echo "FAIL building NIXL ${commit:0:12}'s rail manager"; grep -m5 error "$WORK/build-rails-${commit:0:12}.log"; fail=1; }
done

# run PROFILE SWAP COMMIT OUT: the harness's MAP lines for every GPU of PROFILE, with the EFA devices' NUMA
# nodes exchanged when SWAP is 1.
run() {
    local profile=$1 commit=$3 out=$4
    local -a sw=()
    [ "$2" = 1 ] && sw=(--swap-efa-numa)
    hx() { python3 "$ROOT/tools/hwloc_xml.py" "${sw[@]}" "$@"; }
    hx "$profile" > "$WORK/topology.xml" || return 1
    # shellcheck disable=SC2046
    HWLOC_XMLFILE="$WORK/topology.xml" FI_PROVIDER=efa SRDSIM_NUMA_NODES=$(hx --numa-nodes "$profile") \
        SRDSIM_DEVICE_PCI=$(hx --device-pci "$profile") SRDSIM_DEVICE_NAMES=$(hx --device-names "$profile") \
        LD_LIBRARY_PATH="$WORK/device:$LF/lib" timeout 60 "$WORK/topology-${commit:0:12}" $(hx --gpus "$profile") \
        > "$out" 2> "$out.log"
}

# compare OUT PROFILE SWAP: 0 when OUT gives each GPU what the profile expects (its EFA devices exchanged
# when SWAP is 1).
compare() {
    if [ "$3" = 1 ]; then
        python3 "$ROOT/tools/nixl_compare.py" --swap-efa-numa "$1" "$2"
    else
        python3 "$ROOT/tools/nixl_compare.py" "$1" "$2"
    fi
}

for profile in "$ROOT"/profiles/*.toml; do
    grep -q '^\[expect.nixl\]' "$profile" || continue
    machine=$(basename "$profile" .toml)
    for commit in $NIXL_COMMITS; do
        [ -x "$WORK/topology-${commit:0:12}" ] || continue
        out=$WORK/map-$machine-${commit:0:12}
        checked=$((checked + 1))
        if run "$profile" 0 "$commit" "$out" && compare "$out" "$profile" 0; then
            echo "PASS NIXL ${commit:0:12} on $machine gives each GPU the EFA devices the profile expects"
        else
            echo "FAIL NIXL ${commit:0:12} on $machine"; tail -5 "$out.log"; fail=1
        fi
        if run "$profile" 1 "$commit" "$out.swapped" && compare "$out.swapped" "$profile" 1; then
            echo "PASS with the EFA devices' NUMA nodes exchanged, the assignment follows them"
        else
            echo "FAIL with the EFA devices' NUMA nodes exchanged, the assignment did not follow"; fail=1
        fi
    done
done
cc -O1 -I"$LF/include" "$ROOT/tests/nixl/fabric_probe.c" -L"$LF/lib" -lfabric -o "$WORK/fabric-probe"
for profile in "$ROOT"/profiles/*.toml; do
    grep -q '^\[expect.nixl\]' "$profile" || continue
    machine=$(basename "$profile" .toml)
    nics=$(python3 "$ROOT/tools/hwloc_xml.py" --efa-count "$profile")
    python3 "$ROOT/tools/hwloc_xml.py" "$profile" > "$WORK/topology.xml"
    for commit in $NIXL_COMMITS; do
        [ -x "$WORK/rails-${commit:0:12}" ] || continue
        out=$WORK/rails-$machine-${commit:0:12}
        rails_checked=$((rails_checked + 1))
        st=0
        HWLOC_XMLFILE="$WORK/topology.xml" FI_PROVIDER=efa FI_EFA_ENABLE_SHM_TRANSFER=0 \
            SRDSIM_NUMA_NODES=$(python3 "$ROOT/tools/hwloc_xml.py" --numa-nodes "$profile") \
            SRDSIM_DEVICE_PCI=$(python3 "$ROOT/tools/hwloc_xml.py" --device-pci "$profile") \
            SRDSIM_DEVICE_NAMES=$(python3 "$ROOT/tools/hwloc_xml.py" --device-names "$profile") \
            LD_LIBRARY_PATH="$WORK/device:$LF/lib" timeout 60 "$WORK/rails-${commit:0:12}" > "$out" 2> "$out.log" || st=$?
        if [ "$st" -ne 0 ]; then
            echo "FAIL NIXL ${commit:0:12}'s rail manager on $machine exited with $st"; tail -5 "$out.log"; fail=1; continue
        fi
        # Asked of libfabric, not of NIXL: the entries fi_getinfo gives for NIXL's own hints, one rail each, by
        # device (the domain) and fabric. A probe that fails is an error, not "nothing offered".
        pst=0
        SRDSIM_DEVICE_PCI=$(python3 "$ROOT/tools/hwloc_xml.py" --device-pci "$profile") \
            SRDSIM_DEVICE_NAMES=$(python3 "$ROOT/tools/hwloc_xml.py" --device-names "$profile") \
            LD_LIBRARY_PATH="$WORK/device:$LF/lib" "$WORK/fabric-probe" > "$out.probe" 2>&1 || pst=$?
        if [ "$pst" -ne 0 ]; then
            echo "FAIL fi_getinfo with NIXL's hints failed on $machine ($pst)"; cat "$out.probe"; fail=1; continue
        fi
        want=$(awk '$1 == "ENTRY" && $2 == "efa" {print $4, $3}' "$out.probe" | sort)
        got=$(awk '$1 == "RAIL" {print $3, $4}' "$out" | sort)
        rails=$(sed -n 's/^RAILS //p' "$out")
        entries=$(grep -c . <<< "$want" || true)
        if [ "$entries" -gt "$nics" ]; then
            why="libfabric lists each device under both efa and efa-direct for NIXL's hints, so it is made twice (#74 X4)"
        else
            why="libfabric lists each device once for NIXL's hints (efa-direct refuses them: no unsolicited write recv in these efadv headers)"
        fi
        if [ -n "$want" ] && [ "$got" = "$want" ] && [ "$rails" = "$entries" ]; then
            echo "PASS NIXL ${commit:0:12} on $machine makes $rails rails for $nics EFA devices, one per device and fabric libfabric lists: $why"
        else
            echo "FAIL NIXL ${commit:0:12} on $machine made rails [$(tr '\n' ',' <<< "$got")] for $nics EFA devices, expected [$(tr '\n' ',' <<< "$want")] ($why)"
            tail -5 "$out.log"; fail=1
        fi
    done
done
# a profile list or commit list that matches nothing would otherwise pass with nothing checked
if [ "$checked" -eq 0 ] || [ "$rails_checked" -eq 0 ]; then
    echo "FAIL nothing was checked: $checked topology and $rails_checked rail runs"; fail=1
fi
exit "$fail"
