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
# from the profile too (tests/nixl/topology_harness.cpp), as NIXL's own topology test does. NIXL's topology
# code is compiled alone, with its logging replaced by tests/nixl/shim. Needs g++, libhwloc-dev and
# libnuma-dev.
#
# As a control, each profile is also run with its EFA devices' NUMA nodes exchanged, and the assignment must
# follow: a harness whose answer does not move with the layout checks nothing.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 LIBFABRIC_PREFIX WORK" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
. "$ROOT/versions.env"
LF=$(cd "$1" && pwd)
mkdir -p "$2"; WORK=$(cd "$2" && pwd)
make -s -C "$ROOT/src/device" OUT="$WORK/device" > "$WORK/device-build.log" 2>&1 || { cat "$WORK/device-build.log"; exit 1; }
fail=0

for commit in $NIXL_COMMITS; do
    src=$WORK/nixl-${commit:0:12}
    if [ ! -d "$src" ]; then
        git init -q "$src"
        git -C "$src" fetch -q --depth 1 https://github.com/ai-dynamo/nixl.git "$commit"
        git -C "$src" checkout -q FETCH_HEAD
    fi
    s=$src/src
    g++ -std=c++20 -O1 -I"$ROOT/tests/nixl/shim" -I"$s/utils" -I"$s/api/cpp" -I"$s/infra" -I"$s/core" -I"$LF/include" \
        "$s/utils/libfabric/libfabric_topology.cpp" "$s/utils/libfabric/libfabric_common.cpp" \
        "$ROOT/tests/nixl/topology_harness.cpp" \
        -Wl,--wrap=numa_max_node,--wrap=numa_num_configured_nodes,--wrap=numa_distance \
        -L"$LF/lib" -lfabric -lhwloc -lnuma -o "$WORK/topology-${commit:0:12}" > "$WORK/build-${commit:0:12}.log" 2>&1 \
        || { echo "FAIL building NIXL ${commit:0:12}'s topology"; grep -m5 error "$WORK/build-${commit:0:12}.log"; fail=1; }
done

# run PROFILE SWAP COMMIT OUT: the harness's MAP lines for every GPU of PROFILE, with the EFA devices' NUMA
# nodes exchanged when SWAP is 1.
run() {
    local profile=$1 swap=$2 commit=$3 out=$4 p
    p=$WORK/profile.toml
    python3 - "$profile" "$swap" "$p" <<'PY'
import sys, tomllib
src, swap, dst = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
text = open(src).read()
if swap:
    d = tomllib.loads(text)
    numas = [x["numa"] for x in d["device"] if x["kind"] == "efa"]
    lines, efa, i = text.splitlines(), False, 0
    for n, l in enumerate(lines):
        if l.startswith("kind = "):
            efa = l == 'kind = "efa"'
        if efa and l.startswith("numa = "):
            lines[n] = f"numa = {numas[::-1][i]}"
            i += 1
    text = "\n".join(lines) + "\n"
open(dst, "w").write(text)
PY
    python3 "$ROOT/tools/hwloc_xml.py" "$p" > "$WORK/topology.xml"
    local gpus
    gpus=$(python3 -c 'import sys,tomllib; print(" ".join(d["bus"] for d in tomllib.load(open(sys.argv[1],"rb"))["device"] if d["kind"]=="gpu"))' "$p")
    # shellcheck disable=SC2086
    HWLOC_XMLFILE="$WORK/topology.xml" FI_PROVIDER=efa SRDSIM_NUMA_NODES=$(python3 "$ROOT/tools/hwloc_xml.py" --numa-nodes "$p") \
        SRDSIM_DEVICE_PCI=$(python3 "$ROOT/tools/hwloc_xml.py" --device-pci "$p") \
        SRDSIM_DEVICE_NAMES=$(python3 "$ROOT/tools/hwloc_xml.py" --device-names "$p") \
        LD_LIBRARY_PATH="$WORK/device:$LF/lib" timeout 60 "$WORK/topology-${commit:0:12}" $gpus > "$out" 2> "$out.log"
}

# compare OUT PROFILE SWAP: 0 when OUT gives each GPU what the profile expects (its EFA devices exchanged
# when SWAP is 1).
compare() {
    python3 - "$1" "$2" "$3" <<'PY'
import sys, tomllib
out, profile, swap = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
p = tomllib.load(open(profile, "rb"))
want = {gpu: list(nics) for gpu, nics in p["expect"]["nixl"].items()}
if swap:
    names = [f'{d["name"]}-rdm' for d in p["device"] if d["kind"] == "efa"]
    other = dict(zip(names, names[::-1]))
    want = {g: [other[n] for n in nics] for g, nics in want.items()}
got = {}
for line in open(out):
    f = line.split()
    if f and f[0] == "MAP":
        got[f[1]] = f[3:]
bad = [g for g in want if got.get(g) != want[g]]
for g in bad:
    print(f"  {g}: expected {want[g]}, got {got.get(g)}")
sys.exit(1 if bad else 0)
PY
}

for profile in "$ROOT"/profiles/*.toml; do
    grep -q '^\[expect.nixl\]' "$profile" || continue
    machine=$(basename "$profile" .toml)
    for commit in $NIXL_COMMITS; do
        [ -x "$WORK/topology-${commit:0:12}" ] || continue
        out=$WORK/map-$machine-${commit:0:12}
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
exit "$fail"
