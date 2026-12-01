#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compares the EFA devices NIXL gave each GPU with what a profile expects.

    tools/nixl_compare.py [--swap-efa-numa] OUT PROFILE

OUT holds the MAP lines of tests/nixl/topology_harness.cpp: MAP GPU -> NIC.... PROFILE's [expect.nixl] names the
devices each GPU should get. With --swap-efa-numa, as for a layout tools/hwloc_xml.py --swap-efa-numa made, each
expected device is replaced by the one whose NUMA node it took. Fails when a GPU gets other devices, a GPU is
mapped twice or is not one the profile expects, or the exchange leaves the expected map as it was.
"""
import sys
import tomllib


def main(argv):
    args = argv[1:]
    swap = "--swap-efa-numa" in args
    args = [a for a in args if a != "--swap-efa-numa"]
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out, profile = args
    p = tomllib.load(open(profile, "rb"))
    expected = {gpu: list(nics) for gpu, nics in p["expect"]["nixl"].items()}
    want = expected
    if swap:
        names = [f'{d["name"]}-rdm' for d in p["device"] if d["kind"] == "efa"]
        other = dict(zip(names, names[::-1]))
        want = {g: [other[n] for n in nics] for g, nics in expected.items()}
        if want == expected:
            print("  exchanging the EFA devices leaves the expected map as it was: the control checks nothing")
            return 1
    got = {}
    for line in open(out):
        f = line.split()
        if f and f[0] == "MAP":
            if f[1] in got:
                print(f"  {f[1]} is mapped twice")
                return 1
            got[f[1]] = f[3:]
    bad = [g for g in want if got.get(g) != want[g]]
    for g in bad:
        print(f"  {g}: expected {want[g]}, got {got.get(g)}")
    for g in sorted(set(got) - set(want)):
        print(f"  {g}: mapped, but not a GPU the profile expects")
        bad.append(g)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
