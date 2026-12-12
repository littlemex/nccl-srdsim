#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the [[device]] entries of a profiles/*.toml for the machine it runs on, read from sysfs.

    tools/capture_profile.py [SYSFS]

SYSFS defaults to /sys. Reads, and only reads: every PCI device under SYSFS/bus/pci/devices, keeping the NVIDIA GPUs
(vendor 0x10de, class 0x0302) and the EFA devices (vendor 0x1d0f with an infiniband device below them, which an ENA
interface of the same vendor does not have); each device's numa_node; and the chain of PCI bridges from its root to it,
which is where the device's directory sits under SYSFS/devices. It prints numa_nodes (the NUMA nodes that hold memory,
SYSFS/devices/system/node/has_memory, or every node when that file is absent) and one [[device]] table per device, in
the format profiles/g7.48xlarge.toml uses and tools/hwloc_xml.py reads: grouped by NUMA node, GPUs before EFA devices,
each group in bus order.

It needs neither a GPU nor an EFA device allocated to it: a container sees the host's PCI tree in its sysfs. It fails
when it finds no GPU or no EFA device, or a device whose NUMA node is unknown (-1), since a profile with either would
check nothing.
"""
import os
import re
import sys

GPU_VENDOR, EFA_VENDOR = 0x10DE, 0x1D0F
BDF = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


def read(path):
    with open(path) as f:
        return f.read().strip()


def nodes(sysfs):
    """The NUMA nodes, as a sorted list of integers."""
    base = os.path.join(sysfs, "devices/system/node")
    spec = os.path.join(base, "has_memory")
    if os.path.exists(spec):
        out = []
        for part in read(spec).split(","):
            lo, _, hi = part.partition("-")
            out += range(int(lo), int(hi or lo) + 1)
        return out
    return sorted(int(d[4:]) for d in os.listdir(base) if re.fullmatch(r"node[0-9]+", d))


def path_of(sysfs, bdf):
    """The PCI root bus and the bridges from it to bdf, as lspci -tv shows them: ["0000:56", "0000:56:00.0"]."""
    real = os.path.realpath(os.path.join(sysfs, "bus/pci/devices", bdf))
    parts = real.split(os.sep)
    root = next(i for i, p in enumerate(parts) if p.startswith("pci"))
    bridges = [p for p in parts[root + 1:] if BDF.match(p)]
    if not bridges or bridges[-1] != bdf:
        sys.exit(f"{real}: cannot read the PCI path of {bdf}")
    return [parts[root][3:]] + bridges[:-1]


def devices(sysfs):
    out = []
    pci = os.path.join(sysfs, "bus/pci/devices")
    for bdf in sorted(os.listdir(pci)):
        d = os.path.join(pci, bdf)
        vendor, device, cls = (int(read(os.path.join(d, f)), 16) for f in ("vendor", "device", "class"))
        if vendor == GPU_VENDOR and cls >> 8 == 0x0302:
            entry = {"kind": "gpu"}
        elif vendor == EFA_VENDOR and os.path.isdir(os.path.join(d, "infiniband")):
            names = sorted(os.listdir(os.path.join(d, "infiniband")))
            if len(names) != 1:
                sys.exit(f"{bdf}: expected one infiniband device, found {names}")
            entry = {"kind": "efa", "name": names[0]}
        else:
            continue
        numa = int(read(os.path.join(d, "numa_node")))
        if numa < 0:
            sys.exit(f"{bdf}: NUMA node unknown (-1); a profile needs it")
        entry.update(bus=bdf, numa=numa, vendor=vendor, device=device, path=path_of(sysfs, bdf))
        out.append(entry)
    out.sort(key=lambda e: (e["numa"], e["kind"] != "gpu", e["bus"]))
    kinds = {e["kind"] for e in out}
    for k in ("gpu", "efa"):
        if k not in kinds:
            sys.exit(f"no {k} device under {pci}")
    return out


def main(argv):
    sysfs = argv[1] if len(argv) > 1 else "/sys"
    numa = nodes(sysfs)
    devs = devices(sysfs)
    if numa != list(range(len(numa))):
        sys.exit(f"NUMA nodes {numa} are not numbered from 0 without gaps, which tools/hwloc_xml.py assumes")
    lines = [f"numa_nodes = {len(numa)}", ""]
    for e in devs:
        lines.append("[[device]]")
        lines.append(f'kind = "{e["kind"]}"')
        if "name" in e:
            lines.append(f'name = "{e["name"]}"')
        lines.append(f'bus = "{e["bus"]}"')
        lines.append(f'numa = {e["numa"]}')
        lines.append(f"vendor = 0x{e['vendor']:04x}")
        lines.append(f"device = 0x{e['device']:04x}")
        lines.append("path = [" + ", ".join(f'"{p}"' for p in e["path"]) + "]")
        lines.append("")
    sys.stdout.write("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
