#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the hwloc XML topology of a machine described in profiles/*.toml.

    tools/hwloc_xml.py [--swap-efa-numa] [--pairs=N] PROFILE > topology.xml
    tools/hwloc_xml.py [--swap-efa-numa] [--pairs=N] --device-pci|--device-names|--numa-nodes|--gpus|--efa-count PROFILE

The first form writes what HWLOC_XMLFILE loads: one package and NUMA node per NUMA node of the profile,
and under each, the PCI roots and bridges the profile lists for that node's devices, each once, so that
devices the profile puts behind the same bridge share it, and every device below the last bridge of its path
(an EFA device with its rdmap OS device, a GPU with nothing below it). CPUs are two cores per package,
standing for however many the machine has: what this file is for is which devices share a NUMA node and
which bridges, not how many CPUs there are.

The other forms print what the device stand-in and a harness need to match the profile: the value of
SRDSIM_DEVICE_PCI and of SRDSIM_DEVICE_NAMES that put its EFA devices at the profile's addresses under the
profile's names, in the order the profile lists them, the number of NUMA nodes, the GPUs' PCI addresses
(space separated) and the number of EFA devices.

--pairs=N keeps the first N GPUs and the first N EFA devices of the profile, in its order, and drops the rest:
part of the machine, for a host too small to run every device of it (each open EFA device costs every rank
its endpoints' packet pools). Every form takes it, so all of a run's views keep the same devices.

--swap-efa-numa gives the EFA devices the NUMA nodes in the reverse order, for a control that the answer moves
with the layout; it fails when that leaves the layout as it was.
"""
import sys
import tomllib
from xml.sax.saxutils import quoteattr

CLASS = {"gpu": "0302", "efa": "0200"}


class Writer:
    def __init__(self):
        self.lines = []
        self.gp = 0

    def gp_index(self):
        self.gp += 1
        return self.gp

    def open(self, depth, attrs, close=False):
        a = " ".join(f"{k}={quoteattr(str(v))}" for k, v in attrs.items())
        self.lines.append("  " * depth + f"<object {a}{'/' if close else ''}>")

    def close(self, depth):
        self.lines.append("  " * depth + "</object>")


def bus_of(addr):
    """The bus number of a domain:bus or domain:bus:dev.fn address."""
    return int(addr.split(":")[1], 16)


def tree(devices):
    """The PCI tree below one NUMA node: {root: {bridge: {...}}}, with each device under the last bridge of its
    path in the key "": devices that the profile puts behind the same bridge share it."""
    t = {}
    for d in devices:
        node = t
        for b in d["path"]:
            node = node.setdefault(b, {})
        node.setdefault("", []).append(d)
    return t


def buses(node):
    """Every bus number below node: its devices' and its bridges'."""
    out = [bus_of(d["bus"]) for d in node.get("", [])]
    for k, v in node.items():
        if k:
            out += [bus_of(k)] + buses(v)
    return out


def emit(w, depth, node, level):
    """The bridges and devices of node, one object each, nested as the profile's paths nest them."""
    for b, below in ((k, v) for k, v in node.items() if k):
        under = buses(below)
        children = [bus_of(k) for k in below if k] + [bus_of(d["bus"]) for d in below.get("", [])]
        rng = f"{b.split(':')[0]}:[{min(children):02x}-{max(under):02x}]"
        if level == 0:
            w.open(depth, {"type": "Bridge", "gp_index": w.gp_index(), "bridge_type": "0-1", "depth": 0,
                           "bridge_pci": f"{b.split(':')[0]}:[{bus_of(b):02x}-{max(under):02x}]"})
        else:
            w.open(depth, {"type": "Bridge", "gp_index": w.gp_index(), "bridge_type": "1-1", "depth": level,
                           "bridge_pci": rng, "pci_busid": b, "pci_type": "0604 [1d0f:0200] [1d0f:0200] 00",
                           "pci_link_speed": "15.753846"})
        emit(w, depth + 1, below, level + 1)
        w.close(depth)
    for d in node.get("", []):
        ids = f"[{d['vendor']:04x}:{d['device']:04x}]"
        w.open(depth, {"type": "PCIDev", "gp_index": w.gp_index(), "pci_busid": d["bus"],
                       "pci_type": f"{CLASS[d['kind']]} {ids} {ids} 00", "pci_link_speed": "15.753846"},
               close=d["kind"] != "efa")
        if d["kind"] == "efa":
            w.open(depth + 1, {"type": "OSDev", "gp_index": w.gp_index(), "name": d["name"], "osdev_type": 3},
                   close=True)
            w.close(depth)


def load(profile, swap, pairs=None):
    p = tomllib.load(open(profile, "rb"))
    if pairs is not None:
        kept = {"gpu": 0, "efa": 0}
        devices = []
        for d in p["device"]:
            if kept[d["kind"]] < pairs:
                kept[d["kind"]] += 1
                devices.append(d)
        if min(kept.values()) < pairs:
            sys.exit(f"{profile}: --pairs={pairs}, but it has {kept['gpu']} GPUs and {kept['efa']} EFA devices to keep")
        p["device"] = devices
    if swap:
        efa = [d for d in p["device"] if d["kind"] == "efa"]
        numas = [d["numa"] for d in efa]
        if numas == numas[::-1]:
            sys.exit(f"{profile}: exchanging the EFA devices' NUMA nodes leaves {numas}: no control")
        for d, n in zip(efa, numas[::-1]):
            d["numa"] = n
    return p


def write(p):
    nodes = p["numa_nodes"]
    w = Writer()
    full = (1 << (2 * nodes)) - 1
    w.lines += ['<?xml version="1.0" encoding="UTF-8"?>', '<!DOCTYPE topology SYSTEM "hwloc2.dtd">',
                '<topology version="2.0">']
    w.open(1, {"type": "Machine", "os_index": 0, "cpuset": f"0x{full:08x}", "complete_cpuset": f"0x{full:08x}",
               "allowed_cpuset": f"0x{full:08x}", "nodeset": f"0x{(1 << nodes) - 1:08x}",
               "complete_nodeset": f"0x{(1 << nodes) - 1:08x}", "allowed_nodeset": f"0x{(1 << nodes) - 1:08x}",
               "gp_index": w.gp_index()})
    w.lines.append(f'    <info name="InstanceType" value={quoteattr(p["instance_type"])}/>')
    for n in range(nodes):
        cpus = f"0x{0b11 << (2 * n):08x}"
        node = f"0x{1 << n:08x}"
        common = {"cpuset": cpus, "complete_cpuset": cpus, "nodeset": node, "complete_nodeset": node}
        w.open(2, {"type": "Package", "os_index": n, **common, "gp_index": w.gp_index()})
        w.open(3, {"type": "NUMANode", "os_index": n, **common, "gp_index": w.gp_index(),
                   "local_memory": 1 << 40}, close=True)
        for c in range(2):
            pu = f"0x{1 << (2 * n + c):08x}"
            one = {"cpuset": pu, "complete_cpuset": pu, "nodeset": node, "complete_nodeset": node}
            w.open(3, {"type": "Core", "os_index": 2 * n + c, **one, "gp_index": w.gp_index()})
            w.open(4, {"type": "PU", "os_index": 2 * n + c, **one, "gp_index": w.gp_index()}, close=True)
            w.close(3)
        emit(w, 3, tree(d for d in p["device"] if d["numa"] == n), 0)
        w.close(2)
    w.close(1)
    w.lines.append("</topology>")
    return "\n".join(w.lines) + "\n"


def main(argv):
    args = argv[1:]
    swap = "--swap-efa-numa" in args
    pairs = next((int(a.split("=", 1)[1]) for a in args if a.startswith("--pairs=")), None)
    args = [a for a in args if a != "--swap-efa-numa" and not a.startswith("--pairs=")]
    if len(args) == 1:
        sys.stdout.write(write(load(args[0], swap, pairs)))
        return 0
    if len(args) == 2:
        p = load(args[1], swap, pairs)
        efa = [d for d in p["device"] if d["kind"] == "efa"]
        out = {"--device-pci": lambda: ",".join(d["bus"] for d in efa),
               "--device-names": lambda: ",".join(d["name"] for d in efa),
               "--numa-nodes": lambda: str(p["numa_nodes"]),
               "--gpus": lambda: " ".join(d["bus"] for d in p["device"] if d["kind"] == "gpu"),
               "--efa-count": lambda: str(len(efa))}.get(args[0])
        if out:
            print(out())
            return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
