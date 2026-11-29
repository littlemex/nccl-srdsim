#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the hwloc XML topology of a machine described in profiles/*.toml.

    tools/hwloc_xml.py PROFILE > topology.xml
    tools/hwloc_xml.py --device-pci PROFILE
    tools/hwloc_xml.py --device-names PROFILE
    tools/hwloc_xml.py --numa-nodes PROFILE

The first form writes what HWLOC_XMLFILE loads: one package and NUMA node per NUMA node of the profile,
and under each, the PCI roots and bridges the profile lists for that node's devices, each once, so that
devices the profile puts behind the same bridge share it, and every device below the last bridge of its path
(an EFA device with its rdmap OS device, a GPU with nothing below it). CPUs are two cores per package,
standing for however many the machine has: what this file is for is which devices share a NUMA node and
which bridges, not how many CPUs there are.

The other forms print what the device stand-in and a harness need to match the profile: the value of
SRDSIM_DEVICE_PCI and of SRDSIM_DEVICE_NAMES that put its EFA devices at the profile's addresses under the
profile's names, in the order the profile lists them, and the number of NUMA nodes.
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


def write(profile):
    p = tomllib.load(open(profile, "rb"))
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
    if len(argv) == 2:
        sys.stdout.write(write(argv[1]))
        return 0
    if len(argv) == 3 and argv[1] in ("--device-pci", "--device-names", "--numa-nodes"):
        p = tomllib.load(open(argv[2], "rb"))
        efa = [d for d in p["device"] if d["kind"] == "efa"]
        if argv[1] == "--numa-nodes":
            print(p["numa_nodes"])
        else:
            print(",".join(d["bus" if argv[1] == "--device-pci" else "name"] for d in efa))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
