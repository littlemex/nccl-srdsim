#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the hwloc XML topology of a machine described in profiles/*.toml.

    tools/hwloc_xml.py PROFILE > topology.xml
    tools/hwloc_xml.py --device-pci PROFILE
    tools/hwloc_xml.py --device-names PROFILE
    tools/hwloc_xml.py --numa-nodes PROFILE

The first form writes what HWLOC_XMLFILE loads: one package and NUMA node per NUMA node of the profile,
and under each, one PCI root per device of that node with the bridges the profile lists, the device last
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
        for d in (d for d in p["device"] if d["numa"] == n):
            root, bridges = d["path"][0], d["path"][1:]
            dev_bus = bus_of(d["bus"])
            depth = 3
            w.open(depth, {"type": "Bridge", "gp_index": w.gp_index(), "bridge_type": "0-1", "depth": 0,
                           "bridge_pci": f"{root.split(':')[0]}:[{bus_of(root):02x}-{dev_bus:02x}]"})
            for i, b in enumerate(bridges):
                secondary = bus_of(bridges[i + 1]) if i + 1 < len(bridges) else dev_bus
                depth += 1
                w.open(depth, {"type": "Bridge", "gp_index": w.gp_index(), "bridge_type": "1-1", "depth": i + 1,
                               "bridge_pci": f"{b.split(':')[0]}:[{secondary:02x}-{dev_bus:02x}]",
                               "pci_busid": b, "pci_type": "0604 [1d0f:0200] [1d0f:0200] 00",
                               "pci_link_speed": "15.753846"})
            depth += 1
            ids = f"[{d['vendor']:04x}:{d['device']:04x}]"
            w.open(depth, {"type": "PCIDev", "gp_index": w.gp_index(), "pci_busid": d["bus"],
                           "pci_type": f"{CLASS[d['kind']]} {ids} {ids} 00", "pci_link_speed": "15.753846"},
                   close=d["kind"] != "efa")
            if d["kind"] == "efa":
                w.open(depth + 1, {"type": "OSDev", "gp_index": w.gp_index(), "name": d["name"],
                                   "osdev_type": 3}, close=True)
                w.close(depth)
            while depth > 3:
                depth -= 1
                w.close(depth)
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
