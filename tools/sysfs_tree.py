#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the part of /sys that a machine described in profiles/*.toml has and a runner does not.

    tools/sysfs_tree.py [--pairs=N] PROFILE DIR

--pairs=N keeps part of the machine, as tools/hwloc_xml.py --pairs=N does.

DIR gets, laid out as Linux lays out /sys:

  devices/pci<domain:bus>/<bridge>/.../<device>/   one directory per PCI root, bridge and device of the
                                                   profile, nested as the profile's paths nest them, with
                                                   vendor, device, class, numa_node and the PCIe link files
  bus/pci/devices/<address>                        a link to each bridge's and device's directory
  class/pci_bus/<domain:bus>                       a link to <parent>/pci_bus/<domain:bus>, so that
                                                   class/pci_bus/<bus>/../../<address> is that device
  <EFA device>/infiniband/<name>/node_guid         the RDMA device of each EFA device, and
  class/infiniband/<name>                          a link to it, as the EFA driver makes them
  devices/virtual/dmi/id/product_name              the profile's instance type
  srdsim-host-tree                                 written last: the tree is whole

src/topo/sysfs_view.c shows this tree to a process in place of those parts of /sys. (The device stand-in
keeps a tree of its own below SYSFS_PATH for rdma-core's reads; this one is for the components that read
/sys by absolute path.)

node_guid is written as the EFA driver writes it, four groups of four hex digits. aws-ofi-nccl's
platform-aws.cpp takes bits 7..0 as the PCI function, 15..8 as the bus, 23..16 as the domain and 63..32 as
the low bytes of the function's MAC address. A profile records no MAC, so those bytes are the device's
position among the profile's EFA devices, counting from 1: unique on the machine, as a MAC is.

The link speed and width are not in the profiles: every device and bridge gets 32.0 GT/s and x16, which is
PCIe Gen5 x16, what a B200 and its switch ports negotiate (assumed, not read off a machine).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hwloc_xml import load  # noqa: E402

MARKER = "srdsim-host-tree"
SPEED, WIDTH = "32.0 GT/s PCIe", "16"
CLASS = {"gpu": "0x030200", "efa": "0x020000", "bridge": "0x060400"}


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text + "\n")


def link(target, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.lexists(path):
        os.symlink(os.path.relpath(target, os.path.dirname(path)), path)


def bus(addr):
    """domain:bus of a domain:bus or domain:bus:dev.fn address."""
    return ":".join(addr.split(":")[:2])


def node(root, d, kind, vendor, device, numa, parent):
    """One bridge's or device's directory below parent, with the links that find it."""
    os.makedirs(d, exist_ok=True)
    put(f"{d}/vendor", f"0x{vendor:04x}")
    put(f"{d}/device", f"0x{device:04x}")
    put(f"{d}/class", CLASS[kind])
    put(f"{d}/numa_node", str(numa))
    for p in ("max_link_speed", "current_link_speed"):
        put(f"{d}/{p}", SPEED)
    for p in ("max_link_width", "current_link_width"):
        put(f"{d}/{p}", WIDTH)
    addr = os.path.basename(d)
    link(d, f"{root}/bus/pci/devices/{addr}")
    os.makedirs(f"{parent}/pci_bus/{bus(addr)}", exist_ok=True)
    link(f"{parent}/pci_bus/{bus(addr)}", f"{root}/class/pci_bus/{bus(addr)}")


def write(p, root):
    if os.path.exists(f"{root}/{MARKER}"):
        sys.exit(f"{root} already holds a tree")
    for dev in p["device"]:
        top = f"{root}/devices/pci{dev['path'][0]}"
        os.makedirs(f"{top}/pci_bus/{dev['path'][0]}", exist_ok=True)
        link(f"{top}/pci_bus/{dev['path'][0]}", f"{root}/class/pci_bus/{dev['path'][0]}")
        parent = top
        for b in dev["path"][1:]:
            d = f"{parent}/{b}"
            node(root, d, "bridge", 0x1d0f, 0x0200, dev["numa"], parent)
            parent = d
        node(root, f"{parent}/{dev['bus']}", dev["kind"], dev["vendor"], dev["device"], dev["numa"], parent)
    for i, dev in enumerate((d for d in p["device"] if d["kind"] == "efa"), 1):
        d = f"{root}/devices/pci{dev['path'][0]}/" + "/".join(dev["path"][1:] + [dev["bus"]])
        dom, b, df = dev["bus"].split(":")
        g = (i << 32) | ((int(dom, 16) & 0xff) << 16) | (int(b, 16) << 8) | int(df.split(".")[1], 16)
        put(f"{d}/infiniband/{dev['name']}/node_guid",
            ":".join(f"{(g >> s) & 0xffff:04x}" for s in (48, 32, 16, 0)))
        link(f"{d}/infiniband/{dev['name']}", f"{root}/class/infiniband/{dev['name']}")
        os.symlink(os.path.relpath(d, f"{d}/infiniband/{dev['name']}"), f"{d}/infiniband/{dev['name']}/device")
    put(f"{root}/devices/virtual/dmi/id/product_name", p["instance_type"])
    # on EC2 the instance's ID; one no instance has (assumed: the plugin reads it, and a test does not rely on it)
    put(f"{root}/devices/virtual/dmi/id/board_asset_tag", "i-00000000000000000")
    put(f"{root}/{MARKER}", "")


def main(argv):
    pairs = next((int(a.split("=", 1)[1]) for a in argv[1:] if a.startswith("--pairs=")), None)
    args = [a for a in argv[1:] if not a.startswith("--pairs=")]
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    write(load(args[0], False, pairs), args[1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
