#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compares the device stand-in's completion statuses with rdma-core's libefa.

    tools/libefa_contract.py RDMA_CORE_SRC

The stand-in writes completions as an EFA device does and reads them back as libefa does, from copies of
two pieces of rdma-core: the device's status codes (enum efa_io_comp_status, providers/efa/efa_io_defs.h),
copied as enum sd_status in src/device/device.h, and libefa's to_ibv_status (providers/efa/verbs.c), copied
in src/device/cq.c. Fails unless each copy has the same names, values and mapping as RDMA_CORE_SRC.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def enum(text, name):
    body = re.search(r"enum " + name + r"\s*\{(.*?)\};", text, re.S)
    if not body:
        sys.exit(f"no enum {name}")
    return {k: int(v) for k, v in re.findall(r"\b([A-Z][A-Z0-9_]*)\s*=\s*(\d+)", body.group(1))}


def switch(text, func):
    """The cases of func's switch, each case label mapped to what it returns."""
    m = re.search(r"\b" + func + r"\s*\([^)]*\)\s*\{(.*?)\n\}", text, re.S)
    if not m:
        sys.exit(f"no function {func}")
    out, pending = {}, []
    for tok in re.findall(r"case\s+(\w+)\s*:|default\s*:|return\s+(\w+)\s*;", m.group(1)):
        label, ret = tok
        if label:
            pending.append(label)
        elif ret:
            for p in pending:
                out[p] = ret
            pending = []
    return out


def efa_name(n):
    n = n.removeprefix("EFA_IO_COMP_STATUS_")
    return n.replace("LOCAL_ERROR_", "LOCAL_").replace("REMOTE_ERROR_", "REMOTE_")


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    rc = pathlib.Path(argv[1])
    theirs = enum((rc / "providers/efa/efa_io_defs.h").read_text(), "efa_io_comp_status")
    ours = enum((ROOT / "src/device/device.h").read_text(), "sd_status")
    t = {efa_name(k): v for k, v in theirs.items()}
    o = {k.removeprefix("SD_ST_"): v for k, v in ours.items()}
    bad = 0
    for name in sorted(set(t) | set(o), key=lambda n: t.get(n, o.get(n))):
        if t.get(name) != o.get(name):
            print(f"FAIL status {name}: libefa {t.get(name)}, stand-in {o.get(name)}")
            bad = 1
    tmap = {efa_name(k): v for k, v in switch((rc / "providers/efa/verbs.c").read_text(), "to_ibv_status").items()}
    omap = {k.removeprefix("SD_ST_"): v for k, v in switch((ROOT / "src/device/cq.c").read_text(), "to_ibv_status").items()}
    for name in sorted(set(tmap) | set(omap)):
        if tmap.get(name) != omap.get(name):
            print(f"FAIL to_ibv_status({name}): libefa {tmap.get(name)}, stand-in {omap.get(name)}")
            bad = 1
    if not t or not tmap:
        print("FAIL nothing was read from rdma-core")
        return 1
    if not bad:
        print(f"PASS the stand-in's {len(o)} device statuses and their mapping to ibv statuses are libefa's")
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv))
