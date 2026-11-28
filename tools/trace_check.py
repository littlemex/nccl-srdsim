#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks a device stand-in trace against models/device/SrdDevice.tla.

    tools/trace_check.py TRACE TLA2TOOLS_JAR [--max-ops N]

TRACE is what the stand-in wrote under SRDSIM_DEVICE_TRACE (the format is described in src/device/queue.c).
It is split by pair of sending and receiving QP; in each pair, reads (which the model does not have) and
operations that completed with an error are dropped, the rest are renumbered 1..N in the order they were
posted, and TLC replays the pair's events through SrdDeviceTrace. A pair passes when the whole of it is a
behaviour of the model. At most --max-ops operations of each pair are checked (default 40), the first ones
posted, because TLC's work grows with the operations in flight at once.

Exits 0 when every pair passes, 1 when one does not, 2 on a malformed trace.
"""
import collections
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ROOT / "models" / "device"


def parse(path):
    pairs = collections.defaultdict(list)
    for n, line in enumerate(open(path), 1):
        f = line.split()
        if not f:
            continue
        if f[0] not in ("post", "place", "match", "ack", "rx", "tx") or len(f) < 4:
            sys.exit(f"{path}:{n}: not a trace line: {line.strip()}")
        pairs[(f[1], f[2])].append((f[0], int(f[3]), f[4:]))
    return pairs


def renumber(events, max_ops):
    """The pair's events for the model: posted sends and writes that did not fail, numbered by post order."""
    kind, packets, imm, failed, number = {}, {}, {}, set(), {}
    for a, op, rest in events:
        if a == "post":
            kind[op], packets[op], imm[op] = rest[0], int(rest[1]), rest[2] == "1"
        elif a in ("ack", "tx") and rest[0] != "0":
            failed.add(op)
    for a, op, _ in events:
        if a == "post" and kind[op] != "read" and op not in failed and len(number) < max_ops:
            number[op] = len(number) + 1
    trace = []
    for a, op, rest in events:
        if op not in number:
            continue
        o = number[op]
        if a == "place":
            trace.append(f'[a |-> "place", o |-> {o}, k |-> {int(rest[0])}]')
        else:
            trace.append(f'[a |-> "{a}", o |-> {o}, k |-> 0]')
    ops = sorted(number, key=number.get)
    return ops, kind, packets, imm, trace


def tla_fn(values):
    return " @@ ".join(f"{i} :> {v}" for i, v in enumerate(values, 1)) or "<<>>"


def check_pair(jar, name, events, max_ops):
    ops, kind, packets, imm, trace = renumber(events, max_ops)
    if not ops:
        return True, f"{name}: no sends or writes"
    with tempfile.TemporaryDirectory() as d:
        for f in ("SrdDevice.tla", "SrdDeviceTrace.tla"):
            (pathlib.Path(d) / f).write_text((MODELS / f).read_text())
        (pathlib.Path(d) / "MC_Trace.tla").write_text(
            "---- MODULE MC_Trace ----\nEXTENDS SrdDeviceTrace, TLC\n"
            f"MCN == {len(ops)}\n"
            f"MCKind == {tla_fn([chr(34) + kind[o] + chr(34) for o in ops])}\n"
            f"MCPackets == {tla_fn([packets[o] for o in ops])}\n"
            f"MCImm == {tla_fn(['TRUE' if imm[o] else 'FALSE' for o in ops])}\n"
            f"MCTrace == <<{', '.join(trace)}>>\n====\n")
        (pathlib.Path(d) / "MC_Trace.cfg").write_text(
            "CONSTANTS\n    N <- MCN\n    Kind <- MCKind\n    Packets <- MCPackets\n    Imm <- MCImm\n"
            "    Trace <- MCTrace\nSPECIFICATION TSpec\nINVARIANT NotDone\n")
        r = subprocess.run(["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-deadlock", "-workers", "1",
                            "-metadir", d + "/meta", "-config", "MC_Trace.cfg", "MC_Trace"],
                           cwd=d, capture_output=True, text=True)
        out = r.stdout + r.stderr
    if "Invariant NotDone is violated" in out:
        return True, f"{name}: {len(ops)} operations, {len(trace)} events, a behaviour of the model"
    if "No error has been found" in out:
        return False, f"{name}: {len(ops)} operations, {len(trace)} events, NOT a behaviour of the model"
    return False, f"{name}: TLC failed:\n{out[-2000:]}"


def main(argv):
    if len(argv) not in (3, 5) or (len(argv) == 5 and argv[3] != "--max-ops"):
        print(__doc__, file=sys.stderr)
        return 2
    max_ops = int(argv[4]) if len(argv) == 5 else 40
    pairs = parse(argv[1])
    bad = 0
    for (src, dst), events in sorted(pairs.items()):
        ok, msg = check_pair(argv[2], f"{src} -> {dst}", events, max_ops)
        print(("PASS " if ok else "FAIL ") + msg)
        bad += not ok
    print(f"{len(pairs)} QP pairs, {bad} not a behaviour of the model")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
