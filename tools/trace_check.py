#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks a device stand-in trace against models/device/SrdDevice.tla.

    tools/trace_check.py TRACE TLA2TOOLS_JAR [--max-ops N] [--require KIND]... [--explain]
    tools/trace_check.py --ack-early TRACE EDITED

TRACE is what the stand-in wrote under SRDSIM_DEVICE_TRACE (the format is described in src/device/trace.c).
It is split by pair of sending and receiving QP; in each pair, reads (which the model does not have) and
operations that completed with an error are set aside, the rest are renumbered 1..N in the order they were
posted, and TLC replays the pair's events through SrdDeviceTrace. At most --max-ops operations of each pair
are checked (default 40), the first ones posted, because TLC's work grows with the operations in flight at
once. What was set aside is reported.

A pair passes when the whole of it is a behaviour of the model and every operation checked finished: its
transmit completion reached the sender's CQ (tx), and for a write with immediate data, its completion
reached the target's CQ too (rx). The model allows a trace to stop anywhere, so a trace cut short would
otherwise pass. The run passes when every pair passes, at least one operation was checked, and each KIND
given with --require (send or write) is among the operations checked.

With --explain, a pair that is not a behaviour of the model is replayed again on ever shorter prefixes to
find the first event the model does not allow, which is printed as "stuck at event K: ACTION of operation
ID" (ID as in the trace), so a test can tell which step was rejected.

--ack-early writes EDITED, a copy of TRACE in which the acknowledgement of the first write posted that travels as
several packets is moved to just before its last placement, its transmit completion left after it, so that only
the acknowledgement is out of place. It prints the line a check of EDITED with --explain must print for that
write, as a regular expression. It is the negative control of trace validation.

Exits 0 when the run passes, 1 when it does not, 2 on a malformed trace.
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
            print(f"{path}:{n}: not a trace line: {line.strip()}", file=sys.stderr)
            sys.exit(2)
        pairs[(f[1], f[2])].append((f[0], int(f[3]), f[4:]))
    return pairs


class Pair:
    """The events of one pair of QPs, as the model takes them, and what was set aside."""

    def __init__(self, events, max_ops):
        self.kind, self.packets, self.imm, failed, self.number = {}, {}, {}, set(), {}
        for a, op, rest in events:
            if a == "post":
                self.kind[op], self.packets[op], self.imm[op] = rest[0], int(rest[1]), rest[2] == "1"
            elif a in ("ack", "tx") and rest[0] != "0":
                failed.add(op)
        reads = [op for op in self.kind if self.kind[op] == "read"]
        rest = [op for op in self.kind if self.kind[op] != "read" and op not in failed]
        for op in rest[:max_ops]:
            self.number[op] = len(self.number) + 1
        self.set_aside = {"reads": len(reads), "failed": len(failed & set(self.kind)),
                          "beyond --max-ops": max(0, len(rest) - max_ops)}
        self.events = [(a, op, rest) for a, op, rest in events if op in self.number]
        self.trace = [f'[a |-> "place", o |-> {self.number[op]}, k |-> {int(rest[0])}]' if a == "place"
                      else f'[a |-> "{a}", o |-> {self.number[op]}, k |-> 0]' for a, op, rest in self.events]
        self.ops = sorted(self.number, key=self.number.get)

    def unfinished(self):
        """Operations checked whose completions the trace does not show."""
        seen = collections.defaultdict(set)
        for a, op, _ in self.events:
            seen[op].add(a)
        out = []
        for op in self.ops:
            if "tx" not in seen[op]:
                out.append(f"{op} has no transmit completion")
            elif self.kind[op] == "write" and self.imm[op] and "rx" not in seen[op]:
                out.append(f"{op} has no completion at the target")
        return out


def tla_fn(values):
    return " @@ ".join(f"{i} :> {v}" for i, v in enumerate(values, 1)) or "<<>>"


def replay(jar, pair, length):
    """True when the first length events are a behaviour of the model, False when not, None if TLC failed."""
    ops = pair.ops
    with tempfile.TemporaryDirectory() as d:
        for f in ("SrdDevice.tla", "SrdDeviceTrace.tla"):
            (pathlib.Path(d) / f).write_text((MODELS / f).read_text())
        (pathlib.Path(d) / "MC_Trace.tla").write_text(
            "---- MODULE MC_Trace ----\nEXTENDS SrdDeviceTrace, TLC\n"
            f"MCN == {len(ops)}\n"
            f"MCKind == {tla_fn([chr(34) + pair.kind[o] + chr(34) for o in ops])}\n"
            f"MCPackets == {tla_fn([pair.packets[o] for o in ops])}\n"
            f"MCImm == {tla_fn(['TRUE' if pair.imm[o] else 'FALSE' for o in ops])}\n"
            f"MCTrace == <<{', '.join(pair.trace[:length])}>>\n====\n")
        (pathlib.Path(d) / "MC_Trace.cfg").write_text(
            "CONSTANTS\n    N <- MCN\n    Kind <- MCKind\n    Packets <- MCPackets\n    Imm <- MCImm\n"
            "    Trace <- MCTrace\nSPECIFICATION TSpec\nINVARIANT NotDone\n")
        r = subprocess.run(["java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-deadlock", "-workers", "1",
                            "-metadir", d + "/meta", "-config", "MC_Trace.cfg", "MC_Trace"],
                           cwd=d, capture_output=True, text=True)
        out = r.stdout + r.stderr
    if "Invariant NotDone is violated" in out:
        return True
    if "No error has been found" in out:
        return False
    print(f"TLC failed:\n{out[-2000:]}", file=sys.stderr)
    return None


def stuck_at(jar, pair):
    """The index of the first event the model does not allow: the longest prefix it accepts, by bisection."""
    lo, hi = 0, len(pair.trace)	# the prefix of lo events is accepted, that of hi is not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ok = replay(jar, pair, mid)
        if ok is None:
            return None
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def check_pair(jar, name, pair, explain):
    if not pair.ops:
        return True, f"{name}: no sends or writes"
    ok = replay(jar, pair, len(pair.trace))
    if ok is None:
        return False, f"{name}: TLC failed"
    size = f"{len(pair.ops)} operations, {len(pair.trace)} events"
    if not ok:
        msg = f"{name}: {size}, NOT a behaviour of the model"
        if explain:
            k = stuck_at(jar, pair)
            if k is not None:
                a, op, _ = pair.events[k]
                msg += f"; stuck at event {k + 1}: {a} of operation {op}"
        return False, msg
    missing = pair.unfinished()
    if missing:
        return False, f"{name}: {size}, a behaviour of the model but unfinished: " + "; ".join(missing[:3])
    return True, f"{name}: {size}, a behaviour of the model"


def ack_early(path, out):
    """Moves one multi-packet write's acknowledgement before its last placement; the expected rejection."""
    lines = open(path).read().splitlines()
    f = [line.split() for line in lines]
    key = next((tuple(x[1:4]) for x in f if x and x[0] == "post" and x[4] == "write" and int(x[5]) > 1), None)
    if key is None:
        print(f"{path}: no write of several packets to edit", file=sys.stderr)
        return 2
    ack = next(i for i, x in enumerate(f) if x and x[0] == "ack" and tuple(x[1:4]) == key)
    last = max(i for i, x in enumerate(f) if x and x[0] == "place" and tuple(x[1:4]) == key)
    lines.insert(last, lines.pop(ack))
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"^FAIL {key[0]} -> {key[1]}: .*stuck at event [0-9]*: ack of operation {key[2]}$")
    return 0


def main(argv):
    if len(argv) == 4 and argv[1] == "--ack-early":
        return ack_early(argv[2], argv[3])
    args, max_ops, require, explain = [], 40, set(), False
    it = iter(argv[1:])
    for a in it:
        if a == "--max-ops":
            max_ops = int(next(it))
        elif a == "--require":
            require.add(next(it))
        elif a == "--explain":
            explain = True
        else:
            args.append(a)
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    trace, jar = args
    bad, checked, kinds = 0, 0, set()
    aside = collections.Counter()
    pairs = parse(trace)
    for (src, dst), events in sorted(pairs.items()):
        pair = Pair(events, max_ops)
        ok, msg = check_pair(jar, f"{src} -> {dst}", pair, explain)
        print(("PASS " if ok else "FAIL ") + msg)
        bad += not ok
        checked += len(pair.ops)
        kinds |= {pair.kind[o] for o in pair.ops}
        aside.update(pair.set_aside)
    print(f"{len(pairs)} QP pairs, {checked} operations checked, {bad} pairs failed; set aside: "
          + ", ".join(f"{v} {k}" for k, v in aside.items()))
    if not checked:
        print("FAIL no operation was checked")
        return 1
    if require - kinds:
        print(f"FAIL no {' or '.join(sorted(require - kinds))} operation was checked")
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
