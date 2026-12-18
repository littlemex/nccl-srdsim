#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks the device stand-in's contract on the event logs it wrote under SRDSIM_DEVICE_EVENTS.

    tools/device_monitor.py [--require-ack] [--require-queued-destroy] [--require-drained-destroy] LOG...

Each LOG is a file of JSON objects, one per line, as src/device/trace.c describes. The lines of one context are
in the order its steps happened; lines of different processes or contexts are not ordered against each other,
and nothing here relies on that. The contract:

  1. Every operation the device accepted ends exactly once: completed, its completion in the send CQ, or
     dropped without one, for a reason the stand-in names. An operation that never ends is reported with
     what was last seen of its QP, which is what names the stuck operation in a hang.
  2. The target acknowledges an operation without waiting for the host to see it: for every receive
     completion it pushes (visible), the acknowledgement of that operation left before it, or was queued for
     a full destination before it (deferred).
  3. Nothing completes at a QP after the QP's destroy: an operation accepted before its QP was destroyed may
     be dropped, but not completed, once the destroy has begun. The destroy's event marks the point after the
     device has taken the frames that had already reached the QP, as a real device takes a packet when it
     arrives: an acknowledgement that arrived before the destroy completes its operation before that event,
     and the event's "drained" counts such completions.

A run with no logs, no lines, or no accepted operation fails: a monitor that saw nothing proved nothing. With
--require-ack, a run in which no target pushed a receive completion fails too, for a check of rule 2 that
must have something to check. With --require-queued-destroy, a run in which no QP was destroyed while ops of
its were still queued fails, for the same reason about rule 1 at a destroy. With --require-drained-destroy, a
run in which no destroy completed an operation from a frame already queued on the QP's socket fails, for the
same reason about rule 3.

Exits 0 when the contract holds, 1 when it does not, 2 on a malformed log.
"""
import collections
import json
import sys


def load(paths):
    events = []
    for path in paths:
        try:
            with open(path) as f:
                for n, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError as err:
                        print(f"{path}:{n}: not JSON: {err}")
                        sys.exit(2)
                    if "pid" not in e or "ev" not in e:
                        print(f"{path}:{n}: an event without pid or ev")
                        sys.exit(2)
                    events.append(e)
        except FileNotFoundError:
            print(f"FAIL no event log at {path}: the stand-in wrote nothing there")
            sys.exit(1)
    return events


def check(events, require_ack=False, require_queued_destroy=False, require_drained_destroy=False):
    """The violations, as lines, and a one-line summary of what was checked."""
    bad = []
    accepted = {}                    # (pid, dev, op) -> (qpn, kind, index)
    ends = collections.defaultdict(list)
    destroyed = {}                   # (pid, dev, qpn) -> index of its latest destroy
    acked = set()                    # (pid, dev, qpn, from, op) whose placing acknowledgement left or was deferred
    last_seen = {}                   # (pid, dev, qpn) -> the last event at that QP
    visible = 0
    queued_at_destroy = 0
    drained_at_destroy = 0
    for i, e in enumerate(events):
        pid, ev = e["pid"], e["ev"]
        if "dev" in e and "qpn" in e:
            last_seen[(pid, e["dev"], e["qpn"])] = e
        if ev == "accept":
            key = (pid, e["dev"], e["op"])
            if key in accepted:
                bad.append(f"op {e['op']} of pid {pid} dev {e['dev']} accepted twice")
            accepted[key] = (e["qpn"], e.get("kind", "?"), i)
        elif ev == "end":
            key = (pid, e["dev"], e["op"])
            ends[key].append(e)
            if key not in accepted:
                bad.append(f"op {e['op']} of pid {pid} dev {e['dev']} ended but was never accepted")
            elif e.get("how") == "completed":
                qp = (pid, e["dev"], accepted[key][0])
                if qp in destroyed and accepted[key][2] < destroyed[qp] < i:
                    bad.append(f"op {e['op']} of pid {pid} completed at QP {e['dev']}:{accepted[key][0]} "
                               "after that QP's destroy")
            elif e.get("how") != "dropped" or not e.get("why"):
                bad.append(f"op {e['op']} of pid {pid} ended neither completed nor dropped for a reason: {e}")
        elif ev == "destroy":
            destroyed[(pid, e["dev"], e["qpn"])] = i
            queued_at_destroy += e.get("queued", 0)
            drained_at_destroy += e.get("drained", 0)
        elif ev == "ack" and not e.get("st"):
            # an acknowledgement with a status (an RNR answer) did not place the operation
            acked.add((pid, e["dev"], e["qpn"], e["from"], e["op"]))
        elif ev == "visible":
            visible += 1
            if (pid, e["dev"], e["qpn"], e["from"], e["op"]) not in acked:
                bad.append(f"QP {e['dev']}:{e['qpn']} of pid {pid} pushed the receive completion of op {e['op']} "
                           f"from {e['from']} before it acknowledged it")
    for key, es in ends.items():
        if len(es) > 1:
            bad.append(f"op {key[2]} of pid {key[0]} dev {key[1]} ended {len(es)} times: "
                       + ", ".join(x.get("how", "?") + (f" ({x['why']})" if x.get("why") else "") for x in es))
    open_ops = [(k, v) for k, v in accepted.items() if k not in ends]
    for (pid, dev, op), (qpn, kind, _) in open_ops[:20]:
        last = last_seen.get((pid, dev, qpn))
        bad.append(f"op {op} ({kind}) of pid {pid} at QP {dev}:{qpn} never ended; last seen at that QP: "
                   + json.dumps(last, separators=(",", ":")))
    if len(open_ops) > 20:
        bad.append(f"... and {len(open_ops) - 20} more ops that never ended")
    if not accepted:
        bad.append("no operation was accepted: the log proves nothing")
    if require_ack and not visible:
        bad.append("no receive completion was pushed, so the acknowledgement rule was not exercised")
    if require_queued_destroy and not queued_at_destroy:
        bad.append("no QP was destroyed with ops still queued, so the rule at a destroy was not exercised")
    if require_drained_destroy and not drained_at_destroy:
        bad.append("no destroy completed an op from a frame already queued on its QP's socket, so the order of "
                   "a destroy and its drain was not exercised")
    whys = collections.Counter(es[0].get("why") or "completed" for es in ends.values())
    summary = (f"{len(accepted)} ops from {len({k[0] for k in accepted})} processes, "
               f"{visible} receive completions, {queued_at_destroy} ops queued at a destroy, "
               f"{drained_at_destroy} completed by a destroy's drain; ends: "
               + ", ".join(f"{n} {w}" for w, n in sorted(whys.items())))
    return bad, summary


def main(argv):
    flags = {"--require-ack", "--require-queued-destroy", "--require-drained-destroy"}
    unknown = [a for a in argv[1:] if a.startswith("--") and a not in flags]
    if unknown:
        print(f"unknown option {unknown[0]}", file=sys.stderr)
        return 2
    paths = [a for a in argv[1:] if a not in flags]
    if not paths:
        print("FAIL no event log was given: the monitor checked nothing")
        return 1
    events = load(paths)
    if not events:
        print("FAIL the event logs are empty: the stand-in wrote no events")
        return 1
    bad, summary = check(events, "--require-ack" in argv, "--require-queued-destroy" in argv,
                         "--require-drained-destroy" in argv)
    if bad:
        print(f"FAIL the device contract does not hold ({len(bad)} violations; {summary})")
        for b in bad[:40]:
            print("  " + b)
        return 1
    print(f"PASS the device contract holds: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
