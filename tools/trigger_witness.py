#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What the device did in one run of tests/device/trigger_lost.c, from its event log (SRDSIM_DEVICE_EVENTS).

    trigger_witness.py MODE EVENTS SENDER_PID TARGET_PID

close: the sender's first send (the trigger) was delivered to a receive of the target's QP before that QP's
destroy, and the target sent nothing (no handshake). read: the trigger was delivered and the target sent at least
one message back. Prints one line; exits 0 when it holds, 1 when it does not, 2 on bad input.
"""
import json
import sys


def main(argv):
    if len(argv) != 5 or argv[1] not in ("close", "read"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, path, sender, target = argv[1], argv[2], int(argv[3]), int(argv[4])
    ev = [json.loads(l) for l in open(path) if l.strip()]
    sends = [i for i, e in enumerate(ev) if e["pid"] == sender and e["ev"] == "accept" and e.get("kind") == "send"]
    if not sends:
        print("the sender posted no send, so no trigger was sent")
        return 1
    trig = ev[sends[0]]["op"]
    seen = [i for i, e in enumerate(ev) if e["pid"] == target and e["ev"] == "visible" and e.get("op") == trig]
    destroys = [i for i, e in enumerate(ev) if e["pid"] == target and e["ev"] == "destroy"]
    replies = [e for e in ev if e["pid"] == target and e["ev"] == "accept" and e.get("kind") == "send"]
    if not seen:
        print("the trigger never reached a receive of the target")
        return 1
    if mode == "close":
        if not destroys or destroys[0] < seen[0]:
            print("the target's QP was destroyed before the trigger reached it, or not at all")
            return 1
        if replies:
            print("the target sent %d messages, so the trigger was answered" % len(replies))
            return 1
        print("the trigger reached the target's receive queue, the target's QP was destroyed after it, and the target sent nothing")
        return 0
    if not replies:
        print("the target read its CQ and still sent nothing back")
        return 1
    print("the trigger reached the target and the target sent %d messages back" % len(replies))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
