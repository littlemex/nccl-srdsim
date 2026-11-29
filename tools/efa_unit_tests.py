#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Classify a run of libfabric's efa unit tests against the lists of expected failures and skips.

    tools/efa_unit_tests.py check RESULTS.xml STATUS EXPECTED SKIPS MANIFEST
    tools/efa_unit_tests.py no-device RESULTS.xml STATUS DEVICE_FREE
    tools/efa_unit_tests.py fails BASELINE.xml RESULTS.xml STATUS TEST

RESULTS.xml is what efa_unit_test writes (cmocka's JUnit output) and STATUS a file holding its exit status.
EXPECTED and SKIPS list, one per line, a test name and after it the reason it is expected to fail, or to be
skipped, on this stand-in; '#' starts a comment. MANIFEST is the C source that registers the tests
(prov/efa/test/efa_unit_tests.c), which says which tests a whole run has.

Every check first requires the run to be whole: the XML parses, no test appears twice, and the exit status
is the one cmocka gives for that many failures, not a crash or a timeout.

check fails when a test fails or is skipped that its list does not name, when a listed test passes or ends
in the other state, and when a test the manifest registers did not run: a list that names a test which now
passes no longer says why the rest fail. no-device is the negative control: it fails when a test passes that
DEVICE_FREE does not list as needing no device, or when none fails, so that a later green run is known to
come from the stand-in. fails is the mutation
control: it fails unless TEST passed in BASELINE.xml, the run on the stand-in as it is, and failed in
RESULTS.xml, on a stand-in built wrong on purpose, and no other test changed state between the two.
"""
import re
import sys
import xml.etree.ElementTree as ET


def results(path, status_path):
    """Each test's state and message, after checking the run is whole; exits 1 when it is not."""
    text = open(path, errors="replace").read()
    out, msgs = {}, {}
    docs = [d for d in re.split(r"(?=<\?xml)", text) if d.strip()]
    if not docs:
        sys.exit(f"{path}: no output")
    for doc in docs:
        try:
            root = ET.fromstring(doc)
        except ET.ParseError as e:
            print(f"{path}: the XML is cut short or broken ({e}): the run did not finish")
            sys.exit(1)
        for case in root.iter("testcase"):
            name = case.get("name")
            if name in out:
                print(f"{path}: {name} appears twice")
                sys.exit(1)
            fail = case.find("failure")
            if fail is None:
                fail = case.find("error")
            if case.find("skipped") is not None:
                out[name] = "skipped"
            elif fail is not None:
                out[name] = "failed"
                msgs[name] = (fail.get("message") or "") + (fail.text or "")
            else:
                out[name] = "passed"
    if not out:
        print(f"{path}: no test cases")
        sys.exit(1)
    status = int(open(status_path).read().strip())
    failed = sum(v == "failed" for v in out.values())
    # cmocka returns the number of failed tests; a signal or timeout(1) gives 124 and above
    if status >= 124 or status != failed % 256:
        print(f"{path}: exit status {status} with {failed} failed tests: the run crashed or timed out")
        sys.exit(1)
    return out, msgs


def listed(path):
    out = {}
    for n, line in enumerate(open(path), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, _, reason = line.partition(" ")
        if not reason.strip():
            sys.exit(f"{path}:{n}: {name} has no reason")
        out[name] = reason.strip()
    return out


def listed_names(path):
    return {l.split("#", 1)[0].strip() for l in open(path)} - {""}


def manifest(path):
    return set(re.findall(r"cmocka_unit_test(?:_setup_teardown)?\(\s*(\w+)", open(path).read()))


def counts(res):
    c = {"passed": 0, "failed": 0, "skipped": 0}
    for v in res.values():
        c[v] += 1
    return c


def check(res, exp, skips, registered, exp_path, skip_path):
    bad = 0
    for name, state in sorted(res.items()):
        want = "failed" if name in exp else "skipped" if name in skips else "passed"
        if state == want:
            continue
        bad = 1
        if want == "passed":
            print(f"UNEXPECTED {state.upper()} {name}")
        elif state == "passed":
            print(f"NOW PASSES {name} (remove it from {exp_path if want == 'failed' else skip_path})")
        else:
            print(f"NOW {state.upper()} {name}, listed as {want}")
    for name in sorted((set(exp) | set(skips) | registered) - set(res)):
        print(f"NOT RUN {name}")
        bad = 1
    return bad


def main(argv):
    if len(argv) == 7 and argv[1] == "check":
        res, _ = results(argv[2], argv[3])
        exp, skips = listed(argv[4]), listed(argv[5])
        c = counts(res)
        print(f"{len(res)} tests: {c['passed']} passed, {c['failed']} failed, {c['skipped']} skipped")
        bad = check(res, exp, skips, manifest(argv[6]), argv[4], argv[5])
        for name, reason in sorted(exp.items()):
            if res.get(name) == "failed":
                print(f"expected failure {name}: {reason}")
        return bad
    if len(argv) == 5 and argv[1] == "no-device":
        res, _ = results(argv[2], argv[3])
        free = listed_names(argv[4])
        c = counts(res)
        print(f"without the stand-in: {len(res)} tests, {c['passed']} passed ({len(free)} need no device), "
              f"{c['failed']} failed, {c['skipped']} skipped")
        extra = sorted(n for n, st in res.items() if st == "passed" and n not in free)
        for n in extra:
            print(f"PASSED WITHOUT A DEVICE {n}")
        if extra or not c["failed"]:
            print("tests that need a device passed without one: this host has one, or the control is broken")
            return 1
        return 0
    if len(argv) == 6 and argv[1] == "fails":
        base = {}
        for case in ET.parse(argv[2]).getroot().iter("testcase"):
            base[case.get("name")] = ("skipped" if case.find("skipped") is not None else
                                      "failed" if case.find("failure") is not None or case.find("error") is not None
                                      else "passed")
        res, msgs = results(argv[3], argv[4])
        test = argv[5]
        print(f"{test}: {base.get(test)} on the stand-in, {res.get(test)} on the mutant: {msgs.get(test, '').strip()[:200]}")
        others = sorted(n for n in res if n != test and base.get(n) != res[n])
        for n in others:
            print(f"  also changed: {n} {base.get(n)} -> {res[n]}")
        return 0 if base.get(test) == "passed" and res.get(test) == "failed" and not others else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
