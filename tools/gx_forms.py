#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The instruction forms the GPU execution engine knows: one row per form string, as the census spells it.

  gx_forms.py decode FORM...              prints the row each FORM decodes to
  gx_forms.py rows CENSUS... > TSV        the rows for every form the census files name, sorted
  gx_forms.py check TSV CENSUS...         the table is what `rows` makes of its own forms, and every form the
                                          census files name has a row; exit 6 (GX_E_UNKNOWN_FORM) listing those
                                          that have none
  gx_forms.py c TSV > forms.inc           the table as C initializers of struct gx_form (src/gpuexec/ptxdecode.h),
                                          sorted by form string for the decoder's binary search

A form string is an opcode and its modifiers, separated by dots. Each modifier is classified by its kind (type,
space, order, scope, vector, rounding, comparison, or a word the opcode defines), and a modifier this grammar does
not know is an error, so a new NCCL version that emits a new modifier stops here instead of decoding to the
nearest known form. The status of a row says what the engine does with it:
  exec    it runs the form
  trap    a module that uses it loads, and a thread that reaches it stops the launch with GX_E_UNKNOWN_FORM
  decode  it decodes the form, and a module that uses it is refused at load
"""
import re
import sys

TYPES = {"pred": 1, "b8": 8, "b16": 16, "b32": 32, "b64": 64, "b128": 128, "s8": 8, "s16": 16, "s32": 32,
         "s64": 64, "u8": 8, "u16": 16, "u32": 32, "u64": 64, "f16": 16, "f16x2": 32, "bf16": 16, "bf16x2": 32,
         "f32": 32, "f64": 64, "e4m3x2": 16, "e5m2x2": 16}
SPACES = {"global", "shared", "local", "param", "const"}
ORDERS = {"weak", "volatile", "relaxed", "acquire", "release", "acq_rel", "sc"}
SCOPES = {"cta", "cluster", "gpu", "sys"}
VECTORS = {"v2": 2, "v4": 4, "v8": 8}
ROUNDINGS = {"rn", "rz", "rm", "rp", "rni", "rzi", "rmi", "rpi"}
COMPARES = {"eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs", "equ", "neu", "ltu", "leu", "gtu", "geu",
            "num", "nan"}
# Words each opcode defines, beyond the kinds above. An opcode not listed takes none.
WORDS = {
    "add": set(), "sub": set(), "neg": set(), "and": set(), "or": set(), "xor": set(), "not": set(),
    "min": {"relu"}, "max": {"relu"}, "mul": {"hi", "lo", "wide"}, "mad": {"hi", "lo", "wide"},
    "div": {"full", "approx"}, "rem": set(), "fma": set(), "popc": set(), "clz": set(), "brev": set(),
    "bfind": {"shiftamt"}, "prmt": {"f4e", "b4e", "rc8", "ecl", "ecr", "rc16"}, "shf": {"l", "r", "wrap", "clamp"},
    "shl": set(), "shr": set(), "selp": set(), "setp": set(), "cvt": {"sat", "satfinite", "ftz", "relu"},
    "cvta": {"to"}, "mov": set(), "ld": set(), "st": set(), "bra": {"uni"}, "call": {"uni"}, "ret": {"uni"},
    "trap": set(), "bar": {"sync", "warp", "arrive", "red", "aligned"},
    "barrier": {"sync", "arrive", "red", "aligned", "or", "and", "popc"}, "vote": {"sync", "all", "any", "uni", "ballot"},
    "fence": {"proxy", "async"}, "membar": set(), "atom": {"add", "min", "max", "inc", "dec", "and", "or", "xor", "exch", "cas"},
    "red": {"add", "min", "max", "inc", "dec", "and", "or", "xor"},
    "multimem": {"ld_reduce", "st", "red", "add", "min", "max", "and", "or", "xor", "acc::f32"},
}
COLUMNS = ["form", "status", "op", "words", "types", "space", "order", "scope", "vec", "round", "cmp"]


def decode(form):
    parts = form.split(".")
    op = parts[0]
    if op not in WORDS:
        raise ValueError(f"{form}: opcode {op} is not in the grammar")
    row = {"form": form, "status": "decode", "op": op, "words": [], "types": [], "space": "", "order": "",
           "scope": "", "vec": "1", "round": "", "cmp": ""}
    for p in parts[1:]:
        if p in TYPES:
            row["types"].append(p)
        elif p in SPACES and not row["space"]:
            row["space"] = p
        elif p in ORDERS and not row["order"]:
            row["order"] = p
        elif p in SCOPES and not row["scope"]:
            row["scope"] = p
        elif p in VECTORS and row["vec"] == "1":
            row["vec"] = str(VECTORS[p])
        elif p in ROUNDINGS and not row["round"]:
            row["round"] = p
        elif op == "setp" and p in COMPARES and not row["cmp"]:
            row["cmp"] = p
        elif p in WORDS[op]:
            row["words"].append(p)
        else:
            raise ValueError(f"{form}: modifier {p} is not in the grammar of {op}")
    return row


def line(row):
    return "\t".join(",".join(row[c]) if isinstance(row[c], list) else row[c] for c in COLUMNS)


def census_forms(paths):
    forms = set()
    for path in paths:
        for l in open(path):
            m = re.match(r"form (\S+) \d+$", l)
            if m:
                forms.add(m[1])
    return forms


def read_table(path):
    rows = {}
    for l in open(path):
        if l.startswith("#") or not l.strip():
            continue
        f = l.rstrip("\n").split("\t")
        if len(f) != len(COLUMNS):
            raise ValueError(f"{path}: {l.strip()}: {len(f)} columns, not {len(COLUMNS)}")
        rows[f[0]] = f
    return rows


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 1
    cmd, args = argv[1], argv[2:]
    if cmd == "decode":
        for f in args:
            print(line(decode(f)))
        return 0
    if cmd == "rows":
        print("# " + "\t".join(COLUMNS))
        for f in sorted(census_forms(args)):
            print(line(decode(f)))
        return 0
    if cmd == "check":
        table = read_table(args[0])
        bad = 0
        for form, f in table.items():
            want = line(decode(form)).split("\t")
            got = f[:1] + ["decode"] + f[2:]
            if f[1] not in ("exec", "trap", "decode"):
                print(f"{form}: status {f[1]} is not exec, trap or decode"); bad = 1
            if got != want:
                print(f"{form}: the row is not what the grammar decodes it to: {line(decode(form))}"); bad = 1
        missing = sorted(census_forms(args[1:]) - set(table))
        for form in missing:
            print(f"{form}: no row (GX_E_UNKNOWN_FORM)")
        if missing:
            return 6
        if not bad:
            print(f"{len(table)} forms, every form of the census has a row")
        return bad
    if cmd == "c" and len(args) == 1:
        table = read_table(args[0])
        print("/* generated by tools/gx_forms.py c from forms.tsv; do not edit */")
        for form in sorted(table, key=lambda f: f.encode()):
            f = dict(zip(COLUMNS, table[form]))
            if f["status"] not in ("exec", "trap", "decode"):
                raise ValueError(f"{form}: status {f['status']} is not exec, trap or decode")
            strs = ", ".join('"%s"' % f[c] for c in ("form", "op", "words", "types", "space", "order", "scope",
                                                     "round", "cmp"))
            print("{ %s, GX_FS_%s, %d }," % (strs, f["status"].upper(), int(f["vec"])))
        return 0
    print(__doc__, file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except ValueError as e:
        print(e, file=sys.stderr)
        sys.exit(4)
