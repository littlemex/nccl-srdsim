#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
An independent count of what gx-index's census reports, for checking it: reads the closure gx-index printed
("function <kind> module <m> <name>" lines) and the modules' PTX (gx-index -x DIR), and counts the
instructions of each listed function's body and their forms (opcode with all its modifiers).

It reads differently from gx-index on purpose: by lines and regular expressions, not by tokens. Comments and
.loc lines are dropped, the body is split on ';', labels and scopes are stripped from the front of each piece,
and a piece that then starts with '.' is a directive. Prints "instructions N" then "form <form> <count>"
sorted, the same lines gx-index prints.

    ptx_census.py MODDIR CLOSURE
"""
import re
import sys

HEAD = re.compile(r"^[ \t]*(?:\.(?:visible|weak|extern)[ \t]+)?\.(entry|func)\b", re.M)
LABEL = re.compile(r"^[ \t\n]*[A-Za-z_$%][\w$]*[ \t]*:(?!:)")
BRACE = re.compile(r"[{}]")
GUARD = re.compile(r"^@!?%?[\w$]+\s+")


def bodies(text):
    """name -> body text of every function defined in a module."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    out = {}
    for m in HEAD.finditer(text):
        i = m.end()
        while text[i].isspace():
            i += 1
        if text[i] == "(":
            i = text.index(")", i) + 1
        name = re.match(r"\s*([\w$]+)", text[i:]).group(1)
        depth = 0
        while True:
            c = text[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif depth == 0 and c in "{;":
                break
            i += 1
        if text[i] == ";":
            continue
        start, depth = i + 1, 1
        for b in BRACE.finditer(text, start):
            depth += 1 if b.group() == "{" else -1
            if not depth:
                break
        else:
            sys.exit(f"ptx_census: the body of {name} has no closing brace")
        out[name] = text[start:b.start()]
    return out


def census(body, forms):
    body = "\n".join(line for line in body.split("\n") if not line.strip().startswith(".loc"))
    n = 0
    for piece in body.split(";"):
        while True:
            piece = piece.lstrip("{} \t\r\n")
            m = LABEL.match(piece)
            if not m:
                break
            piece = piece[m.end():]
        if not piece or piece.startswith("."):
            continue
        piece = GUARD.sub("", piece)
        op = re.match(r"[^\s(]+", piece).group(0)
        forms[op] = forms.get(op, 0) + 1
        n += 1
    return n


def main():
    moddir, closure = sys.argv[1], sys.argv[2]
    modules = {}
    forms = {}
    total = 0
    for kind, mod, name in re.findall(r"^function (entry|func) module (\d+) (\S+)$", open(closure).read(), re.M):
        if mod not in modules:
            modules[mod] = bodies(open(f"{moddir}/{mod}.ptx").read())
        if name not in modules[mod]:
            sys.exit(f"ptx_census: {name} has no body in module {mod}")
        total += census(modules[mod][name], forms)
    print(f"instructions {total}")
    for f in sorted(forms, key=lambda s: s.encode()):
        print(f"form {f} {forms[f]}")


main()
