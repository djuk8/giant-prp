#!/usr/bin/env python3
# lint_barriers.py - the twin runs the phases of a block one after the other, so it cannot see a missing barrier.
# This reads the kernel text and checks, in every kernel and in every macro that is used by one, that each block of
# thread work (TFOR { ... }) is followed by TSYNC, except the last one of a kernel (nothing in the block reads what it wrote).
import re, sys
t = open(sys.argv[1] if len(sys.argv) > 1 else "ntt_kernels.inc").read()
t = re.sub(r"\\\n", " ", t)
def blocks(body):
    out = []; i = 0
    while True:
        i = body.find("TFOR", i)
        if i < 0: return out
        j = body.index("{", i); d = 0; k = j
        while True:
            if body[k] == "{": d += 1
            elif body[k] == "}":
                d -= 1
                if d == 0: break
            k += 1
        rest = body[k + 1:].lstrip()
        out.append((body[i:i + 60].replace("\n", " "), rest.startswith("TSYNC"), "TFOR" in body[k + 1:] or "STRIP_" in body[k + 1:]))
        i = k + 1
bad = 0; n = 0
for mm in re.finditer(r"#define (STRIP_FWD|STRIP_INV)\(SI\)(.*)", t):
    for head, sync, more in blocks(mm.group(2)):
        n += 1
        if not sync: bad += 1; print(f"macro {mm.group(1)}: no barrier after: {head}")
for mm in re.finditer(r"__global__ void (\w+)\(", t):
    i = t.index("{", mm.end()); d = 0; k = i
    while True:
        if t[k] == "{": d += 1
        elif t[k] == "}":
            d -= 1
            if d == 0: break
        k += 1
    body = t[i:k + 1]; bl = blocks(body)
    for idx, (head, sync, more) in enumerate(bl):
        n += 1
        if not sync and more: bad += 1; print(f"kernel {mm.group(1)}: no barrier after a block that is not the last: {head}")
    last = bl[-1] if bl else None
    print(f"kernel {mm.group(1):8s}: {len(bl)} blocks of thread work, " + ("the last one without a barrier (it only writes to the card's memory)" if last and not last[1] else "a barrier after each"))
print("LINT BARRIERS:", "FAIL" if bad else "PASS", f"({n} blocks looked at)")
sys.exit(1 if bad else 0)
