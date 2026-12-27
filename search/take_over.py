#!/usr/bin/env python3
# take_over.py - put a deeper survivor list of the SAME window into a running window (the workers read surv.txt anew at
# every batch). usage: take_over.py WINDOW_DIR LIST (for example ~/giant_w3 ~/giant_v06/w3_e13)
#  Nothing is changed unless every check holds: the list's centre is the window's centre, character for character; its
#  depth B is above the window's present depth; it is sorted, holds no 0 and as many offsets as the sieve's own notes
#  say ("after B: n"); it is a part of the window's present list, smaller than it, at least half of it and as wide; and
#  every offset that tested PRP in this window is still in it (a sieve never removes a prime).
#  Then the present list is kept as surv_before_<B>.txt, surv.txt is replaced in one step and FROM.txt gets the depth.
#  Prints one line, "taken: ..." or "refused: ...". Exit code 0 only when the list was taken.
import sys, os, re, time
W, L = sys.argv[1], sys.argv[2]
def refuse(why): print("refused: " + why); sys.exit(1)
try:
    info = open(L + ".info").read(); note = open(L + "_sieve.txt").read()
    mB = re.search(r" B=(\d+)", info); mN = re.search(r"after B: (\d+)", note)
    if not mB or not mN: refuse("the sieve's notes are not complete")
    B = int(mB.group(1)); want = int(mN.group(1))
    if open(L + ".M.hex").read().strip() != open(os.path.join(W, "M.hex")).read().strip(): refuse("another centre")
    fr = os.path.join(W, "FROM.txt"); lines = open(fr).read().split("\n") if os.path.exists(fr) else []
    depth = next((int(float(l.split()[1])) for l in lines if l.startswith("depth ")), 10 ** 12)
    if B <= depth: refuse(f"not deeper (the list {B}, the window {depth})")
    new_txt = open(L + ".surv").read(); new = [int(x) for x in new_txt.split()]
    old_txt = open(os.path.join(W, "surv.txt")).read(); old = [int(x) for x in old_txt.split()]
    if len(new) != want: refuse(f"the list holds {len(new)} offsets, the sieve's notes say {want}")
    if not new or 0 in new or any(a >= b for a, b in zip(new, new[1:])): refuse("the list is empty, holds 0 or is not sorted")
    so = set(old); sn = set(new)
    if not sn <= so: refuse("the list holds offsets that the window's list does not hold")
    if len(new) >= len(old) or 2 * len(new) < len(old): refuse(f"{len(new)} of {len(old)} offsets: not a deeper list of this window")
    if new[0] > 0.99 * old[0] or new[-1] < 0.99 * old[-1]: refuse(f"the list ends at {new[0]} and {new[-1]}, the window's list at {old[0]} and {old[-1]}: another width")
    for line in open(os.path.join(W, "ledger.csv")):
        a = line.split(",")
        if len(a) >= 2 and a[1] == "PRP" and a[0].lstrip("-").isdigit() and int(a[0]) in so and int(a[0]) not in sn:
            refuse(f"the list has lost the offset {a[0]}, which tested PRP here: THE SIEVE OF THIS LIST MUST BE LOOKED AT")
except (OSError, ValueError) as e: refuse(f"cannot read ({e})")
keep = os.path.join(W, f"surv_before_{B}.txt")
if not os.path.exists(keep): open(keep, "w").write(old_txt)
tmp = os.path.join(W, "surv.new"); f = open(tmp, "w"); f.write(new_txt); f.flush(); os.fsync(f.fileno()); f.close(); os.replace(tmp, os.path.join(W, "surv.txt"))
lines = [l for l in lines if l and not l.startswith("depth ")] + [f"depth {B}", f"deeper {os.path.basename(L)} taken {time.strftime('%d %b %H:%M', time.gmtime())} UTC: {len(new)} of {len(old)} survivors"]
open(fr, "w").write("\n".join(lines) + "\n")
print(f"taken: the deeper list {os.path.basename(L)} (sieved to {B}): {len(new)} of {len(old)} survivors stay")
