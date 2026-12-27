#!/usr/bin/env python3
# chance_now.py - one line on a running window: are its ends known, and the chance that its gap still passes the target.
#  usage: chance_now.py WINDOW_DIR [B = depth of the sieve of its list, default 1e12]
#  Reads surv.txt, ledger.csv, target.txt and M.hex of the window. Changes nothing, takes no lock.
#  An end = the first probable prime of a side with every nearer survivor tested (as window.py has it).
#  With ONE end known at distance a, the gap passes the target T only if the other side has no prime up to T - a.
#  The chance of that is (1 - q)^n: n = the survivors of that side up to T - a that are not tested yet, q = the share of
#  primes among the survivors of a sieve to B, e^gamma ln B / ln N (one in 29,438 at 629,168 digits and B = 1e12).
#  Prints one of:
#  none: no end is known yet
#  both: both ends are known, or a probable prime sits on each side (the window ends by itself)
#  one SIDE END NEED CHANCE: SIDE = left or right (the side of the known end), END = its offset, NEED = n as above,
#  CHANCE = a number from 0 to 1
import sys, os, math
d = sys.argv[1]; B = float(sys.argv[2]) if len(sys.argv) > 2 else 1e12
surv = [int(x) for x in open(os.path.join(d, "surv.txt")).read().split()]
T = int(open(os.path.join(d, "target.txt")).read())
lnN = len(open(os.path.join(d, "M.hex")).read().strip()) * 4 * math.log(2); q = 1.7810724179901979 * math.log(B) / lnN
led = {}
for line in open(os.path.join(d, "ledger.csv")):
    a = line.rstrip("\n").split(",")
    if len(a) >= 8 and a[0].lstrip("-").isdigit() and line.endswith("\n"): led[int(a[0])] = a[1]  # whole lines only
right = sorted(j for j in surv if j > 0); left = sorted((j for j in surv if j < 0), key=lambda j: -j)
def state(offs):  # (the end or None, is there a probable prime anywhere on this side)
    for i, j in enumerate(offs):
        if led.get(j) == "PRP": return (j if all(k in led for k in offs[:i]) else None), True
    return None, False
er, pr = state(right); el, pl = state(left)
if (er is not None and el is not None) or (pr and pl): print("both"); sys.exit()
if er is None and el is None: print("none"); sys.exit()
if er is not None: side, end, other, bar = "right", er, left, T - er  # the left side must hold no prime down to -(T - er)
else: side, end, other, bar = "left", el, right, T + el  # el < 0: the right side must hold no prime up to T + el
n = sum(1 for j in other if abs(j) <= bar and j not in led)
print(f"one {side} {end} {n} {(1 - q) ** n:.6f}")
