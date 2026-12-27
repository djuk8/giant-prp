#!/usr/bin/env python3
# price_window.py - what a record costs in tests, from the REAL survivor list of a window (2026-12-24).
# Model: every survivor of the sieve to B is prime with probability p = e^gamma ln B / ln N, independently. The gap around
# the centre runs from the first prime on the left (distance jl) to the first prime on the right (jr); it is a record if
# jl + jr >= T. Finding both ends costs KL + KR tests whatever the order; what a policy can save is the tests it does NOT
# do when it gives a window up early. Two policies, each with its best give-up rule (V = tests per record, fixed point):
#   R  right side first to its prime, then the left side only if the chance that it is clear to T - jr is worth it
#   D  both sides together by distance to the first prime (distance d, side A), then the other side only if the chance
#      that it is clear from d to T - d is worth it. A prime close to the centre on EITHER side is found cheaply.
# The chance of a record per window (no giving up) is printed too: an independent recount of the cover search's figure.
# usage: price_window.py --surv W/surv.txt [--T 16045848] [--bits 2090050] [--B 1e10] [--ms 0.0546,0.02] [--cards 8] [--deep 1e12]
import sys, math, argparse, bisect
ap = argparse.ArgumentParser(); ap.add_argument("--surv", required=True); ap.add_argument("--T", type=int, default=16045848)
ap.add_argument("--bits", type=int, default=2090050); ap.add_argument("--B", type=float, default=1e10); ap.add_argument("--p", type=float, default=0.0)
ap.add_argument("--ms", default="0.176,0.0546,0.02"); ap.add_argument("--cards", type=int, default=8); ap.add_argument("--deep", type=float, default=1e12)
a = ap.parse_args()
js = [int(x) for x in open(a.surv).read().split()]
R = sorted(j for j in js if j > 0); L = sorted(-j for j in js if j < 0); T = a.T
p = a.p or 1.7810724179901979 * math.log(a.B) / (a.bits * math.log(2.0)); q = 1.0 - p; lq = math.log(q)
def price(policy):
    # events: (probability that this survivor is the first prime of phase 1, tests spent so far, chance s that the rest
    # comes out as a record, expected tests e of phase 2 if it is tried)
    ev = []
    if policy == "R":
        for i, r in enumerate(R):
            need = bisect.bisect_left(L, T - r) if r < T else 0
            ev.append((p * math.exp(lq * i), i + 1, math.exp(lq * need), (1.0 - math.exp(lq * len(L))) / p))
        ev.append((math.exp(lq * len(R)), len(R), 1.0, (1.0 - math.exp(lq * len(L))) / p))        # no prime in the whole right list: a gap longer than the list
    else:
        M = sorted([(r, 0) for r in R] + [(l, 1) for l in L]); cnt = [0, 0]; side = (R, L)
        for t, (d, s_) in enumerate(M):
            B_ = side[1 - s_]; done = cnt[1 - s_]; need = bisect.bisect_left(B_, T - d) if d < T else 0
            ev.append((p * math.exp(lq * t), t + 1, math.exp(lq * max(0, need - done)), (1.0 - math.exp(lq * (len(B_) - done))) / p)); cnt[s_] += 1
        ev.append((math.exp(lq * len(M)), len(M), 1.0, 0.0))                                      # no prime in either list
    def run(V):
        cost = succ = tried = 0.0
        for P, c, s, e in ev:
            go = V is None or s * V > e
            cost += P * (c + (e if go else 0.0)); succ += P * (s if go else 0.0); tried += P if go else 0.0
        return cost, succ, tried
    c0, s0, _ = run(None); V = c0 / s0
    for _ in range(200):
        c, s, tr = run(V); Vn = c / s
        if abs(Vn - V) < 1e-9 * V: break
        V = Vn
    c, s, tr = run(V)
    return dict(chance=s0, per_window_all=c0, naive=c0 / s0, V=V, per_window=c, succ=s, tried=tr)
print(f"window: {len(R)} right and {len(L)} left survivors, T = {T}, p = {p:.4e} (1 in {1 / p:.0f}), sieve to {a.B:.0e}")
res = {k: price(k) for k in ("R", "D")}
print(f"record chance per window, no giving up: {100 * res['R']['chance']:.1f}% (policy R), {100 * res['D']['chance']:.1f}% (policy D); tests per window then: {res['R']['per_window_all']:.0f}")
for k, name in (("R", "right side first"), ("D", "both sides by distance")):
    r = res[k]
    print(f"policy {k} ({name}): {r['V']:.0f} tests per record (without giving up: {r['naive']:.0f}); per window {r['per_window']:.0f} tests, second phase tried in {100 * r['tried']:.1f}% of windows, record in {100 * r['succ']:.1f}%, windows per record {1 / r['succ']:.2f}")
f = math.log(a.B) / math.log(a.deep); steps = a.bits - 1
print(f"box-days per record ({a.cards} cards, {steps} steps a test); sieve to {a.deep:.0e} = tests times {f:.4f}")
for ms in [float(x) for x in a.ms.split(",")]:
    day = 86400.0 * a.cards / (steps * ms / 1000.0)
    print(f"  {ms:.4f} ms per candidate-step: {steps * ms / 1000.0:6.1f} s a test, {day:7.0f} tests a day | policy R {res['R']['V'] / day:6.1f} now, {f * res['R']['V'] / day:6.1f} deep | policy D {res['D']['V'] / day:6.1f} now, {f * res['D']['V'] / day:6.1f} deep")
