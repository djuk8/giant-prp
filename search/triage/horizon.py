# horizon.py - with a deadline: the chance that a record is SURE (a run without a prime longer than the record) within h tests,
# for three rules about giving a window up after its first end, by exact recursion on a grid of 100 tests.
# near order inside a window; a change of window costs S tests; fresh windows are always at hand.
import math, sys
from profile import N, Ninv, T, Q
g = 100; S = 4; rho = math.exp(-Q * g); PACE = 1200.0      # S in steps of g; PACE tests an hour
Kmax = 2 * N(T / 2); nk = int(Kmax / g)                    # steps in which a first prime can still show before the record is sure
e_of = [Ninv((i + 0.5) * g / 2) for i in range(nk)]        # distance of the first end when it shows in step i
m_of = [max(0, int(round((N(T - e) - N(e)) / g))) for e in e_of]   # steps the other side must then stay clean
pm_of = [rho ** m for m in m_of]; w_of = [rho ** i * (1 - rho) for i in range(nk)]; tail = rho ** nk
def solve(nmax, rule):
    """rule: 'best' (give up when that is better for this deadline), 'never', or a distance: give up when the first end is nearer"""
    F = [0.0] * (nmax + 1); B = [0.0] * (nmax + 1); cut = [None] * (nmax + 1)
    f = lambda n: F[n] if n >= 0 else 0.0
    b = lambda n: B[n] if n >= 0 else 0.0
    def G(m, pm, n):                                       # the other side must stay clean for m steps, n steps of budget left
        if n <= 0: return 0.0
        x = min(m, n); return (pm if m <= n else 0.0) + (1 - rho) * (b(n) - rho ** x * b(n - x))
    for n in range(nmax + 1):
        B[n] = f(n - 1 - S) + rho * b(n - 1)               # needs F below n only
        tot = tail if nk <= n else 0.0; first = None
        for i in range(min(nk, n)):
            left = n - i - 1; go = G(m_of[i], pm_of[i], left); stop = f(left - S)
            if rule == "best": v = max(go, stop); gave = stop > go
            elif rule == "never": v = go; gave = False
            else: gave = e_of[i] < rule; v = stop if gave else go
            if not gave and first is None: first = i
            tot += w_of[i] * v
        F[n] = tot; cut[n] = first
    return F, B, cut, G
days = [1, 1.5, 2, 3, 3.2, 4, 5, 7, 10, 13.2]; nmax = int(13.2 * 24 * PACE / g) + 1
Fb, Bb, cutb, Gb = solve(nmax, "best"); Fn, _, _, _ = solve(nmax, "never"); Ff, _, _, _ = solve(nmax, 5.15e6)
print("days left | record sure by then: best rule | never give up | fixed rule 5.15 M | best rule gives up when the first end is nearer than (chance after it)")
for d in days:
    n = int(d * 24 * PACE / g); c = cutb[n]
    if c is None: txt = "always (too little time for a window)"
    elif c == 0: txt = "never"
    else:
        e = e_of[c]; txt = f"{e / 1e6:.2f} M ({100 * pm_of[c]:.0f}%)"
    print(f"  {d:5.1f}   | {100 * Fb[n]:5.1f}% | {100 * Fn[n]:5.1f}% | {100 * Ff[n]:5.1f}% | {txt}")
# window 2 tonight: left end at 2,698,678, right side clear to 9,899,102, the bar at 13,347,170
m2 = int(round((N(13347170) - N(9899102)) / g)); pm2 = rho ** m2
print(f"WINDOW 2 TONIGHT ({m2 * g:,} tests to the bar, chance {100 * pm2:.1f}%): chance that a record is sure by the deadline")
for d in (1.5, 2, 3.2, 5, 7, 10, 13.2):
    n = int(d * 24 * PACE / g); go = Gb(m2, pm2, n); stop = Fb[n - S] if n >= S else 0.0
    print(f"  {d:5.1f} days left: stay on window 2 (then window 3 by the best rule) {100 * go:5.1f}%  |  leave it for window 3 now {100 * stop:5.1f}%")
