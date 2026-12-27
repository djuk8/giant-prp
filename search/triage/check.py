# check.py - (1) the recursion of horizon.py against a plain simulation, (2) average time until a record is sure and until it
# is complete (both ends found), for fixed rules
import math, random
from profile import N, Ninv, T, Q
import horizon as H
g, S, rho = H.g, H.S, H.rho; rnd = random.Random(11)
def geom(): return int(math.log(1.0 - rnd.random()) / math.log(1 - Q)) + 1
def run(cut, deadline=None):
    """one hunt with the rule 'give up when the first end is nearer than cut'; returns (tests until sure, tests until complete)"""
    t = 0
    while True:
        k = geom(); Kmax = 2 * N(T / 2)
        if k >= Kmax: return t + Kmax, t + Kmax + geom() + geom()   # both halves clean: sure at Kmax; then both ends (two searches from there)
        e = Ninv(k / 2); t += k
        if e < cut: t += S * g; continue
        m = N(T - e) - N(e); j = geom()
        if j > m: return t + m, t + j                             # the bar is passed after m tests; the other end shows at test j
        t += j + S * g
for cut, name in ((0, "never give up"), (5.15e6, "give up below 5.15 M (31%)"), (5.97e6, "give up below 5.97 M (43%)")):
    R = [run(cut) for _ in range(60000)]; n32 = int(3.2 * 24 * H.PACE); n2 = int(2 * 24 * H.PACE)
    sure = sum(r[0] for r in R) / len(R); comp = sum(r[1] for r in R) / len(R)
    print(f"{name:28s}: sure after {sure:8,.0f} tests = {sure / H.PACE:5.1f} h on average; complete after {comp:8,.0f} = {comp / H.PACE:5.1f} h; sure within 2 days {100 * sum(r[0] <= n2 for r in R) / len(R):5.1f}%, within 3.2 days {100 * sum(r[0] <= n32 for r in R) / len(R):5.1f}%; complete within 3.2 days {100 * sum(r[1] <= n32 for r in R) / len(R):5.1f}%, within 5 days {100 * sum(r[1] <= 5 * 24 * H.PACE for r in R) / len(R):5.1f}%")
# window 2 tonight: stay or leave, by simulation with the two fixed rules for the windows after it
m2 = N(13347170) - N(9899102)
for cut, name in ((5.15e6, "rule 31% afterwards"), (5.97e6, "rule 43% afterwards")):
    out = {}
    for what in ("stay", "leave"):
        R = []
        for _ in range(60000):
            if what == "stay":
                j = geom()
                if j > m2: R.append((m2, j)); continue
                a, b = run(cut); R.append((j + S * g + a, j + S * g + b))
            else:
                a, b = run(cut); R.append((S * g + a, S * g + b))
        out[what] = (sum(r[0] for r in R) / len(R), sum(r[1] for r in R) / len(R), 100 * sum(r[1] <= 3.2 * 24 * H.PACE for r in R) / len(R), 100 * sum(r[1] <= 5 * 24 * H.PACE for r in R) / len(R))
    print(f"window 2 tonight, {name}: STAY: sure after {out['stay'][0] / H.PACE:5.1f} h, complete after {out['stay'][1] / H.PACE:5.1f} h, complete within 3.2 d {out['stay'][2]:.1f}%, within 5 d {out['stay'][3]:.1f}% | LEAVE: sure {out['leave'][0] / H.PACE:5.1f} h, complete {out['leave'][1] / H.PACE:5.1f} h, within 3.2 d {out['leave'][2]:.1f}%, within 5 d {out['leave'][3]:.1f}%")
