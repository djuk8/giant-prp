# weight.py - (1) what tonight's window can still give, by target; (2) what the present cover gives for other targets;
# (3) the exact value of protecting one offset at distance d (the gain in the chance of a record if a survivor there is
#     removed), next to the triangle 1 - d/T that the cover search used
import math
from profile import N, Ninv, T, Q
def chance(Tx, dn=20.0):
    """chance that the gap around the centre is longer than Tx (fresh window, both sides alike)"""
    p = 0.0; n = 0.0; top = N(min(Tx, 31.9e6))
    while n < top:
        r = Ninv(n + dn / 2); p += Q * math.exp(-Q * (n + dn / 2)) * dn * math.exp(-Q * N(Tx - r)); n += dn
    return p + math.exp(-Q * top)
print("1. window 2 tonight (left end at -2,698,678, right side clear to +9,899,102): chance that its gap ends longer than")
for Tx in (12597780, 13e6, 14e6, 15e6, 16045848, 17e6, 18e6, 20e6):
    need = Tx - 2698678; print(f"   {Tx / 1e6:6.2f} M: {100 * math.exp(-Q * max(0.0, N(need) - N(9899102))):5.1f}%")
print("2. a fresh window on the present cover (built for 16.05 M): chance of a gap longer than")
for Tx in (8.2e6, 10e6, 12e6, 14e6, 16045848, 18e6, 20e6, 24e6):
    print(f"   {Tx / 1e6:6.2f} M: {100 * chance(Tx):5.1f}%")
# 3. exact weights. P(rec | right side clean beyond d) and P(left side clean beyond T - d)
def rec_given_right_beyond(d, dn=20.0):
    p = 0.0; n0 = N(d); n = n0; top = N(T)
    while n < top:
        r = Ninv(n + dn / 2); p += Q * math.exp(-Q * (n + dn / 2 - n0)) * dn * math.exp(-Q * N(T - r)); n += dn
    return p + math.exp(-Q * (top - n0))
print("3. value of protecting one offset at distance d, as a share of the value at the centre:  exact   | triangle 1 - d/T")
w0 = None; rows = []
for d in [x * 1e6 for x in (0.5, 2, 4, 6, 8, 10, 12, 14, 16)]:
    w = math.exp(-Q * N(d)) * (rec_given_right_beyond(d) - math.exp(-Q * N(T - d)))
    if w0 is None: w0 = w
    rows.append((d, w / w0)); print(f"   d = {d / 1e6:4.1f} M: {100 * w / w0:6.1f}%   | {100 * (1 - d / T) / (1 - 0.5e6 / T):6.1f}%")
