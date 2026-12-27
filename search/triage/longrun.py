# longrun.py - tests per record in the long run, with and without giving a window up when its first end shows too near
import math
from profile import N, Ninv, T, Q
S = 400.0                                  # tests lost at a change of window (the batches in flight)
def P_after(e):                            # chance of a record when the first end stands at distance e and the other side is clear to e
    return 1.0 if e >= T / 2 else math.exp(-Q * (N(T - e) - N(e)))
# near order: both sides grow together; the first prime is test number k, at distance e with 2 N(e) = k
K = 2 * N(T / 2); dk = 20.0; ks = [dk * (i + 0.5) for i in range(int(K / dk))]
es = [Ninv(k / 2) for k in ks]; ws = [Q * math.exp(-Q * k) * dk for k in ks]; ps = [P_after(e) for e in es]
tail = math.exp(-Q * K)                    # no prime within T/2 on either side: the record is sure
p0 = sum(w * p for w, p in zip(ws, ps)) + tail
print(f"survivors within T/2 on a side: {N(T / 2):,.0f}; chance that both halves are clean: {100 * tail:.1f}%")
print(f"chance of a record, a fresh window, never giving up: {100 * p0:.1f}%  (the cover search said 60.2 to 60.3%)")
print(f"tests per record, never giving up: {(2 / Q) / p0:,.0f}")
best = None; rows = []
for i in range(0, len(ks) + 1, 5):
    # give up when the first end shows among the first i steps of k (distance below es[i])
    pab = 1 - math.exp(-Q * (ks[i - 1] + dk / 2)) if i else 0.0
    ES = sum(w * p for w, p in zip(ws[i:], ps[i:])) + tail; EC = 1 / Q + (1 - pab) / Q + pab * S
    e = es[i] if i < len(es) else T / 2; rows.append((e, pab, ES, EC, EC / ES, P_after(e)))
    if best is None or EC / ES < best[4]: best = rows[-1]
print("give up if the first end is nearer than | windows given up | record chance a window | tests a window | tests per record | chance at that distance")
for e, pab, ES, EC, V, pe in rows:
    if any(abs(e - x) < 12000 for x in (2.0e6, 2.4e6, 2.7e6, 3.0e6, 3.5e6, 4.0e6, 4.5e6, 5.0e6, 5.5e6, 6.0e6, 7.0e6)) or (e, pab, ES, EC, V, pe) == best:
        print(f"  {e / 1e6:6.2f} M | {100 * pab:5.1f}% | {100 * ES:5.1f}% | {EC:8,.0f} | {V:8,.0f} | {100 * pe:5.1f}%" + ("   <- the best" if (e, pab, ES, EC, V, pe) == best else ""))
e, pab, ES, EC, V, pe = best
print(f"BEST RULE: give up when the first end is nearer than {e / 1e6:.2f} M, that is when the chance after it is below {100 * pe:.0f}%; {100 * pab:.1f}% of windows given up; {V:,.0f} tests per record = {100 * (1 - V / ((2 / Q) / p0)):.1f}% fewer than never giving up")
print(f"the rule as a price: go on while (tests to the other end, {1 / Q:,.0f}) / (chance) is below the price of a record in fresh windows, {V:,.0f}: chance above {100 / Q / V:.1f}%")
# window 2 as it stands tonight
m = N(13347170) - N(9899102); p2 = math.exp(-Q * m)
print(f"WINDOW 2 NOW: {m:,.0f} survivors to the bar, chance {100 * p2:.1f}%, tests to its right end {1 / Q:,.0f} on average: {1 / Q / p2:,.0f} tests per record")
print(f"  (my figure of 22:30, 59,000, counted only the tests until the bar is passed or missed: {(1 - p2) / Q:,.0f} / {p2:.3f} = {(1 - p2) / Q / p2:,.0f}; the right end must be found in both cases)")
# the old order (right side to its end, then left), with the best give-up rule after the right end
best_o = None
for Rcut in [x * 1e5 for x in range(0, 100)]:
    # give up if the right end R < Rcut; else the left side must be clean to T - R
    EC = 1 / Q + math.exp(-Q * N(Rcut)) / Q + (1 - math.exp(-Q * N(Rcut))) * S; ES = 0.0; n = N(Rcut); dn = 25.0
    while n < N(T) :
        R = Ninv(n + dn / 2); ES += Q * math.exp(-Q * (n + dn / 2)) * dn * math.exp(-Q * N(T - R)); n += dn
    ES += math.exp(-Q * N(T))
    if best_o is None or EC / ES < best_o[0]: best_o = (EC / ES, Rcut, ES, EC)
    if Rcut == 0: print(f"old order, never giving up: chance {100 * ES:.1f}%, {EC / ES:,.0f} tests per record")
print(f"old order, best rule (give up when the right end is nearer than {best_o[1] / 1e6:.1f} M): {best_o[0]:,.0f} tests per record, chance a window {100 * best_o[2]:.1f}%, tests a window {best_o[3]:,.0f}")
