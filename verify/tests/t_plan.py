#!/usr/bin/env python3
# t_plan.py - tests of the order of work in window.py v0.3 (no card, no numbers: only the planning and the status line)
#  1. --order right hands out exactly what v0.2 handed out, on random states of a window
#  2. --order near: the batch comes from one side, in testing order, never claimed, never tested, never beyond a prime found;
#     with candidates on both sides the nearer one goes first; "done" exactly when both ends stand
#  3. whole windows with several workers finishing in random order: both orders end in the true gap, test every survivor
#     between the ends exactly once, and the near order knows a record earlier
#  4. the status line against a count by hand
import random, sys, os
here = os.path.dirname(os.path.abspath(__file__))
def funcs(path):
    src = open(path).read(); ns = {}; exec(src[:src.index("ap = argparse.ArgumentParser()")], ns); return ns
new = funcs(os.path.join(here, "window.py")); old = funcs(os.path.join(here, "window_v02.py")); rnd = random.Random(5); bad = 0
def fail(msg):
    global bad; bad += 1; print("FAIL", msg)
def state():
    n = rnd.randrange(2, 60); surv = sorted(rnd.sample([j for j in range(-400, 401) if j], n)); led = {}; claimed = set()
    mode = rnd.randrange(4)
    for j in surv:
        u = rnd.random(); near = abs(j) < rnd.choice((50, 150, 400))
        if mode == 0: continue
        if near and u < 0.8: led[j] = "PRP" if rnd.random() < (0.02 if mode < 3 else 0.2) else "composite"
        elif u < 0.15: claimed.add(j)
        elif u < 0.25: led[j] = "PRP" if rnd.random() < 0.1 else "composite"
    return surv, led, claimed
# 1 and 2
for it in range(40000):
    surv, led, claimed = state(); k = rnd.choice((1, 3, 8))
    if new["plan"](surv, led, claimed, k, "right") != old["plan"](surv, led, claimed, k): fail(f"order right differs from v0.2: {surv} {led} {claimed}")
    jr, jl, batch, side = new["plan"](surv, led, claimed, k, "near")
    right = [j for j in surv if j > 0]; left = sorted((j for j in surv if j < 0), key=lambda j: -j)
    def truth(offs):                     # by hand: the end of a side, and what may be handed out on it
        for i, j in enumerate(offs):
            if led.get(j) == "PRP": return (j if all(x in led for x in offs[:i]) else None), [x for x in offs[:i] if x not in led and x not in claimed]
        return None, [x for x in offs if x not in led and x not in claimed]
    er, cr = truth(right); el, cl = truth(left)
    if (jr, jl) != (er, el): fail(f"ends {jr} {jl} against {er} {el}")
    if (side == "done") != (er is not None and el is not None): fail("done at the wrong time")
    if side == "done":
        if batch: fail("a batch after the end")
        continue
    want = None
    if cr and cl: want = cl[:k] if -cl[0] < cr[0] else cr[:k]
    elif cr: want = cr[:k]
    elif cl: want = cl[:k]
    else: want = []
    if batch != want: fail(f"batch {batch} against {want}")
    if batch and side != ("right" if batch[0] > 0 else "left"): fail("side label")
print("1, 2: 40,000 random states:", "PASS" if not bad else f"{bad} FAILED"); b12 = bad
# 3: whole windows
def window(order, seed, workers=8, k=6, T=None):
    r = random.Random(seed); dens = lambda y: 0.02 + 0.5 * y / 3000.0     # fewest survivors near the centre, like the cover
    surv = sorted([j for j in range(1, 3001) if r.random() < dens(j) * 0.25] + [-j for j in range(1, 3001) if r.random() < dens(j) * 0.25])
    prime = {j for j in surv if r.random() < 1 / 120.0}; led = {}; fly = {}; tests = 0; sure_at = None; steps = 0
    right = [j for j in surv if j > 0]; left = sorted((j for j in surv if j < 0), key=lambda j: -j)
    tr = next((j for j in right if j in prime), None); tl = next((j for j in left if j in prime), None)
    if tr is None or tl is None: return None
    while True:
        steps += 1
        if steps > 100000: return "hung"
        idle = [w for w in range(workers) if w not in fly]
        if idle and (not fly or r.random() < 0.6):
            w = r.choice(idle); claimed = set().union(*fly.values()) if fly else set()
            jr, jl, batch, side = new["plan"](surv, led, claimed, k, order)
            if side == "done": 
                if not fly: break
            elif batch: fly[w] = batch; continue
            elif not fly: return "stuck"
        if fly:
            w = r.choice(list(fly)); 
            for j in fly.pop(w):
                if j in led: return "tested twice"
                led[j] = "PRP" if j in prime else "composite"; tests += 1
            if sure_at is None and T:
                a = next((j for j in left if led.get(j, "PRP") == "PRP"), left[-1] - 1); b = next((j for j in right if led.get(j, "PRP") == "PRP"), right[-1] + 1)
                if b - a > T: sure_at = tests
    inside = [j for j in surv if tl <= j <= tr]
    if (jr, jl) != (tr, tl): return "wrong ends"
    if any(j not in led for j in inside): return "a survivor inside the gap was not tested"
    return dict(gap=tr - tl, tests=tests, inside=len(inside), sure=sure_at, record=(tr - tl > T) if T else None)
res = {"near": [], "right": []}; T = 2400
for seed in range(1500):
    for order in ("near", "right"):
        o = window(order, seed, T=T)
        if o is None: continue
        if isinstance(o, str): fail(f"window {seed} order {order}: {o}"); continue
        res[order].append(o)
for i, (x, y) in enumerate(zip(res["near"], res["right"])):
    if (x["gap"], x["inside"]) != (y["gap"], y["inside"]): fail("the two orders end in different gaps")
    if x["record"] and (x["sure"] is None or y["sure"] is None): fail("a record that was never sure before the end")
rec = [(x, y) for x, y in zip(res["near"], res["right"]) if x["record"]]
avg = lambda v: sum(v) / max(1, len(v))
print(f"3: {len(res['near'])} windows, 8 workers, random finishing order: both orders end in the true gap, every survivor inside it tested once:", "PASS" if bad == b12 else "FAILED")
print(f"   tests per window: near {avg([x['tests'] for x in res['near']]):.1f}, right {avg([y['tests'] for y in res['right']]):.1f}, survivors inside the gap {avg([x['inside'] for x in res['near']]):.1f}")
print(f"   windows with a gap above {T}: {len(rec)}; tests until that was sure: near {avg([x['sure'] for x, y in rec]):.1f}, right {avg([y['sure'] for x, y in rec]):.1f}; near earlier or equal in {sum(1 for x, y in rec if x['sure'] <= y['sure'])} of {len(rec)}")
b3 = bad
# 4: the status line
for it in range(20000):
    surv, led, claimed = state(); tgt = rnd.choice((0, 30, 120, 400, 900)); txt = new["run_text"](surv, led, tgt)
    right = [j for j in surv if j > 0]; left = sorted((j for j in surv if j < 0), key=lambda j: -j)
    def edge(offs, step, ld):
        for j in offs:
            if j not in ld: return j, "next to test"
            if ld[j] == "PRP": return j, "end"
        return (offs[-1] if offs else 0) + step, "past the end of the list"
    b, kb = edge(right, 1, led); a, ka = edge(left, -1, led); done = ka == "end" and kb == "end"
    exp = [f"M{a:+,d} ({'the left end' if ka == 'end' else ka})", f"M{b:+,d} ({'the right end' if kb == 'end' else kb})", f"the gap is {'' if done else 'at least '}{b - a:,}"]
    if tgt and b - a > tgt: exp.append(f"ABOVE THE TARGET {tgt:,}")
    elif tgt and done: exp.append(f"below the target {tgt:,}")
    elif tgt:
        for side, offs, k, lim in (("left", left, ka, tgt - b), ("right", right, kb, tgt + a)):
            if k == "end":
                if f"on the {side}" in txt: fail(f"{side} offered although its end stands: {txt}")
                continue
            # by hand: test every untested survivor of this side within the distance; is the run then above the target?
            led2 = dict(led); todo = [j for j in offs if j not in led and abs(j) <= lim]
            for j in todo: led2[j] = "composite"
            b2, _ = edge(right, 1, led2); a2, _ = edge(left, -1, led2); reach = b2 - a2 > tgt
            # a prime already found further out on this side, or the end of the list, can still be in the way
            led3 = dict(led); [led3.__setitem__(j, "composite") for j in offs if j not in led]; rb, _ = edge(right, 1, led3); la, _ = edge(left, -1, led3)
            if f"more than the list holds on the {side}" in txt:
                listend = (offs[-1] if offs else 0) + (1 if side == "right" else -1); far = (listend - a) if side == "right" else (b - listend)
                if far > tgt: fail(f"'more than the list holds' although the list reaches: {txt}")
            else:
                exp.append(f"{len(todo):,} more composite on the {side}")
                if not reach and rb - la > tgt: fail(f"the count on the {side} does not lead above the target: {txt}")
    if any(e not in txt for e in exp) or ("ABOVE" in txt) != bool(tgt and b - a > tgt): fail(f"status line: {txt} | expected parts {exp}")
print("4: 20,000 status lines against a count by hand:", "PASS" if bad == b3 else "FAILED")
print("T_PLAN:", "PASS" if not bad else f"FAIL ({bad})"); sys.exit(1 if bad else 0)
