#!/usr/bin/env python3
# ref_sample.py - complete tests with GMP on CPU cores for a random sample of the candidates a window has already tested,
# each compared with the ledger as soon as it is done. A third of the sample comes from the newest 2000 tests (the
# kernel that runs now), the rest from all tests. Results: ref_<offset>.txt in the window (same form as ref_check.py).
# ref_sample.py --dir W [--count 24] [--procs 24] [--seed 1]
import os, argparse, time, random
from multiprocessing import Pool
import gmpy2
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--count", type=int, default=24)
ap.add_argument("--procs", type=int, default=24); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args(); d = a.dir
def one(j):
    out = os.path.join(d, f"ref_{j}.txt")
    if os.path.exists(out): x = open(out).read().split(); return j, x[0], x[1], 0.0
    M = gmpy2.mpz(open(os.path.join(d, "M.hex")).read().strip(), 16); N = M + j; t0 = time.time()
    r = gmpy2.powmod(2, N - 1, N); res = format(int(r & ((1 << 64) - 1)), "x"); v = "PRP" if r == 1 else "composite"
    tmp = out + ".tmp"; open(tmp, "w").write(f"{res} {v} {time.time() - t0:.0f}s\n"); os.replace(tmp, out)
    return j, res, v, time.time() - t0
rows = []
for line in open(os.path.join(d, "ledger.csv")):
    x = line.strip().split(",")
    if len(x) >= 3 and x[0].lstrip("-").isdigit(): rows.append((int(x[0]), x[1], x[2]))
led = {j: (v, r) for j, v, r in rows}; rnd = random.Random(a.seed)
new = [j for j, _, _ in rows[-2000:]]; k = min(a.count // 3, len(new)); pick = rnd.sample(new, k)
rest = [j for j, _, _ in rows if j not in set(pick)]; pick += rnd.sample(rest, min(a.count - k, len(rest)))
print(f"{len(pick)} references on {a.procs} processes, {k} of them from the newest 2000 tests: {sorted(pick)}", flush=True)
os.nice(19); n = bad = 0
with Pool(a.procs) as p:
    for j, res, v, dt in p.imap_unordered(one, pick):
        ok = led[j] == (v, res); n += 1; bad += not ok
        print(f"offset {j}: GMP {v} {res} | giant_prp {led[j][0]} {led[j][1]} | {'EQUAL' if ok else 'DIFFERENT'}  ({dt:.0f} s)", flush=True)
print("REF SAMPLE:", "PASS" if n and not bad else "FAIL", f"({n - bad}/{n} equal)", flush=True)
