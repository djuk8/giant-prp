#!/usr/bin/env python3
# ref_check.py - full-size cross-check of giant_prp against GMP on real candidates of a window (v0.1, 2026-12-24)
# For the first COUNT right offsets of the window it computes 2^(N-1) mod N with gmpy2 on CPU cores (one process each) and
# keeps the low 64 bits in ref_<j>.txt. Then it compares with the res64 column of ledger.csv. At 629,000 digits one
# reference takes many hours on one core (estimate 10 to 20), so start it detached and compare the next day.
#   ref_check.py run     --dir W [--count 8] [--procs 8] [--skip 0]      computes what is missing
#   ref_check.py compare --dir W                                         exit 0 only if at least one pair exists and all agree
import sys, os, argparse, time
from multiprocessing import Pool
import gmpy2
ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "compare"]); ap.add_argument("--dir", required=True)
ap.add_argument("--count", type=int, default=8); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--skip", type=int, default=0)
a = ap.parse_args(); d = a.dir
def one(j):
    out = os.path.join(d, f"ref_{j}.txt")
    if os.path.exists(out): return j, open(out).read().split()[0], 0.0
    M = gmpy2.mpz(open(os.path.join(d, "M.hex")).read().strip(), 16); N = M + j; t0 = time.time()
    r = gmpy2.powmod(2, N - 1, N); res = format(int(r & ((1 << 64) - 1)), "x")
    tmp = out + ".tmp"; open(tmp, "w").write(f"{res} {'PRP' if r == 1 else 'composite'} {time.time() - t0:.0f}s\n"); os.replace(tmp, out)
    return j, res, time.time() - t0
if a.cmd == "run":
    surv = [int(x) for x in open(os.path.join(d, "surv.txt")).read().split()]
    js = sorted(j for j in surv if j > 0)[a.skip:a.skip + a.count]
    print(f"references for offsets {js} on {a.procs} processes", flush=True)
    with Pool(a.procs) as p:
        for j, res, dt in p.imap_unordered(one, js): print(f"ref {j}: res64={res} ({dt:.0f} s)", flush=True)
else:
    led = {}
    for line in open(os.path.join(d, "ledger.csv")):
        x = line.strip().split(",")
        if len(x) >= 3 and x[0].lstrip("-").isdigit(): led[int(x[0])] = (x[1], x[2])
    n = bad = 0
    for fn in sorted(os.listdir(d)):
        if fn.startswith("ref_") and fn.endswith(".txt"):
            j = int(fn[4:-4]); res, verdict = open(os.path.join(d, fn)).read().split()[:2]
            if j not in led: print(f"offset {j}: reference ready, not in the ledger yet"); continue
            n += 1; ok = led[j][1] == res and led[j][0] == verdict; bad += not ok
            print(f"offset {j}: GMP {verdict} {res} | giant_prp {led[j][0]} {led[j][1]} | {'EQUAL' if ok else 'DIFFERENT'}")
    print("REF CHECK:", "PASS" if n and not bad else "FAIL" if bad else "NOTHING TO COMPARE YET", f"({n - bad}/{n} equal)")
    sys.exit(0 if n and not bad else 2)
