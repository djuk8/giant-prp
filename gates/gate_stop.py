#!/usr/bin/env python3
# gate_stop.py - gate E for giant_prp v0.7: the arithmetic at FULL SIZE against GMP, in minutes instead of a whole test.
# giant_prp --stop K runs only the first K steps of the ladder and prints the residue of 2^(top K+1 bits of N-1) mod N;
# gmpy2 computes the same power directly. Every candidate of the batch must agree in the low 64 bits.
# usage: gate_stop.py --bin ./giant_prp [--device 0] [--stop 20000] [--procs 8] [--extra "--nograph"]
#            --dir W [--count 8]         the first COUNT right offsets of a window (M.hex and surv.txt of window.py)
#            --dir W --offs j1,j2,...    these offsets of the window, in this order (v1.3: offsets of both signs, falling order,
#                                        as the left side of a window is run; they need not be survivors)
#            [--refs h1,h2,...]          with --dir: the GMP residues printed by an earlier run of this gate (same window, count and stop), no GMP now
#        or  --bits 2090049 [--count 2] [--seed 1]      random odd numbers of that length (no window needed)
import sys, os, argparse, subprocess, random, time
from multiprocessing import Pool
import gmpy2
ap = argparse.ArgumentParser(); ap.add_argument("--bin", required=True); ap.add_argument("--device", type=int, default=0)
ap.add_argument("--stop", type=int, default=20000); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--extra", default="")
ap.add_argument("--refs", default=""); ap.add_argument("--dir"); ap.add_argument("--bits", type=int, default=0); ap.add_argument("--count", type=int, default=0); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--offs", default="")
a = ap.parse_args()
if a.dir:
    M = gmpy2.mpz(open(os.path.join(a.dir, "M.hex")).read().strip(), 16); surv = [int(x) for x in open(os.path.join(a.dir, "surv.txt")).read().split()]
    js = [int(x) for x in a.offs.split(",")] if a.offs else sorted(j for j in surv if j > 0)[:a.count or 8]; Ns = [M + j for j in js]; what = f"window {a.dir}, offsets {js}"
    cmd = [a.bin, "--base", os.path.join(a.dir, "M.hex"), "--offs", ",".join(map(str, js))]
elif a.bits:
    rnd = random.Random(a.seed); Ns = [gmpy2.mpz(rnd.getrandbits(a.bits) | (1 << (a.bits - 1)) | 1) for _ in range(a.count or 2)]
    fn = f"gate_stop_{os.getpid()}.dec"; open(fn, "w").write("\n".join(n.digits(10) for n in Ns) + "\n"); what = f"{len(Ns)} random numbers of {a.bits} bits"
    cmd = [a.bin, "--dec", fn]
else: sys.exit("give --dir W or --bits B")
def ref(n):
    E = n - 1; top = E >> (E.bit_length() - 1 - a.stop) if a.stop < E.bit_length() - 1 else E
    return format(int(gmpy2.powmod(2, top, n) & ((1 << 64) - 1)), "x")
if __name__ == "__main__":
    t0 = time.time(); print(f"gate E: {what}, first {a.stop} steps", flush=True)
    p = subprocess.Popen(cmd + ["--device", str(a.device), "--stop", str(a.stop), "--check", "0"] + a.extra.split(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if a.refs:                                  # references computed by GMP in an earlier run of this gate on the same candidates and stop
        want = a.refs.split(","); assert len(want) == len(Ns), "--refs wants one value per candidate"
    else:
        with Pool(min(a.procs, len(Ns))) as pool: want = pool.map(ref, Ns)
    out, err = p.communicate(); lines = [l for l in out.splitlines() if l.startswith("GIANT")]
    if a.bits: os.remove(fn)
    if p.returncode != 0 or len(lines) != len(Ns): print(err[-600:]); print(f"GATE STOP: FAIL (the program gave {len(lines)} of {len(Ns)} lines, exit {p.returncode})"); sys.exit(2)
    bad = 0
    for i, (w, l) in enumerate(zip(want, lines)):
        g = dict(x.split("=", 1) for x in l.split()[1:]); part = a.stop < (Ns[i] - 1).bit_length() - 1      # a stop beyond the end = the whole test
        ok = g["res64"] == w and (g["verdict"] == "PARTIAL") == part; bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} candidate {i}: GMP {w} | giant_prp {g['res64']} | L={g['L']} maxerr={g['maxerr']} ms/cand={g['ms/cand']}")
    print(f"GATE STOP: {'PASS' if not bad else 'FAIL'} ({len(Ns) - bad}/{len(Ns)} equal, {time.time() - t0:.0f} s)"); sys.exit(0 if not bad else 2)
