#!/usr/bin/env python3
# gate_batch.py - gate A2 for giant_prp v0.4: every residue of a BATCH bit-identical to gmpy2 (GPU build or CPU twin).
# Legs: (1) K random numbers of equal bit length through --dec; (2) one window k*P#/d + j for a list of j through --expr
# (exponents differ in their low bits: the per-candidate doubling path); (3) --batch K copies of one number all agree.
# usage: gate_batch.py --bin ./giant_prp [--device 0] [--sizes 500,3000] [--batches 1,5,8] [--seed 1] [--extra "--nograph"]
# Exit 0 only if everything matched and at least one residue was checked. Writes gate_batch_receipt.json.
import sys, argparse, random, subprocess, json, time, os
import gmpy2
sys.set_int_max_str_digits(10**8)
ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True); ap.add_argument("--device", type=int, default=0)
ap.add_argument("--big", action="store_true"); ap.add_argument("--sizes", default="500,3000"); ap.add_argument("--batches", default="1,5,8"); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--extra", default="")
a = ap.parse_args()
rnd = random.Random(a.seed); results = []; allok = True; checked = 0
def run(args, out):
    if os.path.exists(out): os.remove(out)
    t0 = time.time(); p = subprocess.run([a.bin] + args + ["--device", str(a.device), "--out", out] + a.extra.split(), capture_output=True, text=True); dt = time.time() - t0
    got = open(out).read().split() if os.path.exists(out) else []
    lines = [l for l in p.stdout.splitlines() if l.startswith("GIANT")]
    return got, lines, p.returncode, dt, p.stderr.strip().splitlines()[-1:] 
def check(label, ok, info):
    global allok; allok &= ok; results.append(dict(label=label, ok=ok, info=info)); print(("PASS " if ok else "FAIL ") + label + "  " + info, flush=True)
def want(N): return format(int(gmpy2.powmod(2, N - 1, N)), "x")

for d in [int(x) for x in a.sizes.split(",")]:
    for K in [int(x) for x in a.batches.split(",")]:
        bits = int(d * 3.3219); Ns = [gmpy2.mpz(rnd.getrandbits(bits)) | 1 | (gmpy2.mpz(1) << (bits - 1)) for _ in range(K)]
        fn = f"gb_{d}_{K}.txt"; open(fn, "w").write("".join(str(N) + "\n" for N in Ns))
        got, lines, rc, dt, err = run(["--dec", fn], fn + ".res"); w = [want(N) for N in Ns]; checked += len(w)
        check(f"random {d} digits, batch {K}", rc == 0 and got == w and len(lines) == K, f"{dt:.1f}s {sum(x == y for x, y in zip(got, w))}/{K} equal {err}")
WIN = ((2657, 30, [2, 4, 8, 14, 16, 22, 26, 32]), (3229, 30030, [-2, 2, -4, 4, 256, -256, 2048]), (1019, 1, [1, 3, 7, 9, 13])); PC = 2657
if a.big: WIN = ((18523, 30, [2, 4, 8, 14, 16, 22, 26, 32]), (15877, 30030, [-2, 2, -4, 4, 256, -256, 2048])); PC = 18523      # for --fused: nothing below 5,000 digits
for P, dd, js in WIN:
    M = gmpy2.primorial(P) // dd; Ns = [M + j for j in js]
    if any(N % 2 == 0 for N in Ns) or len({N.bit_length() for N in Ns}) != 1: check(f"window {P}#/{dd}", False, "bad test design"); continue
    got, lines, rc, dt, err = run(["--expr", "1", str(P), str(dd), ",".join(str(j) for j in js)], f"gb_w{P}.res"); w = [want(N) for N in Ns]; checked += len(w)
    check(f"window {P}#/{dd} + {len(js)} offsets", rc == 0 and got == w, f"{dt:.1f}s {sum(x == y for x, y in zip(got, w))}/{len(js)} equal {err}")
N = gmpy2.primorial(PC) + 1
got, lines, rc, dt, err = run(["--expr", "1", str(PC), "1", "1", "--batch", "6"], "gb_copies.res"); checked += 6
check(f"6 copies of {PC}#+1 all PRP", rc == 0 and got == ["1"] * 6 and all("verdict=PRP" in l for l in lines) and len(lines) == 6, f"{dt:.1f}s {err}")
if checked == 0: allok = False
json.dump(dict(bin=a.bin, ts=time.time(), results=results, checked=checked, pass_=allok), open("gate_batch_receipt.json", "w"), indent=1)
print("GATE BATCH:", "PASS" if allok else "FAIL", f"({sum(r['ok'] for r in results)}/{len(results)} legs, {checked} residues)")
sys.exit(0 if allok else 2)
