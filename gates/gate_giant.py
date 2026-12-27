#!/usr/bin/env python3
# gate_giant.py - gate A for giant_prp (GPU build or CPU twin): residues bit-identical to gmpy2, verdicts right on known primes.
# usage: gate_giant.py --bin ./giant_prp [--device 0] [--sizes 1000,10000,100000] [--count 3] [--seed 1] [--big]
#   --big: the known-answer legs at 5,600 to 8,100 digits (for giant_prp --fused, which takes no smaller number)
# Exit 0 only if every residue equals gmpy2's and every known answer is right. Writes gate_giant_receipt.json.
import sys, argparse, random, subprocess, json, time, re, os
import gmpy2
sys.set_int_max_str_digits(10**8)
ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True); ap.add_argument("--device", type=int, default=0)
ap.add_argument("--big", action="store_true"); ap.add_argument("--sizes", default="1000,10000,100000"); ap.add_argument("--count", type=int, default=3); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
rnd = random.Random(a.seed); results = []; allok = True; merrs = []
def run(args):
    t0 = time.time(); p = subprocess.run([a.bin] + args + ["--device", str(a.device)], capture_output=True, text=True); dt = time.time() - t0
    line = [l for l in p.stdout.splitlines() if l.startswith("GIANT")]
    merrs.extend(float(x) for l in line for x in re.findall(r"maxerr=([\d.]+)", l))
    return (line[0] if line else ""), p.returncode, dt, p.stderr.strip()
def check(label, ok, info):
    global allok; allok &= ok; results.append(dict(label=label, ok=ok, info=info)); print(("PASS " if ok else "FAIL ") + label + "  " + info, flush=True)

# 1. random numbers, residue against gmpy2
for d in [int(x) for x in a.sizes.split(",")]:
    for t in range(a.count):
        bits = int(d * 3.3219); N = gmpy2.mpz(rnd.getrandbits(bits)) | 1 | (gmpy2.mpz(1) << (bits - 1))
        fn = f"gate_n{d}_{t}.txt"; open(fn, "w").write(str(N) + "\n")
        want = format(int(gmpy2.powmod(2, N - 1, N)), "x")
        line, rc, dt, err = run(["--dec", fn, "--out", fn + ".res"])
        got = open(fn + ".res").read().strip() if os.path.exists(fn + ".res") else ""
        check(f"residue {d} digits #{t}", rc == 0 and got == want, f"{dt:.1f}s {line[:90]} {err[:80]}")
# 2. known answers: primorial primes P#+1 (PRP) and neighbours (composite); P#-1 primes
KNOWN = ((1, 1019, 1, 1, "PRP"), (1, 1021, 1, 1, "PRP"), (1, 1031, 1, 1, "composite"), (1, 2657, 1, 1, "PRP"), (1, 2663, 1, 1, "composite"),
         (1, 3229, 1, 1, "PRP"), (1, 15877, 1, -1, "PRP"), (1, 13649, 1, 1, "PRP"), (1, 13669, 1, 1, "composite"))
if a.big:      # --big: known answers between 5,600 and 8,100 digits only (transforms of 1024 points: the smallest size the fused transform takes)
    KNOWN = ((1, 18523, 1, 1, "PRP"), (1, 18539, 1, 1, "composite"), (1, 15877, 1, -1, "PRP"), (1, 13033, 1, -1, "PRP"), (1, 13037, 1, -1, "composite"))
    assert all(gmpy2.is_prime(p) for p in (18523, 18539, 15877, 13033, 13037))
for k, P, dd, j, expect in KNOWN:
    line, rc, dt, err = run(["--expr", str(k), str(P), str(dd), str(j)])
    m = re.search(r"verdict=(\w+)", line); got = m.group(1) if m else "?"
    check(f"known {k}*{P}#/{dd}{j:+d} = {expect}", rc == 0 and got == expect, f"{dt:.1f}s {line[:90]} {err[:80]}")
# 3. rounding error bound seen
me = merrs            # v0.4: read from the full output lines (the info field is cut at 90 characters)
check("max rounding error < 0.1 everywhere", bool(me) and max(me) < 0.1, f"max {max(me) if me else 'n/a'}")
json.dump(dict(bin=a.bin, ts=time.time(), results=results, pass_=allok), open("gate_giant_receipt.json", "w"), indent=1)
print("GATE GIANT:", "PASS" if allok else "FAIL", f"({sum(r['ok'] for r in results)}/{len(results)})")
sys.exit(0 if allok else 2)
