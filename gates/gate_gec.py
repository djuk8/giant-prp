#!/usr/bin/env python3
# gate_gec.py - gate C for giant_prp v0.5: the Gerbicz check must (1) leave clean runs alone, (2) catch an injected error,
# go back and still give the right residue, (3) the same injection with the check OFF must give a WRONG residue (the drill
# has teeth). All residues against gmpy2. GPU build or CPU twin.
# usage: gate_gec.py --bin ./giant_prp [--device 0] [--digits 400] [--batch 5] [--seed 1]
# Exit 0 only if every leg passed. Writes gate_gec_receipt.json.
import sys, argparse, random, subprocess, json, time, os, re
import gmpy2
sys.set_int_max_str_digits(10**8)
ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True); ap.add_argument("--device", type=int, default=0)
ap.add_argument("--big", action="store_true"); ap.add_argument("--digits", type=int, default=400); ap.add_argument("--batch", type=int, default=5); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
rnd = random.Random(a.seed); results = []; allok = True
def run(args, out):
    if os.path.exists(out): os.remove(out)
    t0 = time.time(); p = subprocess.run([a.bin] + args + ["--device", str(a.device), "--out", out], capture_output=True, text=True); dt = time.time() - t0
    got = open(out).read().split() if os.path.exists(out) else []
    lines = [l for l in p.stdout.splitlines() if l.startswith("GIANT")]
    m = re.search(r"gec=(\d+)/(\d+)", lines[0]) if lines else None
    alarms, checks = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
    return got, alarms, checks, p.returncode, dt, "INJECTED" in p.stderr
def check(label, ok, info):
    global allok; allok &= ok; results.append(dict(label=label, ok=ok, info=info)); print(("PASS " if ok else "FAIL ") + label + "  " + info, flush=True)
def want(N): return format(int(gmpy2.powmod(2, N - 1, N)), "x")

bits = int(a.digits * 3.3219); S = bits - 1
Ns = [gmpy2.mpz(rnd.getrandbits(bits)) | 1 | (gmpy2.mpz(1) << (bits - 1)) for _ in range(a.batch)]
fn = "gg_batch.txt"; open(fn, "w").write("".join(str(N) + "\n" for N in Ns)); w = [want(N) for N in Ns]
# 1. clean runs, several block settings
for extra, label in (([], "default blocks"), (["--gec", "7", "--gec-span", "3"], "blocks 7 span 3"), (["--gec", "50", "--gec-span", "1"], "blocks 50 span 1"), (["--gec", "0"], "check off")):
    got, al, ck, rc, dt, inj = run(["--dec", fn] + extra, "gg.res")
    ok = rc == 0 and got == w and al == 0 and (ck > 0 if extra[:2] != ["--gec", "0"] else ck == 0)
    check(f"clean, {label}", ok, f"{dt:.1f}s residues {sum(x == y for x, y in zip(got, w))}/{a.batch} gec={al}/{ck}")
# 2. injection drill: the check must fire and the residue must still be right
for st in (1, 2, S // 3, S // 2, S - 30, S - 1, S):
    got, al, ck, rc, dt, inj = run(["--dec", fn, "--inject", str(st)], "gg.res")
    check(f"injected at step {st} of {S}", rc == 0 and inj and al >= 1 and got == w, f"{dt:.1f}s alarms {al} checks {ck} residues {sum(x == y for x, y in zip(got, w))}/{a.batch}")
# 3. teeth: the same injection without the check gives a wrong residue for candidate 0
got, al, ck, rc, dt, inj = run(["--dec", fn, "--gec", "0", "--inject", str(S // 2)], "gg.res")
check("check off + injection = wrong residue (teeth)", rc == 0 and inj and len(got) == a.batch and got[0] != w[0] and got[1:] == w[1:], f"{dt:.1f}s candidate 0 {'wrong' if got and got[0] != w[0] else 'RIGHT?'}, the others {'right' if got[1:] == w[1:] else 'wrong'}")
# 4. a known prime with an injection: still PRP
PK = "18523" if a.big else "3229"      # --big: a known prime of 8,002 digits, for --fused
got, al, ck, rc, dt, inj = run(["--expr", "1", PK, "1", "1", "--inject", "2000"], "gg.res")
check(f"{PK}#+1 with an injection is still PRP", rc == 0 and inj and al >= 1 and got == ["1"], f"{dt:.1f}s alarms {al}")
json.dump(dict(bin=a.bin, ts=time.time(), results=results, pass_=allok), open("gate_gec_receipt.json", "w"), indent=1)
print("GATE GEC:", "PASS" if allok else "FAIL", f"({sum(r['ok'] for r in results)}/{len(results)})")
sys.exit(0 if allok else 2)
