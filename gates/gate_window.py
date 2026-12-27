#!/usr/bin/env python3
# gate_window.py - gate D (small): a whole window end to end, checked exactly. sieve_giant builds M and the survivors,
# window.py drives giant_prp (CPU twin or GPU build) with two workers at once, and the gap it reports must be the true gap:
# gmpy2.next_prime(M + jl) == M + jr, both ends prime for gmpy2, and M inside the gap. Two legs: the plain design and a
# file of random classes. Also: every ledger verdict agrees with gmpy2, and no offset was tested twice.
# usage: gate_window.py --bin ./giant_prp_cpu --sieve ./sieve_giant [--P 1019] [--X 40000] [--B 1e6] [--batch 8] [--device 0]
import sys, os, argparse, subprocess, shutil, random, json, time
import gmpy2
ap = argparse.ArgumentParser(); ap.add_argument("--bin", required=True); ap.add_argument("--sieve", required=True)
ap.add_argument("--P", type=int, default=1019); ap.add_argument("--X", type=int, default=40000); ap.add_argument("--B", default="1e6")
ap.add_argument("--batch", type=int, default=8); ap.add_argument("--device", type=int, default=0)
a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); allok = True; results = []
def check(label, ok, info):
    global allok; allok &= ok; results.append(dict(label=label, ok=ok, info=info)); print(("PASS " if ok else "FAIL ") + label + "  " + info, flush=True)
rnd = random.Random(11); p = gmpy2.mpz(2); lines = []
while p <= a.P:
    if rnd.random() < 0.3: lines.append(f"{int(p)} {rnd.randrange(int(p))}")
    p = gmpy2.next_prime(p)
open("gw_classes.txt", "w").write("\n".join(lines) + "\n")
for leg, extra in (("plain design", []), ("random classes, window t=2", ["--classes", "gw_classes.txt", "--t", "2"])):
    pre = "gw_" + leg.split()[0]; W = pre + "_dir"; shutil.rmtree(W, ignore_errors=True); t0 = time.time()
    r = subprocess.run([a.sieve, "--P", str(a.P), "--X", str(a.X), "--B", a.B, "--threads", "2", "--out", pre] + extra, capture_output=True, text=True)
    if r.returncode: check(leg + ": sieve", False, r.stderr[-200:]); continue
    subprocess.run([sys.executable, os.path.join(here, "window.py"), "init", "--dir", W, "--surv", pre + ".surv", "--base", pre + ".M.hex", "--target", "1"], check=True, capture_output=True)
    ws = [subprocess.Popen([sys.executable, os.path.join(here, "window.py"), "work", "--dir", W, "--bin", a.bin, "--device", str(dv), "--batch", str(a.batch)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
          for dv in ((a.device, a.device + 100) if "cpu" in a.bin else (a.device,))]
    outs = [w.communicate() for w in ws]
    if any(w.returncode for w in ws) or not os.path.exists(os.path.join(W, "RESULT.txt")): check(leg + ": workers", False, " | ".join(o[1][-200:] for o in outs)); continue
    txt = open(os.path.join(W, "RESULT.txt")).read().split("\n")[0]
    import re
    m = re.search(r"gap (\d+) from M([+-]\d+) to M([+-]\d+)", txt); gap, jl, jr = int(m.group(1)), int(m.group(2)), int(m.group(3))
    M = gmpy2.mpz(open(pre + ".M.hex").read().strip(), 16)
    true_r = gmpy2.next_prime(M) - M; true_l = M - gmpy2.prev_prime(M) if hasattr(gmpy2, "prev_prime") else None
    ok = jl < 0 < jr and gmpy2.is_prime(M + jl, 25) and gmpy2.is_prime(M + jr, 25) and gmpy2.next_prime(M + jl) == M + jr and gap == jr - jl and true_r == jr
    led = [l.split(",") for l in open(os.path.join(W, "ledger.csv")).read().split("\n")[1:] if l]
    js = [int(x[0]) for x in led]; wrong = sum(1 for x in led if (x[1] == "PRP") != bool(gmpy2.is_prime(M + int(x[0]), 25)))
    surv = [int(x) for x in open(pre + ".surv").read().split()]
    need = [j for j in surv if 0 < j <= jr or jl <= j < 0]
    check(leg, ok and wrong == 0 and len(js) == len(set(js)) and set(need) <= set(js),
          f"{time.time() - t0:.0f}s {txt[:70]} | true next prime at +{int(true_r)} | ledger {len(js)} tests, {wrong} wrong verdicts, {len(js) - len(set(js))} repeats, {len(set(need) - set(js))} survivors inside the gap untested")
json.dump(dict(ts=time.time(), results=results, pass_=allok), open("gate_window_receipt.json", "w"), indent=1)
if not results: allok = False
print("GATE WINDOW:", "PASS" if allok else "FAIL", f"({sum(r['ok'] for r in results)}/{len(results)})")
sys.exit(0 if allok else 2)
