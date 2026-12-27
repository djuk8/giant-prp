#!/usr/bin/env python3
# gen_done.py - makes a FINISHED test window by hand (no driver): true ends by GMP, a ledger with true residues, the
# result file, the files of the ends, referee files. For the rehearsal of audit_gap.py.
#  gen_done.py HOME N LIST [--switch SHALLOW K] [--bases 2,3,5,7,11] [--beyond 6]
import os, sys, argparse, gmpy2, math
ap = argparse.ArgumentParser(); ap.add_argument("home"); ap.add_argument("n"); ap.add_argument("lst"); ap.add_argument("--switch", nargs=2); ap.add_argument("--bases", default="2,3,5,7,11"); ap.add_argument("--beyond", type=int, default=6)
a = ap.parse_args(); P = "/tmp/qpool"; W = f"{a.home}/giant_w{a.n}"; os.makedirs(W, exist_ok=True)
hexs = open(f"{P}/{a.lst}.M.hex").read(); M = gmpy2.mpz(hexs.strip(), 16); open(W + "/M.hex", "w").write(hexs)
surv = [int(x) for x in open(f"{P}/{a.lst}.surv").read().split()]; open(W + "/surv.txt", "w").write(open(f"{P}/{a.lst}.surv").read())
def test(j):
    r = gmpy2.powmod(2, M + j - 1, M + j); return ("PRP" if r == 1 else "composite"), format(int(r & ((1 << 64) - 1)), "x")
right = [j for j in surv if j > 0]; left = sorted((j for j in surv if j < 0), key=lambda j: -j); rows = []; t = 1766800000
def add(j):
    global t
    v, r = test(j); t += 7; rows.append(f"{j},{v},{r},0/1,0.0000,{t},{len(rows) % 8},10"); return v
if a.switch:  # the window began on a shallower list: its first K survivors by distance were tested before the deeper list came
    sh = sorted((int(x) for x in open(f"{P}/{a.switch[0]}.surv").read().split()), key=abs)[:int(a.switch[1])]
    for j in sh: add(j)
    open(W + f"/surv_before_x.txt", "w").write(open(f"{P}/{a.switch[0]}.surv").read())
done = {int(r.split(",")[0]) for r in rows}; ends = {}
for side, offs in (("left", left), ("right", right)):
    for i, j in enumerate(offs):
        v = test(j)[0] if j in done else add(j)
        if v == "PRP":
            ends[side] = j
            for k in offs[i + 1:i + 1 + a.beyond]:
                if k not in done: add(k)
            break
c, b = ends["left"], ends["right"]; gap = b - c; ln = len(hexs.strip()) * 4 * math.log(2)
open(W + "/ledger.csv", "w").write("j,verdict,res64,gec,maxerr,unix_time,device,batch_seconds\n" + "\n".join(rows) + "\n")
open(W + "/RESULT.txt", "w").write(f"WINDOW DONE: gap {gap} from M{c:+d} to M{b:+d}, merit {gap / ln:.4f}, about {ln / math.log(10):.0f} digits, {len(rows)} tests in the ledger, target 3000: RECORD CANDIDATE\nBoth ends are PRP by giant_prp only.\n")
open(W + "/target.txt", "w").write("3000\n"); open(W + "/FROM.txt", "w").write(f"list {a.lst}\ndepth {10 ** 7 if a.lst.endswith('_e7') else 10 ** 6}\n")
bases = [int(x) for x in a.bases.split(",")]
for j in (c, b):
    open(W + f"/prp_{j}.txt", "w").write((M + j).digits(10) + "\n")
    L = [f"base {x}: strong test passed, Fermat value 1, 3 s" for x in bases] + [f"REFEREE offset {j:+d} ({(M + j).num_digits(10)} digits): PROBABLE PRIME to the bases {', '.join(map(str, bases))} (strong test, GMP)"]
    open(W + f"/referee_{j}.txt", "w").write("\n".join(L) + "\n")
print(f"   test window {W}: list {a.lst}, true ends {c} and {b}, gap {gap}, {len(rows)} ledger lines")
