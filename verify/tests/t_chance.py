#!/usr/bin/env python3
# t_chance.py - chance_now.py against the driver's own status lines and a count made here by other code, on random windows
import os, random, subprocess, re, math, shutil, sys
W = "/tmp/t_chance"; DRV = "/home/claude/work/order/window.py"; random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
kinds = {"none": 0, "both": 0, "one": 0}; sure = 0; trunc = 0
for trial in range(int(sys.argv[2]) if len(sys.argv) > 2 else 400):
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    R = random.choice([2000, 6000, 20000]); n = random.choice([40, 120, 400]); T = random.choice([R // 3, R // 2, R, 2 * R - 5])
    surv = sorted(random.sample([j for j in range(-R, R + 1) if j], n)); open(W + "/surv.txt", "w").write("\n".join(map(str, surv)) + "\n")
    hexlen = random.choice([200, 700, 3000]); open(W + "/M.hex", "w").write("".join(random.choice("0123456789abcdef") for _ in range(hexlen)) + "\n"); open(W + "/target.txt", "w").write(str(T))
    B = random.choice([1e6, 1e9, 1e12]); prime = {j for j in surv if random.random() < random.choice([0.01, 0.05, 0.15])}
    right = sorted(j for j in surv if j > 0); left = sorted((j for j in surv if j < 0), key=lambda j: -j)
    # a random state of the hunt: each side tested out to some depth, with holes (tests in flight) near the front
    led = {}
    for offs in (right, left):
        depth = random.randint(0, len(offs)); holes = random.choice([0, 0, 1, 3])
        for i, j in enumerate(offs[:depth]):
            if i >= depth - 8 and holes and random.random() < 0.4: holes -= 1; continue
            led[j] = "PRP" if j in prime else "composite"
            if j in prime and random.random() < 0.8: break   # the side stops at its first prime most of the time
    rows = [f"{j},{v},0123456789abcdef,0/4,0.0000,1766700000,{random.randint(0, 7)},1123\n" for j, v in led.items()]; random.shuffle(rows)
    txt = "j,verdict,res64,gec,maxerr,unix_time,device,batch_seconds\n" + "".join(rows)
    if random.random() < 0.3:   # a line that is still being written: it must not count
        extra = random.choice([j for j in surv if j not in led] or [None])
        if extra is not None: txt += random.choice([f"{extra},PRP,01234", f"{extra},composite,0123456789abcdef,0/4,0.0000,1766700000,3,11", f"{extra},PR"]); trunc += 1
    open(W + "/ledger.csv", "w").write(txt)
    out = subprocess.run(["python3", "chance_now.py", W, str(B)], capture_output=True, text=True).stdout.split()
    drv = subprocess.run(["python3", DRV, "status", "--dir", W], capture_output=True, text=True).stdout
    # the driver reads a half-written line too (it holds the lock when it reads, so it never sees one): give it the whole lines only
    if not txt.endswith("\n"):
        open(W + "/ledger.csv", "w").write(txt[:txt.rindex("\n") + 1]); drv = subprocess.run(["python3", DRV, "status", "--dir", W], capture_output=True, text=True).stdout
    m = re.search(r"right end (\S+), left end (\S+)", drv); jr = None if m.group(1) == "None" else int(m.group(1)); jl = None if m.group(2) == "None" else int(m.group(2))
    prp_r = any(led.get(j) == "PRP" for j in right); prp_l = any(led.get(j) == "PRP" for j in left)
    want = "both" if (jr is not None and jl is not None) or (prp_r and prp_l) else "none" if jr is None and jl is None else "one"
    assert out and out[0] == want, (trial, out, want, drv)
    kinds[want] += 1
    if want == "one":
        side, end, need, ch = out[1], int(out[2]), int(out[3]), float(out[4])
        assert (side == "right" and end == jr) or (side == "left" and end == jl), (trial, out, drv)
        lnN = hexlen * 4 * math.log(2); q = 1.7810724179901979 * math.log(B) / lnN
        # a count made another way: walk outwards from the centre on the other side up to the bar
        bar = T - abs(end); cnt = 0
        for j in (left if side == "right" else right):
            if abs(j) > bar: break
            if j not in led: cnt += 1
        assert need == cnt, (trial, out, cnt)
        assert abs(ch - math.exp(cnt * math.log(1 - q))) < 2e-6, (trial, out, cnt, q)
        other = "left" if side == "right" else "right"; line3 = [l for l in drv.splitlines() if l.startswith("no prime between")][0]
        if "ABOVE THE TARGET" in line3: assert need == 0 and ch == 1.0, (trial, out, line3); sure += 1
        elif "more than the list holds" not in line3:
            mm = re.search(r"([\d,]+) more composite on the " + other, line3); assert mm and int(mm.group(1).replace(",", "")) == need, (trial, out, line3)
print("t_chance: PASS;", kinds, "| of the one-end states already above the target:", sure, "| trials with a half-written last line:", trunc)
