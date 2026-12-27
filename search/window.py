#!/usr/bin/env python3
# window.py - run one giant-gap window: find the two ends of the gap around the centre, with a ledger of every test (v0.3, 2026-12-25)
# v0.3: the order of the tests (Mario's question of 25 Dec). On each side the survivors are tested from the centre outwards
#  until the first PRP with every nearer one tested composite: that PRP is the end of that side. Which side gets the next batch:
#  --order near (the default): the side whose next candidate is nearer to the centre. The cover leaves the fewest survivors
#  near the centre, so this makes a run without a prime longer than the target in the fewest tests, and from that moment
#  the window is sure to end in a record candidate, before either end is known.
#  --order right: the order of v0.1 and v0.2, the right side to its end, then the left side.
#  The order changes when we know, not what a window costs or its chance: every survivor between the two ends is tested once
#  in any order. A side with nothing to hand out (its last candidates are in flight on other cards) passes the turn.
#  Also new: status prints the stretch known to hold no prime and what the target still needs; STOP_<device> stops one card.
# v0.2: the progress lines of giant_prp go to log_<device>.txt in the window directory while a batch runs (v0.1 kept them hidden).
#  window.py init  --dir W --surv w1.surv --base w1.M.hex [--target 16045848]
#  window.py work  --dir W --bin ./giant_prp --device 0 [--batch 64] [--order near] [--extra "--check 100000"]  one worker per card
#  window.py status --dir W [--order near]
# Files in W: M.hex, surv.txt, ledger.csv (j,verdict,res64,gec,maxerr,unix_time,device,batch_seconds), claim_<device>.txt,
# RESULT.txt when both ends are known, STOP (touch it: workers finish their batch and leave; STOP_<device>: that card only),
# prp_<j>.txt (decimal, for the referee).
# A test with gec alarms is still valid (the check repaired it); a worker stops if giant_prp fails.
import sys, os, argparse, subprocess, time, fcntl, re, shutil, math

def lock(d):
    f = open(os.path.join(d, ".lock"), "w"); fcntl.flock(f, fcntl.LOCK_EX); return f
def load(d):
    surv = [int(x) for x in open(os.path.join(d, "surv.txt")).read().split()]
    led = {}
    p = os.path.join(d, "ledger.csv")
    if os.path.exists(p):
        for line in open(p):
            a = line.strip().split(",")
            if len(a) >= 2 and a[0].lstrip("-").isdigit(): led[int(a[0])] = a[1]
    claimed = set()
    for fn in os.listdir(d):
        if fn.startswith("claim_"): claimed |= {int(x) for x in open(os.path.join(d, fn)).read().split()}
    return surv, led, claimed
def side_state(offs, led):
    """offs in testing order. Returns (end, untested_before_end): end = first PRP with everything before it tested, else None."""
    first_prp = None
    for i, j in enumerate(offs):
        if led.get(j) == "PRP": first_prp = i; break
    lim = len(offs) if first_prp is None else first_prp
    todo = [j for j in offs[:lim] if j not in led]
    if first_prp is not None and not todo: return offs[first_prp], []
    return None, todo
def plan(surv, led, claimed, k, order="near"):
    """Returns (right end or None, left end or None, the next batch, the side of that batch or "done")."""
    right = sorted(j for j in surv if j > 0); left = sorted((j for j in surv if j < 0), key=lambda j: -j)
    jr, todo_r = side_state(right, led)
    if order == "right":  # v0.2: the right side to its end, then the left side
        if jr is None: return None, None, [j for j in todo_r if j not in claimed][:k], "right"
        jl, todo_l = side_state(left, led)
        if jl is None: return jr, None, [j for j in todo_l if j not in claimed][:k], "left"
        return jr, jl, [], "done"
    jl, todo_l = side_state(left, led)
    if jr is not None and jl is not None: return jr, jl, [], "done"
    br = [j for j in todo_r if j not in claimed][:k]; bl = [j for j in todo_l if j not in claimed][:k]
    if br and bl: side = "left" if -bl[0] < br[0] else "right"  # both sides open: the nearer candidate goes first
    else: side = "right" if br else "left" if bl else "right" if jr is None else "left"
    return jr, jl, (br if side == "right" else bl), side
def run_text(surv, led, tgt):
    """One line for status: the stretch around the centre known to hold no prime, and what the target still needs."""
    right = sorted(j for j in surv if j > 0); left = sorted((j for j in surv if j < 0), key=lambda j: -j)
    def edge(offs, step):  # outwards: the first survivor not tested composite, and what it is
        for j in offs:
            if led.get(j, "PRP") == "PRP": return j, ("end" if j in led else "next")
        return (offs[-1] if offs else 0) + step, "list"  # the whole list of this side is composite: the edge lies beyond it
    b, kb = edge(right, 1); a, ka = edge(left, -1); done = ka == "end" and kb == "end"
    what = lambda k, side: f"the {side} end" if k == "end" else "next to test" if k == "next" else "past the end of the list"
    txt = f"no prime between M{a:+,d} ({what(ka, 'left')}) and M{b:+,d} ({what(kb, 'right')}): the gap is {'' if done else 'at least '}{b - a:,}"
    if not tgt: return txt
    if b - a > tgt: return txt + f", ABOVE THE TARGET {tgt:,}" + ("" if done else ": a record candidate wherever the open end" + (" lies" if "end" in (ka, kb) else "s lie"))
    if done: return txt + f", below the target {tgt:,}"
    need = []  # a side can close the distance alone if its list reaches far enough
    if ka != "end": need.append(f"{sum(1 for j in left if j not in led and -j <= tgt - b):,} more composite on the left" if left and b - left[-1] + 1 > tgt else "more than the list holds on the left")
    if kb != "end": need.append(f"{sum(1 for j in right if j not in led and j <= tgt + a):,} more composite on the right" if right and right[-1] + 1 - a > tgt else "more than the list holds on the right")
    return txt + f"; the target {tgt:,} needs " + " or ".join(need)
def lnM(d):
    return (len(open(os.path.join(d, "M.hex")).read().strip()) * 4) * math.log(2)
def result_text(d, jr, jl, led, surv):
    gap = jr - jl; ln = lnM(d); n = sum(1 for j in surv if j in led)
    tgt = int(open(os.path.join(d, "target.txt")).read()) if os.path.exists(os.path.join(d, "target.txt")) else 0
    return (f"WINDOW DONE: gap {gap} from M{jl:+d} to M{jr:+d}, merit {gap / ln:.4f}, about {ln / math.log(10):.0f} digits, {n} tests in the ledger"
            + (f", target {tgt}: {'RECORD CANDIDATE' if gap > tgt else 'below the target'}" if tgt else "") + "\nBoth ends are PRP by giant_prp only: run the referee (PFGW, 3 bases) on prp_*.txt before any claim.\n")

ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["init", "work", "status"]); ap.add_argument("--dir", required=True)
ap.add_argument("--surv"); ap.add_argument("--base"); ap.add_argument("--target", type=int, default=0)
ap.add_argument("--bin"); ap.add_argument("--device", type=int, default=0); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--extra", default="")
ap.add_argument("--order", choices=["near", "right"], default="near")
a = ap.parse_args(); d = a.dir

if a.cmd == "init":
    if os.path.exists(os.path.join(d, "ledger.csv")): sys.exit("this window already has a ledger: not touching it")
    os.makedirs(d, exist_ok=True); shutil.copy(a.surv, os.path.join(d, "surv.txt")); shutil.copy(a.base, os.path.join(d, "M.hex"))
    if a.target: open(os.path.join(d, "target.txt"), "w").write(str(a.target))
    surv = [int(x) for x in open(os.path.join(d, "surv.txt")).read().split()]
    if not surv or 0 in surv or surv != sorted(surv): sys.exit("bad survivor file (empty, holds 0, or not sorted)")
    open(os.path.join(d, "ledger.csv"), "w").write("j,verdict,res64,gec,maxerr,unix_time,device,batch_seconds\n")
    print(f"window ready in {d}: {sum(j > 0 for j in surv)} right and {sum(j < 0 for j in surv)} left survivors, {lnM(d) / math.log(10):.0f} digits")
elif a.cmd == "status":
    surv, led, claimed = load(d); jr, jl, nxt, phase = plan(surv, led, claimed, a.batch, a.order)
    nr = sum(1 for j in led if j > 0); nl = sum(1 for j in led if j < 0); prps = sorted(j for j, v in led.items() if v == "PRP")
    print(f"phase {phase}: tested right {nr}, left {nl}, in flight {len(claimed)}, PRPs at {prps if prps else 'none yet'}, right end {jr}, left end {jl}")
    if nxt: print(f"next offsets: {nxt[0]} .. {nxt[-1]}")
    tp = os.path.join(d, "target.txt"); print(run_text(surv, led, int(open(tp).read()) if os.path.exists(tp) else 0))
    if phase == "done": print(result_text(d, jr, jl, led, surv), end="")
else:
    if not a.bin: sys.exit("work needs --bin")
    me = os.path.join(d, f"claim_{a.device}.txt")
    if os.path.exists(me): os.remove(me)  # a restart of this card drops its old claim
    while True:
        if os.path.exists(os.path.join(d, "STOP")) or os.path.exists(os.path.join(d, f"STOP_{a.device}")): print("STOP file: leaving"); break
        lk = lock(d); surv, led, claimed = load(d); jr, jl, batch, phase = plan(surv, led, claimed, a.batch, a.order)
        if phase == "done":
            txt = result_text(d, jr, jl, led, surv); open(os.path.join(d, "RESULT.txt"), "w").write(txt); lk.close(); print(txt, end=""); break
        if not batch:
            lk.close()
            if not claimed: sys.exit(f"side {phase}: survivors used up without an end. Sieve a wider window (--X) and init a new directory with the old ledger.")
            time.sleep(5 if a.batch < 16 else 60); continue  # the other cards hold what is left of this side
        open(me, "w").write(" ".join(str(j) for j in batch)); lk.close()
        res = os.path.join(d, f"res_{a.device}.txt"); t0 = time.time()
        if os.path.exists(res): os.remove(res)
        logp = os.path.join(d, f"log_{a.device}.txt")
        with open(logp, "a") as lf:
            lf.write(f"--- batch of {len(batch)} on the {phase} side, {batch[0]} .. {batch[-1]}, started {time.strftime('%Y-%m-%d %H:%M:%S')}\n"); lf.flush()
            p = subprocess.run([a.bin, "--base", os.path.join(d, "M.hex"), "--offs", ",".join(str(j) for j in batch), "--device", str(a.device), "--out", res] + a.extra.split(),
                               stdout=subprocess.PIPE, stderr=lf, text=True)
        lines = [l for l in p.stdout.splitlines() if l.startswith("GIANT")]
        if p.returncode != 0 or len(lines) != len(batch):
            open(os.path.join(d, f"FAILED_{a.device}.txt"), "w").write(p.stdout[-4000:] + f"\n--- exit {p.returncode}; the program's own messages are at the end of log_{a.device}.txt\n")
            sys.exit(f"giant_prp failed on device {a.device} (exit {p.returncode}, {len(lines)} of {len(batch)} lines): see FAILED_{a.device}.txt and log_{a.device}.txt; the claim stays")
        dt = time.time() - t0; rows = []
        for j, l in zip(batch, lines):
            g = dict(re.findall(r"(\w+)=(\S+)", l))
            if int(g["idx"]) != batch.index(j): sys.exit("line order does not match the batch")
            rows.append(f"{j},{g['verdict']},{g['res64']},{g.get('gec', '')},{g['maxerr']},{int(time.time())},{a.device},{dt:.0f}\n")
            if g["verdict"] == "PRP":
                try:
                    import gmpy2
                    open(os.path.join(d, f"prp_{j}.txt"), "w").write(gmpy2.mpz(open(os.path.join(d, "M.hex")).read().strip(), 16).__add__(j).digits(10) + "\n")
                except ImportError: pass
                print(f"PRP at offset {j}", flush=True)
        lk = lock(d)
        with open(os.path.join(d, "ledger.csv"), "a") as f: f.write("".join(rows)); f.flush(); os.fsync(f.fileno())
        os.remove(me); lk.close()
        print(f"device {a.device}: {len(batch)} tests on the {phase} side ({batch[0]} .. {batch[-1]}) in {dt:.0f} s", flush=True)
