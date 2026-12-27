#!/usr/bin/env python3
# t_take.py - take_over.py: the good case and every reason to refuse; a refusal must leave the window as it was
import os, shutil, subprocess, random
R = "/tmp/t_take"; random.seed(5)
def mk(name, offs, B, M="abc123", notes=True, count=None):
    open(f"{R}/sv/{name}.surv", "w").write("".join(f"{j}\n" for j in offs)); open(f"{R}/sv/{name}.M.hex", "w").write(M + "\n")
    open(f"{R}/sv/{name}.info", "w").write(f"SIEVE GIANT: P=2003 primes=304 off_zero=8 (file lines 0) t=7 bits=2813 digits=847 X=60000 B={B} primes_in_(P,B]=1\n")
    open(f"{R}/sv/{name}_sieve.txt", "w").write(f"SIEVE GIANT: survivors after P: 9999, after B: {len(offs) if count is None else count} (ratio)\n" if notes else "still running\n")
def window(offs, prps=(), tested=(), depth=None):
    shutil.rmtree(R, ignore_errors=True); os.makedirs(R + "/sv"); os.makedirs(R + "/w")
    open(R + "/w/surv.txt", "w").write("".join(f"{j}\n" for j in offs)); open(R + "/w/M.hex", "w").write("abc123\n"); open(R + "/w/target.txt", "w").write("3000")
    rows = [f"{j},{'PRP' if j in prps else 'composite'},0123456789abcdef,0/4,0.0000,1766700000,1,11\n" for j in list(tested) + list(prps)]
    open(R + "/w/ledger.csv", "w").write("j,verdict,res64,gec,maxerr,unix_time,device,batch_seconds\n" + "".join(rows))
    if depth is not None: open(R + "/w/FROM.txt", "w").write(f"list n16_t0\ndepth {depth}\nmade now\n")
def run(name):
    before = {f: open(f"{R}/w/{f}").read() for f in os.listdir(R + "/w")}
    p = subprocess.run(["python3", "take_over.py", R + "/w", f"{R}/sv/{name}"], capture_output=True, text=True); out = p.stdout.strip()
    after = {f: open(f"{R}/w/{f}").read() for f in os.listdir(R + "/w")}
    return p.returncode, out, before == after, after
old = sorted(random.sample([j for j in range(-5000, 5001) if j], 600)); new = sorted(random.sample(old, 540)); n = 0
def must_refuse(label, word, **kw):
    global n; rc, out, same, _ = run("L"); n += 1
    assert rc != 0 and out.startswith("refused") and word in out and same, (label, rc, out, same); print(f"  refused as it must: {label}: {out[:110]}")
# the good case, without and with a FROM.txt
for depth in (None, 10 ** 6):
    window(old, prps=[new[100]], tested=new[90:100], depth=depth); mk("L", new, 10 ** 13)
    rc, out, same, after = run("L"); assert rc == 0 and out.startswith("taken") and not same, (rc, out)
    assert after["surv.txt"] == "".join(f"{j}\n" for j in new) and after["surv_before_10000000000000.txt"] == "".join(f"{j}\n" for j in old), "lists"
    assert "depth 10000000000000\n" in after["FROM.txt"] and after["FROM.txt"].count("depth ") == 1 and ("list n16_t0\n" in after["FROM.txt"]) == (depth is not None), after["FROM.txt"]
    assert not os.path.exists(R + "/w/surv.new"); print("  taken:", out[:110], "| FROM.txt:", after["FROM.txt"].replace("\n", " / ")[:120])
    rc, out, same, _ = run("L"); assert rc != 0 and "not deeper" in out and same, out; print("  a second time:", out)
window(old, depth=10 ** 12); mk("L", new, 10 ** 13, M="abc124"); must_refuse("another centre", "another centre")
window(old); mk("L", new, 10 ** 13, notes=False); must_refuse("the sieve has not finished", "not complete")
window(old); mk("L", new[:400], 10 ** 13, count=540); must_refuse("a list cut short", "the sieve's notes say 540")
window(old); mk("L", new[:300] + [new[299]] + new[300:], 10 ** 13); must_refuse("an offset twice", "not sorted")
window(old); mk("L", sorted(new[:-1] + [0]), 10 ** 13); must_refuse("the list holds 0", "holds 0")
extra = next(j for j in range(-5000, 5001) if j and j not in old); window(old); mk("L", sorted(new + [extra]), 10 ** 13); must_refuse("an offset the window does not have", "does not hold")
window(old); mk("L", old, 10 ** 13); must_refuse("the same list again", "not a deeper list")
window(old); mk("L", old[:200], 10 ** 13); must_refuse("less than half of the list", "not a deeper list")
lost = [j for j in old if j not in new][0]; window(old, prps=[lost]); mk("L", new, 10 ** 13); must_refuse("a probable prime of this window is missing", "THE SIEVE OF THIS LIST MUST BE LOOKED AT")
window(old); mk("L", [j for j in old if abs(j) <= 3600], 10 ** 13); must_refuse("a deeper list of a narrower stretch", "another width")
window(old, depth=10 ** 13); mk("L", new, 10 ** 13); must_refuse("the window is that deep already", "not deeper")
window(old, depth=10 ** 12); mk("L", new, 10 ** 12); must_refuse("the default depth of a window without notes", "not deeper")
window(old); os.remove(R + "/w/ledger.csv"); mk("L", new, 10 ** 13); rc, out, same, _ = run("L"); assert rc != 0 and "cannot read" in out and same; print("  refused as it must: no ledger:", out[:80])
print(f"t_take: PASS (2 good cases, {n + 3} refusals, the window untouched after every refusal)")
