# deliberate faults in resieve.py: each must end in something other than "RESIEVE: EXACT" on a window where the right program says EXACT
import subprocess, sys, os, shutil
S = "/tmp/smoke7/giant_v06"; src = open("resieve.py").read()
faults = [
 ("every second remainder one too high",          "rs = [int(r) for r in remainders(GM, qs)]", "rs = [int(r) + (t & 1) for t, r in enumerate(remainders(GM, qs))]"),
 ("remainder taken from the neighbour's parent",  "r = [r[i >> 1] % a[i] for i in range(len(a))]", "r = [r[(i >> 1) ^ (lev == 3 and (i >> 1) + 1 < len(r))] % a[i] for i in range(len(a))]"),
 ("step 1 leaves out the prime 13",               "for p in sp[:nP]:\n        i = (X - int(M % p)) % p; alive", "for p in sp[:nP]:\n        if p == 13: continue\n        i = (X - int(M % p)) % p; alive"),
 ("the first prime of every batch dropped",       "qs = list(islice(it, 16384))\n        if not qs: break", "qs = list(islice(it, 16384))[1:]\n        if not qs: break"),
 ("only the first hit of a prime in the window",  "                i += q\n    return k, lo, hi, n, kills", "                break\n    return k, lo, hi, n, kills"),
 ("hit one place too far",                        "if alive[i]: kills.append((i - X, q))", "if alive[i]: kills.append((i - X + 1, q))"),
 ("sieve of the primes starts one multiple late", "f += p * (f % 2 == 0)", "f += p * (f % 2 == 0) + 2 * p"),
 ("the last piece of the number line left out",   "for k in range(lo0 // C, B // C + 1)]", "for k in range(lo0 // C, B // C)]"),
 ("largest prime kept instead of the smallest",   "(j not in fac or q < fac[j])", "(j not in fac or q > fac[j])"),
]
res = []
for L, B in (("w2_deep", None), ("w2_e13", None)):
    for name, old, new in faults:
        if L == "w2_e13" and name not in ("the last piece of the number line left out", "only the first hit of a prime in the window"): continue
        assert src.count(old) == 1, name; open("/tmp/rs/fault.py", "w").write(src.replace(old, new)); shutil.rmtree("/tmp/rs/fo", ignore_errors=True)
        r = subprocess.run([sys.executable, "/tmp/rs/fault.py", "run", "--base", f"{S}/{L}.M.hex", "--surv", f"{S}/{L}.surv", "--info", f"{S}/{L}.info", "--out", "/tmp/rs/fo", "--procs", "2"], capture_output=True, text=True)
        out = r.stdout + r.stderr; caught = r.returncode != 0 and "RESIEVE: EXACT" not in out
        how = "stopped by the plain check of the tree" if "STOPPED" in out else ", ".join(x for x, c in (("count differs from the note", "DIFFERENT)" in out), ("factor lines wrong", ", 0 wrong" not in out and "wrong" in out), ("list differs", "RESIEVE: DIFFERENT" in out)) if c)
        if name == "largest prime kept instead of the smallest":      # harmless for the verdict by design: every factor is still a factor; it must show in the file
            a = open("/tmp/rs/fo/factors.txt").read(); b = open(f"/tmp/rs/{L}/factors.txt").read(); caught = a != b; how = "verdict EXACT as it must be (any factor proves the number composite); the file differs from the right one"
        res.append(caught); print(f"{L}: {name}: {'caught' if caught else 'NOT CAUGHT'} ({how})")
print(f"FAULTS: {sum(res)} of {len(res)} caught")
