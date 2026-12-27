# brute force against resieve.py on a small window: survivors, the factor file, the damaged list, verify
import random, subprocess, sys, os, shutil
from math import prod
import gmpy2
from gmpy2 import mpz
sys.path.insert(0, "."); from resieve import primes_to
def case(seed, bits, P, X, B, procs=2):
    rnd = random.Random(seed); M = mpz(rnd.getrandbits(bits)) | (1 << (bits - 1)); d = f"/tmp/rs/c{seed}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    open(d + "/M.hex", "w").write(M.digits(16) + "\n"); pr = primes_to(B); small = [p for p in pr if p <= P]; big = [p for p in pr if p > P]
    PP = mpz(prod(small)); BB = mpz(prod(big)); surv = []; fac = {}; aP = 0
    for j in range(-X, X + 1):
        n = M + j
        if gmpy2.gcd(n, PP) > 1: continue
        aP += 1; g = gmpy2.gcd(n, BB)
        if g == 1: surv.append(j)
        else: fac[j] = int(g) if gmpy2.is_prime(g) else next(p for p in big if g % p == 0)
    open(d + "/list.txt", "w").write("".join(f"{j}\n" for j in surv))
    open(d + "/w.info", "w").write(f"SIEVE GIANT: P={P} primes={len(small)} off_zero=0 (file lines 0) t=0 bits={bits} digits=0 X={X} B={B} primes_in_(P,B]={len(big)}\n"
                                   f"SIEVE GIANT: survivors after P: {aP}, after B: {len(surv)} (ratio 0, ln P / ln B = 0), right 0, left 0, centre dead\n")
    r = subprocess.run([sys.executable, "resieve.py", "run", "--base", d + "/M.hex", "--surv", d + "/list.txt", "--info", d + "/w.info", "--out", d + "/out", "--procs", str(procs)], capture_output=True, text=True)
    got = dict(tuple(map(int, l.split())) for l in open(d + "/out/factors.txt"))
    ok1 = r.returncode == 0 and "RESIEVE: EXACT" in r.stdout and got == fac and r.stdout.count("EQUAL") == 4 and "DIFFERENT" not in r.stdout
    print(f"case {seed}: {bits} bits, P {P}, X {X}, B {B}: brute force {len(surv)} survivors, {len(fac)} factor lines; resieve exit {r.returncode}, factor file equal: {got == fac}, four counts equal: {r.stdout.count('EQUAL') == 4} -> {'ok' if ok1 else 'WRONG'}")
    if not ok1: print(r.stdout[-1500:], r.stderr[-800:])
    # a damaged list: one survivor taken out, one number with a factor in (P, B] put in, one number with a factor up to P put in
    dead_small = next(j for j in range(5, X) if gmpy2.gcd(M + j, PP) > 1); kj = sorted(fac)[len(fac) // 2]; out = surv[len(surv) // 3]
    open(d + "/bad.txt", "w").write("".join(f"{j}\n" for j in sorted(set(surv) - {out} | {kj, dead_small})))
    r2 = subprocess.run([sys.executable, "resieve.py", "run", "--base", d + "/M.hex", "--surv", d + "/bad.txt", "--info", d + "/w.info", "--out", d + "/out", "--procs", str(procs)], capture_output=True, text=True)
    ok2 = r2.returncode == 2 and "RESIEVE: DIFFERENT" in r2.stdout and "with a prime factor up to %d: 2; not in the list but without one: 1" % B in r2.stdout and f"M{out:+d}" in r2.stdout and f"{fac[kj]} divides M{kj:+d}" in r2.stdout and "kept from an earlier run" in r2.stdout
    print(f"  damaged list (one survivor out, two dead numbers in): exit {r2.returncode} -> {'ok' if ok2 else 'WRONG'}"); 
    if not ok2: print(r2.stdout[-1500:], r2.stderr[-800:])
    for l in r2.stdout.splitlines()[-7:]: print("      " + l[:170])
    # verify: the factor file; one line changed; a range with the list; the range with a survivor missing
    v = lambda *x: subprocess.run([sys.executable, "resieve.py", "verify", "--base", d + "/M.hex", "--procs", "2"] + list(x), capture_output=True, text=True)
    a = v("--fac", d + "/out/factors.txt"); lines = open(d + "/out/factors.txt").read().splitlines(); j, q = lines[7].split(); lines[7] = f"{j} {int(q) + 2}"
    open(d + "/f_bad.txt", "w").write("\n".join(lines) + "\n"); b = v("--fac", d + "/f_bad.txt")
    A, Z = -X // 2, X // 3; c = v("--fac", d + "/out/factors.txt", "--P", str(P), "--surv", d + "/list.txt", "--from", str(A), "--to", str(Z))
    inr = [s for s in surv if A <= s <= Z]; open(d + "/l_bad.txt", "w").write("".join(f"{s}\n" for s in surv if s != inr[3]))
    e = v("--fac", d + "/out/factors.txt", "--P", str(P), "--surv", d + "/l_bad.txt", "--from", str(A), "--to", str(Z))
    lines2 = [l for l in open(d + "/out/factors.txt").read().splitlines() if not (A <= int(l.split()[0]) <= Z and int(l.split()[0]) == [k for k in sorted(fac) if A <= k <= Z][2])]
    open(d + "/f_short.txt", "w").write("\n".join(lines2) + "\n"); g = v("--fac", d + "/f_short.txt", "--P", str(P), "--surv", d + "/list.txt", "--from", str(A), "--to", str(Z))
    ok3 = (a.returncode, b.returncode, c.returncode, e.returncode, g.returncode) == (0, 2, 0, 2, 2) and "1 wrong" in b.stdout and "none of the three: 0" in c.stdout and "none of the three: 1" in e.stdout and "none of the three: 1" in g.stdout
    print(f"  verify: good file {a.returncode}, one line changed {b.returncode}, range {c.returncode}, range with a survivor missing {e.returncode}, range with a factor line missing {g.returncode} -> {'ok' if ok3 else 'WRONG'}")
    print("      " + c.stdout.strip().splitlines()[-2][:230])
    return ok1 and ok2 and ok3
res = [case(1, 3000, 1000, 30000, 300000), case(2, 2000, 97, 5000, 2000003), case(3, 5000, 20000, 200000, 3000000), case(4, 700, 2, 3000, 150000, procs=1)]
print("SMALL CASES:", "PASS" if all(res) else "FAIL", res)
