#!/usr/bin/env python3
# resieve.py - a second sieve for a giant-gap window, written from scratch (Python 3 and gmpy2, nothing else), v0.1.
# It checks the survivor list of the first sieve (sieve_giant.c) and writes down a prime factor for every number the
# first sieve removed. The numbers are M + j for -X <= j <= X; a survivor is a j with no prime factor up to B.
# RUN: resieve.py run --base w.M.hex --surv w.surv --info w.info --out DIR [--procs 32]
#  P, X, B and the counts to compare come from the notes of the first sieve (w.info), or from --P --X --B.
#  Step 1: every prime up to P, M mod p by plain division.
#  Step 2: every prime q in (P, B], M mod q for 16,384 primes at a time (product tree, then remainder tree); the
#  first and the last prime of every batch are checked by plain division. Finished pieces are kept in
#  DIR/chunks.txt, so a stopped run goes on where it was.
#  End: every factor found is checked by plain division; DIR/factors.txt gets a line "j q" for every j without
#  a factor up to P that a prime q in (P, B] divides (the smallest such q); the survivors are compared
#  with the list, both ways, and the counts with the first sieve's notes and with the known number of
#  primes up to B. Last line: RESIEVE: EXACT or RESIEVE: DIFFERENT.
# VERIFY: resieve.py verify --base w.M.hex --fac DIR/factors.txt [--P 1450000 --surv LIST --from A --to Z] [--procs 8]
#  checks every line of the factor file by plain division. With a range it also checks that every number from
#  M+A to M+Z has a prime factor up to P, or a checked line in the file, or is in LIST. Last line: VERIFY: PASS/FAIL.
import sys, os, re, time, argparse, hashlib, multiprocessing as mp
from math import isqrt
from bisect import bisect_right
from itertools import compress, islice
from gmpy2 import mpz
PI = {10 ** 9: 50847534, 10 ** 10: 455052511, 10 ** 11: 4118054813, 10 ** 12: 37607912018, 10 ** 13: 346065536839, 10 ** 14: 3204941750802}  # the number of primes up to 10^k

def primes_to(n):  # every prime up to n
    s = bytearray([1]) * (n + 1); s[0:2] = b"\0\0"
    for p in range(2, isqrt(n) + 1):
        if s[p]: s[p * p::p] = bytes(len(range(p * p, n + 1, p)))
    return list(compress(range(n + 1), s))

def primes_in(lo, hi, bp):  # the primes q with lo <= q < hi (lo > 2); bp = the primes up to sqrt(hi)
    lo |= 1; n = max(0, (hi - lo + 1) // 2); s = bytearray([1]) * n  # place i stands for lo + 2 i
    for p in bp[1:]:
        if p * p >= hi: break
        f = max(p * p, (lo + p - 1) // p * p); f += p * (f % 2 == 0)  # first odd multiple of p from lo and from p*p on
        if f < hi: i = (f - lo) // 2; s[i::p] = bytes(len(range(i, n, p)))
    return compress(range(lo, hi, 2), s)

def remainders(M, qs):  # M mod q for every q of the list
    tree = [[mpz(q) for q in qs]]
    while len(tree[-1]) > 1:  # products of neighbours, level by level
        a = tree[-1]; b = [a[i] * a[i + 1] for i in range(0, len(a) - 1, 2)]
        if len(a) & 1: b.append(a[-1])
        tree.append(b)
    r = [M % tree[-1][0]]
    for lev in range(len(tree) - 2, -1, -1):  # and down again: the remainder of a node from the remainder of its parent
        a = tree[lev]; r = [r[i >> 1] % a[i] for i in range(len(a))]
    return r

def work(job):  # one piece of step 2: the primes q with lo <= q < hi
    k, lo, hi = job; kills = []; n = 0; it = primes_in(lo, hi, BP); X, W, alive = GX, 2 * GX + 1, ALIVE
    while True:
        qs = list(islice(it, 16384))
        if not qs: break
        rs = [int(r) for r in remainders(GM, qs)]; n += len(qs)
        for t in (0, len(qs) - 1):
            if int(GM % qs[t]) != rs[t]: return k, lo, hi, -1, [(qs[t], rs[t])]
        for q, r in zip(qs, rs):
            i = (X - r) % q  # q divides M + j for j = -r (mod q); place i stands for j = i - X
            while i < W:
                if alive[i]: kills.append((i - X, q))
                i += q
    return k, lo, hi, n, kills

def wrong(part):  # how many lines "j q" are wrong: plain division of M + j by q
    return sum(1 for j, q in part if q < 2 or (GM + j) % q != 0)

def plain_check(pool, pairs):
    return sum(pool.map(wrong, [pairs[i:i + 2000] for i in range(0, len(pairs), 2000)]))

def run(a):
    global GM, GX, ALIVE, BP
    info = open(a.info).read() if a.info else ""
    def note(pat):
        m = re.search(pat, info); return int(m.group(1)) if m else None
    P = a.P or note(r"SIEVE GIANT: P=(\d+)"); X = a.X or note(r" X=(\d+)"); B = int(a.B) if a.B else note(r" B=(\d+)")
    if not (P and X and B and B > P): sys.exit("P, X and B are needed: give --info (the notes of the first sieve) or --P --X --B")
    lo0 = a.lo or P; hexs = open(a.base).read().strip(); GM = M = mpz(hexs, 16); GX = X; W = 2 * X + 1
    tag = f"# resieve M={hashlib.sha256(hexs.encode()).hexdigest()[:16]} X={X} P={P}"
    print(f"resieve: M has {M.bit_length()} bits, offsets -{X} to {X}, primes up to {B}, {a.procs} processes", flush=True)
    t0 = time.time(); sp = primes_to(max(P, isqrt(B) + 1)); nP = bisect_right(sp, P); BP = sp; ALIVE = alive = bytearray([1]) * W
    for p in sp[:nP]:
        i = (X - int(M % p)) % p; alive[i::p] = bytes(len(range(i, W, p)))
    aP = alive.count(1); n1, n2, n3, n4 = note(r" primes=(\d+)"), note(r"survivors after P: (\d+)"), note(r"primes_in_\(P,B\]=(\d+)"), note(r"after B: (\d+)")
    diff = []
    def eq(mine, his, who="the first sieve's note says"):
        if his is None: return "no note to compare"
        if mine != his: diff.append(who)
        return f"{who} {his}: {'EQUAL' if mine == his else 'DIFFERENT'}"
    rep = [f"step 1 ({time.time() - t0:.0f} s): {nP} primes up to {P} ({eq(nP, n1)})", f"numbers without a prime factor up to {P}: {aP} ({eq(aP, n2)})"]
    print("\n".join(rep), flush=True)
    C = 1 << 26; jobs = [(k, max(lo0 + 1, k * C), min(B + 1, (k + 1) * C)) for k in range(lo0 // C, B // C + 1)]
    os.makedirs(a.out, exist_ok=True); cf = os.path.join(a.out, "chunks.txt"); done = {}; ev = []
    if os.path.exists(cf) and os.path.getsize(cf):
        raw = open(cf, "rb").read(); cut = raw.rfind(b"\n") + 1
        if cut != len(raw): os.truncate(cf, cut)  # a line cut short by a stop: dropped
        lines = raw[:cut].decode().splitlines()
        if lines[0] != tag: sys.exit(f"{a.out} holds pieces of another window ({lines[0]}): use another --out")
        for line in lines[1:]:
            x = line.split(); done[(int(x[0]), int(x[1]), int(x[2]))] = int(x[3]); ev += [tuple(map(int, y.split(":"))) for y in x[4:]]
    else: open(cf, "w").write(tag + "\n")
    todo = [j for j in jobs if j not in done]; nq = sum(done[j] for j in jobs if j in done); t1 = tl = time.time()
    print(f"step 2: {len(jobs)} pieces of {C} numbers, {len(jobs) - len(todo)} of them kept from an earlier run", flush=True)
    with mp.get_context("fork").Pool(a.procs) as pool, open(cf, "a") as f:
        for i, (k, lo, hi, n, kl) in enumerate(pool.imap_unordered(work, todo), 1):
            if n < 0: sys.exit(f"RESIEVE: STOPPED. The tree gave M mod {kl[0][0]} = {kl[0][1]}, plain division says otherwise. Nothing of this run counts.")
            f.write(f"{k} {lo} {hi} {n} " + " ".join(f"{j}:{q}" for j, q in kl) + "\n"); f.flush(); nq += n; ev += kl
            if time.time() - tl > a.say or i == len(todo):
                tl = time.time(); el = tl - t1; print(f"  {time.strftime('%d %b %H:%M')}  piece {i} of {len(todo)}, {nq} primes done, {el / 3600:.2f} h so far, about {el / i * (len(todo) - i) / 3600:.2f} h to go", flush=True)
        fac = {}
        for j, q in ev:
            if lo0 < q <= B and (j not in fac or q < fac[j]): fac[j] = q
        pairs = sorted(fac.items()); bad = plain_check(pool, pairs)
    with open(os.path.join(a.out, "factors.txt"), "w") as f: f.write("".join(f"{j} {q}\n" for j, q in pairs))
    mine = set(compress(range(-X, X + 1), alive)) - set(fac); lst = set(int(x) for x in open(a.surv).read().split()) if a.surv else None
    rep += [f"step 2 ({(time.time() - t1) / 3600:.2f} h): {nq} primes in ({lo0}, {B}] ({eq(nq, n3 if lo0 == P else None)})"
            + (f"; with those of step 1 that is {nP + nq} primes up to {B} ({eq(nP + nq, PI[B], 'the known count is')})" if lo0 == P and B in PI else ""),
            f"factors found for {len(pairs)} numbers that have none up to {P}; checked by plain division: {len(pairs) - bad} right, {bad} wrong; file {a.out}/factors.txt",
            f"survivors of this sieve: {len(mine)} ({eq(len(mine), n4 if lo0 == P else None)})"]
    ok = bad == 0 and not diff
    if lst is not None:
        extra = sorted(lst - mine); miss = sorted(mine - lst); ok = ok and not extra and not miss
        rep.append(f"the list {a.surv}: {len(lst)} offsets; in the list but with a prime factor up to {B}: {len(extra)}; not in the list but without one: {len(miss)}")
        for j in extra[:5]:
            q = fac.get(j) or next((p for p in sp[:nP] if (M + j) % p == 0), 0) if abs(j) <= X else 0
            rep.append(f"  in the list, yet {q} divides M{j:+d}" if q else f"  in the list, outside the window: {j}")
        for j in miss[:5]: rep.append(f"  not in the list, and this sieve finds no factor up to {B}: M{j:+d}")
        if extra: rep.append("  (a number of the first kind costs a test and nothing else)")
        if miss: rep.append("  (a number of the second kind must be looked at: either the first sieve removed a number it should have kept, or this one missed a factor)")
        rep.append("RESIEVE: EXACT. The same survivors, and every removed number has a checked prime factor." if ok else "RESIEVE: DIFFERENT. See the lines above.")
    else: rep.append("RESIEVE: no list given, nothing compared." if ok else "RESIEVE: DIFFERENT. See the lines above.")
    open(os.path.join(a.out, "report.txt"), "w").write("\n".join(rep) + "\n"); print("\n".join(rep[2:]), flush=True); sys.exit(0 if ok else 2)

def verify(a):
    global GM
    GM = M = mpz(open(a.base).read().strip(), 16); pairs = [tuple(map(int, l.split())) for l in open(a.fac) if l.strip()]
    with mp.get_context("fork").Pool(a.procs) as pool: bad = plain_check(pool, pairs)
    print(f"factor file: {len(pairs)} lines, {len(pairs) - bad} right by plain division, {bad} wrong"); ok = bad == 0
    if a.frm is not None and a.to is not None:
        if not a.P: sys.exit("a range needs --P")
        A, Z = a.frm, a.to; n = Z - A + 1; cov = bytearray(n); ns = nb = 0
        for p in primes_to(a.P):
            i = (-int(M % p) - A) % p; cov[i::p] = b"\x01" * len(range(i, n, p))
        for j, q in pairs:
            if A <= j <= Z and not cov[j - A]: cov[j - A] = 2
        for j in (int(x) for x in open(a.surv).read().split()) if a.surv else ():
            if A <= j <= Z:
                if cov[j - A]: nb += 1
                else: cov[j - A] = 3; ns += 1
        left = cov.count(0); ok = ok and left == 0
        print(f"numbers from M{A:+d} to M{Z:+d}: {n}; with a prime factor up to {a.P}: {cov.count(1)}; with a checked line in the factor file: {cov.count(2)}; in the list: {ns}"
              + (f" (and {nb} listed ones that have a factor)" if nb else "") + f"; none of the three: {left}")
    print("VERIFY: PASS" if ok else "VERIFY: FAIL"); sys.exit(0 if ok else 2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "verify"]); ap.add_argument("--base", required=True)
    ap.add_argument("--surv"); ap.add_argument("--info"); ap.add_argument("--out"); ap.add_argument("--fac"); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--P", type=int); ap.add_argument("--X", type=int); ap.add_argument("--B", type=float); ap.add_argument("--lo", type=int)
    ap.add_argument("--from", dest="frm", type=int); ap.add_argument("--to", type=int); ap.add_argument("--say", type=float, default=600)
    a = ap.parse_args()
    if a.mode == "run":
        if not a.out: sys.exit("run needs --out DIR")
        run(a)
    else:
        if not a.fac: sys.exit("verify needs --fac FILE")
        verify(a)
