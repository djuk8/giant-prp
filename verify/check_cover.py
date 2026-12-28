#!/usr/bin/env python3
# check_cover.py - does the published cover define the published centre? v0.1. It reads only.
#  check_cover.py [DIR] [--P 1450000]      DIR holds M.hex and cover.txt (a packed result), default "."
# cover.txt has one line "p r" for every prime p whose class is not 0: M + r is a multiple of p.
# Every other prime up to P has class 0: it divides M. Last line: COVER: PASS or COVER: FAIL.
import os, sys, gmpy2
args = sys.argv[1:]; P = 0
if "--P" in args: i = args.index("--P"); P = int(args[i + 1]); del args[i:i + 2]
d = args[0] if args else "."
M = gmpy2.mpz(open(os.path.join(d, "M.hex")).read().strip(), 16)
rows = [tuple(int(x) for x in l.split()[:2]) for l in open(os.path.join(d, "cover.txt")) if l.strip() and l.split()[0].isdigit()]
cls = dict(rows); bad = [p for p, r in rows if (M + r) % p != 0 or not gmpy2.is_prime(p) or not 0 < r < p]
print(f"cover.txt: {len(rows)} lines for {len(cls)} primes; {len(rows) - len(bad)} fit the centre, {len(bad)} do not" + (f" (first: {bad[:5]})" if bad else ""))
ok = not bad and len(cls) == len(rows)
if P:
    n = 0; zero = 0; miss = []; p = gmpy2.mpz(2)
    while p <= P:
        n += 1
        if int(p) not in cls:
            zero += 1
            if M % p != 0: miss.append(int(p))
        p = gmpy2.next_prime(p)
    print(f"primes up to {P}: {n}; with class 0: {zero}, of them dividing the centre: {zero - len(miss)}" + (f"; NOT dividing: {miss[:5]}" if miss else ""))
    ok = ok and not miss and all(q <= P for q in cls)
print("COVER: PASS" if ok else "COVER: FAIL")
