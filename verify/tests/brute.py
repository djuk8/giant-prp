#!/usr/bin/env python3
# brute.py - an independent count of the numbers strictly between two offsets of a small test window: with a prime factor
# up to P / with a factor in (P, B] only / with none up to B. Plain trial division and a gcd, no sieve.  brute.py M.hex A Z P B
import sys, gmpy2
M = gmpy2.mpz(open(sys.argv[1]).read().strip(), 16); A, Z, P, B = (int(x) for x in sys.argv[2:6])
ps = [p for p in range(2, P + 1) if gmpy2.is_prime(p)]; big = gmpy2.primorial(B) // gmpy2.primorial(P); c1 = c2 = c3 = 0
for j in range(A + 1, Z):
    N = M + j
    if any(N % p == 0 for p in ps): c1 += 1
    elif gmpy2.gcd(N, big % N) > 1: c2 += 1
    else: c3 += 1
print(f"   brute force: {Z - A - 1} numbers between = {c1} with a prime factor up to {P} + {c2} with a larger factor up to {B} + {c3} with none")
