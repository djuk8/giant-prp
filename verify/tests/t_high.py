# primes above 2^32: resieve (--lo) against plain division with gmpy2.next_prime, small M, wide window
import random, subprocess, sys, os, shutil
from math import prod
import gmpy2
from gmpy2 import mpz
sys.path.insert(0, "."); from resieve import primes_to
rnd = random.Random(7); bits, P, X = 3000, 1000, 2000000; lo, B = 2 ** 33 + 12345, 2 ** 33 + 3 * 2 ** 26 - 777
M = mpz(rnd.getrandbits(bits)) | (1 << (bits - 1)); d = "/tmp/rs/high"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); open(d + "/M.hex", "w").write(M.digits(16) + "\n")
PP = mpz(prod(primes_to(P))); want = {}; q = gmpy2.next_prime(lo); n = 0; W = 2 * X + 1
while q <= B:
    n += 1; i = int((X - M % q) % q)
    while i < W:
        j = i - X
        if gmpy2.gcd(M + j, PP) == 1 and j not in want: want[j] = int(q)
        i += int(q)
    q = gmpy2.next_prime(q)
r = subprocess.run([sys.executable, "resieve.py", "run", "--base", d + "/M.hex", "--P", str(P), "--X", str(X), "--B", str(B), "--lo", str(lo), "--out", d + "/out", "--procs", "1"], capture_output=True, text=True)
got = dict(tuple(map(int, l.split())) for l in open(d + "/out/factors.txt"))
print(f"primes in ({lo}, {B}]: {n} by next_prime; resieve says: {[l for l in r.stdout.splitlines() if l.startswith('step 2 (')][0][:90]}")
print(f"kills by plain division: {len(want)}; by resieve: {len(got)}; the same lines: {got == want}; primes counted the same: {(' ' + str(n) + ' primes in') in r.stdout} -> {'ok' if got == want and (' ' + str(n) + ' primes in') in r.stdout and len(want) > 100 else 'WRONG'}")
