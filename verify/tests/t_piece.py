import time, sys
from math import isqrt
from gmpy2 import mpz
import resieve as R
M = mpz(open("/tmp/rs/full/wf9.M.hex").read().strip(), 16); X = 32000000; R.GM = M; R.GX = X; R.ALIVE = bytearray([1]) * (2 * X + 1)
C = 1 << 26
for B, k in ((10 ** 9, 14), (10 ** 10, 148), (10 ** 11, 1489), (10 ** 12, 14900), (10 ** 13, 149010)):
    R.BP = R.primes_to(isqrt(B) + 1000); t0 = time.time(); kk, lo, hi, n, kills = R.work((k, k * C, (k + 1) * C)); dt = time.time() - t0
    t1 = time.time(); m = sum(1 for _ in R.primes_in(k * C, (k + 1) * C, R.BP)); tg = time.time() - t1
    print(f"piece {k} (numbers near {k * C:.3g}): {n} primes, {dt:.2f} s = {dt / n * 1e6:.2f} us a prime (making the primes alone: {tg:.2f} s = {tg / n * 1e6:.2f} us), hits in the window: {len(kills)}", flush=True)
