#!/usr/bin/env python3
# referee.py - an independent test of a probable prime that giant_prp found: GMP on CPU cores, the strong test to the
# bases 2, 3, 5, 7 and 11, one process a base. N = M + j is built from M.hex and must equal the number in prp_<j>.txt.
#  referee.py --dir W --j OFFSET writes referee_<j>.txt in the window
#  referee.py --dir W --j OFFSET --bases 11 tests only the bases named and writes referee_<j>_b11.txt
import os, argparse, time
from multiprocessing import Pool
import gmpy2
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--j", type=int, required=True); ap.add_argument("--bases", default="")
a = ap.parse_args(); d = a.dir; bases = [int(x) for x in a.bases.split(",") if x] or [2, 3, 5, 7, 11]
N = gmpy2.mpz(open(os.path.join(d, "M.hex")).read().strip(), 16) + a.j
def strong(b):
    t0 = time.time(); s = gmpy2.bit_scan1(N - 1); dd = (N - 1) >> s
    x = gmpy2.powmod(b, dd, N); ok = (x == 1 or x == N - 1); r = 0
    while not ok and r < s - 1:
        x = x * x % N; r += 1; ok = (x == N - 1)
    f = x  # carry on to b^(N-1), the plain Fermat value
    for _ in range(s - r): f = f * f % N
    return b, bool(ok), bool(f == 1), format(int(f & ((1 << 64) - 1)), "x"), time.time() - t0
if __name__ == "__main__":
    out = os.path.join(d, f"referee_{a.j}" + ("_b" + "-".join(map(str, bases)) if a.bases else "") + ".txt"); lines = []
    p = os.path.join(d, f"prp_{a.j}.txt")
    if os.path.exists(p) and gmpy2.mpz(open(p).read().strip()) != N: lines.append(f"WARNING: prp_{a.j}.txt does not hold M{a.j:+d}")
    os.nice(5)
    with Pool(len(bases)) as pool: res = pool.map(strong, bases)
    for b, ok, fer, r64, dt in res: lines.append(f"base {b}: strong test {'passed' if ok else 'FAILED'}, Fermat value {'1' if fer else 'not 1 (low 64 bits ' + r64 + ')'}, {dt:.0f} s")
    allok = all(ok and fer for _, ok, fer, _, _ in res); names = ", ".join(map(str, bases))
    lines.append(f"REFEREE offset {a.j:+d} ({N.num_digits(10)} digits): " + (f"PROBABLE PRIME to the base{'s' if len(bases) > 1 else ''} {names} (strong test, GMP)" if allok else "NOT PRIME by GMP: the ledger line of this offset is wrong, stop and look"))
    open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)
