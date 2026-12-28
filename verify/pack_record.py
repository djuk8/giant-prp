#!/usr/bin/env python3
# pack_record.py - gathers everything that proves the gap of a finished window into one folder and one archive, v0.2.
# It reads the window, the lists and the second sieve's folder, copies, and writes SHA256SUMS. It changes nothing else.
#  pack_record.py --dir ~/giant_w3 [--lists ~/giant_v06] [--cover FILE] [--out ~/giant_record_w3]
import os, re, sys, glob, shutil, hashlib, argparse, tarfile, time
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--lists"); ap.add_argument("--cover"); ap.add_argument("--out"); a = ap.parse_args()
H = os.path.expanduser("~"); W = a.dir.rstrip("/"); S = a.lists or os.path.join(H, "giant_v06"); name = os.path.basename(W).replace("giant_", "")
out = a.out or os.path.join(H, "giant_record_" + name); miss = []
def rd(p): return open(p).read()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
if not os.path.exists(os.path.join(W, "RESULT.txt")): sys.exit(f"{W} has no RESULT.txt: the window is not done, nothing was packed")
m = re.search(r"gap (\d+) from M([+-]\d+) to M([+-]\d+)", rd(os.path.join(W, "RESULT.txt")))
if not m: sys.exit("RESULT.txt does not name a gap: nothing was packed")
gap, c, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
if os.path.exists(out): sys.exit(f"{out} is there already: move it away or name another --out; nothing was packed")
os.makedirs(os.path.join(out, "references")); os.makedirs(os.path.join(out, "sieve")); os.makedirs(os.path.join(out, "reports"))
def put(src, dst, need=True):
    if os.path.exists(src): shutil.copyfile(src, os.path.join(out, dst)); return True
    if need: miss.append(dst)
    return False
put(os.path.join(W, "M.hex"), "M.hex"); put(os.path.join(W, "surv.txt"), "survivors.txt"); put(os.path.join(W, "ledger.csv"), "ledger.csv")
put(os.path.join(W, "RESULT.txt"), "reports/RESULT.txt"); put(os.path.join(W, "FROM.txt"), "reports/FROM.txt", False)
put(os.path.join(W, f"prp_{c}.txt"), "end_left.txt"); put(os.path.join(W, f"prp_{b}.txt"), "end_right.txt")
for f in sorted(glob.glob(os.path.join(W, "referee_*.txt")) + glob.glob(os.path.join(W, "ref_*.txt"))): shutil.copyfile(f, os.path.join(out, "references", os.path.basename(f)))
hexs = rd(os.path.join(W, "M.hex")); tag = hashlib.sha256(hexs.strip().encode()).hexdigest()[:16]; lists = []
for f in sorted(glob.glob(os.path.join(S, "*.M.hex"))):  # the first sieve's lists and notes of this centre
    if rd(f) == hexs:
        n = os.path.basename(f)[:-6]; lists.append(n)
        for e in (".info", ".surv", "_sieve.txt"): put(os.path.join(S, n + e), f"sieve/{n}{e}", e != "_sieve.txt")
fd = None; X = 0
for cf in glob.glob(os.path.join(H, "resieve_*", "chunks.txt")):  # the second sieve's folder of this centre, the widest
    t = re.match(r"# resieve M=(\w+) X=(\d+) P=(\d+)", open(cf).readline())
    if t and t.group(1) == tag and int(t.group(2)) > X: X = int(t.group(2)); fd = os.path.dirname(cf)
if fd:
    put(os.path.join(fd, "factors.txt"), "factors.txt")
    for f in sorted(glob.glob(os.path.join(fd, "report_*.txt"))): shutil.copyfile(f, os.path.join(out, "reports", "second_sieve_" + os.path.basename(f)[7:]))
else: miss.append("factors.txt (no folder of the second sieve for this centre)")
cov = a.cover or next((f for f in sorted(glob.glob(os.path.join(S, "cover*.txt"))) if any(f"off_zero={sum(1 for _ in open(f))} " in rd(os.path.join(S, n + ".info")) or f"(file lines {sum(1 for _ in open(f))})" in rd(os.path.join(S, n + ".info")) for n in lists if os.path.exists(os.path.join(S, n + ".info")))), None)
if cov and os.path.exists(cov): shutil.copyfile(cov, os.path.join(out, "cover.txt"))
else: miss.append("cover.txt (name it with --cover)")
for f, d in ((os.path.join(H, "audit_" + os.path.basename(W) + ".txt"), "reports/audit.txt"), (os.path.join(H, "annie_bench", "REPORT.txt"), "reports/annie.txt")): put(f, d, False)
nd = len(rd(os.path.join(W, f"prp_{c}.txt")).strip()) if os.path.exists(os.path.join(W, f"prp_{c}.txt")) else "?"
readme = f"""The gap of {gap} from M{c:+d} to M{b:+d}: the files (packed {time.strftime('%d %b %Y %H:%M UTC', time.gmtime())})

M.hex            the centre M in hexadecimal
cover.txt        the residue classes other than 0, one line "p r" each (the centre follows from them)
survivors.txt    the offsets j the sieve left, the list the tests ran on
factors.txt      one line "j q" for every sieved number without a factor up to the cover's bound: q divides M + j
ledger.csv       one line for every test: offset, verdict, residue (low 64 bits of 2^(N-1) mod N), check, time, card
end_left.txt, end_right.txt   the two ends in decimal
references/      GMP's strong tests on the ends (referee_*) and whole tests repeated with GMP (ref_*)
sieve/           the notes and lists of the first sieve for this centre
reports/         the driver's result, the second sieve's reports, the audit, other checks
SHA256SUMS       the checksum of every file here

The ends have {nd} decimal digits (the characters of end_left.txt). Where a referee report prints one digit more, that
is GMP's size estimate (mpz_sizeinbase), which can be one too high; the number tested is the same.

To check it yourself: python3 audit_gap.py --dir . --fac factors.txt --P <the cover's bound> (verify/ in the repository).
"""
open(os.path.join(out, "README.txt"), "w").write(readme)
files = sorted(os.path.relpath(os.path.join(r, f), out) for r, _, fs in os.walk(out) for f in fs)
open(os.path.join(out, "SHA256SUMS"), "w").write("".join(f"{sha(os.path.join(out, f))}  {f}\n" for f in files))
tgz = out + ".tgz"
with tarfile.open(tgz, "w:gz") as t: t.add(out, arcname=os.path.basename(out))
print(f"packed {len(files) + 1} files into {out} and {tgz} ({os.path.getsize(tgz)} bytes)")
print(f"the gap {gap} from M{c:+d} to M{b:+d}; lists of the first sieve: {', '.join(lists) if lists else 'none found'}; references: {len(glob.glob(os.path.join(out, 'references', '*')))} files")
print("sha256 of the archive:", sha(tgz))
print("MISSING: " + "; ".join(miss) if miss else "nothing is missing")
