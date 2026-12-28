#!/usr/bin/env python3
# audit_gap.py - the audit of a finished window, v0.3. It reads only, and it shares no code with the driver (window.py).
# The claim it checks: M+a and M+b are probable primes and no number between them is prime, because every number
# between them has (1) a prime factor up to P, or (2) a line "j q" in the factor file of the second sieve, checked here
# by plain division, or (3) is a survivor of the window's list with a test line that says composite.
#  audit_gap.py --dir W [--fac FILE [--P 1450000]] [--rs resieve.py] [--procs 16] [--out REPORT]
# Without --fac the factor file is looked for in ~/resieve_*: the folder whose pieces belong to this centre.
# Last line: AUDIT: PASS or AUDIT: FAIL with the reasons. Lines that start with OPEN are things still to do, not faults.
import os, re, sys, glob, math, time, hashlib, argparse, subprocess
import gmpy2
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--fac"); ap.add_argument("--rs")
ap.add_argument("--procs", type=int, default=16); ap.add_argument("--out"); ap.add_argument("--P", type=int, default=0); a = ap.parse_args()
W = a.dir.rstrip("/"); H = os.path.expanduser("~"); out = []; fail = []; todo = []
def say(s=""): out.append(s); print(s, flush=True)
def rd(name):  # in a packed result the list is called survivors.txt
    p = os.path.join(W, name); return open(p if os.path.exists(p) or name != "surv.txt" else os.path.join(W, "survivors.txt")).read()
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stamp(t): return time.strftime("%d %b %Y %H:%M UTC", time.gmtime(t))
def done(code):  # the report file is written whatever the ending
    if a.out: open(a.out, "w").write("\n".join(out) + "\n")
    sys.exit(code)
say(f"AUDIT of {W}, made {stamp(time.time())} by audit_gap.py v0.3")
if not os.path.exists(os.path.join(W, "ledger.csv")): say("no ledger in this folder"); say("AUDIT: FAIL: no ledger"); done(2)
hexs = rd("M.hex").strip(); M = gmpy2.mpz(hexs, 16); tag = hashlib.sha256(hexs.encode()).hexdigest()[:16]
surv = [int(x) for x in rd("surv.txt").split()]; S = set(surv)
if surv != sorted(S): fail.append("the list is not sorted or holds an offset twice")
if 0 in S: fail.append("the list holds the centre itself")
# 1. the ledger
rows = {}; nrow = 0; cut = 0; first = None; last = None; byd = {}; alarms = []; maxerr = 0.0
for line in rd("ledger.csv").split("\n")[1:]:
    x = line.strip().split(",")
    if not line.strip(): continue
    if len(x) < 8 or not x[0].lstrip("-").isdigit() or x[1] not in ("composite", "PRP") or not x[5].isdigit(): cut += 1; continue
    j = int(x[0]); nrow += 1; rows.setdefault(j, []).append((x[1], x[2])); t = int(x[5]); first = t if first is None else min(first, t); last = t if last is None else max(last, t)
    byd[x[6]] = byd.get(x[6], 0) + 1
    if "/" in x[3] and x[3].split("/")[0] not in ("0", ""): alarms.append(j)
    try: maxerr = max(maxerr, float(x[4]))
    except ValueError: pass
say(f"ledger: {nrow} test lines for {len(rows)} offsets, from {stamp(first)} to {stamp(last)}" + (f"; {cut} line(s) not of the ledger's form were left out" if cut else ""))
say("  tests by card: " + ", ".join(f"card {k}: {v}" for k, v in sorted(byd.items())))
say(f"  lines with an alarm of the check that was repaired inside the test: {len(alarms)}" + (f" (offsets {alarms[:8]})" if alarms else "") + f"; largest rounding error noted: {maxerr:.4f}")
if maxerr >= 0.25: fail.append("a rounding error of 0.25 or more is noted in the ledger")
if cut > 1: todo.append(f"{cut} lines of the ledger are not of its form (one cut line at the end is normal while a window runs): look at them")
twice = {j: v for j, v in rows.items() if len(v) > 1}; bad2 = sorted(j for j, v in twice.items() if len(set(v)) > 1)
say(f"  offsets tested more than once: {len(twice)}; with verdict and residue the same every time: {len(twice) - len(bad2)}")
if bad2: fail.append(f"{len(bad2)} offset(s) have test lines that disagree: {bad2[:5]}")
# 2. the two ends
prp = sorted(j for j, v in rows.items() if any(x[0] == "PRP" for x in v)); R = [j for j in prp if j > 0]; L = [j for j in prp if j < 0]
if not R or not L:
    say(f"probable primes in the ledger: {prp}. An end is missing on the {'right' if not R else 'left'}: the window is not done, nothing to audit yet."); say("AUDIT: NOT DONE"); done(3)
b = min(R); c = max(L); gap = b - c; e2 = M.bit_length() - 64; lnp = math.log(int((M + c) >> e2)) + e2 * math.log(2); digits = (M + c).digits().__len__(), (M + b).digits().__len__()
say(f"the ends by the ledger: M{c:+d} and M{b:+d}; gap {gap}; the ends have {digits[0]} and {digits[1]} digits; ln of the lower end {lnp:.3f}; merit {gap / lnp:.6f}")
if len(prp) > 2: say(f"  other probable primes in the ledger, beyond the ends: {[j for j in prp if j not in (b, c)]}")
RES = next((n for n in ("RESULT.txt", os.path.join("reports", "RESULT.txt")) if os.path.exists(os.path.join(W, n))), None)  # reports/ in a packed result
if RES:
    m = re.search(r"gap (\d+) from M([+-]\d+) to M([+-]\d+)", rd(RES))
    if m and (int(m.group(1)), int(m.group(2)), int(m.group(3))) == (gap, c, b): say("  RESULT.txt of the driver names the same ends and the same gap")
    else: fail.append("RESULT.txt names other ends or another gap than the ledger gives")
else: todo.append("the driver has written no RESULT.txt for this window")
for j in (c, b):
    if j not in S: fail.append(f"the end M{j:+d} is not in the window's list")
    p = os.path.join(W, f"prp_{j}.txt")
    if not os.path.exists(p) and os.path.exists(os.path.join(W, "end_left.txt" if j < 0 else "end_right.txt")): p = os.path.join(W, "end_left.txt" if j < 0 else "end_right.txt")  # a packed result
    if not os.path.exists(p): todo.append(f"no file prp_{j}.txt for the end M{j:+d}"); continue
    if gmpy2.mpz(open(p).read().strip()) != M + j: fail.append(f"prp_{j}.txt does not hold M{j:+d}")
    bases = set(); bad = False
    for f in sorted([g for d in (W, os.path.join(W, "references")) for g in glob.glob(os.path.join(d, f"referee_{j}.txt")) + glob.glob(os.path.join(d, f"referee_{j}_b*.txt"))]):
        txt = open(f).read(); bases |= {int(x) for x in re.findall(r"base (\d+): strong test passed, Fermat value 1,", txt)}
        bad = bad or "FAILED" in txt or "NOT PRIME" in txt or "WARNING" in txt
    say(f"  end M{j:+d}: the file prp_{j}.txt holds this number; GMP strong test passed to the bases {sorted(bases) if bases else 'none yet'}")
    if bad: fail.append(f"a referee file of the end M{j:+d} says FAILED, NOT PRIME or WARNING")
    if len(bases) < 5: todo.append(f"the end M{j:+d} has {len(bases)} base(s) by the referee, the Top-20 page asks for five")
# 3. every survivor between the ends has a test line that says composite
inside = [j for j in surv if c < j < b]; miss = [j for j in inside if j not in rows]; notc = [j for j in inside if j in rows and any(x[0] != "composite" for x in rows[j])]
nl = sum(1 for j in inside if j < 0); nr = len(inside) - nl
say(f"survivors of the list between the ends: {len(inside)} ({nl} left of the centre, {nr} right); with a test line that says composite: {len(inside) - len(miss) - len(notc)}; without a test line: {len(miss)}")
if miss: fail.append(f"{len(miss)} survivor(s) between the ends have no test line: {miss[:5]}")
if notc: fail.append(f"{len(notc)} survivor(s) between the ends have a line that does not say composite: {notc[:5]}")
beyond = sum(len(v) for j, v in rows.items() if j < c or j > b); gone = sorted(j for j in rows if c < j < b and j not in S)
say(f"  test lines beyond the ends (batches that were in flight): {beyond}; lines between the ends for offsets no longer in the list (tested before a deeper list took them out): {len(gone)}")
# 4. references made with GMP in the window
ref = sorted(glob.glob(os.path.join(W, "ref_*.txt")) + glob.glob(os.path.join(W, "references", "ref_*.txt"))); req = 0; rbad = []
for f in ref:
    j = int(os.path.basename(f)[4:-4]); x = open(f).read().split()
    if j in rows and len(x) >= 2 and (x[1], x[0]) in rows[j]: req += 1
    else: rbad.append(j)
say(f"complete tests repeated with GMP in this window: {len(ref)}; equal to the ledger in verdict and residue: {req}")
if rbad: fail.append(f"{len(rbad)} GMP reference(s) differ from the ledger or have no ledger line: {rbad[:5]}")
if not ref: todo.append("no test of this window has been repeated with GMP yet")
# 5. every number between the ends: the factor file and the cover, by the second sieve's own check
fac = a.fac; P = 0; X = 0
if not fac:
    for cf in glob.glob(os.path.join(H, "resieve_*", "chunks.txt")):
        m = re.match(r"# resieve M=(\w+) X=(\d+) P=(\d+)", open(cf).readline())
        if m and m.group(1) == tag and int(m.group(2)) > X and os.path.exists(os.path.join(os.path.dirname(cf), "factors.txt")): X = int(m.group(2)); P = int(m.group(3)); fac = os.path.join(os.path.dirname(cf), "factors.txt")
else:  # a factor file named by hand: the pieces file beside it says which centre and cover it belongs to; without one --P is needed
    cf = os.path.join(os.path.dirname(os.path.abspath(fac)), "chunks.txt"); m = re.match(r"# resieve M=(\w+) X=(\d+) P=(\d+)", open(cf).readline()) if os.path.exists(cf) else None
    if m and m.group(1) != tag: fail.append("the factor file named belongs to another centre"); fac = None
    elif m: X = int(m.group(2)); P = int(m.group(3))
    else: P = a.P
rs = a.rs or next((p for p in (os.path.join(H, "q_new", "resieve.py"), os.path.join(H, "resieve.py")) if os.path.exists(p)), None)
if not fac or not P or not rs:
    fail.append("resieve.py was not found" if not rs else "the factor file has no pieces file beside it: give the cover bound with --P" if fac else "no factor file of the second sieve was found for this centre")
    say("the factor file of the second sieve: not usable (run the second sieve on this window's list first, or name the file with --fac and the cover bound with --P)")
else:
    d = os.path.dirname(fac); deep = max((int(l.split()[1]) for l in open(fac) if l.strip()), default=0)
    reps = [f"{os.path.basename(f)[7:-4]} {'EXACT' if 'RESIEVE: EXACT' in open(f).read() else 'NOT EXACT'}" for f in sorted(glob.glob(os.path.join(d, "report_*.txt")))] + [f"{os.path.basename(f)[13:-4]} {'EXACT' if 'RESIEVE: EXACT' in open(f).read() else 'NOT EXACT'}" for f in sorted(glob.glob(os.path.join(d, "reports", "second_sieve_*.txt")))]
    say(f"the factor file: {fac} ({'width ' + str(X) + ', ' if X else ''}cover to {P}); largest factor in it {deep}; lists the second sieve has reported on in that folder: {', '.join(reps) if reps else 'none'}")
    if not any(x.endswith(" EXACT") for x in reps): todo.append("no report of the second sieve beside the factor file says EXACT")
    r = subprocess.run([sys.executable, rs, "verify", "--base", os.path.join(W, "M.hex"), "--fac", fac, "--P", str(P), "--surv", os.path.join(W, "surv.txt" if os.path.exists(os.path.join(W, "surv.txt")) else "survivors.txt"), "--from", str(c + 1), "--to", str(b - 1), "--procs", str(a.procs)], capture_output=True, text=True)
    for l in r.stdout.strip().split("\n"): say("  " + l)
    m = re.search(r": (\d+); with a prime factor up to \d+: (\d+); with a checked line in the factor file: (\d+); in the list: (\d+)(?: \(and (\d+) listed ones that have a factor\))?; none of the three: (\d+)", r.stdout)
    if "VERIFY: PASS" not in r.stdout or not m: fail.append("the check of every number between the ends did not pass" + (f" ({r.stderr.strip()[-200:]})" if r.stderr.strip() else ""))
    if m:
        n, c1, c2, ns, nb, left = (int(x or 0) for x in m.groups())
        if left: say(f"  {left} number(s) between the ends have no factor on file and are not in the list: if the list is deeper than the factor file, the second sieve has to run to the list's depth")
        if n != gap - 1 or c1 + c2 + ns + left != n or ns + nb != len(inside): fail.append("the counts of the check do not add up to the numbers between the ends")
        say(f"THE COUNT: {n} numbers between the ends = {c1} with a prime factor up to {P} + {c2} with a larger factor on file + {ns} tested composite" + (f" ({nb} more tested ones also have a factor on file)" if nb else "") + (f" + {left} NOT ACCOUNTED FOR" if left else ""))
lst = [l.split(" ", 1)[1].strip() for l in rd("FROM.txt").split("\n") if l.startswith("list ")] if os.path.exists(os.path.join(W, "FROM.txt")) else []
dep = [l.split()[1] for l in rd("FROM.txt").split("\n") if l.startswith("depth ")] if os.path.exists(os.path.join(W, "FROM.txt")) else []
say(f"the window's list: {len(surv)} offsets" + (f", from the list {lst[0]}" if lst else "") + (f", sieved to {dep[-1]}" if dep else ""))
say("checksums (sha256): " + "; ".join(f"{n} {sha(os.path.join(W, n))[:16]}" for n in ("M.hex", "surv.txt" if os.path.exists(os.path.join(W, "surv.txt")) else "survivors.txt", "ledger.csv")) + (f"; factors.txt {sha(fac)[:16]}" if fac and os.path.exists(fac) else ""))
for s in todo: say("OPEN: " + s)
say("AUDIT: PASS" if not fail else "AUDIT: FAIL: " + "; ".join(fail))
done(0 if not fail else 2)
