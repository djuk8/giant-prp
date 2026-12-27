#!/usr/bin/env python3
# gate_same.py - gate F for a new giant_prp kernel: on candidates of a running window that the OLD kernel has already tested,
# the new binary must give the same verdict and the same 64-bit residue as the ledger. Full tests, so this takes as long
# as one batch (about half an hour for 8 candidates at 629,000 digits on v0.7).
# usage: gate_same.py --dir W --bin ./giant_prp [--device 0] [--count 8] [--extra "--check 20000"]
import sys, os, argparse, subprocess, time
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--bin", required=True)
ap.add_argument("--device", type=int, default=0); ap.add_argument("--count", type=int, default=8); ap.add_argument("--extra", default="--check 20000")
a = ap.parse_args(); rows = []
for line in open(os.path.join(a.dir, "ledger.csv")):
    x = line.strip().split(",")
    if len(x) >= 3 and x[0].lstrip("-").isdigit(): rows.append((int(x[0]), x[1], x[2]))
rows = rows[:a.count]
if not rows: print("GATE SAME: NOTHING TO COMPARE (the ledger has no tests yet)"); sys.exit(2)
t0 = time.time(); print(f"gate F: {len(rows)} candidates of {a.dir} already tested by the old kernel: offsets {[r[0] for r in rows]}", flush=True)
p = subprocess.run([a.bin, "--base", os.path.join(a.dir, "M.hex"), "--offs", ",".join(str(r[0]) for r in rows), "--device", str(a.device)] + a.extra.split(), stdout=subprocess.PIPE, text=True)
lines = [l for l in p.stdout.splitlines() if l.startswith("GIANT")]
if p.returncode != 0 or len(lines) != len(rows): print(f"GATE SAME: FAIL (the program gave {len(lines)} of {len(rows)} lines, exit {p.returncode})"); sys.exit(2)
bad = 0
for (j, verdict, res), l in zip(rows, lines):
    g = dict(x.split("=", 1) for x in l.split()[1:]); ok = g["verdict"] == verdict and g["res64"] == res; bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} offset {j}: ledger {verdict} {res} | new {g['verdict']} {g['res64']} | gec {g['gec']} maxerr {g['maxerr']} ms/cand {g['ms/cand']}")
print(f"GATE SAME: {'PASS' if not bad else 'FAIL'} ({len(rows) - bad}/{len(rows)} equal, {time.time() - t0:.0f} s)"); sys.exit(0 if not bad else 2)
