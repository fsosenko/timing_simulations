#!/usr/bin/env python3
"""score_reading_v1.py -- reads the output of read_lu_full_v1.py as it came back from MARS, checks it, extracts its two tables and scores the
registered predictions R1 to R4 (c20_lu_full_reading_registration_v1.md).

usage: python3 -I score_reading_v1.py READING.txt OUT_TABLE.csv OUT_POPS.csv [--quiet]

Checks before anything is scored: the reader is the registered one (md5 in the first line); eleven files read and no gate failed; in the table every md5 is
the manifest's and every gate passed; the figures printed in the text agree with the table.  If a check fails the script stops and writes nothing.
"""
import csv, io, re, sys

READER_MD5 = "53f4b749f14c03595f5a007314e67d41"
SEVEN = ["temp99", "temp76", "temp75", "temp73", "temp72", "temp96", "temp95"]
LABEL = {"temp99": "balanced", "temp76": "25%", "temp75": "10%", "temp73": "5%, mixed ties", "temp72": "5%, few ties", "temp96": "3%, mixed ties", "temp95": "3%, few ties"}
path, out_table, out_pops = sys.argv[1:4]
QUIET = "--quiet" in sys.argv
text = open(path, encoding="utf-8").read()
lines = text.split("\n")
problems = []

# ---- the reader and the summary line
m = re.match(r"read_lu_full_v1\.py, version 1; md5 of this file ([0-9a-f]{32}); python (\S+)", lines[0])
if not m or m.group(1) != READER_MD5:
    problems.append("the first line does not name the registered reader: " + lines[0][:120])
m2 = re.search(r"^files read: (\d+) of (\d+); gates failed: (\d+)$", text, flags=re.M)
if not m2 or m2.groups() != ("11", "11", "0"):
    problems.append("files read / gates failed: " + (m2.group(0) if m2 else "line not found"))

# ---- part 1: the populations
pops = []
for ln in lines:
    mm = re.match(r"^  (temp\d+)\.csv\s+(.+?)\s{2,}(\d+)\s+(\d+)\s+(\d\.\d{4})\s+(.*)$", ln)
    if mm:
        pops.append(dict(pop=mm.group(1), label=mm.group(2).strip(), N=int(mm.group(3)), group_A=int(mm.group(4)), share_A=float(mm.group(5)), note=mm.group(6).strip()))
if [p["pop"] for p in pops] != SEVEN:
    problems.append("the seven populations were not all read: " + str([p["pop"] for p in pops]))
for p in pops:
    if "DIFFERENT" in p["note"]:
        problems.append("a recorded N was not found again: " + str(p))
    if abs(p["group_A"] / p["N"] - p["share_A"]) > 5e-5:
        problems.append("share of group A does not follow from the counts: " + str(p))

# ---- part 2: the table
a = text.index("--- table (csv) ---\n") + len("--- table (csv) ---\n"); b = text.index("--- end of table ---")
block = text[a:b]
rows = list(csv.DictReader(io.StringIO(block)))
if len(rows) != 22:
    problems.append(f"the table has {len(rows)} rows, not 22")
T = {(r["arm"], r["pop"], r["basis"]): r for r in rows}
f = lambda r, k: float(r[k])
for r in rows:
    if r["md5_ok"] != "1" or r["gate_ok"] != "1" or r["n"] != "807":
        problems.append("md5, gate or n: " + str((r["arm"], r["pop"], r["basis"], r["md5_ok"], r["gate_ok"], r["n"])))

# ---- the text agrees with the table (every "loss" figure printed for the five estimators, both bases)
cell = basis = None; checked = 0
for ln in lines:
    mm = re.match(r"^--- (\w+)_(temp\d+)_n807$", ln)
    if mm:
        cell = (mm.group(1), mm.group(2)); basis = None; continue
    if ln.startswith("  basis (a)"): basis = "a"; continue
    if ln.startswith("  basis (b)"): basis = "b"; continue
    mm = re.match(r"^    (naive|rds2|rds1|Lu, simple|Lu, in full)\s+(\d+)\s+([+-]\d+\.\d\d)\s", ln)
    if mm and cell and basis:
        est = {"Lu, simple": "lu", "Lu, in full": "lu_full"}.get(mm.group(1), mm.group(1))
        r = T[(cell[0], cell[1], basis)]
        if int(mm.group(2)) != int(r[est + "_pairs"]) or abs(float(mm.group(3)) - 100 * f(r, est + "_delta")) > 0.00501:
            problems.append(f"text and table differ: {cell} {basis} {est}: {mm.group(2)} {mm.group(3)} against {r[est + '_pairs']} {100 * f(r, est + '_delta'):+.4f}")
        checked += 1
if checked != 110:
    problems.append(f"{checked} printed losses were compared, not 110")

if problems:
    print("STOPPED; nothing written.  %d problem(s):" % len(problems))
    for p in problems:
        print("  -", p)
    sys.exit(1)

# ---- write the two tables
open(out_table, "w", encoding="utf-8").write(block)
with open(out_pops, "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["pop", "label", "N", "group_A", "share_A"], lineterminator="\n"); w.writeheader()
    for p in pops:
        w.writerow({k: p[k] for k in ("pop", "label", "N", "group_A", "share_A")})

# ---- score
P = lambda x, d=2: f"{100 * x:+.{d}f}"
print(f"reader {READER_MD5}, python {m.group(2)}; 11 of 11 files read; every md5 as in the manifests; every gate passed; {checked} printed losses agree with the table")
print("\nPopulations (N; members of group A)")
for p in pops:
    print(f"  {p['pop']:7} {p['label']:16} {p['N']:6d} {p['group_A']:6d}   {p['note']}")

print("\nThe seven populations, arm B1c (response time x2), growing model, n = 807.  Losses in points.")
print("  basis (a): all pairs in which the estimator could be computed (the basis of the stored tables)")
print(f"  {'population':16} {'naive':>7} {'Lu simple':>10} {'Lu full':>8} {'passed on, simple':>18} {'full':>6} | {'same pairs':>10} {'full-simple':>12} {'(SE)':>7} | {'RMSE simple':>11} {'full':>6} {'ratio':>6} | smallest RMSE of the four")
r1, r2, r3a, r3b = [], [], [], []
for pop in SEVEN:
    r = T[("B1c", pop, "a")]
    own_s, own_f = f(r, "lu_delta") / f(r, "naive_delta"), f(r, "lu_full_delta") / f(r, "naive_delta")
    diff = f(r, "forms_diff"); ratio = f(r, "lu_full_dep_rmse") / f(r, "lu_dep_rmse")
    four = {e: f(r, e + "_dep_rmse") for e in ("naive", "rds2", "rds1", "lu_full")}
    best = min(four, key=four.get)
    r1.append(abs(100 * diff) <= 0.05); r2.append(0.11 <= own_f <= 0.25); r3a.append(best == "lu_full"); r3b.append(1.00 <= ratio <= 1.30)
    print(f"  {LABEL[pop]:16} {P(f(r, 'naive_delta')):>7} {P(f(r, 'lu_delta')):>10} {P(f(r, 'lu_full_delta')):>8} {100 * own_s:17.1f}% {100 * own_f:5.1f}% | {r['forms_pairs']:>10} {P(diff, 3):>12} "
          f"({100 * f(r, 'forms_diff_se'):.3f}) | {100 * f(r, 'lu_dep_rmse'):11.4f} {100 * f(r, 'lu_full_dep_rmse'):6.4f} {ratio:6.4f} | {best} ({', '.join(f'{e} {100 * v:.2f}' for e, v in four.items())})")
print("  basis (b): pairs in which both runs reached 807; the two forms and the naive share on the same pairs")
print(f"  {'population':16} {'pairs':>6} {'naive':>7} {'Lu simple':>10} {'Lu full':>8} {'passed on, simple':>18} {'full':>6} | all pairs that reached: naive {'':3} neutral share")
for pop in SEVEN:
    r = T[("B1c", pop, "b")]
    print(f"  {LABEL[pop]:16} {r['forms_pairs']:>6} {P(f(r, 'forms_naive')):>7} {P(f(r, 'forms_simple')):>10} {P(f(r, 'forms_full')):>8} {100 * f(r, 'forms_simple') / f(r, 'forms_naive'):17.1f}% "
          f"{100 * f(r, 'forms_full') / f(r, 'forms_naive'):5.1f}% | {r['naive_pairs']:>5} {P(f(r, 'naive_delta')):>7} {100 * f(r, 'naive_n1_mean'):8.2f}%")

print("\nThe pairs that stopped short, all eleven cells")
r4 = []
print(f"  {'cell':12} {'short: dep':>10} {'neutral':>8} {'either':>7} {'both':>5} {'loss in them':>13} {'naive (a)':>10} {'naive (b)':>10} {'(b)/(a)':>8} {'1000/(1000-short)':>18}")
for arm, pop in [("B1c", p) for p in SEVEN] + [(x, "temp99") for x in ("B1", "B1b", "B1d", "B6b")]:
    ra, rb = T[(arm, pop, "a")], T[(arm, pop, "b")]
    sd, sn, se, sb = (int(ra[k]) for k in ("short_dep", "short_n1", "short_either", "short_both"))
    ratio = f(rb, "naive_delta") / f(ra, "naive_delta")
    ok = (sd == sn == se == sb) and abs(100 * f(ra, "short_delta_naive")) <= 0.2 and 1.005 <= ratio <= 1.020
    r4.append(ok)
    print(f"  {arm + ' ' + pop:12} {sd:10d} {sn:8d} {se:7d} {sb:5d} {P(f(ra, 'short_delta_naive')):>13} {P(f(ra, 'naive_delta')):>10} {P(f(rb, 'naive_delta')):>10} {ratio:8.4f} {1000 / (1000 - sd):18.4f}")

def verdict(name, flags, what):
    print(f"  {name}: {'HELD' if all(flags) else 'MISSED'} ({sum(flags)} of {len(flags)}) -- {what}")
print("\nScores")
verdict("R1", r1, "on each of the seven populations the full form's paired loss is within 0.05 points of the simplified form's (same pairs, basis a)")
verdict("R2", r2, "on each of the seven the full form passes on between 11% and 25% of the naive loss (basis a, as in the paper)")
verdict("R3, first part", r3a, "on each of the seven the full form has the smallest RMSE under the timing difference of the four estimators (basis a)")
verdict("R3, second part", r3b, "its RMSE is between 1.00 and 1.30 times that of the simplified form")
verdict("R4", r4, "in each of the eleven cells: both runs short together; loss in those pairs within 0.2 points of zero; (b)/(a) between 1.005 and 1.020")
if not QUIET:
    print(f"\nwritten: {out_table} ({len(rows)} rows) and {out_pops} ({len(pops)} rows)")
