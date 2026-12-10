#!/usr/bin/env python3
"""score_reached_v1.py -- reads the output of read_reached_v1.py as it came back from MARS, checks it, extracts its table and scores the registered
predictions S1 to S6 (c20_reached_reading_registration_v1.md).

usage: python3 -I score_reached_v1.py READING.txt OUT_TABLE.csv FIRST_READING_TABLE.csv [--quiet]

FIRST_READING_TABLE.csv is the table of the first reading of 3 December (c20_lu_full_reading_table_v1.csv): prediction S1 says that the scenario with
no selection is the same runs as its neutral-clock runs, and S6 compares the larger samples with its losses at 807.

Checks before anything is scored: the reader is the registered one (md5 in the first line); nine files read, no gate failed and no error; in the table
every md5 is the manifest's and every gate passed; no run went past its target; the figures printed in the text agree with the table.  If a check
fails the script stops and writes nothing.
"""
import csv, io, re, sys

READER_MD5 = "d55a3730db48dc58762e7549b1d6d755"
MANIFEST = {("A1", 807): "d92eaa3130d6076644948c763b05433b", ("C1", 807): "e26803dcebb3873cb0b79daa501e8bda", ("C2", 807): "29de18b3ed5e35edd3a662c81794a4b5",
            ("C5", 807): "7e237f61675ea1d14f3fee9ae85539f1", ("C3", 807): "71ea11ea2517314272f75d2a6bebe8f3", ("B1", 2000): "69a4328e2ab4226af7751eb22b7e469c",
            ("B1", 5000): "4f4a279e166187292a659d745bda0e13", ("B1c", 2000): "dd4a9e655286a66f6711718f57706657", ("B1c", 5000): "b208d57affacfa68fb8d37f4baab3ce9"}
ORDER = [("A1", 807), ("C1", 807), ("C2", 807), ("C5", 807), ("C3", 807), ("B1", 2000), ("B1", 5000), ("B1c", 2000), ("B1c", 5000)]
LABEL = {"A1": "no selection", "C1": "threefold preference", "C2": "threefold preference, own group asked first", "C5": "twenty-fold preference",
         "C3": "group A takes up its codes 30% less often"}
path, out_table, first_table = sys.argv[1:4]
QUIET = "--quiet" in sys.argv
text = open(path, encoding="utf-8").read()
lines = text.split("\n")
problems = []

# ---- the reader and the summary line
m = re.match(r"read_reached_v1\.py, version 1; md5 of this file ([0-9a-f]{32}); python (\S+)", lines[0])
if not m or m.group(1) != READER_MD5:
    problems.append("the first line does not name the registered reader: " + lines[0][:120])
m2 = re.search(r"^files read: (\d+) of (\d+); gates failed: (\d+); errors: (\d+)$", text, flags=re.M)
if not m2 or m2.groups() != ("9", "9", "0", "0"):
    problems.append("files read / gates failed / errors: " + (m2.group(0) if m2 else "line not found"))
for bad in ("MISSING", "FAILED", "DIFFERENT", "ERROR", "NOTE:"):
    if bad in text:
        problems.append("the text has the word " + bad)

# ---- the table
a = text.index("--- table (csv) ---\n") + len("--- table (csv) ---\n"); b = text.index("--- end of table ---")
block = text[a:b]
rows = list(csv.DictReader(io.StringIO(block)))
T = {(r["arm"], int(r["n"])): r for r in rows}
f = lambda r, k: float(r[k])
if [(r["arm"], int(r["n"])) for r in rows] != ORDER:
    problems.append("the table does not have the nine cells in their order: " + str([(r["arm"], r["n"]) for r in rows]))
for r in rows:
    key = (r["arm"], int(r["n"]))
    if r["md5_ok"] != "1" or r["gate_ok"] != "1" or r["pop"] != "temp99" or r["studies"] != "1000" or r["over_target"] != "0":
        problems.append("md5, gate, population, studies or a run past its target: " + str(key))
    if MANIFEST.get(key) != r["md5"]:
        problems.append("md5 is not the manifest's: " + str(key))
    if int(r["reached_studies"]) + int(r["short_studies"]) != 1000 or int(r["reached_n"]) != int(r["reached_studies"]) or int(r["all_n"]) != 1000:
        problems.append("the studies that reached the target and the short ones do not add up to 1,000, or an estimate is missing: " + str(key))

# ---- the text agrees with the table (the two errors and the paired loss printed for each cell)
cell = None; checked = 0
for ln in lines:
    mm = re.match(r"^--- (\w+)_temp99_n(\d+)   \(", ln)
    if mm:
        cell = (mm.group(1), int(mm.group(2))); continue
    if cell is None or cell not in T:
        continue
    r = T[cell]
    mm = re.match(r"^  all 1000 studies:\s+naive share ([\d.]+)%; ([\d.]+) points below the truth", ln)
    if mm:
        checked += 1
        if abs(float(mm.group(1)) - 100 * f(r, "all_mean")) > 0.00501 or abs(float(mm.group(2)) + 100 * f(r, "all_err")) > 0.00501:
            problems.append("text and table differ (all studies): " + str(cell))
    mm = re.match(r"^  the (\d+) that reached (\d+):\s+naive share ([\d.]+)%; ([\d.]+) points below the truth", ln)
    if mm:
        checked += 1
        if int(mm.group(1)) != int(r["reached_studies"]) or int(mm.group(2)) != cell[1] or abs(float(mm.group(4)) + 100 * f(r, "reached_err")) > 0.00501:
            problems.append("text and table differ (reached): " + str(cell))
    mm = re.search(r"the (\d+) pairs in which both runs reached (\d+): ([+\-][\d.]+) points", ln)
    if mm:
        checked += 1
        if int(mm.group(1)) != int(r["d_both_pairs"]) or abs(float(mm.group(3)) - 100 * f(r, "d_both")) > 0.000501:
            problems.append("text and table differ (paired loss): " + str(cell))
if checked != 27:
    problems.append(f"{checked} printed figures were compared with the table, not 27")

if problems:
    print("THE FILE DID NOT PASS ITS CHECKS.  Nothing written.")
    for p in problems:
        print("  -", p)
    sys.exit(1)
with open(out_table, "w", encoding="utf-8") as fh:
    fh.write(block)

# ---- the first reading (for S1 and S6)
F = {(r["arm"], r["pop"], r["basis"]): r for r in csv.DictReader(open(first_table, encoding="utf-8"))}
first_neutral = float(F[("B1c", "temp99", "b")]["naive_n1_err"])
first_807 = {a_: float(F[(a_, "temp99", "b")]["naive_delta"]) for a_ in ("B1", "B1c")}

# ---- the predictions
out = []
def say(s=""):
    out.append(s)
def below(r):
    return -100 * f(r, "reached_err")
def verdict(ok):
    return "HELD" if ok else "MISSED"
score = {}

r = T[("A1", 807)]
s1 = [1.07 <= below(r) <= 1.09, int(r["short_studies"]) == 16, 27.8 <= 100 * f(r, "short_mean") <= 28.8]
same_runs = abs(f(r, "reached_err") - first_neutral) < 1e-12
score["S1"] = all(s1)
say(f"S1  no selection: {below(r):.4f} points below the truth over the {r['reached_studies']} studies that reached 807 (band 1.07-1.09); over all 1,000: {-100 * f(r, 'all_err'):.4f}.  "
    f"{r['short_studies']} short studies, mean naive share {100 * f(r, 'short_mean'):.2f}% (band 27.8-28.8).  {verdict(all(s1))}")
say(f"    the same figure as the neutral-clock runs of the first reading ({-100 * first_neutral:.4f}): {'yes, to 1e-12' if same_runs else 'NO'}")

BANDS = {"C1": (3.46, 3.62, 3.54), "C2": (3.53, 3.63, 3.58), "C5": (22.15, 22.31, 22.20), "C3": (17.81, 18.93, 18.30)}
s2 = []
for arm, (lo, hi, central) in BANDS.items():
    r = T[(arm, 807)]; v = below(r); ok = lo <= v <= hi and v < -100 * f(r, "all_err")
    s2.append(ok)
    say(f"S2  {LABEL[arm]}: {v:.4f} over the {r['reached_studies']} that reached 807 (predicted {central:.2f}, band {lo:.2f}-{hi:.2f}); over all 1,000: {-100 * f(r, 'all_err'):.4f}; "
        f"the {r['short_studies']} short studies: naive share {100 * f(r, 'short_mean'):.2f}%, {100 * (f(r, 'truth') - f(r, 'short_mean')):.1f} points below the truth.  {verdict(ok)}")
score["S2"] = all(s2)

top = max(below(T[(a_, 807)]) for a_ in ("C1", "C5", "C3"))
score["S3"] = 22.1 <= top <= 22.3 and f"{top:.1f}" == "22.2"
say(f"S3  the largest of the three figures the sentence of Section 6.6 is about: {top:.4f}, which prints {top:.1f} (predicted 22.2, band 22.1-22.3).  {verdict(score['S3'])}")

ident = {a_: int(T[(a_, 807)]["identical"]) for a_ in ("A1", "C1", "C2", "C5", "C3")}
score["S4"] = all(ident[a_] == 1000 for a_ in ("A1", "C1", "C2", "C5")) and 1000 - ident["C3"] > 950
say(f"S4  pairs whose two runs are identical: no selection {ident['A1']}, threefold {ident['C1']}, threefold with own group first {ident['C2']}, twenty-fold {ident['C5']} "
    f"(predicted 1,000 each); lower uptake {ident['C3']} (predicted fewer than 50).  {verdict(score['S4'])}")

SHORT = {"A1": 16, "C1": 15, "C2": 9, "C5": 14, "C3": 122}; SIZE = {"A1": 25.4, "C1": 31.7, "C5": 22.3, "C3": 53.5}
s5 = [int(T[(a_, 807)]["short_studies"]) == k for a_, k in SHORT.items()] + [int(T[("C5", 807)]["short_zero"]) >= 9] + \
     [abs(f(T[(a_, 807)], "size_mean") - v) <= 0.1 for a_, v in SIZE.items()]
score["S5"] = all(s5)
say("S5  short studies: " + ", ".join(f"{LABEL[a_].split(',')[0]} {T[(a_, 807)]['short_studies']}" for a_ in SHORT) + " (predicted 16, 15, 9, 14, 122); under the twenty-fold preference "
    f"{T[('C5', 807)]['short_zero']} of them have no member of group A (predicted at least 9); mean size " +
    ", ".join(f"{f(T[(a_, 807)], 'size_mean'):.2f}" for a_ in SIZE) + f" people (predicted 25.4, 31.7, 22.3, 53.5, each within 0.1).  {verdict(all(s5))}")

PRED = {("B1", 2000): 2.215, ("B1", 5000): 2.175, ("B1c", 2000): 5.732, ("B1c", 5000): 5.671}
s6 = []; diffs = []
for key, p in PRED.items():
    r = T[key]; v = -100 * f(r, "d_both")
    ok = int(r["either_short"]) == int(r["both_short"]) == 16 and f(r, "d_short") == 0.0 and abs(v - p) <= 0.006
    s6.append(ok); d = 100 * (f(r, "d_both") - first_807[key[0]]); diffs.append(d)
    say(f"S6  {key[0]} at {key[1]:,}: loss {v:.4f} points over the {r['d_both_pairs']} pairs that reached the target (predicted {p:.3f}, within 0.006); over all 1,000 pairs {-100 * f(r, 'd_all'):.4f}; "
        f"short pairs {r['either_short']}, both runs short in {r['both_short']}, loss in them {100 * f(r, 'd_short'):+.3f}; difference from the loss at 807 ({-100 * first_807[key[0]]:.4f}): {d:+.4f}.  {verdict(ok)}")
big = max(abs(d) for d in diffs)
in_band = 0.190 <= big <= 0.200
prints = f"{big:.1f}"
say(f"S6  the largest difference from the loss at 807: {big:.4f} points (predicted 0.195, band 0.190-0.200), which prints {prints} (predicted 0.2).  "
    f"{verdict(in_band and prints == '0.2')}")
score["S6"] = all(s6) and in_band and prints == "0.2"
say()
say("predictions: " + ", ".join(f"{k} {verdict(v)}" for k, v in score.items()))
say(f"table written: {out_table} ({len(rows)} rows)")
if not QUIET:
    print("\n".join(out))
