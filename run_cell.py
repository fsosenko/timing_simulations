#!/usr/bin/env python3
"""
run_cell.py -- simulate one cell of the paper again, read its studies into a result table, or check the package quickly.

    python3 run_cell.py --list                     the cells behind the paper's 14 tables, and which of them you can run
    python3 run_cell.py CELL_ID                    run the cell in full, as it was run for the paper
    python3 run_cell.py CELL_ID --studies 20       run its first 20 studies only
    python3 run_cell.py --quick-check              run the first studies of a few cells and compare them with ours
    python3 run_cell.py --read FOLDER              read the studies in runs/FOLDER into a result table, as they were read for
                                                  the paper, and compare its rows with ours (--readers lists the folders;
                                                  with --studies N it reads runs/firstN/FOLDER)
    python3 run_cell.py --compare MINE.csv OURS.csv     compare the rows of a result table of yours with the same rows of ours

A cell is one scenario on one population at one sample size: one line of cells.csv.  Its studies are written, one line
per study, to

    runs/<runs_folder>/<studies_file>                  a full run
    runs/first<N>/<runs_folder>/<studies_file>         its first N studies

where runs_folder and studies_file are columns of cells.csv.  studies_file is the name the file had when the paper was
made, because the program that reads the studies into a result table (column reader) takes the scenario, the population
and the sample size from that name.  Study i of every cell has the seed 1,000,000 + i, so the first 20 studies of a run
are the first 20 studies of ours.

After a full run the file is compared with ours by its checksum, where ours is on record (column stored_md5).  Each
record names the population file as it was typed on the command line, so that name is first put back to the one we
typed.  The same checksum means the same studies, to the last digit.  Another checksum need not mean other studies:
the last digit of a test statistic can differ between machines and versions of numpy.  Then compare the figures with
--read.  Fourteen of our files were made on a cluster (the grid of the first simulator); the others on one machine.

What a cell needs of the real study (column real_study_file of cells.csv):
    none                   nothing: the cell runs from this package alone
    seeds and start hour   the file real_study_file/seeds_and_start_hour.json, which is in this package
    full                   the timing profile of the real study, real_study_file/delay_profile_v1_out.json, which is not
                           in this package (see the README)
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(HERE, "real_study_file", "delay_profile_v1_out.json")
REDUCED = os.path.join(HERE, "real_study_file", "seeds_and_start_hour.json")
CELLS = {r["cell_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "cells.csv"), newline=""))}
# the quick check: the first studies of eight cells against records cut from our stored files, compared by the
# checker that was used on the cluster (code/p5_gate_check.py; numbers must agree to nine significant figures)
QUICK = [("p4_p3c_A1_n807", 2, "same", "ref_p3c_A1.jsonl"), ("p4_p3b_A1_n807", 2, "same", "ref_p3b_A1.jsonl"), ("p4_p3k_C1", 2, "same", "ref_p3k_C1.jsonl"),
         ("p4_p3h_S1", 2, "same", "ref_p3h_S1.jsonl"), ("p5_p5lu_L1_temp99_n807", 6, "lu", "ref_p3l_L1.jsonl"),
         ("p4_p3d_B1c_n807", 2, "same", "ref_p3d_B1c.jsonl"), ("p4_p3h_S4", 4, "same", "ref_p3h_S4.jsonl"), ("p5_p5lu_L5_temp99_n807", 8, "lu", "ref_p3l_L5.jsonl")]
# One program has two folders of our machine written inside it: the population and a folder for its working files.
# run_cell.py runs a copy of it in which these two lines are replaced; the file in code/ is not changed.  (The program
# itself works in this way: it sets the population and the folder at run time and edits no other program.)
PATHS_INSIDE = {"p4_weights.py": (('NEW_POP = "/home/claude/c20_phase4/pop/temp99.csv"', "NEW_POP = %r", "POP"),
                                  ('w3i.CACHE = "/home/claude/c20_phase4/cache"', "w3i.CACHE = %r", "CACHE"))}
PATHS_INSIDE_POP = "/home/claude/c20_phase4/pop/temp99.csv"          # the population's name in the records of that program
ID_COLUMNS = ("cell", "arm", "pop", "n", "weighting", "rule", "basis", "est")          # the columns that name a row of a result table
RUNS = os.path.join(HERE, "runs")
TABLES = os.path.join(RUNS, "tables")                                 # where --read writes your result tables
# --read: for each folder of runs/, the program in code/ that reads its studies into a result table, how that program
# is called, and the result table(s) of ours in results/ that hold the same rows.
#   files    python3 READER <the files of the folder> --csv TABLE [more]
#   folder   python3 READER --out-dir FOLDER --csv TABLE [more]
#   copy     the reader has two folders of our machine written inside it: a copy is run in which they are replaced by
#            FOLDER and by runs/tables/ (the file in code/ is not changed)
#   grid     python3 parse_c20.py output/*.jsonl > raw.txt, then python3 tabulate_c20.py raw.txt TABLE
#   p7       python3 read_p7.py --out-dir FOLDER (it writes its table into FOLDER)
#   p8       the two cells of phase 8 that the paper's tables read: read_p7.summarise, as score_p8.py calls it
#   p3k      read_p3c.load and read_p3c.summarise, as read_p3k_p4.py calls them
P4, P5 = "/home/claude/c20_phase4/", "/home/claude/c20_phase5/"
READ = {
    "p4_p3": dict(reader="read_c20_p3.py", how="files", ours=["c20_phase4_p3_table_v1.csv"]),
    "p4_p3b": dict(reader="read_p3b.py", how="files", ours=["c20_phase4_p3b_table_v1.csv"]),
    "p4_p3c": dict(reader="read_p3c.py", how="files", ours=["c20_phase4_p3c_table_v1.csv"], more=["--p3b", os.path.join(RUNS, "p4_p3b")]),
    "p4_p3d": dict(reader="read_p3d.py", how="files", ours=["c20_phase4_p3d_table_v1.csv"]),
    "p4_p3e": dict(reader="read_p3e.py", how="files", ours=["c20_phase4_p3e_table_v1.csv"]),
    "p4_p3g": dict(reader="read_p3g.py", how="files", ours=["c20_phase4_p3g_table_v1.csv"]),
    "p4_p3h": dict(reader="read_p3h_p4.py", how="copy", ours=["c20_phase4_p3h_table_v1.csv"], swap=[(P4 + "out/p3h", "FOLDER"), (P4 + "tables/", "TABLES")]),
    "p4_p3i": dict(reader="read_p3i_p4.py", how="copy", ours=["c20_phase4_p3i_table_v1.csv"], swap=[(P4 + "out/p3i", "FOLDER"), (P4 + "tables/", "TABLES")]),
    "p4_p3k": dict(reader="read_p3c.py", how="p3k", ours=["c20_phase4_p3k_table_v1.csv"],
                   note="our table was made by read_p3k_p4.py, which needs two more cells that the paper's tables do not read; it reads these cells with read_p3c.py, as is done here, and adds columns"),
    "p4_p3l": dict(reader="read_p3l_p4.py", how="copy", ours=["c20_phase4_p3l_table_v1.csv"], swap=[('"' + P4 + 'tables"', "TABLES_QUOTED")], cells=True),
    "grid_p4/output": dict(reader="parse_c20.py, tabulate_c20.py", how="grid", ours=["c20_phase4_grid_table_v1.csv"]),
    "grid_oct/output": dict(reader="parse_c20.py, tabulate_c20.py", how="grid", ours=["c20_grid_table_v2.csv", "c20_phase1c_table_v1.csv"]),
    "p5_p3b": dict(reader="read_p3b_p5.py", how="files", ours=["c20_phase5_p3b_table_v1.csv"]),
    "p5_p3c": dict(reader="read_p3c_p5.py", how="files", ours=["c20_phase5_p3c_table_v1.csv"]),
    "p5_p3d": dict(reader="read_p3d_p5.py", how="files", ours=["c20_phase5_p3d_table_v1.csv"]),
    "p5_p3h": dict(reader="read_p3h_p5.py", how="copy", ours=["c20_phase5_p3h_table_v1.csv"], swap=[(P5 + "read/p3h", "FOLDER"), (P5 + "tables/", "TABLES")]),
    "p5_p5lu": dict(reader="read_p5lu_v2.py", how="folder", ours=["c20_phase5_p5lu_table_120d_v1.csv"], more=["--max-hard-stop", "120"],
                    # the soft-close figures of cell S9 come from the first 600 studies of cell L7 of this folder
                    also=("p5lu_L7_temp99_n807.jsonl", "p6_softclose_from_p5.py", ["600", "S9"], "c20_phase6_s9_softclose_v1.csv")),
    "p6": dict(reader="read_p6.py", how="folder", ours=["c20_phase6_table_v1.csv"]),
    "p7": dict(reader="read_p7.py", how="p7", ours=["c20_phase7_table_v1.csv"]),
    "p8": dict(reader="read_p7.py", how="p8", ours=["c20_phase8_seed_table_v1.csv"], note="our table was made by score_p8.py, which needs all nine cells of phase 8; the paper's tables read two"),
    "p3d_oct": dict(reader="read_p3d.py", how="files", ours=["c20_phase3d_table_v1.csv"]),
    "p3l_nov": dict(reader="read_p3l.py", how="copy", ours=["c20_phase3l_table_v1.csv"], swap=[('"/home/claude/c20_phase3l"', "TABLES_QUOTED")], cells=True),
}
P3K_ROWS = r'''
import sys
import pandas as pd
import read_p3c
pd.DataFrame([read_p3c.summarise(read_p3c.load(p), None) for p in sys.argv[2:]]).to_csv(sys.argv[1], index=False)
'''
P8_ROWS = r'''
import csv, os, sys
import read_p7
src, dst = sys.argv[1], sys.argv[2]
rows = []
for u, m in (("U1", "M1"), ("U2", "M2")):          # the records carry the cell names of phase 7; the files say which is which
    p = os.path.join(src, "p8_%s_spread_n807.jsonl" % u)
    if os.path.exists(p):
        records = read_p7.load(p)
        assert all(o["cell"] == m for o in records), (u, m)
        r = read_p7.summarise(m, records)
        r["cell"] = u; r["cell_in_records"] = m; r["desc"] = {"U1": "tenth population, growing, recruits slow, three seeds from each group",
                                                              "U2": "tenth population, growing, recruiters slow, three seeds from each group"}[u]
        rows.append(r)
with open(dst, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
'''


def can_run(cell):
    """(yes or no, the profile file to use or None, the reason if no)"""
    if not os.path.exists(os.path.join(HERE, "code", cell["program"])):
        return False, None, "its program, %s, is not in this package" % cell["program"]
    if "{POP}" not in cell["command"] and cell["program"] not in PATHS_INSIDE:
        return False, None, cell["note"] or "its command cannot be run from this package as it stands"
    need = cell["real_study_file"]
    if need == "none":
        return True, None, ""
    if os.path.exists(FULL):
        return True, FULL, ""
    if need == "seeds and start hour" and os.path.exists(REDUCED):
        return True, REDUCED, ""
    return False, None, ("it needs the timing profile of the real study" if need == "full" else
                         "it needs the start times of the seeds and the start hour of the real study") + ", which is not in this package"


def where(cell, studies=None):
    """the file of studies of a cell: a full run, or its first so many studies"""
    parts = [HERE, "runs"] + (["first%d" % studies] if studies is not None else []) + [cell["runs_folder"], cell["studies_file"]]
    return os.path.join(*parts)


def run(cell, studies=None):
    ok, profile, why = can_run(cell)
    if not ok:
        raise SystemExit("%s cannot be run here: %s." % (cell["cell_id"], why))
    pop = os.path.join("..", "populations", cell["population"])
    if not os.path.exists(os.path.join(HERE, "populations", cell["population"])):
        raise SystemExit("the population file populations/%s is missing" % cell["population"])
    out = where(cell, studies)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)                                     # the programs add to a file that is already there
    command = [word.replace("{POP}", pop).replace("{OUT}", out) for word in cell["command"].split()]      # a folder name may hold a space
    env = dict(os.environ)
    if cell["program"] in PATHS_INSIDE:                    # run a copy with the two folders of our machine replaced
        pop = os.path.join(HERE, "populations", cell["population"])
        new = {"POP": pop, "CACHE": os.path.join(HERE, "runs", "cache_" + cell["runs_folder"])}
        text = open(os.path.join(HERE, "code", cell["program"]), encoding="utf-8").read()
        for old, form, what in PATHS_INSIDE[cell["program"]]:
            if text.count(old) != 1:
                raise SystemExit("%s is not the file this package was made with: the line %s is not in it once" % (cell["program"], old))
            text = text.replace(old, form % new[what])
        os.makedirs(os.path.join(HERE, "runs", "programs"), exist_ok=True)
        copy = os.path.join(HERE, "runs", "programs", cell["program"])
        with open(copy, "w", encoding="utf-8") as f:
            f.write(text)
        command[1] = copy
        env["PYTHONPATH"] = os.path.join(HERE, "code") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    command[0] = sys.executable
    if studies is not None:
        command[command.index("--reps") + 1] = str(studies)
    if profile:
        env["DELAY_PROFILE"] = profile
    print("running:", " ".join(command[1:]), flush=True)
    subprocess.run(command, cwd=os.path.join(HERE, "code"), env=env, check=True)
    return out, pop


def as_stored(path, typed, stored):
    """the checksum of the file with the population's name put back to the one typed when our file was made"""
    data = open(path, "rb").read()
    if stored:
        data = data.replace(json.dumps(typed).encode(), json.dumps(stored).encode())
    return hashlib.md5(data).hexdigest()


def quick_check():
    bad = 0
    for cid, k, mode, ref in QUICK:
        cell = CELLS[cid]
        ok, _, why = can_run(cell)
        if not ok:
            print("SKIPPED %-26s %s" % (cid, why)); continue
        out, _ = run(cell, studies=k)
        r = subprocess.run([sys.executable, "p5_gate_check.py", mode, cid, os.path.join(HERE, "checks", "reference_records", ref), out, str(k)],
                           cwd=os.path.join(HERE, "code"), capture_output=True, text=True)
        good = r.stdout.startswith("PASS")
        bad += not good
        print("%s %-26s the first %d studies %s" % ("PASS   " if good else "FAIL   ", cid, k, "are ours" if good else "DIFFER from ours: " + r.stdout.strip()[:200]))
    print("quick check passed" if not bad else "%d cells differ" % bad)
    return bad


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def same(a, b):
    """two cells of a table: the same text, or the same number to nine significant figures (an empty cell is 'no number')"""
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    x, y = number(a), number(b)
    nothing = lambda t, v: t == "" or (v is not None and math.isnan(v))
    if nothing(a, x) or nothing(b, y):
        return nothing(a, x) and nothing(b, y)
    if x is None or y is None:
        return False
    return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))


def name_of(row, ids):
    """the columns that name a row, with 807 and 807.0 written alike"""
    return tuple(("%g" % number(row[c])) if number(row[c]) is not None else row[c].strip() for c in ids)


def compare(mine, ours):
    """each row of the table MINE against the row of the same name in OURS (one table, or several), column by column"""
    ours = [ours] if isinstance(ours, str) else list(ours)
    A = list(csv.DictReader(open(mine, newline=""))); B = [r for t in ours for r in csv.DictReader(open(t, newline=""))]
    if not A or not B:
        raise SystemExit("one of the tables has no rows")
    ids = [c for c in ID_COLUMNS if c in A[0] and all(c in r for r in B)]
    names = " or ".join(os.path.basename(t) for t in ours)
    if not ids:
        raise SystemExit("the two tables share none of the columns that name a row: %s" % ", ".join(ID_COLUMNS))
    index = {}
    for r in B:
        index.setdefault(name_of(r, ids), []).append(r)
    bad = 0; absent = {}
    for r in A:
        label = ", ".join("%s %s" % (c, v) for c, v in zip(ids, name_of(r, ids)))
        found = index.get(name_of(r, ids), [])
        if len(found) != 1:
            print("%-40s %s" % (label, "is not a row of %s" % names if not found else "names %d rows of %s" % (len(found), names)))
            bad += 1; continue
        shared = [c for c in r if c in found[0] and c not in ids]
        for c in found[0]:
            if c not in r:
                absent.setdefault(c)
        if not shared:
            print("%-40s no figure to compare: the two tables share only the columns that name a row" % label)
            bad += 1; continue
        differ = [c for c in shared if not same(r[c], found[0][c])]
        bad += bool(differ)
        print("%-40s %d of %d columns are the same as ours%s" % (label, len(shared) - len(differ), len(shared),
                                                                 "" if not differ else "; these differ: " + ", ".join(differ[:12]) + (" ..." if len(differ) > 12 else "")))
    if absent:
        print("%d column%s of ours %s not in your table, and %s not compared: %s%s"
              % (len(absent), "" if len(absent) == 1 else "s", "is" if len(absent) == 1 else "are", "was" if len(absent) == 1 else "were",
                 ", ".join(list(absent)[:12]), " ..." if len(absent) > 12 else ""))
    print("%d rows compared; %s" % (len(A), ("all the same as ours" if not absent else "every figure that both tables hold is the same as ours")
                                    if not bad else "%d differ" % bad))
    return bad


def read_folder(folder, first=None):
    """the studies of one folder of runs/ read into a result table by the reader of that kind of cell; its rows against ours"""
    if folder not in READ:
        raise SystemExit("give one of these folders of runs/: " + ", ".join(READ))
    spec = READ[folder]
    base = os.path.join(RUNS, "first%d" % first) if first is not None else RUNS
    src = os.path.join(base, *folder.split("/"))
    files = sorted(f for f in (os.listdir(src) if os.path.isdir(src) else []) if f.endswith(".jsonl"))
    if not files:
        raise SystemExit("there are no studies in %s: run a cell of that folder first" % os.path.relpath(src, HERE))
    tables = os.path.join(base, "tables")
    os.makedirs(tables, exist_ok=True)
    mine = os.path.join(tables, spec["ours"][0])
    code = os.path.join(HERE, "code")
    env = dict(os.environ)
    env["PYTHONPATH"] = code + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def call(args, cwd=code, stdout=subprocess.DEVNULL):
        subprocess.run([sys.executable] + args, cwd=cwd, env=env, check=True, stdout=stdout)

    how = spec["how"]
    # a folder of runs/ that READ names as a companion is taken from the same run: runs/firstN/ for the first N studies
    more = [os.path.join(base, os.path.relpath(m, RUNS)) if m.startswith(RUNS + os.sep) else m for m in spec.get("more", [])]
    print("reading %d file%s of %s with %s" % (len(files), "" if len(files) == 1 else "s", os.path.relpath(src, HERE), spec["reader"]), flush=True)
    if how == "files":
        call([spec["reader"]] + [os.path.join(src, f) for f in files] + ["--csv", mine] + more)
    elif how == "folder":
        call([spec["reader"], "--out-dir", src, "--csv", mine] + more)
    elif how == "copy":
        text = open(os.path.join(code, spec["reader"]), encoding="utf-8").read()
        slash = lambda path: path.replace(os.sep, "/")
        new = {"FOLDER": slash(src), "TABLES": slash(tables) + "/", "TABLES_QUOTED": repr(slash(tables))}
        for old, what in spec["swap"]:
            if old not in text:
                raise SystemExit("%s is not the file this package was made with: %s is not in it" % (spec["reader"], old))
            text = text.replace(old, new[what])
        os.makedirs(os.path.join(RUNS, "programs"), exist_ok=True)
        copy = os.path.join(RUNS, "programs", spec["reader"])
        with open(copy, "w", encoding="utf-8") as f:
            f.write(text)
        call([copy] + (["--out-dir", src, "--cells"] + [f[:-len(".jsonl")] for f in files] if spec.get("cells") else []))
    elif how == "grid":
        raw = os.path.join(tables, "raw_%s.txt" % folder.split("/")[0])
        with open(raw, "w") as f:
            call([os.path.join(code, "parse_c20.py")] + ["output/" + x for x in files], cwd=os.path.dirname(src), stdout=f)
        call([os.path.join(code, "tabulate_c20.py"), raw, mine])
    elif how == "p7":
        call([spec["reader"], "--out-dir", src])
        mine = os.path.join(src, spec["ours"][0])
    elif how == "p8":
        call(["-c", P8_ROWS, src, mine])
    elif how == "p3k":
        call(["-c", P3K_ROWS, mine] + [os.path.join(src, f) for f in files])
    if spec.get("note"):
        print("note: " + spec["note"])
    print("your table: %s" % os.path.relpath(mine, HERE))
    bad = compare(mine, [os.path.join(HERE, "results", t) for t in spec["ours"]])
    if spec.get("also") and spec["also"][0] in files:
        name, reader, more, table = spec["also"]
        print("reading %s of %s with %s" % (name, os.path.relpath(src, HERE), reader), flush=True)
        call([reader, os.path.join(src, name)] + more + [os.path.join(tables, table)])
        print("your table: %s" % os.path.relpath(os.path.join(tables, table), HERE))
        bad += compare(os.path.join(tables, table), os.path.join(HERE, "results", table))
    return bad


def main():
    ap = argparse.ArgumentParser(description="Simulate one cell of the paper again, read its studies into a result table, or check the package quickly.")
    ap.add_argument("cell_id", nargs="?")
    ap.add_argument("--studies", type=int, default=None, help="run only the first so many studies")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--quick-check", action="store_true")
    ap.add_argument("--read", metavar="FOLDER", help="read the studies of a folder of runs/ into a result table and compare its rows with ours")
    ap.add_argument("--readers", action="store_true", help="list the folders of runs/ with their readers")
    ap.add_argument("--compare", nargs=2, metavar=("MINE.csv", "OURS.csv"), help="compare the rows of a result table of yours with ours")
    a = ap.parse_args()
    if a.readers:
        print("%-16s %-30s %-7s %s" % ("folder of runs/", "reader", "called", "result table of ours"))
        for folder, spec in READ.items():
            print("%-16s %-30s %-7s %s" % (folder, spec["reader"], spec["how"], ", ".join(spec["ours"])))
        return 0
    if a.read:
        return 1 if read_folder(a.read, a.studies) else 0
    if a.list:
        print("%-28s %-9s %-22s %-9s %-13s %s" % ("cell", "model", "needs of the real study", "runs here", "tables", "its studies are read by"))
        for c in CELLS.values():
            print("%-28s %-9s %-22s %-9s %-13s %s" % (c["cell_id"], c["delay_model"], c["real_study_file"], "yes" if can_run(c)[0] else "no", c["paper_tables"], c["reader"]))
        print("%d cells; %d run here" % (len(CELLS), sum(can_run(c)[0] for c in CELLS.values())))
        return 0
    if a.quick_check:
        return 1 if quick_check() else 0
    if a.compare:
        return 1 if compare(*a.compare) else 0
    if not a.cell_id or a.cell_id not in CELLS:
        raise SystemExit("give a cell of cells.csv (python3 run_cell.py --list shows them)")
    cell = CELLS[a.cell_id]
    out, pop = run(cell, a.studies)
    n = sum(1 for _ in open(out))
    print("%d studies written to %s" % (n, os.path.relpath(out, HERE)))
    if a.studies is None and cell["stored_md5"]:
        got = as_stored(out, pop, cell["stored_population_path"] or (PATHS_INSIDE_POP if cell["program"] in PATHS_INSIDE else ""))
        hint = ("The last digit of a test statistic can differ between machines and versions of numpy, and the checksum with it.\n"
                "Compare the figures instead:  python3 run_cell.py --read %s" % cell["runs_folder"])
        if got == cell["stored_md5"]:
            print("the same studies as ours, to the last digit (checksum %s)" % got)
        elif "cluster" in cell["group"]:
            print("the checksum is %s; ours, of a file made on a cluster, is %s.\n%s" % (got, cell["stored_md5"], hint))
        else:
            print("NOT the same file as ours: checksum %s, ours %s.\n%s" % (got, cell["stored_md5"], hint))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
