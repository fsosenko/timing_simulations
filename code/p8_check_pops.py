"""p8_check_pops.py -- phase 8 gate G1: the two population files on this machine are the registered populations.

temp99.csv is identified by the three-column hash of campaign c20 (the md5 of the three columns the simulator reads, ego_pid,
ego_male and alts, one line per row as "pid|male|alts\\n", header excluded), registered on 16 November 2026.
temp99_spread_v1.csv is identified by the md5 of the whole file, recorded on 23 November 2026 (c20_phase7_registration_v1.md).

Prints one line per population: PASS or FAIL, the code found, and, for the record only, the number of people, the share of the
group coded 1, the mean number of contacts and the share of that group's ties that cross to the other group."""
import csv, hashlib, os, sys
import numpy as np
import timing_sim as ts

REGISTERED = {
    "temp99.csv": ("hash3", "48e55d3ee01f7d1e0af62180ec619eae"),               # the balanced population
    "temp99_spread_v1.csv": ("md5", "f58af50a319bee2f1115c2ea3b2a1101"),       # the tenth population
}


def hash3(path):
    h = hashlib.md5()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            h.update(f"{row['ego_pid']}|{row['ego_male']}|{row['alts']}\n".encode())
    return h.hexdigest()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


ok_all = True
for name, (kind, reg) in REGISTERED.items():
    path = os.path.join("..", "painted", name)
    if not os.path.exists(path):
        print(f"FAIL population {name}: file not found at {path}"); ok_all = False; continue
    try:
        hx = hash3(path) if kind == "hash3" else md5(path)
        alts, group, pids = ts.load_population(path)
        n = len(group); share = float(np.mean(group == 1)); deg = np.array([len(a) for a in alts])
        a_rows = np.where(group == 1)[0]
        cross = float(sum(int(np.sum(group[alts[i]] != 1)) for i in a_rows) / max(1, int(deg[a_rows].sum())))
    except Exception as e:
        print(f"FAIL population {name}: cannot be read ({type(e).__name__}: {e})"); ok_all = False; continue
    ok = hx == reg
    ok_all = ok_all and ok
    print(f"{'PASS' if ok else 'FAIL'} population {name}: {kind} {hx}" + ("" if ok else f" (registered {reg})")
          + f"; {n} people, group share {share:.4f}, mean contacts {deg.mean():.2f}, cross-tie share {cross:.3f}")
sys.exit(0 if ok_all else 1)
