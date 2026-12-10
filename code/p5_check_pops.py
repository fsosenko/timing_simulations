"""p5_check_pops.py -- phase 5 gate G1: the five population files on this machine are the registered populations.

Identity is by the three-column hash of campaign c20 (hash3.py; c20_specification_v4.md, section 7, G0): the md5 of the three
columns the simulator reads (ego_pid, ego_male, alts), one line per row as "pid|male|alts\\n", header excluded.  Registered values:
temp96 on 17 October 2026 (phase 1); temp75, temp73 and temp72 on 18 October 2026 (phase 1c); temp99 on 16 November 2026, from the
copy whose whole-file md5 is dfc96ea9f8b5358e25229a5b0b693b01 (the md5 checked on MARS before phase 4).

Prints one line per population: PASS or FAIL, the hash, and, for the record only, the number of people, the share of the group
coded 1, the mean number of contacts and the share of that group's ties that cross to the other group.  PASS means the hash is the
registered one; the other figures decide nothing."""
import csv, hashlib, os, sys
import numpy as np
import timing_sim as ts

REGISTERED = {
    "temp99.csv": "48e55d3ee01f7d1e0af62180ec619eae",   # balanced
    "temp75.csv": "3614775529929a0c56c1468d8d334181",   # 10%, 40% of its ties crossing
    "temp73.csv": "bbb7f9194f26bc0f3796be2e210b6494",   # 5%, 40%
    "temp72.csv": "9e8877c580cdbee4369fe1d81001b790",   # 5%, 15%
    "temp96.csv": "52e645f28dba767bbfd32740a588b2e8",   # 3%, 40%
}


def hash3(path):
    h = hashlib.md5()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            h.update(f"{row['ego_pid']}|{row['ego_male']}|{row['alts']}\n".encode())
    return h.hexdigest()


ok_all = True
for name, reg in REGISTERED.items():
    path = os.path.join("..", "painted", name)
    if not os.path.exists(path):
        print(f"FAIL population {name}: file not found at {path}"); ok_all = False; continue
    try:
        hx = hash3(path)
        alts, group, pids = ts.load_population(path)
        n = len(group); share = float(np.mean(group == 1)); deg = np.array([len(a) for a in alts])
        a_rows = np.where(group == 1)[0]
        cross = float(sum(int(np.sum(group[alts[i]] != 1)) for i in a_rows) / max(1, int(deg[a_rows].sum())))
    except Exception as e:
        print(f"FAIL population {name}: cannot be read ({type(e).__name__}: {e})"); ok_all = False; continue
    ok = hx == reg
    ok_all = ok_all and ok
    print(f"{'PASS' if ok else 'FAIL'} population {name}: hash {hx}" + ("" if ok else f" (registered {reg})")
          + f"; {n} people, group share {share:.4f}, mean contacts {deg.mean():.2f}, cross-tie share {cross:.3f}")
sys.exit(0 if ok_all else 1)
