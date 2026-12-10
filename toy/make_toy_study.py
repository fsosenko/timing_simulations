#!/usr/bin/env python3
"""make_toy_study.py -- the toy study of the rdstiming package: one simulated study, written as a survey would export it.

The study is the first one that the paper's first simulator (timing_sim.py, the growing model) makes on the made-up
population of make_toy_population.py with the campaign's seed 1: scenario B1d (group A's response time three times as
long, random choice of contacts, recruiters with a personal speed factor), three codes per participant, six seeds drawn
from group B, a hard stop at 807 participants.  The choices were fixed before the study was simulated, and the study was
taken as it came.

usage: python3 -I make_toy_study.py SIMULATOR_FOLDER POPULATION.csv OUT.csv
Output columns: id, recruiter_id, group, start_datetime, finish_datetime, degree, share_contacts_A.
"""
import csv
import hashlib
import sys
from datetime import datetime, timedelta

import numpy as np

sim_dir, pop_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, sim_dir)
import timing_sim as ts                                        # noqa: E402

assert hashlib.md5(open(ts.__file__, "rb").read()).hexdigest() == "03946c08ae1bceb4af05ec15fc0ef174", "not the campaign's simulator"

ARM, N_TARGET, CAMPAIGN_SEED, REPLICATE = "B1d", 807, 1, 0
ORIGIN = datetime(2025, 3, 3, 9, 0, 0)                        # an arbitrary Monday morning; the dates mean nothing

alts, group, pids = ts.load_population(pop_path)
seed = CAMPAIGN_SEED * 1_000_000 + REPLICATE                   # as the campaign numbers its replicates
seeds_idx = ts.stream(seed, 0).choice(np.where(group == 0)[0], size=6, replace=False)
run = ts.simulate(alts, group, ts.arm_spec(ARM), N_TARGET, seeds_idx, seed)
k = run["stop"]
assert k == N_TARGET, f"the study died out at {k}"
node, parent = run["node"][:k], run["parent"][:k]
name = {int(nd): f"P{i + 1:04d}" for i, nd in enumerate(node)}  # identifiers in order of arrival
stamp = lambda t: (ORIGIN + timedelta(seconds=round(float(t) * 86400))).strftime("%Y-%m-%d %H:%M:%S")
with open(out_path, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "recruiter_id", "group", "start_datetime", "finish_datetime", "degree", "share_contacts_A"])
    for i in range(k):
        nd = int(node[i])
        w.writerow([name[nd], name[int(parent[i])] if parent[i] >= 0 else "", "A" if group[nd] == 1 else "B",
                    stamp(run["start"][i]), stamp(run["finish"][i]), len(alts[nd]), f"{np.mean(group[alts[nd]] == 1):.4f}"])
print(f"wrote {out_path}: {k} participants; group A in the population {100 * np.mean(group == 1):.2f}% of {len(group)}; "
      f"stop at day {run['start'][k - 1]:.2f}; potential process {run['n_potential']} arrivals")
