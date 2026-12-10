#!/usr/bin/env python3
"""make_toy_population.py -- the made-up population behind the toy study of the rdstiming package.

It is built by the procedure that built seven of the paper's populations (the supplement, "The populations"), with its
own figures: 50,000 people planned, 30% of them in group A, and 40% of group A's ties crossing to group B.
Each member of group A is given a number of contacts drawn from a Poisson distribution with mean 10, and at least one.
Each of those contacts is placed in group B with probability 0.40.  Each tie to group B is joined to a member of group B
drawn at random.  The other ties of group A are joined at random within group A.  Ties within group B are joined at
random, in such number that members of group B also have 10 contacts on average.  Double ties and ties from a person to
themselves are removed.  People left with no contact are not in the population.

It is not one of the paper's populations, and no result from it is a result of the paper.

usage: python3 make_toy_population.py OUT.csv
Output columns, as in the paper's population files: ego_pid, ego_male (1 = group A), alts (the contacts' ids).
"""
import csv
import sys

import numpy as np

SEED = 20261203
N, SHARE_A, MEAN_DEGREE, CROSS_A = 50_000, 0.30, 10, 0.40

out = sys.argv[1]
rng = np.random.default_rng(SEED)
nA = round(N * SHARE_A); nB = N - nA                       # ids 0..nB-1 are group B, nB..N-1 group A
degA = np.maximum(1, rng.poisson(MEAN_DEGREE, nA))
toB = rng.binomial(degA, CROSS_A); toA = degA - toB
if toA.sum() % 2:                                          # the ties within group A are joined in pairs
    i = int(np.argmax(toA)); toA[i] -= 1; toB[i] += 1
A_ids = np.arange(nB, N)
e_cross = np.column_stack([np.repeat(A_ids, toB), rng.integers(0, nB, toB.sum())])
e_AA = rng.permutation(np.repeat(A_ids, toA)).reshape(-1, 2)
e_BB = rng.integers(0, nB, ((MEAN_DEGREE * nB - toB.sum()) // 2, 2))
E = np.vstack([e_cross, e_AA, e_BB])
E = E[E[:, 0] != E[:, 1]]
E = np.unique(np.sort(E, axis=1), axis=0)
adj = [[] for _ in range(N)]
for a, b in E:
    adj[a].append(int(b)); adj[b].append(int(a))
keep = [i for i in range(N) if adj[i]]
new = {old: k + 1 for k, old in enumerate(keep)}
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["ego_pid", "ego_male", "alts"])
    for i in keep:
        w.writerow([new[i], int(i >= nB), " ".join(str(new[j]) for j in sorted(adj[i]))])
deg = np.array([len(adj[i]) for i in keep]); grp = np.array([int(i >= nB) for i in keep])
cross = np.array([sum((j >= nB) != (i >= nB) for j in adj[i]) for i in keep])
print(f"wrote {out}: {len(keep)} people, {len(E)} ties, group A {int(grp.sum())} ({100 * grp.mean():.2f}%)")
for g_, name in ((1, "A"), (0, "B")):
    m = grp == g_
    print(f"  group {name}: {int(m.sum())} people, mean number of contacts {deg[m].mean():.2f} (SD {deg[m].std():.2f}), "
          f"share of ties crossing groups {cross[m].sum() / deg[m].sum():.3f}")
