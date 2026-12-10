"""
phase3l_lu.py -- phase 3l (c20_phase3l_registration_v1.md): Lu's estimator (Lu 2013, RDSI^ego, eq. 10) in the paper's main cells,
on a population whose cross-group ties vary between people (temp76: 25% minority, 40% of the minority's ties crossing).

Phases 3d to 3j ran homophily, recruiter-borne slowness and the second delay model on the balanced population temp1, where every
person has exactly two cross-group contacts and Lu's estimator cannot be judged.  This phase runs the same kinds of cell on temp76
and records, for the paired dep / N1 runs of every study, the four estimators of the campaign and Lu's estimator in full:

  naive      the minority's share of the first n participants
  rds2       RDS-II (Volz and Heckathorn 2008), as timing_sim.study_summary computes it
  rds1       RDS-I from the recruitment transition proportions and the groups' harmonic-mean degrees (study_summary)
  lu_simple  the campaign's simplified form: cA / (cA + cB), where cA is the mean over sampled majority members of the share of
             their contacts who are minority and cB the mean over sampled minority members of the share who are majority
             (Lu's s^ego, eq. 8, from the TRUE contact composition); equal to study_summary's "lu"
  lu_full    Lu's estimator, eq. 10: cA * DA / (cA * DA + cB * DB), with DA, DB the harmonic-mean degrees of the sampled
             majority and minority (the degree term RDS-I uses); true contact composition
  lu_full_noseed   the same with the six seeds left out of cA, cB, DA and DB (Lu's own simulations left seeds out)

Simulation: timing_sim_hetero.simulate, UNCHANGED (md5 aa91fbf0000258cec0b461e884b35a32), with the paired N1 counterfactual of
phase 3g (neutralise); seeds and streams as in phases 3d to 3j (study i has seed 1_000_000 + i; six majority seeds drawn from
stream 0).  The cell definitions are added to timing_sim_hetero.CELLS at run time; no pinned file is edited.

Cells (base C = the campaign model of phases 3f to 3j, base D = the second delay model; "recruits" = minority recruits' own
response time doubled, arm B1c; "recruiters" = every recruit of a minority recruiter twice as slow on the whole delay,
g_rec_min = 2; psi = same-group preference weight; sigma_r = recruiter heterogeneity on the whole delay):
  L1  C  recruits    psi 1  sigma_r 0        L5  D  recruits    psi 1  sigma_r 0
  L2  C  recruiters  psi 1  sigma_r 0        L6  D  recruiters  psi 1  sigma_r 0
  L3  C  recruits    psi 3  sigma_r 0.5      L7  D  recruits    psi 3  sigma_r 0.5
  L4  C  recruiters  psi 3  sigma_r 0.5      L8  D  recruiters  psi 3  sigma_r 0.5
A cell name already in timing_sim_hetero.CELLS (for example Y1) may be passed with --pop temp1.csv for the gate.

Usage: python3 phase3l_lu.py --pop <population.csv> --cell L1 --n 807 --reps 1000 --out output/L1.jsonl
"""
import argparse, json, math, sys, time
import numpy as np

sys.path.insert(0, "/home/claude/c20_phase3g"); sys.path.insert(0, "/home/claude/c20_phase3f"); sys.path.insert(0, "/home/claude/c20_phase3d")
sys.path.insert(0, "/home/claude")
import timing_sim_hetero as th
import timing_sim as ts

NEW_CELLS = {
    "L1": dict(base="C", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0),
    "L2": dict(base="C", arm="A1",  psi=1.0, sigma_r=0.0, g_rec_min=2.0),
    "L3": dict(base="C", arm="B1c", psi=3.0, sigma_r=0.5, g_rec_min=1.0),
    "L4": dict(base="C", arm="A1",  psi=3.0, sigma_r=0.5, g_rec_min=2.0),
    "L5": dict(base="D", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0),
    "L6": dict(base="D", arm="A1",  psi=1.0, sigma_r=0.0, g_rec_min=2.0),
    "L7": dict(base="D", arm="B1c", psi=3.0, sigma_r=0.5, g_rec_min=1.0),
    "L8": dict(base="D", arm="A1",  psi=3.0, sigma_r=0.5, g_rec_min=2.0),
}
for _name, _spec in NEW_CELLS.items():
    assert _name not in th.CELLS, f"{_name} already defined"
    th.CELLS[_name] = _spec


def to_json(x):
    if isinstance(x, float) and math.isnan(x):
        return None
    if hasattr(x, "item"):
        v = x.item()
        return None if (isinstance(v, float) and math.isnan(v)) else v
    return str(x)


def hmean(x):
    x = x[x > 0]
    return len(x) / np.sum(1.0 / x) if len(x) else np.nan


def lu_eq10(cross, grp, deg, keep):
    """Lu (2013) eq. 10 for the minority: s^ego(maj->min) * D_maj / (s^ego(maj->min) * D_maj + s^ego(min->maj) * D_min), over the
    sampled persons flagged in keep; also returns the simplified form (degree ratio one) and the four ingredients"""
    a = keep & (grp == 0); b = keep & (grp == 1)
    if not a.any() or not b.any():
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    cA = float(np.mean(cross[a])); cB = float(np.mean(cross[b]))
    DA = float(hmean(deg[a].astype(float))); DB = float(hmean(deg[b].astype(float)))
    simple = cA / (cA + cB) if (cA + cB) > 0 else np.nan
    den = cA * DA + cB * DB
    full = cA * DA / den if den > 0 else np.nan
    return full, simple, cA, cB, DA, DB


def estimators(run, group, alts, xshare_all, n_target):
    s = ts.study_summary(run, group, alts, n_target)
    k = run["stop"]
    node = run["node"][:k]; grp = run["grp"][:k]; parent = run["parent"][:k]; deg = run["deg"][:k]
    cross = xshare_all[node]
    allp = np.ones(k, dtype=bool)
    full, simple, cA, cB, DA, DB = lu_eq10(cross, grp, deg, allp)
    full_ns, simple_ns, *_ = lu_eq10(cross, grp, deg, parent >= 0)
    # internal check: the simplified form here is the campaign's own "lu"
    if np.isfinite(simple) and s["lu"] == s["lu"]:
        assert abs(simple - s["lu"]) < 1e-12, (simple, s["lu"])
    pos = {int(nd): i for i, nd in enumerate(node)}
    pr = np.array([pos.get(int(pp), -1) if pp >= 0 else -1 for pp in parent])
    ok = pr >= 0
    same = float(np.mean(grp[ok] == grp[pr[ok]])) if ok.any() else np.nan
    min_par_min = float(np.mean(grp[pr[ok & (grp == 1)]] == 1)) if (ok & (grp == 1)).any() else np.nan
    min_par_maj = float(np.mean(grp[pr[ok & (grp == 0)]] == 1)) if (ok & (grp == 0)).any() else np.nan
    return dict(n=int(k), naive=s["share_min"], rds2=s["rds2"], rds1=s["rds1"], lu_simple=simple, lu_full=full, lu_full_noseed=full_ns,
                cA=cA, cB=cB, DA=DA, DB=DB, hm_deg=s["hm_deg"], counts=s["counts"], stop_time=s["stop_time"], same_group=same,
                minority_recruiter_share_of_minority=min_par_min, minority_recruiter_share_of_majority=min_par_maj,
                mixed_families=s["mixed_families"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--cell", required=True)
    ap.add_argument("--n", type=int, default=807); ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    xshare_all = np.array([np.mean(group[al] != group[i]) if len(al) else np.nan for i, al in enumerate(alts)])
    maj = np.where(group == 0)[0]
    p = th.spec(a.cell); q = th.neutralise(p)
    t0 = time.time()
    with open(a.out, "w") as fh:
        for i in range(a.reps):
            seed = a.seed * 1_000_000 + i
            rs = ts.stream(seed, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
            dep = th.simulate(alts, group, p, a.n, seeds_idx, seed)
            n1 = th.simulate(alts, group, q, a.n, seeds_idx, seed)
            rec = dict(seed=seed, cell=a.cell, settings=th.CELLS[a.cell], pop=a.pop.split("/")[-1], truth=float(np.mean(group == 1)),
                       reached_dep=bool(dep["stop"] >= a.n), reached_N1=bool(n1["stop"] >= a.n))
            rec["reached"] = rec["reached_dep"] and rec["reached_N1"]
            rec["dep"] = estimators(dep, group, alts, xshare_all, a.n)
            rec["N1"] = estimators(n1, group, alts, xshare_all, a.n)
            fh.write(json.dumps(rec, default=to_json) + "\n")
    print(f"done: {a.reps} paired studies of {a.cell} on {a.pop} at n={a.n} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
