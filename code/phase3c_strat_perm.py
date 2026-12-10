"""
phase3c_strat_perm.py -- the calendar-stratified permutation test (c20_phase3c_registration_v1.md).

Each recruit is placed in a stratum by the day on which its recruiter finished (floor of the recruiter's finish time).
Recruit group labels are permuted within strata (NPERM permutations); within a stratum every recruit has the same time
available before the stop to within a day, so the censoring that produces the calendar confound is equalised, and every
recruit is used.  Statistics (minority - majority), each on all recruits and on followed recruiters' recruits:
  strat_mean      weighted within-stratum difference in mean delay, weights n1*n0/n per stratum
  condperm_mean   plain pooled difference in mean delay, with the within-stratum permutation null
  strat_late      weighted within-stratum difference in the share of delays beyond one day
Pinned grid simulator timing_sim.py (md5 03946c08ae1bceb4af05ec15fc0ef174), imported unchanged via phase3_c20; seeds as in
phases 3 and 3b (seed * 1_000_000 + i), so the studies are the same and D5 can be joined from the phase 3b outputs.
Usage: python3 phase3c_strat_perm.py --pop ../pops/temp1.csv --arm B1c --n 807 --reps 1000 --seed 1 --out output/x.jsonl
"""
import argparse, json, sys, time
import numpy as np
sys.path.insert(0, "/home/claude")
import timing_sim as ts
import phase3_c20 as p3

H = p3.H_WINDOW
NPERM = 300


def strat_stats(d, lab, strat, late):
    """weighted within-stratum differences (minority - majority) in mean delay and in late share, and the plain pooled
    mean difference; strata holding both groups only.  lab: 1 = minority.  Vectorised with bincount."""
    n1 = np.bincount(strat, weights=lab); n0 = np.bincount(strat, weights=1 - lab)
    s1 = np.bincount(strat, weights=lab * d); s0 = np.bincount(strat, weights=(1 - lab) * d)
    l1 = np.bincount(strat, weights=lab * late); l0 = np.bincount(strat, weights=(1 - lab) * late)
    ok = (n1 > 0) & (n0 > 0)
    if not ok.any():
        return np.nan, np.nan, np.nan, 0
    w = n1[ok] * n0[ok] / (n1[ok] + n0[ok])
    dm = s1[ok] / n1[ok] - s0[ok] / n0[ok]
    dl = l1[ok] / n1[ok] - l0[ok] / n0[ok]
    pooled = (s1.sum() / n1.sum() - s0.sum() / n0.sum()) if (n1.sum() > 0 and n0.sum() > 0) else np.nan
    return float(np.sum(w * dm) / w.sum()), float(np.sum(w * dl) / w.sum()), float(pooled), int(ok.sum())


def strat_perm_full(d, g, strat, mask, nperm, rng):
    """as strat_perm_test but returns p-values; condperm uses the permutation distribution's own centre"""
    dm = d[mask]; lab = g[mask].astype(float); st = strat[mask]
    empty = dict(strat_mean=[np.nan, np.nan], condperm_mean=[np.nan, np.nan], strat_late=[np.nan, np.nan], n_strata=0,
                 n_min=int(lab.sum()), n_maj=int((1 - lab).sum()))
    if lab.sum() < 5 or (1 - lab).sum() < 5:
        return empty
    _, st = np.unique(st, return_inverse=True)
    late = (dm > 1.0).astype(float)
    obs_m, obs_l, obs_p, n_strata = strat_stats(dm, lab, st, late)
    if not np.isfinite(obs_m):
        return empty
    order = np.argsort(st, kind="stable")
    ms = np.empty(nperm); ls = np.empty(nperm); ps = np.empty(nperm)
    for k in range(nperm):
        keys = rng.random(len(dm))
        perm_order = np.lexsort((keys, st))
        lab_p = np.empty_like(lab); lab_p[order] = lab[perm_order]
        ms[k], ls[k], ps[k], _ = strat_stats(dm, lab_p, st, late)
    p_m = (np.sum(np.abs(ms) >= abs(obs_m) - 1e-12) + 1) / (nperm + 1)
    p_l = (np.sum(np.abs(ls) >= abs(obs_l) - 1e-12) + 1) / (nperm + 1)
    c = float(np.mean(ps))                                  # centre of the conditional null
    p_p = (np.sum(np.abs(ps - c) >= abs(obs_p - c) - 1e-12) + 1) / (nperm + 1)
    return dict(strat_mean=[obs_m, float(p_m)], condperm_mean=[obs_p, float(p_p), c], strat_late=[obs_l, float(p_l)],
                n_strata=n_strata, n_min=int(lab.sum()), n_maj=int((1 - lab).sum()))


def one_replicate(alts, group, p, n_target, seed):
    rs = ts.stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)
    dep = ts.simulate(alts, group, p, n_target, seeds_idx, seed, 3)
    rng = np.random.default_rng(seed + 30_000_041)
    out = dict(seed=seed, arm=p["name"], n=int(dep["stop"]), g_r_true=float(p["g_r_min"]),
               stop_time=float(dep["start"][dep["stop"] - 1]))
    tab = p3.recruits_table(dep)
    d, g, r, rfin, stop_t = tab["d"], tab["g"], tab["r"], tab["rfin"], tab["stop_t"]
    strat = np.floor(rfin).astype(int)
    win = (stop_t - rfin) >= H
    allm = np.ones(len(d), bool)
    for tag, mask in (("all", allm), ("win", win)):
        res = strat_perm_full(d, g, strat, mask, NPERM, rng)
        for k, v in res.items():
            out[f"{k}_{tag}"] = v
    out["n_recruits"] = int(len(d)); out["n_win"] = int(win.sum()); out["n_days"] = int(strat.max() + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--arm", default="A1"); ap.add_argument("--n", type=int, default=807)
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    p = ts.arm_spec(a.arm)
    t0 = time.time()
    with open(a.out, "a") as fh:
        for i in range(a.reps):
            rec = one_replicate(alts, group, p, a.n, a.seed * 1_000_000 + i)
            rec["pop"] = a.pop
            fh.write(json.dumps(rec, default=p3.to_json) + "\n")
    print(f"done: {a.reps} replicates of {a.arm} on {a.pop} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
