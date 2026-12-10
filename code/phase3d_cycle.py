"""
phase3d_cycle.py -- the power cells of stocktake 3.8 rerun under the daily-cycle delay model (timing_sim_cycle.py).
Registration: c20_phase3d_registration_v1.md.  Per study (paired dep / N1 runs on the same uniforms):
  share_dep, share_N1, delta_N1; within-family D1, D3, D5, D2f (timing_sim.within_family_tests, 300 permutations);
  the calendar-stratified permutation tests (strata = recruiter finish day x six-hour block, 300 permutations): weighted
  within-cell mean difference, late-share difference, van Elteren rank statistic with the probability index, all recruits;
  the followed-recruiter pooled median (phase 3) and pooled mean (phase 3b) with recruiter-cluster bootstrap (200);
  calibration fields (stop time, arrivals by day 7/12/24, recruits per followed recruiter, delay quantiles, night table).
Usage: python3 phase3d_cycle.py --pop ../pops/temp1.csv --arm B1c --n 807 --reps 1000 --seed 1 --p-floor .. --lam .. [--sigma-p ..] [--tau2 ..] --out output/x.jsonl
"""
import argparse, json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/c20_phase3d"); sys.path.insert(0, "/home/claude")
import timing_sim_cycle as tc
import timing_sim as ts
import phase3_c20 as p3

H = p3.H_WINDOW
NPERM = 200
NBOOT = 150


def strat_stats(d, lab, strat, late):
    n1 = np.bincount(strat, weights=lab); n0 = np.bincount(strat, weights=1 - lab)
    s1 = np.bincount(strat, weights=lab * d); s0 = np.bincount(strat, weights=(1 - lab) * d)
    l1 = np.bincount(strat, weights=lab * late); l0 = np.bincount(strat, weights=(1 - lab) * late)
    ok = (n1 > 0) & (n0 > 0)
    if not ok.any():
        return np.nan, np.nan, 0
    w = n1[ok] * n0[ok] / (n1[ok] + n0[ok])
    return float(np.sum(w * (s1[ok] / n1[ok] - s0[ok] / n0[ok])) / w.sum()), float(np.sum(w * (l1[ok] / n1[ok] - l0[ok] / n0[ok])) / w.sum()), int(ok.sum())


def stratified_tests(d, g, strat, nperm, rng):
    lab = g.astype(float)
    out = dict(n_min=int(lab.sum()), n_maj=int((1 - lab).sum()), n_strata=0)
    if lab.sum() < 5 or (1 - lab).sum() < 5:
        return out
    _, st = np.unique(strat, return_inverse=True)
    late = (d > 1.0).astype(float)
    r = pd.Series(d).groupby(st).rank(method="average").to_numpy(dtype=float)
    n = np.bincount(st); nA = np.bincount(st, weights=lab); nB = n - nA; ok = (nA > 0) & (nB > 0)
    wgt = np.where(ok, 1.0 / (n + 1.0), 0.0)[st]; E = np.sum(np.where(ok, nA * (n + 1) / 2.0 / (n + 1.0), 0.0))
    obs_m, obs_l, n_strata = strat_stats(d, lab, st, late); obs_r = float(np.sum(wgt * r * lab) - E)
    U = np.bincount(st, weights=lab * r) - nA * (nA + 1) / 2.0
    pidx = float(np.sum(U[ok]) / np.sum((nA * nB)[ok])) if ok.any() else np.nan
    order = np.argsort(st, kind="stable")
    cm = cl = cr = 0
    for _ in range(nperm):
        perm_order = np.lexsort((rng.random(len(d)), st))
        lab_p = np.empty_like(lab); lab_p[order] = lab[perm_order]
        m, l, _ = strat_stats(d, lab_p, st, late)
        cm += abs(m) >= abs(obs_m) - 1e-12; cl += abs(l) >= abs(obs_l) - 1e-12
        cr += abs(np.sum(wgt * r * lab_p) - E) >= abs(obs_r) - 1e-9
    out.update(n_strata=n_strata, strat_mean=[obs_m, (cm + 1) / (nperm + 1)], strat_late=[obs_l, (cl + 1) / (nperm + 1)],
               strat_rank=[obs_r, (cr + 1) / (nperm + 1)], prob_index=pidx)
    return out


def boot_mean_test(d, g, r, mask, nboot, rng):
    dm = d[mask]; gm = g[mask]; rm = r[mask]
    a0 = dm[gm == 1]; b0 = dm[gm == 0]
    if len(a0) < 5 or len(b0) < 5:
        return [np.nan, np.nan]
    obs = float(np.mean(a0) - np.mean(b0))
    recruiters, ridx = np.unique(rm, return_inverse=True); R = len(recruiters)
    isa = gm == 1; isb = gm == 0; stats = []
    for _ in range(nboot):
        w = np.bincount(rng.integers(0, R, R), minlength=R)[ridx].astype(float)
        wa = w[isa]; wb = w[isb]
        if wa.sum() >= 5 and wb.sum() >= 5:
            stats.append(np.sum(wa * dm[isa]) / wa.sum() - np.sum(wb * dm[isb]) / wb.sum())
    stats = np.array(stats)
    if len(stats) < 50:
        return [obs, np.nan]
    return [obs, float(min(1.0, 2 * min(np.mean(stats <= 0), np.mean(stats >= 0))))]


def one_replicate(alts, group, p, n_target, seed):
    rs = ts.stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)
    dep = tc.simulate(alts, group, p, n_target, seeds_idx, seed)
    n1 = tc.simulate(alts, group, ts.neutralise(p, "N1"), n_target, seeds_idx, seed)
    k = dep["stop"]; k1 = n1["stop"]
    share_dep = float(np.mean(dep["grp"][:k] == 1)); share_n1 = float(np.mean(n1["grp"][:k1] == 1))
    rng = np.random.default_rng(seed + 40_000_051)
    out = dict(seed=seed, arm=p["name"], n=int(k), n_N1=int(k1), reached=bool(k >= n_target), g_r_true=float(p["g_r_min"]),
               share_dep=share_dep, share_N1=share_n1, delta_N1=share_dep - share_n1)
    wf = ts.within_family_tests(dep, NPERM, rng)
    out.update(n_mixed=wf["n_mixed"], n_pairs=wf["n_pairs"], d1=wf["d1"], p1=wf["p1"], d3=wf["d3"], p3=wf["p3"], d5=wf["d5"], p5=wf["p5"], d2=wf["d2"], p2=wf["p2"])
    tab = p3.recruits_table(dep)
    d, g, r, rfin, stop_t = tab["d"], tab["g"], tab["r"], tab["rfin"], tab["stop_t"]
    win = (stop_t - rfin) >= H
    strat = np.floor(rfin).astype(int) * 4 + np.floor(tc.hour_of(rfin) / 6).astype(int)
    out.update({f"{k_}_all": v for k_, v in stratified_tests(d, g, strat, NPERM, rng).items()})
    obs, pv, na, nb = p3.boot_median_test(d, g, r, win, NBOOT, rng)
    out["pooled_median_win"] = [obs, pv]; out["n_min_win"] = int(na); out["n_maj_win"] = int(nb)
    out["pooled_mean_win"] = boot_mean_test(d, g, r, win, NBOOT, rng)
    out["pooled_median_all"] = list(p3.boot_median_test(d, g, r, np.ones(len(d), bool), NBOOT, rng)[:2])
    cs = tc.calibration_summary(dep, n_target)
    out.update({f"cal_{k_}": v for k_, v in cs.items() if k_ not in ("start_hour_hist",)})
    out["cal_start_hour_hist"] = cs["start_hour_hist"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--arm", default="A1"); ap.add_argument("--n", type=int, default=807)
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--p-floor", type=float, required=True); ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--sigma-p", type=float, default=0.0); ap.add_argument("--tau2", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    p = tc.set_recruitment(tc.arm_spec(a.arm), a.p_floor, a.lam, a.sigma_p, a.tau2)
    t0 = time.time()
    with open(a.out, "a") as fh:
        for i in range(a.reps):
            rec = one_replicate(alts, group, p, a.n, a.seed * 1_000_000 + i)
            rec["pop"] = a.pop; rec["p_floor"] = a.p_floor; rec["lam"] = a.lam; rec["sigma_p"] = a.sigma_p; rec["tau2"] = a.tau2
            fh.write(json.dumps(rec, default=p3.to_json) + "\n")
    print(f"done: {a.reps} replicates of {a.arm} on {a.pop} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
