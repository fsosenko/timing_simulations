"""
phase3g_hetero.py -- phase 3g cells (c20_phase3g_registration_v1.md): recruiter heterogeneity on the whole delay, group-neutral
(H cells) and group-correlated (V cells), and the offsetting world (X1), via timing_sim_hetero.simulate on the balanced
population at 807.  Per study as phase3f_ablate.py: paired dep / N1 runs, within-family D1, D3, D5, D2f (200 permutations),
the stratified mean / late share / rank with strata = recruiter's finish day x six-hour block (200 recruit-level
permutations), the followed-recruiter pooled median and mean (150 recruiter-cluster bootstrap draws), Delta(N1), calibration
fields -- plus, new in this phase, a RECRUITER-CLUSTER BOOTSTRAP interval (200 draws, 95% percentile) for the stratified
mean and the stratified late share on all recruits: strat_mean_boot_all = [estimate, lower, upper], and the same for the late
share; a rejection is an interval that excludes zero.
Usage: python3 phase3g_hetero.py --pop ../pops/temp1.csv --cell H1 --n 807 --reps 600 --seed 1 --out output/H1_temp1_n807.jsonl
"""
import argparse, json, sys, time
import numpy as np
sys.path.insert(0, "/home/claude/c20_phase3g"); sys.path.insert(0, "/home/claude/c20_phase3f"); sys.path.insert(0, "/home/claude/c20_phase3d")
sys.path.insert(0, "/home/claude/c20_phase3"); sys.path.insert(0, "/home/claude")
import timing_sim_hetero as th
import timing_sim_cycle as tc
import timing_sim as ts
import phase3_c20 as p3
import phase3d_cycle as pc

H = p3.H_WINDOW
NPERM = 200
NBOOT = 150
NBOOT_STRAT = 200


def strat_cluster_boot(d, g, r, strat, nboot, rng):
    """recruiter-cluster bootstrap of the stratified mean and late-share differences (minority minus majority), weights
    n_A n_B / n over cells holding both groups; recruiters resampled with replacement as multinomial weights"""
    lab = g.astype(float)
    if lab.sum() < 5 or (1 - lab).sum() < 5:
        return dict(strat_mean_boot=[np.nan] * 3, strat_late_boot=[np.nan] * 3)
    _, st = np.unique(strat, return_inverse=True)
    late = (d > 1.0).astype(float)
    obs_m, obs_l, _ = pc.strat_stats(d, lab, st, late)
    recruiters, ridx = np.unique(r, return_inverse=True); R = len(recruiters)
    ms, ls = [], []
    for _ in range(nboot):
        w = np.bincount(rng.integers(0, R, R), minlength=R)[ridx].astype(float)
        n1 = np.bincount(st, weights=w * lab); n0 = np.bincount(st, weights=w * (1 - lab))
        ok = (n1 > 0) & (n0 > 0)
        if not ok.any():
            continue
        s1 = np.bincount(st, weights=w * lab * d); s0 = np.bincount(st, weights=w * (1 - lab) * d)
        l1 = np.bincount(st, weights=w * lab * late); l0 = np.bincount(st, weights=w * (1 - lab) * late)
        cw = n1[ok] * n0[ok] / (n1[ok] + n0[ok])
        ms.append(np.sum(cw * (s1[ok] / n1[ok] - s0[ok] / n0[ok])) / cw.sum())
        ls.append(np.sum(cw * (l1[ok] / n1[ok] - l0[ok] / n0[ok])) / cw.sum())
    if len(ms) < 50:
        return dict(strat_mean_boot=[obs_m, np.nan, np.nan], strat_late_boot=[obs_l, np.nan, np.nan])
    ms = np.array(ms); ls = np.array(ls)
    return dict(strat_mean_boot=[obs_m, float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
                strat_late_boot=[obs_l, float(np.percentile(ls, 2.5)), float(np.percentile(ls, 97.5))])


def one_replicate(alts, group, p, n_target, seed):
    rs = ts.stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)
    dep = th.simulate(alts, group, p, n_target, seeds_idx, seed)
    n1 = th.simulate(alts, group, th.neutralise(p), n_target, seeds_idx, seed)
    k = dep["stop"]; k1 = n1["stop"]
    share_dep = float(np.mean(dep["grp"][:k] == 1)); share_n1 = float(np.mean(n1["grp"][:k1] == 1))
    rng = np.random.default_rng(seed + 40_000_051)
    out = dict(seed=seed, arm=p["name"], cell=p["cell"], n=int(k), n_N1=int(k1), reached=bool(k >= n_target), g_r_true=float(p["g_r_min"]),
               g_rec_min=float(p["g_rec_min"]), sigma_r=float(p["sigma_r"]), psi=float(p["psi"]),
               share_dep=share_dep, share_N1=share_n1, delta_N1=share_dep - share_n1)
    wf = ts.within_family_tests(dep, NPERM, rng)
    out.update(n_mixed=wf["n_mixed"], n_pairs=wf["n_pairs"], d1=wf["d1"], p1=wf["p1"], d3=wf["d3"], p3=wf["p3"], d5=wf["d5"], p5=wf["p5"], d2=wf["d2"], p2=wf["p2"])
    tab = p3.recruits_table(dep)
    d, g, r, rfin, stop_t = tab["d"], tab["g"], tab["r"], tab["rfin"], tab["stop_t"]
    win = (stop_t - rfin) >= H
    strat = np.floor(rfin).astype(int) * 4 + np.floor(tc.hour_of(rfin) / 6).astype(int)
    out.update({f"{k_}_all": v for k_, v in pc.stratified_tests(d, g, strat, NPERM, rng).items()})
    out.update({f"{k_}_all": v for k_, v in strat_cluster_boot(d, g, r, strat, NBOOT_STRAT, rng).items()})
    # same-group recruiting share and recruiter-level dispersion of log delay, for the record
    out["same_group_share"] = float(np.mean(tab["rg"] == g))
    obs, pv, na, nb = p3.boot_median_test(d, g, r, win, NBOOT, rng)
    out["pooled_median_win"] = [obs, pv]; out["n_min_win"] = int(na); out["n_maj_win"] = int(nb)
    out["pooled_mean_win"] = pc.boot_mean_test(d, g, r, win, NBOOT, rng)
    out["pooled_median_all"] = list(p3.boot_median_test(d, g, r, np.ones(len(d), bool), NBOOT, rng)[:2])
    cs = tc.calibration_summary(dep, n_target)
    out.update({f"cal_{k_}": v for k_, v in cs.items() if k_ not in ("start_hour_hist", "night_rows", "q_followed")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--cell", required=True)
    ap.add_argument("--n", type=int, default=807); ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    p = th.spec(a.cell)
    t0 = time.time()
    with open(a.out, "a") as fh:
        for i in range(a.reps):
            rec = one_replicate(alts, group, p, a.n, a.seed * 1_000_000 + i)
            rec["pop"] = a.pop; rec["settings"] = th.CELLS[a.cell]
            fh.write(json.dumps(rec, default=p3.to_json) + "\n")
    print(f"done: {a.reps} replicates of {a.cell} on {a.pop} at n={a.n} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
