"""
phase3_c20.py -- campaign c20, phase 3 (registered in c20_phase3_registration_v1.md): the windowed pooled comparison
and the single-study lag correction, evaluated on the same paired studies as phases 1 and 1c.

Runs the pinned grid simulator (timing_sim.py, md5 03946c08ae1bceb4af05ec15fc0ef174, imported unchanged) for the dep
and N1 runs of each replicate exactly as replicate() does (same seeds, same six majority seeds), and computes:

  * the pooled comparison of all observed recruits (as in the campaign; recruiter-cluster bootstrap of the median
    difference), and the same comparison on the share of delays beyond one day (the late share) and the WINDOWED pooled comparison of the case study: recruits whose recruiter finished at least H days
    before the stop (H = 8.95 d, the case study's 0.95 quantile of delays), with the same bootstrap; stratified by
    recruiter group and the single-recruit version, windowed;
  * the calendar-position difference, all recruits and windowed;
  * two single-study estimates of the minority's lag ratio: r_W = median delay of minority recruits / majority recruits in
    the window; r_F = the same ratio over recruits in mixed families (recruiters with recruits of both groups);
  * the first-order correction of the minority share (the study designer's idea, 18 Oct): for each recruiter i that
    finished t_i days before the stop, the observed minority redemptions m_i are inflated by 1 / P(r D <= t_i), D drawn
    from the windowed majority delays (the counterfactual clock), and the arrivals the minority would have added by the
    stop under the majority's clock are m_i / P(r D <= t_i) * [P(D <= t_i) - P(r D <= t_i)]; summed and added to the
    minority count (and to n), with the lag ratio r taken as (a) the true multiplier (oracle), (b) r_W, (c) r_F; recruiters
    with t_i < 0.5 d are skipped and the inflation is capped at 5;
  * the truth from the paired N1 run: the minority share the study would have had with the group-level clocks removed.

One JSON object per replicate.  Usage:
  python3 phase3_c20.py --pop pops/temp1.csv --arm B1c --n 807 --reps 1000 --seed 1 --nboot 200 --out out/B1c_temp1_n807.jsonl
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timing_sim as ts  # noqa: E402  (the pinned grid simulator)

H_WINDOW = 8.95          # days: the case study's followed-recruiter window
T_MIN = 0.5              # days: recruiters closer to the stop than this are skipped in the correction
INFL_CAP = 5.0           # cap on the inflation factor 1 / P(r D <= t_i)


def recruits_table(run):
    k = run["stop"]
    node = run["node"][:k]; grp = run["grp"][:k]; parent = run["parent"][:k]; delay = run["delay"][:k]
    pos = {int(nd): i for i, nd in enumerate(node)}
    rec = np.array([pos[int(p_)] if (p_ >= 0 and int(p_) in pos) else -1 for p_ in parent])
    ok = rec >= 0
    stop_t = float(run["start"][k - 1])
    fin = run["finish"][:k]
    return dict(d=delay[ok], g=grp[ok], r=rec[ok], rg=grp[rec[ok]], rfin=fin[rec[ok]], stop_t=stop_t, k=k,
                fin=fin, grp=grp)


def boot_median_test(d, g, r, mask, nboot, rng):
    """difference in medians (minority - majority) and a recruiter-cluster bootstrap two-sided p (recruiters resampled
    with replacement; implemented as multinomial weights on recruiters, so each bootstrap sample is a vector operation)"""
    dm = d[mask]; gm = g[mask]; rm = r[mask]
    a0 = dm[gm == 1]; b0 = dm[gm == 0]
    if len(a0) < 5 or len(b0) < 5:
        return np.nan, np.nan, len(a0), len(b0)
    obs = float(np.median(a0) - np.median(b0))
    recruiters, ridx = np.unique(rm, return_inverse=True)
    R = len(recruiters)
    stats = []
    for _ in range(nboot):
        counts = np.bincount(rng.integers(0, R, R), minlength=R)
        w = counts[ridx]
        a = np.repeat(dm[gm == 1], w[gm == 1]); b = np.repeat(dm[gm == 0], w[gm == 0])
        if len(a) >= 5 and len(b) >= 5:
            stats.append(np.median(a) - np.median(b))
    stats = np.array(stats)
    if len(stats) < 50:
        return obs, np.nan, len(a0), len(b0)
    p = 2 * min(np.mean(stats <= 0), np.mean(stats >= 0))
    return obs, float(min(1.0, p)), len(a0), len(b0)


def boot_late_test(d, g, r, mask, nboot, rng, cut=1.0):
    """difference in the share of delays beyond `cut` days (minority - majority), recruiter-cluster bootstrap p"""
    dm = d[mask]; gm = g[mask]; rm = r[mask]
    a0 = dm[gm == 1]; b0 = dm[gm == 0]
    if len(a0) < 5 or len(b0) < 5:
        return np.nan, np.nan
    obs = float(np.mean(a0 > cut) - np.mean(b0 > cut))
    recruiters, ridx = np.unique(rm, return_inverse=True)
    R = len(recruiters)
    la = (dm > cut).astype(float)
    stats = []
    for _ in range(nboot):
        counts = np.bincount(rng.integers(0, R, R), minlength=R)
        w = counts[ridx].astype(float)
        wa = w[gm == 1]; wb = w[gm == 0]
        if wa.sum() >= 5 and wb.sum() >= 5:
            stats.append(np.sum(wa * la[gm == 1]) / wa.sum() - np.sum(wb * la[gm == 0]) / wb.sum())
    stats = np.array(stats)
    if len(stats) < 50:
        return obs, np.nan
    p = 2 * min(np.mean(stats <= 0), np.mean(stats >= 0))
    return obs, float(min(1.0, p))


def correction(tab, r_ratio, d_maj_window):
    """first-order estimate of the minority arrivals the study would have added by the stop had the minority
    followed the majority's clock (the counterfactual N1); see the module docstring"""
    if not np.isfinite(r_ratio) or r_ratio <= 0 or len(d_maj_window) < 20:
        return np.nan, 0
    D = np.sort(d_maj_window)
    cdf = lambda x: float(np.searchsorted(D, x, side="right") / len(D))
    gain = 0.0; used = 0
    recs = np.unique(tab["r"])
    for i in recs:
        t_i = tab["stop_t"] - float(tab["fin"][i])
        if t_i < T_MIN:
            continue
        m_i = int(np.sum((tab["r"] == i) & (tab["g"] == 1)))
        if m_i == 0:
            continue
        p_slow = cdf(t_i / r_ratio)          # P(r D <= t_i)
        p_fast = cdf(t_i)                     # P(D <= t_i)
        if p_slow <= 0:
            continue
        infl = min(1.0 / p_slow, INFL_CAP)
        gain += m_i * infl * (p_fast - p_slow)
        used += 1
    return float(gain), used


def one_replicate(alts, group, p, n_target, seed, nboot):
    rs = ts.stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)
    dep = ts.simulate(alts, group, p, n_target, seeds_idx, seed, 3)
    n1 = ts.simulate(alts, group, ts.neutralise(p, "N1"), n_target, seeds_idx, seed, 3)
    s_dep = ts.study_summary(dep, group, alts, n_target); s_n1 = ts.study_summary(n1, group, alts, n_target)
    out = dict(seed=seed, arm=p["name"], n=int(dep["stop"]), truth=float(np.mean(group == 1)), g_r_true=float(p["g_r_min"]),
               share_dep=s_dep["share_min"], share_N1=s_n1["share_min"], delta_N1=s_dep["share_min"] - s_n1["share_min"],
               naive_dep=s_dep["naive"], lu_dep=s_dep["lu"], rds1_dep=s_dep["rds1"], mixed_families=s_dep["mixed_families"],
               stop_time=float(dep["start"][dep["stop"] - 1]))
    rng = np.random.default_rng(seed + 10_000_019)
    tab = recruits_table(dep)
    d, g, r, rg, rfin, stop_t = tab["d"], tab["g"], tab["r"], tab["rg"], tab["rfin"], tab["stop_t"]
    fam_size = np.bincount(r, minlength=tab["k"])[r]
    all_mask = np.ones(len(d), bool)
    win = (stop_t - rfin) >= H_WINDOW
    # pooled, all recruits (campaign) and windowed (case study)
    for tag, base in (("all", all_mask), ("win", win)):
        obs, pv, na, nb = boot_median_test(d, g, r, base, nboot, rng)
        out[f"pooled_{tag}"] = [obs, pv]; out[f"n_min_{tag}"] = int(na); out[f"n_maj_{tag}"] = int(nb)
        for rgv, name in ((0, "maj"), (1, "min")):
            obs2, pv2, _, _ = boot_median_test(d, g, r, base & (rg == rgv), nboot, rng)
            out[f"strat_{name}_{tag}"] = [obs2, pv2]
        obs3, pv3, _, _ = boot_median_test(d, g, r, base & (fam_size == 1), nboot, rng)
        out[f"single_{tag}"] = [obs3, pv3]
        obs4, pv4 = boot_late_test(d, g, r, base, nboot, rng)
        out[f"lateshare_{tag}"] = [obs4, pv4]
        a = d[base & (g == 1)]; b = d[base & (g == 0)]
        out[f"med_min_{tag}"] = float(np.median(a)) if len(a) else np.nan; out[f"med_maj_{tag}"] = float(np.median(b)) if len(b) else np.nan
        out[f"late_min_{tag}"] = float(np.mean(a > 1)) if len(a) else np.nan; out[f"late_maj_{tag}"] = float(np.mean(b > 1)) if len(b) else np.nan
        out[f"cal_diff_{tag}"] = float(np.mean(rfin[base & (g == 1)]) - np.mean(rfin[base & (g == 0)])) if (np.any(base & (g == 1)) and np.any(base & (g == 0))) else np.nan
    # lag ratio estimates
    out["r_W"] = out["med_min_win"] / out["med_maj_win"] if (out["med_maj_win"] and np.isfinite(out["med_maj_win"]) and out["med_maj_win"] > 0) else np.nan
    # mixed families: recruiters with recruits of both groups (all recruits, as the within-family tests)
    has_min = np.zeros(tab["k"], bool); has_maj = np.zeros(tab["k"], bool)
    has_min[r[g == 1]] = True; has_maj[r[g == 0]] = True
    mixed = has_min[r] & has_maj[r]
    a = d[mixed & (g == 1)]; b = d[mixed & (g == 0)]
    out["n_pairs_recruits"] = int(mixed.sum())
    out["r_F"] = float(np.median(a) / np.median(b)) if (len(a) >= 3 and len(b) >= 3 and np.median(b) > 0) else np.nan
    # the correction, oracle and estimated
    d_maj_win = d[win & (g == 0)]
    n_min = int(np.sum(tab["grp"] == 1))          # minority participants, seeds included
    n_tot = tab["k"]
    for tag, rr in (("oracle", out["g_r_true"]), ("W", out["r_W"]), ("F", out["r_F"])):
        gain, used = correction(tab, rr, d_maj_win)
        out[f"gain_{tag}"] = gain; out[f"used_{tag}"] = used
        out[f"share_corr_{tag}"] = (n_min + gain) / (n_tot + gain) if np.isfinite(gain) else np.nan
    return out


def to_json(x):
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(str(type(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--arm", default="A1"); ap.add_argument("--n", type=int, default=807)
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    p = ts.arm_spec(a.arm)
    t0 = time.time()
    with open(a.out, "a") as fh:
        for r in range(a.reps):
            rec = one_replicate(alts, group, p, a.n, a.seed * 1_000_000 + r, a.nboot)
            rec["pop"] = a.pop
            fh.write(json.dumps(rec, default=to_json) + "\n")
    print(f"done: {a.reps} replicates of {a.arm} on {a.pop} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
