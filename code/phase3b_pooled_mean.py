"""
phase3b_pooled_mean.py -- the pooled MEAN comparison against the within-family D5, on the same simulated studies.

Registered before running (stocktake v6, section 8, 18 October 2026, 21:15): on the balanced population at 807 the pooled
mean over followed recruiters' recruits is within Monte Carlo error of 5% under the null, 10-30% at the doubled response
time (point expectation about 20%), the capped version at least as high, at least 84% against the change in shape; on the
3% population with few ties under the null 7-11%.  Added in the chat before running: C5 (twenty-fold preference) on the
balanced population within Monte Carlo error of 5% through the window; B1d (trebled response time) above B1c.

Statistics per study (the dep run only; the pinned grid simulator timing_sim.py, md5 03946c08ae1bceb4af05ec15fc0ef174,
imported unchanged via phase3_c20):
  within-family D1, D3, D5 (permutation within mixed families, nperm 300; the campaign's statistics)
  pooled difference in MEAN delay (minority - majority), recruiter-cluster bootstrap two-sided p (nboot 200), on:
    mean_all      all recruits
    mean_mixed    recruits in mixed families only, pooled (same recruits as D5; isolates the design from the statistic)
    mean_win      recruits of followed recruiters (window H = 8.95 d)
    meancap_win   the same with delays capped at H (every recruit observed over the same nine days)
    mean_single_win  lone recruits of followed recruiters
  pooled median, windowed (the phase 3 statistic, for consistency with c20_phase3_table_v1.csv)
Usage: python3 phase3b_pooled_mean.py --pop ../pops/temp1.csv --arm B1c --n 807 --reps 1000 --seed 1 --out output/x.jsonl
"""
import argparse, json, sys, time
import numpy as np
sys.path.insert(0, "/home/claude")
import timing_sim as ts
import phase3_c20 as p3

H = p3.H_WINDOW
NPERM = 300


def boot_mean_test(d, g, r, mask, nboot, rng):
    """difference in means (minority - majority) with a recruiter-cluster bootstrap two-sided p"""
    dm = d[mask]; gm = g[mask]; rm = r[mask]
    a0 = dm[gm == 1]; b0 = dm[gm == 0]
    if len(a0) < 5 or len(b0) < 5:
        return np.nan, np.nan, int(len(a0)), int(len(b0))
    obs = float(np.mean(a0) - np.mean(b0))
    recruiters, ridx = np.unique(rm, return_inverse=True)
    R = len(recruiters)
    isa = gm == 1; isb = gm == 0
    stats = []
    for _ in range(nboot):
        counts = np.bincount(rng.integers(0, R, R), minlength=R)
        w = counts[ridx].astype(float)
        wa = w[isa]; wb = w[isb]
        if wa.sum() >= 5 and wb.sum() >= 5:
            stats.append(np.sum(wa * dm[isa]) / wa.sum() - np.sum(wb * dm[isb]) / wb.sum())
    stats = np.array(stats)
    if len(stats) < 50:
        return obs, np.nan, int(len(a0)), int(len(b0))
    p = 2 * min(np.mean(stats <= 0), np.mean(stats >= 0))
    return obs, float(min(1.0, p)), int(len(a0)), int(len(b0))


def one_replicate(alts, group, p, n_target, seed, nboot):
    rs = ts.stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)
    dep = ts.simulate(alts, group, p, n_target, seeds_idx, seed, 3)
    rng = np.random.default_rng(seed + 20_000_033)
    wf = ts.within_family_tests(dep, NPERM, rng)
    out = dict(seed=seed, arm=p["name"], n=int(dep["stop"]), g_r_true=float(p["g_r_min"]),
               stop_time=float(dep["start"][dep["stop"] - 1]), n_mixed=wf["n_mixed"], n_pairs=wf["n_pairs"],
               d1=wf["d1"], p1=wf["p1"], d3=wf["d3"], p3=wf["p3"], d5=wf["d5"], p5=wf["p5"])
    tab = p3.recruits_table(dep)
    d, g, r, rfin, stop_t = tab["d"], tab["g"], tab["r"], tab["rfin"], tab["stop_t"]
    k = tab["k"]
    fam_size = np.bincount(r, minlength=k)[r]
    nmin_f = np.bincount(r, weights=(g == 1), minlength=k); nmaj_f = np.bincount(r, weights=(g == 0), minlength=k)
    mixed = (nmin_f[r] > 0) & (nmaj_f[r] > 0)
    win = (stop_t - rfin) >= H
    allm = np.ones(len(d), bool)
    dcap = np.minimum(d, H)
    for tag, dd, mask in (("mean_all", d, allm), ("mean_mixed", d, mixed), ("mean_win", d, win),
                          ("meancap_win", dcap, win), ("mean_single_win", d, win & (fam_size == 1))):
        obs, pv, na, nb = boot_mean_test(dd, g, r, mask, nboot, rng)
        out[tag] = [obs, pv]; out[tag + "_nmin"] = na; out[tag + "_nmaj"] = nb
    obs, pv, na, nb = p3.boot_median_test(d, g, r, win, nboot, rng)
    out["median_win"] = [obs, pv]
    out["n_recruits"] = int(len(d)); out["n_win"] = int(win.sum()); out["n_mixed_recruits"] = int(mixed.sum())
    return out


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
        for i in range(a.reps):
            rec = one_replicate(alts, group, p, a.n, a.seed * 1_000_000 + i, a.nboot)
            rec["pop"] = a.pop
            fh.write(json.dumps(rec, default=p3.to_json) + "\n")
    print(f"done: {a.reps} replicates of {a.arm} on {a.pop} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
