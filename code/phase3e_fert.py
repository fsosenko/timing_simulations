"""
phase3e_fert.py -- phase 3e cells (c20_phase3e_registration_v1.md): group-dependent fertility under neutral clocks, campaign
model, via timing_sim_fert.simulate.  Per study: within-family D1, D3, D5, D2f, D4 (timing_sim.within_family_tests, 200
permutations); stratified mean / late share / rank with strata = recruiter finish day (200 permutations); pooled median on
all recruits and on the followed-recruiter window, pooled mean on the window (150 bootstrap draws); minority share, mixed
families, pairs, stop time.  dep == N1 under neutral clocks, so the N1 run is not repeated; share_N1 = share_dep.
Usage: python3 phase3e_fert.py --pop ../pops/temp1.csv --arm F1 --n 807 --reps 1000 --seed 1 --out output/F1_temp1_n807.jsonl
"""
import argparse, json, sys, time
import numpy as np
sys.path.insert(0, "/home/claude/c20_phase3e"); sys.path.insert(0, "/home/claude/c20_phase3d"); sys.path.insert(0, "/home/claude/c20_phase3"); sys.path.insert(0, "/home/claude")
import timing_sim_fert as tf
import timing_sim as ts
import phase3_c20 as p3
import phase3d_cycle as pc

H = p3.H_WINDOW
NPERM = 200
NBOOT = 150


def one_replicate(alts, group, p, n_target, seed):
    rs = ts.stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)
    dep = tf.simulate(alts, group, p, n_target, seeds_idx, seed, 3)
    k = dep["stop"]
    share_dep = float(np.mean(dep["grp"][:k] == 1))
    rng = np.random.default_rng(seed + 40_000_051)
    out = dict(seed=seed, arm=p["name"], n=int(k), reached=bool(k >= n_target), share_dep=share_dep, share_N1=share_dep, delta_N1=0.0,
               stop_time=float(dep["start"][k - 1]))
    wf = ts.within_family_tests(dep, NPERM, rng)
    out.update(n_mixed=wf["n_mixed"], n_pairs=wf["n_pairs"], d1=wf["d1"], p1=wf["p1"], d3=wf["d3"], p3=wf["p3"], d5=wf["d5"], p5=wf["p5"], d2=wf["d2"], p2=wf["p2"])
    for key in ("d4_maj", "p4_maj", "n4_maj", "d4_min", "p4_min", "n4_min"):
        if key in wf:
            out[key] = wf[key]
    tab = p3.recruits_table(dep)
    d, g, r, rfin, stop_t = tab["d"], tab["g"], tab["r"], tab["rfin"], tab["stop_t"]
    win = (stop_t - rfin) >= H
    strat = np.floor(rfin).astype(int)
    out.update({f"{k_}_all": v for k_, v in pc.stratified_tests(d, g, strat, NPERM, rng).items()})
    obs, pv, na, nb = p3.boot_median_test(d, g, r, win, NBOOT, rng)
    out["pooled_median_win"] = [obs, pv]; out["n_min_win"] = int(na); out["n_maj_win"] = int(nb)
    out["pooled_mean_win"] = pc.boot_mean_test(d, g, r, win, NBOOT, rng)
    out["pooled_median_all"] = list(p3.boot_median_test(d, g, r, np.ones(len(d), bool), NBOOT, rng)[:2])
    out["cal_diff_all"] = float(np.mean(rfin[g == 1]) - np.mean(rfin[g == 0])) if (g == 1).any() and (g == 0).any() else np.nan
    out["n_recruits"] = int(len(d)); out["n_min_recruits"] = int((g == 1).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--arm", default="F1"); ap.add_argument("--n", type=int, default=807)
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    p = tf.arm_spec(a.arm)
    t0 = time.time()
    with open(a.out, "a") as fh:
        for i in range(a.reps):
            rec = one_replicate(alts, group, p, a.n, a.seed * 1_000_000 + i)
            rec["pop"] = a.pop
            fh.write(json.dumps(rec, default=p3.to_json) + "\n")
    print(f"done: {a.reps} replicates of {a.arm} on {a.pop} at n={a.n} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
