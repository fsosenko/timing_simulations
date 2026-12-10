"""p6_weights.py -- phase 6 (c20_phase6_registration_v1.md): RDS-I, and Lu's estimator, with the lineage weights.

Phases 3i, 3j and 4 (phase3i_weights.py) reweighted the hard-stop sample with eight sets of lineage weights and recomputed two
estimators: the naive share and RDS-II.  RDS-I and Lu's estimator were never computed with the weights.  This driver repeats
the weights of phase 4 on the same studies, weight for weight, and adds the two estimators.

What is unchanged.  phase3i_weights.py is imported UNCHANGED (md5 92737dfd32c4f118345db1e10d68cf37, checked at run time), and
through it the pinned simulators.  The studies are simulated and cached by its simulate_cell; the delay pools, the cdfs, the
Monte Carlo draws and the weights come from its functions true_pools, cumsums, estimated_cdf_grid, sample_from_grid_cdf, weights
and shares, called in the order of its main() with the same random streams (cell stream 3_000_000 + the sum of the character
codes of the cell name; study stream 7_000_000 + i).  A record written here therefore holds every field of the phase 4 record of
the same study with the same value; the gate (p6_gate_check.py) compares them study by study.

What is set at run time (no pinned file is edited), as p4_weights.py did:
  1. the population: simulate_cell loads "/home/claude/pops/temp1.csv" by name; that one call is redirected to --pop;
  2. the cache folder (--cache);
  3. the cells: S7 and S8 as phase3j_weights.py defines them, and one new cell,
       S9   base D (the slowing model), arm B1c (group A's response time doubled), psi 3, sigma_r 0.5, g_rec_min 1
     which is cell L7 of phase 3l and the slowing-model twin of S2;
  4. the node of every arrival is kept in the cache (needed for the composition of each participant's contacts).

What is new.  For the unweighted sample and for each of the eight weightings {F, C} x {true, est} x {R, P}, per run:
  rds1    RDS-I as timing_sim.study_summary computes it, with every recruit counted by its weight in the table of recruitments
          (recruiter's group by recruit's group) and every participant counted by its weight in the two harmonic-mean degrees:
            s01 = W(recruiter B, recruit A) / W(recruiter B),   s10 = W(recruiter A, recruit B) / W(recruiter A),
            hm_g = sum of w over group g / sum of w / degree over group g,
            rds1 = s01 * hm_0 / (s01 * hm_0 + s10 * hm_1)                 (group A is coded 1, group B 0; seeds have weight 1)
  rds1_t  the same with the weights in the table of recruitments only (the degrees unweighted)
  lu      Lu's estimator (Lu 2013, eq. 10; lu_full of phase3l_lu.py) with weighted means:
            cA = weighted mean over sampled B members of the share of their contacts in group A (true composition),
            cB = weighted mean over sampled A members of the share of their contacts in group B,
            lu = cA * hm_0 / (cA * hm_0 + cB * hm_1)
With every weight equal to one these are the estimators of phase 3l; the gate compares them with the phase 5 records.

Usage: python3 p6_weights.py --pop ../painted/temp99.csv --cell S1 --reps 600 --n 807 --cache cache --out output/p6_S1_temp99_n807.jsonl
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import phase3i_weights as w3i

PINNED_MD5 = "92737dfd32c4f118345db1e10d68cf37"
OLD_POP = "/home/claude/pops/temp1.csv"
_POP = {"path": None}
_load = w3i.ts.load_population


def _load_p6(path):
    assert path == OLD_POP, f"unexpected population path {path}"
    return _load(_POP["path"])


w3i.ts.load_population = _load_p6

NEW_CELLS = {
    "S7": dict(base="C", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0, ref="phase 3j: recruiter-borne twin of S1"),
    "S8": dict(base="D", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0, ref="phase 3j: recruiter-borne twin of S4"),
    "S9": dict(base="D", arm="B1c", psi=3.0, sigma_r=0.5, g_rec_min=1.0, ref="phase 6: slowing-model twin of S2 (cell L7 of phase 3l)"),
}
for _name, _spec in NEW_CELLS.items():
    assert _name not in w3i.CELLS, f"{_name} already defined"
    w3i.CELLS[_name] = _spec
assert w3i.ph.CELLS is w3i.CELLS

_frozen_arrays = w3i.frozen_arrays


def _frozen_arrays_p6(run, n_target):
    a = _frozen_arrays(run, n_target)
    a["node"] = np.asarray(run["node"], dtype=np.int64)
    return a


w3i.frozen_arrays = _frozen_arrays_p6
KEYS = tuple(w3i.KEYS) + ("node",)


def fin(x):
    """a float for the record: None where the value is missing or not finite"""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def new_estimators(w, grp, pgrp, rec, deg, cross, hm_unw=None):
    """RDS-I and Lu's estimator from the first n arrivals with weights w (see the module text).  rec flags the recruits (the
    seeds have no recruiter); hm_unw, if given, is the pair of unweighted harmonic-mean degrees used for rds1_t."""
    cnt = np.array([[float(np.sum(w[rec & (pgrp == a) & (grp == b)])) for b in (0, 1)] for a in (0, 1)])
    rows = cnt.sum(axis=1)
    hm = []
    for g in (0, 1):
        sel = (grp == g) & (deg > 0)
        hm.append(float(np.sum(w[sel]) / np.sum(w[sel] / deg[sel])) if sel.any() else np.nan)
    out = dict(rds1=np.nan, rds1_t=np.nan, s01=np.nan, s10=np.nan, hm0=hm[0], hm1=hm[1], row0=float(rows[0]), row1=float(rows[1]),
               lu=np.nan, cA=np.nan, cB=np.nan)
    if rows[0] > 0 and rows[1] > 0:
        s01 = cnt[0, 1] / rows[0]; s10 = cnt[1, 0] / rows[1]
        out["s01"] = float(s01); out["s10"] = float(s10)
        if s01 + s10 > 0 and math.isfinite(hm[0]) and math.isfinite(hm[1]):
            out["rds1"] = float(s01 * hm[0] / (s01 * hm[0] + s10 * hm[1]))
        h = hm if hm_unw is None else hm_unw
        if s01 + s10 > 0 and math.isfinite(h[0]) and math.isfinite(h[1]):
            out["rds1_t"] = float(s01 * h[0] / (s01 * h[0] + s10 * h[1]))
    a = grp == 0; b = grp == 1
    if a.any() and b.any():
        cA = float(np.sum(w[a] * cross[a]) / np.sum(w[a])); cB = float(np.sum(w[b] * cross[b]) / np.sum(w[b]))
        out["cA"] = cA; out["cB"] = cB
        den = cA * hm[0] + cB * hm[1]
        if math.isfinite(den) and den > 0:
            out["lu"] = float(cA * hm[0] / den)
    return out


def selftest():
    """the new estimators on a hand-made sample of six: two seeds (group B), then B->A, B->B, A->B, A->A"""
    grp = np.array([0, 0, 1, 0, 0, 1]); pgrp = np.array([0, 0, 0, 0, 1, 1]); rec = np.array([False, False, True, True, True, True])
    deg = np.array([2.0, 4.0, 2.0, 4.0, 4.0, 4.0]); cross = np.array([0.5, 0.25, 0.5, 0.25, 0.25, 0.75])
    e = new_estimators(np.ones(6), grp, pgrp, rec, deg, cross)
    hm0 = 4 / (1 / 2 + 3 / 4); hm1 = 2 / (1 / 2 + 1 / 4)
    assert abs(e["s01"] - 0.5) < 1e-12 and abs(e["s10"] - 0.5) < 1e-12 and abs(e["hm0"] - hm0) < 1e-12 and abs(e["hm1"] - hm1) < 1e-12
    assert abs(e["rds1"] - 0.5 * hm0 / (0.5 * hm0 + 0.5 * hm1)) < 1e-12
    cA = (0.5 + 0.25 + 0.25 + 0.25) / 4; cB = (0.5 + 0.75) / 2
    assert abs(e["lu"] - cA * hm0 / (cA * hm0 + cB * hm1)) < 1e-12
    w = np.array([1.0, 1.0, 3.0, 1.0, 1.0, 2.0])                     # the two group A recruits weighted 3 and 2
    e = new_estimators(w, grp, pgrp, rec, deg, cross, hm_unw=(hm0, hm1))
    s01 = 3 / 4; s10 = 1 / 3; h1 = 5 / (3 / 2 + 2 / 4)
    assert abs(e["s01"] - s01) < 1e-12 and abs(e["s10"] - s10) < 1e-12 and abs(e["hm1"] - h1) < 1e-12 and abs(e["hm0"] - hm0) < 1e-12
    assert abs(e["rds1"] - s01 * hm0 / (s01 * hm0 + s10 * h1)) < 1e-12 and abs(e["rds1_t"] - s01 * hm0 / (s01 * hm0 + s10 * hm1)) < 1e-12
    cB = (3 * 0.5 + 2 * 0.75) / 5
    assert abs(e["lu"] - cA * hm0 / (cA * hm0 + cB * h1)) < 1e-12
    e2 = new_estimators(7.0 * w, grp, pgrp, rec, deg, cross, hm_unw=(hm0, hm1))
    assert all(abs(e2[k] - e[k]) < 1e-12 for k in ("rds1", "rds1_t", "lu", "s01", "s10", "hm0", "hm1", "cA", "cB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--cell", required=True); ap.add_argument("--reps", type=int, default=600)
    ap.add_argument("--n", type=int, default=807); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    md5 = hashlib.md5(open(w3i.__file__, "rb").read()).hexdigest()
    assert md5 == PINNED_MD5, f"phase3i_weights.py is not the pinned file (md5 {md5})"
    selftest()
    n = a.n
    _POP["path"] = a.pop; w3i.CACHE = a.cache
    alts, group, pids = _load(a.pop)
    truth = float(np.mean(group == 1))
    xshare_all = np.array([np.mean(group[al] != group[i]) if len(al) else np.nan for i, al in enumerate(alts)])
    path = w3i.simulate_cell(a.cell, a.reps, n_target=n)
    Z = np.load(path)
    t0 = time.time()
    # ---- from here to the end of the study loop: the body of phase3i_weights.main, with the new estimators added
    pools = {(lab, by): w3i.true_pools(Z, lab, a.reps, n, by) for lab in ("dep", "N1") for by in ("grp", "pgrp")}
    rng = np.random.default_rng(3_000_000 + sum(ord(c) for c in a.cell))
    cum_true = {}
    for lab in ("dep", "N1"):
        for by in ("grp", "pgrp"):
            dr = rng.choice(pools[(lab, by)][w3i.REF], size=(w3i.N_DRAW, w3i.G_MAX + 1)); ds = rng.choice(pools[(lab, by)][1], size=(w3i.N_DRAW, w3i.G_MAX + 1))
            cum_true[(lab, by)] = w3i.cumsums(dr, ds)
    BY = {"R": "grp", "P": "pgrp"}
    NEW = ("rds1", "rds1_t", "lu", "s01", "s10", "hm0", "hm1", "row0", "row1", "cA", "cB")
    with open(a.out, "w") as fh:
        for i in range(a.reps):
            rec = dict(seed=1_000_000 + i, cell=a.cell, settings=w3i.CELLS[a.cell], w_cap=w3i.W_CAP, p_floor=w3i.P_FLOOR, min_risk=w3i.MIN_RISK,
                       n_draw=w3i.N_DRAW, g_max=w3i.G_MAX, pop=a.pop.split("/")[-1], truth=truth)
            arrs = {lab: {k: Z[f"{lab}_{i}_{k}"] for k in KEYS} for lab in ("dep", "N1")}
            reached = all(int(arrs[lab]["m"]) >= n for lab in ("dep", "N1"))
            rec["reached"] = bool(reached)
            if not reached:
                fh.write(json.dumps(rec, default=w3i.ph.to_json) + "\n"); continue
            for lab in ("dep", "N1"):
                ar = arrs[lab]
                grp = ar["grp"][:n]; pgrp = ar["pgrp"][:n]; deg = ar["deg"][:n].astype(float); prow = ar["prow"][:n]; pfin = ar["pfin"][:n]; delay = ar["delay"][:n]
                t_hard = float(ar["t_hard"]); tau_all = t_hard - pfin
                isrec = prow >= 0; cross = xshare_all[ar["node"][:n]]
                out = {}
                sh0, r20, _ = w3i.shares(np.ones(n), grp, deg)
                out["share"] = sh0; out["rds2"] = r20; out["t_hard"] = t_hard
                e0 = new_estimators(np.ones(n), grp, pgrp, isrec, deg, cross)
                hm_unw = (e0["hm0"], e0["hm1"])
                for k in NEW:
                    out[k] = fin(e0[k])
                out["n_seeds"] = int(np.sum(~isrec)); out["n_A"] = int(np.sum(grp == 1))
                out["gen_max"] = int(ar["gen"][:n].max()); out["gen_mean"] = float(ar["gen"][:n].mean())
                out["gen_mean_min"] = float(ar["gen"][:n][grp == 1].mean()) if (grp == 1).any() else np.nan
                out["gen_mean_maj"] = float(ar["gen"][:n][grp == 0].mean()) if (grp == 0).any() else np.nan
                out["nmin_mean"] = float(ar["nmin"][:n].mean())
                m_all = int(ar["m"]); later = (np.arange(m_all) >= n) & (ar["prow"] >= 0) & (ar["prow"] < n)
                out["later_n"] = int(later.sum()); out["later_min_share"] = float(np.mean(ar["grp"][later] == 1)) if later.any() else np.nan

                def pack(w, extra=None):
                    sh, r2, mx = w3i.shares(w, grp, deg)
                    d = dict(share=sh, rds2=r2, max_min_weight_share=mx, max_w=float(w.max()), at_cap=float(np.mean(w >= w3i.W_CAP - 1e-9)),
                             mean_w_min=float(np.mean(w[grp == 1])) if (grp == 1).any() else np.nan, mean_w_maj=float(np.mean(w[grp == 0])), sum_w=float(w.sum()))
                    if extra:
                        d.update(extra)
                    e = new_estimators(w, grp, pgrp, isrec, deg, cross, hm_unw=hm_unw)
                    for k in NEW:
                        d[k] = fin(e[k])
                    return d

                for mo in ("R", "P"):
                    by = BY[mo]
                    pr_sorted = pools[(lab, by)][w3i.REF]; pm_sorted = pools[(lab, by)][1]
                    wF, wC = w3i.weights(ar, n, lambda x: w3i.cdf_from_sorted(pr_sorted, x), lambda x: w3i.cdf_from_sorted(pm_sorted, x), *cum_true[(lab, by)], model=mo)
                    for name, w in ((f"F_true_{mo}", wF), (f"C_true_{mo}", wC)):
                        out[name] = pack(w)
                    key = grp if mo == "R" else pgrp
                    Fg, vst = {}, {}
                    for g in (0, 1):
                        sel = (prow >= 0) & (key == g)
                        Fg[g], vst[g] = w3i.estimated_cdf_grid(delay[sel], tau_all[sel]) if sel.sum() >= 5 else (None, None)
                    if Fg[0] is None or Fg[1] is None:
                        out[f"F_est_{mo}"] = out[f"C_est_{mo}"] = None
                        continue
                    v_common = min(vst[0], vst[1]); b_common = min(w3i.NB - 1, int(np.floor(v_common / w3i.BIN)))
                    Fn = {}
                    for g in (0, 1):
                        F = Fg[g] / max(Fg[g][b_common], 1e-9); F = np.minimum(1.0, F); F[b_common:] = 1.0
                        Fn[g] = F
                    rng_s = np.random.default_rng(7_000_000 + i)
                    dr = w3i.sample_from_grid_cdf(Fn[w3i.REF], w3i.N_DRAW * (w3i.G_MAX + 1), rng_s).reshape(w3i.N_DRAW, w3i.G_MAX + 1)
                    ds = w3i.sample_from_grid_cdf(Fn[1], w3i.N_DRAW * (w3i.G_MAX + 1), rng_s).reshape(w3i.N_DRAW, w3i.G_MAX + 1)
                    cr, cs = w3i.cumsums(dr, ds)
                    look = lambda F: (lambda x: F[np.clip(np.floor(x / w3i.BIN).astype(int), 0, w3i.NB - 1)])
                    wFe, wCe = w3i.weights(ar, n, look(Fn[w3i.REF]), look(Fn[1]), cr, cs, model=mo)
                    for name, w in ((f"F_est_{mo}", wFe), (f"C_est_{mo}", wCe)):
                        out[name] = pack(w, extra=dict(v_star=v_common))
                rec[lab] = out
            rec["delta_H"] = rec["dep"]["share"] - rec["N1"]["share"]; rec["delta_rds2_H"] = rec["dep"]["rds2"] - rec["N1"]["rds2"]
            for name in w3i.WEIGHTINGS:
                if rec["dep"].get(name) and rec["N1"].get(name):
                    rec[f"delta_{name}"] = rec["dep"][name]["share"] - rec["N1"][name]["share"]
                    rec[f"delta_{name}_vsN1"] = rec["dep"][name]["share"] - rec["N1"]["share"]
                    rec[f"null_distortion_{name}"] = rec["N1"][name]["share"] - rec["N1"]["share"]
                    rec[f"delta_rds2_{name}"] = rec["dep"][name]["rds2"] - rec["N1"][name]["rds2"]
            fh.write(json.dumps(rec, default=w3i.ph.to_json) + "\n")
    print(f"done: {a.cell}, {a.reps} studies, weights in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
