"""
phase3i_weights.py -- phase 3i (c20_phase3i_registration_v1.md): can weights recover what the soft close cannot?

On the same studies as phase 3h (balanced population, n = 807, seeds 1_000_000 + i), each paired study is run as the frozen
potential process (timing_sim_softclose.simulate_frozen) and cached.  The hard-stop sample (the first 807 arrivals) is then
reweighted and its minority share recomputed.  The weights are IMPORTANCE RATIOS -- the chance the person would have been in the
sample had the slow group's recruits arrived like the reference group's, over the chance under the clocks as they are -- so
that the weighted sample estimates the composition of the same tree under neutral clocks (the N1 counterfactual).  The
reference group is the majority, whose clock the N1 counterfactual gives to everyone.

  F   first-order:  for a recruit i of group G whose code had been out tau_i = t_n - f_p(i) when the study stopped,
                    w_i = F_ref(tau_i) / F_G(tau_i);  = 1 for reference-group recruits.  Repairs the recruit's own
                    chance of arriving in time -- the part a soft close repairs.
  C   chain-sum:    for a recruit at generation g whose lineage (itself and its non-seed ancestors) holds m minority members,
                    w_i = P(sum of g reference delays <= T_i) / P(sum of m minority delays + (g - m) reference delays <= T_i),
                    T_i = t_n - (seed's start) - g * survey duration.  Repairs the whole lineage's chance of having got
                    this far by the stop, time shifts included.  Sums by Monte Carlo (N_DRAW draws of each delay type,
                    cumulative sums, one comparison per recruit).
Each in two versions:
  true  -- F_G from the pooled delays of every recruit in the cell's 600 frozen processes (uncut: the frozen process holds
           every recruit of every code issued by the first 807), separately for the dep and the N1 runs;
  est   -- F_G from the study's own hard-stop sample by the reverse-time product-limit estimator for right-truncated delays,
           both groups renormalised at a common largest supported delay.
Weights capped at W_CAP; probabilities floored at P_FLOOR; seeds weight 1.  Reported per study and run: weighted minority
share and weighted RDS-II (w / degree), the largest minority weight as a share of all minority weight, the share of recruits
at the cap, the generation profile.  Delta_w = share_w(dep) - share_w(N1) under the same weighting; the weighting's own
distortion under neutral clocks = share_w(N1) - share(N1).
Usage: python3 phase3i_weights.py --cell S1 --reps 600 --out output/S1.jsonl
"""
import argparse, json, math, os, sys, time
import numpy as np
sys.path.insert(0, "/home/claude/c20_phase3h"); sys.path.insert(0, "/home/claude/c20_phase3g"); sys.path.insert(0, "/home/claude/c20_phase3f")
sys.path.insert(0, "/home/claude/c20_phase3d"); sys.path.insert(0, "/home/claude")
import timing_sim_softclose as sc
import phase3h_softclose as ph
import timing_sim_hetero as th
import timing_sim_cycle as tc
import timing_sim as ts

CELLS = ph.CELLS
W_CAP = 50.0          # weights capped here
P_FLOOR = 1e-4        # probabilities floored here before taking ratios
MIN_RISK = 10         # risk-set floor of the product-limit estimator (as in phase 3h)
BIN = 0.1             # days, grid for the cdfs
TAU_MAX = 150.0
NB = int(TAU_MAX / BIN) + 1
N_DRAW = 20_000       # Monte Carlo draws per delay type for the chain sums
G_MAX = 80            # deepest generation supported by the chain sums
CACHE = "/home/claude/c20_phase3i/cache"
REF = 0               # reference group: the majority


def frozen_arrays(run, n_target):
    node = run["node"]; parent = run["parent"]; start = run["start"]; finish = run["finish"]; grp = run["grp"]; deg = run["deg"]
    m = len(node)
    pos = {int(nd): i for i, nd in enumerate(node)}
    prow = np.array([pos.get(int(pp), -1) if pp >= 0 else -1 for pp in parent], dtype=np.int64)
    pfin = np.where(prow >= 0, finish[np.clip(prow, 0, m - 1)], 0.0)
    gen = np.zeros(m, dtype=np.int64); nmin = np.zeros(m, dtype=np.int64); nminpar = np.zeros(m, dtype=np.int64); seedt = np.zeros(m)
    pgrp = np.zeros(m, dtype=np.int8)
    for i in range(m):
        if prow[i] < 0:
            gen[i] = 0; nmin[i] = 0; nminpar[i] = 0; seedt[i] = start[i]; pgrp[i] = 0
        else:
            pr = prow[i]
            gen[i] = gen[pr] + 1; nmin[i] = nmin[pr] + int(grp[i] == 1); nminpar[i] = nminpar[pr] + int(grp[pr] == 1); seedt[i] = seedt[pr]; pgrp[i] = grp[pr]
    return dict(grp=grp.astype(np.int8), pgrp=pgrp, prow=prow, pfin=pfin, start=start, delay=start - pfin, gen=gen, nmin=nmin, nminpar=nminpar,
                seedt=seedt, deg=deg.astype(np.int64), t_hard=np.array(float(start[n_target - 1]) if m >= n_target else np.nan), m=np.array(m))


def simulate_cell(cell, reps, seed_base=1_000_000, n_target=807):
    os.makedirs(CACHE, exist_ok=True)
    path = f"{CACHE}/{cell}_{reps}.npz"
    if os.path.exists(path):
        return path
    alts, group, pids = ts.load_population("/home/claude/pops/temp1.csv")
    p = ph.spec(cell)
    maj = np.where(group == 0)[0]
    store = {}
    t0 = time.time()
    for i in range(reps):
        seed = seed_base + i
        rs = ts.stream(seed, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
        for lab, q in (("dep", p), ("N1", th.neutralise(p))):
            run = sc.simulate_frozen(alts, group, q, n_target, seeds_idx, seed)
            a = frozen_arrays(run, n_target)
            for k, v in a.items():
                store[f"{lab}_{i}_{k}"] = np.asarray(v)
    np.savez_compressed(path, **store)
    print(f"simulated {cell}: {reps} studies x 2 runs in {time.time() - t0:.0f} s -> {path}", file=sys.stderr)
    return path


KEYS = ("grp", "pgrp", "prow", "pfin", "start", "delay", "gen", "nmin", "nminpar", "seedt", "deg", "t_hard", "m")


def true_pools(Z, lab, reps, n_target, by="grp"):
    """pooled delays of every recruit of a code issued by one of the first n participants, by recruit group (by="grp") or by
    the recruiter's group (by="pgrp"), over the cell"""
    pools = {0: [], 1: []}
    for i in range(reps):
        if int(Z[f"{lab}_{i}_m"]) < n_target:
            continue
        key = Z[f"{lab}_{i}_{by}"]; prow = Z[f"{lab}_{i}_prow"]; delay = Z[f"{lab}_{i}_delay"]
        ok = (prow >= 0) & (prow < n_target)
        for g in (0, 1):
            pools[g].append(delay[ok][key[ok] == g])
    return {g: np.sort(np.concatenate(v)) for g, v in pools.items()}


def cdf_from_sorted(d_sorted, x):
    return np.searchsorted(d_sorted, x, side="right") / len(d_sorted)


def estimated_cdf_grid(d, tau):
    """reverse-time product-limit cdf on the grid, unnormalised top (returned with the index of the largest supported delay)"""
    if len(d) < 5:
        return None, None
    d_sorted = np.sort(d); tau_sorted = np.sort(tau)
    vs, mcount = np.unique(d, return_counts=True)
    n_le = np.searchsorted(d_sorted, vs, side="right"); n_tau_lt = np.searchsorted(tau_sorted, vs, side="left")
    risk = n_le - n_tau_lt
    use = risk >= MIN_RISK
    if not use.any():
        return None, None
    v_star = float(vs[use].max())
    fac = np.where(use, 1.0 - mcount / np.maximum(risk, 1), 1.0)
    rev = np.cumprod(fac[::-1])[::-1]
    Fv = np.concatenate([rev[1:], [1.0]])
    grid = np.arange(NB) * BIN
    idx = np.searchsorted(vs, grid, side="right") - 1
    F = np.where(idx >= 0, Fv[np.clip(idx, 0, len(vs) - 1)], 0.0)
    return np.minimum(1.0, np.maximum.accumulate(F)), v_star


def sample_from_grid_cdf(F, n, rng):
    """inverse-transform draws from a step cdf on the grid (values at bin upper edges)"""
    u = rng.random(n) * F[-1]
    b = np.searchsorted(F, u, side="left")
    return np.clip(b, 0, NB - 1) * BIN + rng.random(n) * BIN


def chain_probs(draw_ref, draw_slow, g, m, T):
    """P(sum of m slow + (g - m) ref delays <= T) for arrays g, m, T (per recruit); draws are (N_DRAW, G_MAX+1) cumulative sums.
    Evaluated once per distinct (g, m, T) and mapped back."""
    keys = np.stack([g, m, np.round(T, 6)], axis=1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    pu = np.empty(len(uniq))
    for k in range(len(uniq)):
        gk, mk, Tk = int(uniq[k, 0]), int(uniq[k, 1]), uniq[k, 2]
        pu[k] = np.mean(draw_slow[:, mk] + draw_ref[:, gk - mk] <= Tk)
    return pu[inv.ravel()]


def weights(ar, n, F_ref_fn, F_min_fn, cum_ref, cum_slow, model="R"):
    """first-order and chain-sum importance weights for the first n arrivals.  model "R": the slow clock belongs to minority
    RECRUITS (the first-order weight applies to minority recruits; a lineage's slow steps are its minority members);
    model "P": the slow clock belongs to the recruits of minority RECRUITERS (the weight applies to recruits whose recruiter
    is minority; a lineage's slow steps are those whose parent is minority)."""
    grp = ar["grp"][:n]; pgrp = ar["pgrp"][:n]; prow = ar["prow"][:n]; pfin = ar["pfin"][:n]; gen = ar["gen"][:n]; seedt = ar["seedt"][:n]
    key = grp if model == "R" else pgrp
    nslow = ar["nmin"][:n] if model == "R" else ar["nminpar"][:n]
    t_hard = float(ar["t_hard"])
    rec = prow >= 0
    tau = t_hard - pfin
    wF = np.ones(n)
    sel = rec & (key == 1)
    if sel.any():
        pr = np.maximum(F_ref_fn(tau[sel]), P_FLOOR); pm = np.maximum(F_min_fn(tau[sel]), P_FLOOR)
        wF[sel] = np.minimum(W_CAP, pr / pm)
    wC = np.ones(n)
    sel = rec & (nslow > 0)
    if sel.any():
        g = np.minimum(gen[sel], G_MAX); m = np.minimum(nslow[sel], g)
        T = t_hard - seedt[sel] - gen[sel] * tc.SURVEY_DURATION
        p_ref = np.maximum(chain_probs(cum_ref, cum_slow, g, np.zeros_like(m), T), P_FLOOR)
        p_mix = np.maximum(chain_probs(cum_ref, cum_slow, g, m, T), P_FLOOR)
        wC[sel] = np.minimum(W_CAP, p_ref / p_mix)
    return wF, wC


def shares(w, grp, deg):
    sh = float(np.sum(w * (grp == 1)) / np.sum(w))
    r2 = float(np.sum(w / deg * (grp == 1)) / np.sum(w / deg))
    wm = w[grp == 1]
    return sh, r2, (float(wm.max() / wm.sum()) if len(wm) else np.nan)


WEIGHTINGS = [f"{k}_{v}_{mo}" for mo in ("R", "P") for v in ("true", "est") for k in ("F", "C")]


def cumsums(dr, ds):
    cr = np.concatenate([np.zeros((N_DRAW, 1)), np.cumsum(dr, axis=1)], axis=1)[:, : G_MAX + 1]
    cs = np.concatenate([np.zeros((N_DRAW, 1)), np.cumsum(ds, axis=1)], axis=1)[:, : G_MAX + 1]
    return cr, cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True); ap.add_argument("--reps", type=int, default=600); ap.add_argument("--n", type=int, default=807)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = a.n
    path = simulate_cell(a.cell, a.reps, n_target=n)
    Z = np.load(path)
    t0 = time.time()
    pools = {(lab, by): true_pools(Z, lab, a.reps, n, by) for lab in ("dep", "N1") for by in ("grp", "pgrp")}
    rng = np.random.default_rng(3_000_000 + sum(ord(c) for c in a.cell))
    cum_true = {}
    for lab in ("dep", "N1"):
        for by in ("grp", "pgrp"):
            dr = rng.choice(pools[(lab, by)][REF], size=(N_DRAW, G_MAX + 1)); ds = rng.choice(pools[(lab, by)][1], size=(N_DRAW, G_MAX + 1))
            cum_true[(lab, by)] = cumsums(dr, ds)
    BY = {"R": "grp", "P": "pgrp"}
    with open(a.out, "w") as fh:
        for i in range(a.reps):
            rec = dict(seed=1_000_000 + i, cell=a.cell, settings=CELLS[a.cell], w_cap=W_CAP, p_floor=P_FLOOR, min_risk=MIN_RISK, n_draw=N_DRAW, g_max=G_MAX)
            arrs = {lab: {k: Z[f"{lab}_{i}_{k}"] for k in KEYS} for lab in ("dep", "N1")}
            reached = all(int(arrs[lab]["m"]) >= n for lab in ("dep", "N1"))
            rec["reached"] = bool(reached)
            if not reached:
                fh.write(json.dumps(rec, default=ph.to_json) + "\n"); continue
            for lab in ("dep", "N1"):
                ar = arrs[lab]
                grp = ar["grp"][:n]; pgrp = ar["pgrp"][:n]; deg = ar["deg"][:n].astype(float); prow = ar["prow"][:n]; pfin = ar["pfin"][:n]; delay = ar["delay"][:n]
                t_hard = float(ar["t_hard"]); tau_all = t_hard - pfin
                out = {}
                sh0, r20, _ = shares(np.ones(n), grp, deg)
                out["share"] = sh0; out["rds2"] = r20; out["t_hard"] = t_hard
                out["gen_max"] = int(ar["gen"][:n].max()); out["gen_mean"] = float(ar["gen"][:n].mean())
                out["gen_mean_min"] = float(ar["gen"][:n][grp == 1].mean()) if (grp == 1).any() else np.nan
                out["gen_mean_maj"] = float(ar["gen"][:n][grp == 0].mean()) if (grp == 0).any() else np.nan
                out["nmin_mean"] = float(ar["nmin"][:n].mean())
                # the N1 process's later arrivals (recruits of the first n's codes arriving after the stop): composition drift indicator
                m_all = int(ar["m"]); later = (np.arange(m_all) >= n) & (ar["prow"] >= 0) & (ar["prow"] < n)
                out["later_n"] = int(later.sum()); out["later_min_share"] = float(np.mean(ar["grp"][later] == 1)) if later.any() else np.nan
                for mo in ("R", "P"):
                    by = BY[mo]
                    pr_sorted = pools[(lab, by)][REF]; pm_sorted = pools[(lab, by)][1]
                    wF, wC = weights(ar, n, lambda x: cdf_from_sorted(pr_sorted, x), lambda x: cdf_from_sorted(pm_sorted, x), *cum_true[(lab, by)], model=mo)
                    for name, w in ((f"F_true_{mo}", wF), (f"C_true_{mo}", wC)):
                        sh, r2, mx = shares(w, grp, deg)
                        out[name] = dict(share=sh, rds2=r2, max_min_weight_share=mx, max_w=float(w.max()), at_cap=float(np.mean(w >= W_CAP - 1e-9)),
                                         mean_w_min=float(np.mean(w[grp == 1])) if (grp == 1).any() else np.nan, mean_w_maj=float(np.mean(w[grp == 0])), sum_w=float(w.sum()))
                    key = grp if mo == "R" else pgrp
                    Fg, vst = {}, {}
                    for g in (0, 1):
                        sel = (prow >= 0) & (key == g)
                        Fg[g], vst[g] = estimated_cdf_grid(delay[sel], tau_all[sel]) if sel.sum() >= 5 else (None, None)
                    if Fg[0] is None or Fg[1] is None:
                        out[f"F_est_{mo}"] = out[f"C_est_{mo}"] = None
                        continue
                    v_common = min(vst[0], vst[1]); b_common = min(NB - 1, int(np.floor(v_common / BIN)))
                    Fn = {}
                    for g in (0, 1):
                        F = Fg[g] / max(Fg[g][b_common], 1e-9); F = np.minimum(1.0, F); F[b_common:] = 1.0
                        Fn[g] = F
                    rng_s = np.random.default_rng(7_000_000 + i)
                    dr = sample_from_grid_cdf(Fn[REF], N_DRAW * (G_MAX + 1), rng_s).reshape(N_DRAW, G_MAX + 1)
                    ds = sample_from_grid_cdf(Fn[1], N_DRAW * (G_MAX + 1), rng_s).reshape(N_DRAW, G_MAX + 1)
                    cr, cs = cumsums(dr, ds)
                    look = lambda F: (lambda x: F[np.clip(np.floor(x / BIN).astype(int), 0, NB - 1)])
                    wFe, wCe = weights(ar, n, look(Fn[REF]), look(Fn[1]), cr, cs, model=mo)
                    for name, w in ((f"F_est_{mo}", wFe), (f"C_est_{mo}", wCe)):
                        sh, r2, mx = shares(w, grp, deg)
                        out[name] = dict(share=sh, rds2=r2, max_min_weight_share=mx, max_w=float(w.max()), at_cap=float(np.mean(w >= W_CAP - 1e-9)),
                                         mean_w_min=float(np.mean(w[grp == 1])) if (grp == 1).any() else np.nan, mean_w_maj=float(np.mean(w[grp == 0])),
                                         sum_w=float(w.sum()), v_star=v_common)
                rec[lab] = out
            rec["delta_H"] = rec["dep"]["share"] - rec["N1"]["share"]; rec["delta_rds2_H"] = rec["dep"]["rds2"] - rec["N1"]["rds2"]
            for name in WEIGHTINGS:
                if rec["dep"].get(name) and rec["N1"].get(name):
                    rec[f"delta_{name}"] = rec["dep"][name]["share"] - rec["N1"][name]["share"]
                    rec[f"delta_{name}_vsN1"] = rec["dep"][name]["share"] - rec["N1"]["share"]
                    rec[f"null_distortion_{name}"] = rec["N1"][name]["share"] - rec["N1"]["share"]
                    rec[f"delta_rds2_{name}"] = rec["dep"][name]["rds2"] - rec["N1"][name]["rds2"]
            fh.write(json.dumps(rec, default=ph.to_json) + "\n")
    print(f"done: {a.cell}, {a.reps} studies, weights in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
