"""p5_lu_softclose.py -- phase 5 (c20_phase5_registration_v1.md): Lu's estimator on soft-closed studies.

Phase 3l (phase3l_lu.py) computed the four estimators of the campaign and Lu's estimator (Lu 2013, eq. 10) on the hard-stop
study: the first n arrivals.  Phase 3h (timing_sim_softclose.py) evaluated the soft close on the naive share and RDS-II.  The two
were never combined.  This driver computes every estimator of phase 3l on three samples of the same study:

  H    the hard stop: the first n arrivals (must reproduce phase 3l study by study; checked by the gate)
  O    the oracle soft close of phase 3h: stop issuing codes at the first arrival at which arrivals so far plus the codes out that
       will be redeemed within 21 days reach n; honour every code out for 21 days
  Ua   the adjusted nowcast of phase 3h, aiming low (the rule the paper recommends for practice)

Simulation: timing_sim_softclose.simulate_frozen, UNCHANGED, whose first n arrivals are those of timing_sim_hetero.simulate; the
paired N1 counterfactual of phases 3g to 3l (neutralise); seeds and streams as in phase 3l (study i has seed 1_000_000 + i; six
majority seeds from stream 0).  Cells L1 to L8 are those of phase3l_lu.py, imported unchanged.  Estimators: phase3l_lu.estimators,
unchanged, applied to each sample (the soft-closed sample holds the seeds and every recruit whose code was issued at or before the
close and who arrived within 21 days of it, in arrival order).  No pinned file is edited.

Usage: python3 p5_lu_softclose.py --pop ../painted/temp99.csv --cell L1 --n 807 --reps 1000 --seed 1 --out output/p5lu_L1.jsonl
"""
import argparse, json, sys, time
import numpy as np
import phase3l_lu as pl              # adds L1..L8 to timing_sim_hetero.CELLS on import
import timing_sim_softclose as sc
import timing_sim_hetero as th
import timing_sim as ts

H_HORIZON = 21.0; W_RECENT = 10.0; Z = 1.645          # as phase3h_softclose.py
RULES = ("H", "O", "Ua")
KEEP = ("node", "parent", "grp", "start", "finish", "delay", "wave", "deg")


def sub_run(run, mask):
    """the study restricted to the rows in mask, in arrival order, in the form phase3l_lu.estimators expects"""
    out = {k: run[k][mask] for k in KEEP}
    out["stop"] = int(mask.sum()); out["n_potential"] = run["n_potential"]
    return out


def samples(run, n_target):
    """masks of the hard-stop sample and of the honoured samples under the O and Ua closes, with their close times"""
    res = sc.evaluate_rules(run, n_target, H=H_HORIZON, W=W_RECENT, z=Z)
    if not res["reached"]:
        return None, res
    node = run["node"]; parent = run["parent"]; start = run["start"]; finish = run["finish"]; m = len(node)
    pos = {int(nd): i for i, nd in enumerate(node)}
    prow = np.array([pos.get(int(pp), -1) if pp >= 0 else -1 for pp in parent])
    pfin = np.where(prow >= 0, finish[np.clip(prow, 0, m - 1)], 0.0)
    is_seed = prow < 0
    masks = {"H": np.arange(m) < n_target}
    for r in ("O", "Ua"):
        tcl = res[r]["Tc"]
        mk = (is_seed & (start <= tcl + H_HORIZON)) | ((~is_seed) & (pfin <= tcl) & (start <= tcl + H_HORIZON))
        # internal check against timing_sim_softclose's own count and share for this rule
        assert int(mk.sum()) == res[r]["n_final"], (r, int(mk.sum()), res[r]["n_final"])
        assert abs(float(np.mean(run["grp"][mk] == 1)) - res[r]["share_min"]) < 1e-12
        masks[r] = mk
    return masks, res


def one_run(run, group, alts, xshare_all, n_target):
    masks, res = samples(run, n_target)
    if masks is None:
        return dict(reached=False, n_potential=int(res["n_potential"]))
    out = dict(reached=True, n_potential=int(res["n_potential"]), t_hard=res["t_hard"], Tc_O=res["O"]["Tc"], Tc_Ua=res["Ua"]["Tc"],
               horizon_ok=bool(res["horizon_ok"]))
    for r in RULES:
        est = pl.estimators(sub_run(run, masks[r]), group, alts, xshare_all, n_target)
        out[r] = {k: est[k] for k in ("n", "naive", "rds2", "rds1", "lu_simple", "lu_full", "lu_full_noseed", "cA", "cB", "DA", "DB", "same_group")}
    return out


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
            dep = sc.simulate_frozen(alts, group, p, a.n, seeds_idx, seed)
            n1 = sc.simulate_frozen(alts, group, q, a.n, seeds_idx, seed)
            rec = dict(seed=seed, cell=a.cell, settings=th.CELLS[a.cell], pop=a.pop.split("/")[-1], truth=float(np.mean(group == 1)),
                       horizon_days=H_HORIZON, recent_days=W_RECENT, z=Z, margin=sc.MARGIN)
            rec["dep"] = one_run(dep, group, alts, xshare_all, a.n)
            rec["N1"] = one_run(n1, group, alts, xshare_all, a.n)
            rec["reached"] = bool(rec["dep"]["reached"] and rec["N1"]["reached"])
            fh.write(json.dumps(rec, default=pl.to_json) + "\n")
    print(f"done: {a.reps} paired studies of {a.cell} on {a.pop} at n={a.n} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
