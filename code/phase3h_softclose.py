"""
phase3h_softclose.py -- phase 3h cells (c20_phase3h_registration_v1.md): the soft close against the hard stop, on the balanced
population at 807, paired dep / N1 as in phases 3f and 3g (same seeds: 1_000_000 + i), via timing_sim_softclose.
Per study: the frozen potential process for dep and for N1; the six closing rules (H, O, Mp, Up, Ma, Ua) applied to each;
per rule the final count, the honoured sample's minority share and RDS-II, the honoured arrivals after the close and their
minority share, overrun and shortfall, and Delta = share_dep - share_N1; the in-flight count at the hard stop.
Usage: python3 phase3h_softclose.py --pop /home/claude/pops/temp1.csv --cell S1 --n 807 --reps 600 --seed 1 --out output/S1_temp1_n807.jsonl
"""
import argparse, json, math, sys, time
import numpy as np
sys.path.insert(0, "/home/claude/c20_phase3h"); sys.path.insert(0, "/home/claude/c20_phase3g"); sys.path.insert(0, "/home/claude/c20_phase3f")
sys.path.insert(0, "/home/claude/c20_phase3d"); sys.path.insert(0, "/home/claude")
import timing_sim_softclose as sc
import timing_sim_hetero as th
import timing_sim_ablate as ta
import timing_sim as ts

PSI_MIX = 0.06       # S6: calibrated on 21 October 2026 on five studies (same-group share only looked at), see the registration
# base "C" = the campaign model (mixture delays, flat clock, constant redemption 0.42, no dispersion), base "D" = the phase 3d
# real-study model (real delays, hourly clock, wave recruitment, dispersion 0.6); sigma_r and g_rec_min as in phase 3g
CELLS = {
    "S0": dict(base="C", arm="A1",  psi=1.0, sigma_r=0.0, g_rec_min=1.0, ref="3f cell C, arm A1 (null)"),
    "S1": dict(base="C", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0, ref="3f cell C, arm B1c: Delta -5.19"),
    "S2": dict(base="C", arm="B1c", psi=3.0, sigma_r=0.5, g_rec_min=1.0, ref="3g Y1: Delta -9.40"),
    "S3": dict(base="C", arm="A1",  psi=3.0, sigma_r=0.5, g_rec_min=2.0, ref="3g V1: Delta -6.71"),
    "S4": dict(base="D", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0, ref="3f cell D, arm B1c: Delta -1.76"),
    "S5": dict(base="D", arm="A1",  psi=3.0, sigma_r=0.5, g_rec_min=2.0, ref="3g V2: Delta -2.00"),
    # S6: the random-mixing check -- a same-group weight below one, calibrated so that realised same-group recruiting is about one
    # half on this population (whose ties are 77% within group), so that lineages carry no group and the stop's effect is first-order only
    "S6": dict(base="C", arm="B1c", psi=PSI_MIX, sigma_r=0.0, g_rec_min=1.0, ref="random-mixing check (no earlier cell)"),
}
H_HORIZON = 21.0     # days: codes out at the close are honoured if redeemed within this time of the close
W_RECENT = 10.0      # days: window for the adjusted nowcast's redemption level
Z = 1.645


def spec(cell: str) -> dict:
    c = CELLS[cell]
    p = ta.spec(c["arm"], c["base"])
    p.update(psi=c["psi"], sigma_r=c["sigma_r"], g_rec_min=c["g_rec_min"], cell=cell, base=c["base"])
    return p


def to_json(x):
    if isinstance(x, float) and math.isnan(x):
        return None
    if hasattr(x, "item"):
        v = x.item()
        return None if (isinstance(v, float) and math.isnan(v)) else v
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def same_group_share(run, n_target):
    """share of the hard-stop study's recruits whose group equals their recruiter's"""
    node = run["node"][:n_target]; parent = run["parent"][:n_target]; grp = run["grp"][:n_target]
    pos = {int(nd): i for i, nd in enumerate(node)}
    pr = np.array([pos.get(int(pp), -1) if pp >= 0 else -1 for pp in parent])
    ok = pr >= 0
    return float(np.mean(grp[ok] == grp[pr[ok]])) if ok.any() else float("nan")


def one_replicate(alts, group, p, n_target, seed):
    rs = ts.stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)
    dep = sc.simulate_frozen(alts, group, p, n_target, seeds_idx, seed)
    n1 = sc.simulate_frozen(alts, group, th.neutralise(p), n_target, seeds_idx, seed)
    rd = sc.evaluate_rules(dep, n_target, H=H_HORIZON, W=W_RECENT, z=Z)
    rn = sc.evaluate_rules(n1, n_target, H=H_HORIZON, W=W_RECENT, z=Z)
    out = dict(seed=seed, cell=p["cell"], arm=p["name"], psi=float(p["psi"]), sigma_r=float(p["sigma_r"]), g_rec_min=float(p["g_rec_min"]),
               g_r_min=float(p["g_r_min"]), reached=bool(rd["reached"] and rn["reached"]), n_potential_dep=rd["n_potential"], n_potential_N1=rn["n_potential"])
    if not out["reached"]:
        return out
    out.update(t_hard_dep=rd["t_hard"], t_hard_N1=rn["t_hard"], inflight_hard_dep=rd["inflight_hard"], inflight_hard_min_dep=rd["inflight_hard_min"],
               inflight_hard_N1=rn["inflight_hard"], inflight_hard_min_N1=rn["inflight_hard_min"], horizon_ok=bool(rd["horizon_ok"] and rn["horizon_ok"]),
               same_group_share=same_group_share(dep, n_target), same_group_share_N1=same_group_share(n1, n_target))
    for r in sc.RULES:
        x = rd[r]; y = rn[r]
        out[r] = dict(dep=x, N1=y, delta_share=x["share_min"] - y["share_min"],
                      delta_rds2=(x["rds2"] - y["rds2"]) if (x["rds2"] == x["rds2"] and y["rds2"] == y["rds2"]) else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--cell", required=True)
    ap.add_argument("--n", type=int, default=807); ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    p = spec(a.cell)
    t0 = time.time()
    with open(a.out, "a") as fh:
        for i in range(a.reps):
            rec = one_replicate(alts, group, p, a.n, a.seed * 1_000_000 + i)
            rec["pop"] = a.pop; rec["settings"] = CELLS[a.cell]; rec["horizon_days"] = H_HORIZON; rec["recent_days"] = W_RECENT; rec["z"] = Z; rec["margin"] = sc.MARGIN
            fh.write(json.dumps(rec, default=to_json) + "\n")
    print(f"done: {a.reps} replicates of {a.cell} on {a.pop} at n={a.n} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
