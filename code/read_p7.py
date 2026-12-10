"""read_p7.py -- read the phase 7 output (out/W1.jsonl ... out/E1.jsonl) into c20_phase7_table_v1.csv, render the tables of the
results document (table_p7_output.md) and score the predictions of c20_phase7_registration_v1.md.

Written 23 November 2026 after the five cells on temp99.csv were started and before any output file of phase 7 was read.
Conventions (registration, section 2):

  * Every figure is over the studies in which BOTH runs of the pair reached 807.  The standard figures of each cell come from
    read_p3l.summarise, unchanged (paired loss with SE; share passed on; mean error and RMSE run by run; usable counts).
  * A test rejects in a run if its permutation p-value is at most 0.05; rates are over the reached studies in which the test
    could be computed.  N1 runs give the size, dep runs the power.
  * A banded prediction is met if the figure lies in the band, ends included, after rounding to the digits of the band.
  * Cells that have not been run are skipped and their predictions are listed as "not run".
  * The cells on the new population are W1, W2, W5, W6 (registration, amendment 1); their predictions keep the labels SP1 to SP8.

Usage: python3 -I read_p7.py [--out-dir ../out] [--tag v1] [--dry]
"""
import argparse, json, math, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import read_p3l as rp

CELLS = ["W1", "W2", "W5", "W6", "K1", "K5", "M1", "M2", "E1"]
DESC = {"W1": "new population, growing, recruits slow", "W2": "new population, growing, recruiters slow",
        "W5": "new population, slowing, recruits slow", "W6": "new population, slowing, recruiters slow",
        "K1": "temp99, growing, slow half of A", "K5": "temp99, slowing, slow half of A",
        "M1": "temp99, growing, recruits slow, mixed seeds", "M2": "temp99, growing, recruiters slow, mixed seeds",
        "E1": "temp99, growing, recruits slow (= L1), early recruiters",
        "L1": "temp99, growing, recruits slow (gate, = version 19)", "L2": "temp99, growing, recruiters slow (gate, = version 19)"}
BASE_EST = list(rp.EST)
EARLY = ["rds1_H7", "rds1_H895", "rds1_H14", "rds1_H21"]
TESTS = ["AB", "inA", "inB"]; STATS = ["strat_mean", "strat_late", "strat_rank"]
FOUR = ["naive", "rds2", "rds1", "lu_full"]
NAME = dict(rp.NAME); NAME.update({"rds1_H7": "RDS-I, H = 7", "rds1_H895": "RDS-I, H = 8.95", "rds1_H14": "RDS-I, H = 14", "rds1_H21": "RDS-I, H = 21"})


ROUTE = {"temp99.csv": (0.3058, 0.2066, 0.3063, 0.2062), "temp99_spread_v1.csv": (0.4771, 0.1556, 0.4748, 0.1561)}
# (group A member reached from B, from A; group B member reached from A, from B): mean share of contacts in the other group


def calc_lu_loss(p_n1, p_dep, h, route):
    """the calculation of Appendix I.3 of version 19 (registration, amendment 2): the loss of Lu's simplified form that the
    change in the mix of recruiters alone gives"""
    a_other, a_own, b_other, b_own = route
    def lu(p):
        qa = (1 - p) * (1 - h) / ((1 - p) * (1 - h) + p * h)        # part of the sampled group A members recruited from group B
        qb = p * (1 - h) / (p * (1 - h) + (1 - p) * h)              # part of the sampled group B members recruited from group A
        cb = qa * a_other + (1 - qa) * a_own                         # mean group B share of sampled group A members' contacts
        ca = qb * b_other + (1 - qb) * b_own                         # mean group A share of sampled group B members' contacts
        return ca / (ca + cb)
    return lu(p_dep) - lu(p_n1)


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def summarise(cell, rows):
    rp.DESC[cell] = DESC[cell]
    rp.EST = BASE_EST + (EARLY if cell == "E1" else [])
    r = rp.summarise(cell, rows)
    rp.EST = BASE_EST
    R = [o for o in rows if o["reached"]]
    r["seeds_group1_mean"] = float(np.mean([o["dep"].get("seeds_group1", 0) for o in R])) if R else np.nan
    pop = rows[0]["pop"]
    if R and pop in ROUTE:
        r["calc_lu_loss"] = calc_lu_loss(r["truth"] + r["naive_N1_err"], r["truth"] + r["naive_dep_err"], r["same_group_N1_mean"], ROUTE[pop])
    if cell == "E1":
        for h in ["H0", "H7", "H895", "H14", "H21"]:
            for run in ("dep", "N1"):
                r[f"n_used_{h}_{run}_mean"] = float(np.mean([o[run][f"n_used_{h}"] for o in R]))
    if cell in ("K1", "K5"):
        for run in ("dep", "N1"):
            r[f"slow_share_of_A_{run}_mean"] = float(np.nanmean([rp.val(o[run].get("slow_share_of_A")) for o in R]))
            for t in TESTS:
                T = [o[run]["tests"][t] for o in R]
                r[f"{t}_{run}_n_low_mean"] = float(np.mean([x["n_min"] for x in T])); r[f"{t}_{run}_n_high_mean"] = float(np.mean([x["n_maj"] for x in T]))
                r[f"{t}_{run}_n_slots_mean"] = float(np.mean([x["n_strata"] for x in T]))
                if t != "AB":
                    r[f"{t}_{run}_share_low_mean"] = float(np.nanmean([rp.val(x.get("share_low_mean")) for x in T]))
                    r[f"{t}_{run}_share_high_mean"] = float(np.nanmean([rp.val(x.get("share_high_mean")) for x in T]))
                for s in STATS:
                    pv = np.array([rp.val(x[s][1]) if s in x else np.nan for x in T]); ob = np.array([rp.val(x[s][0]) if s in x else np.nan for x in T])
                    ok = np.isfinite(pv)
                    r[f"{t}_{run}_{s}_n"] = int(ok.sum())
                    r[f"{t}_{run}_{s}_reject"] = float(np.mean(pv[ok] <= 0.05)) if ok.any() else np.nan
                    r[f"{t}_{run}_{s}_obs_mean"] = float(np.mean(ob[ok])) if ok.any() else np.nan
                r[f"{t}_{run}_prob_index_mean"] = float(np.nanmean([rp.val(x.get("prob_index")) for x in T]))
    return r


def same_records(a_rows, b_rows, runs, keys=("naive", "rds2", "rds1", "lu_simple", "lu_full")):
    """number of studies compared and number in which any estimator differs (exactly) in any of the runs named"""
    n = min(len(a_rows), len(b_rows)); bad = 0
    for a, b in zip(a_rows[:n], b_rows[:n]):
        assert a["seed"] == b["seed"]
        for run in runs:
            for k in keys:
                x, y = rp.val(a[run].get(k)), rp.val(b[run].get(k))
                if not ((np.isnan(x) and np.isnan(y)) or x == y):
                    bad += 1; break
            else:
                continue
            break
    return n, bad


# ------------------------------------------------------------------------------------------------ predictions
def band(label, value, lo, hi, digits, scale=100.0):
    v = round(scale * value, digits) if value == value else float("nan")
    met = (v == v) and (lo <= v <= hi)
    return dict(pred=label, value=v, band=f"{lo} to {hi}", met=bool(met))


def score(T):
    """T: dict cell -> summary row.  Returns a list of dicts (pred, value, band, met)."""
    out = []
    def have(*cells): return all(c in T for c in cells)
    def add(x): out.append(x)
    def notrun(label): out.append(dict(pred=label, value=None, band="", met=None))
    # ---- S cells
    sp1 = {"W1": (-9.2, -7.6), "W2": (-6.7, -5.1), "W5": (-3.8, -2.3), "W6": (-2.9, -1.5)}
    sp3 = {"W1": (72, 95), "W5": (65, 100), "W2": (30, 70), "W6": (20, 75)}
    sp4d = {"W1": (-4.6, -3.0, 1), "W2": (-4.7, -3.0, 1), "W5": (-1.8, -0.8, 1), "W6": (-1.9, -0.85, 2)}
    sp4p = {"W1": (36, 55), "W2": (52, 80), "W5": (30, 58), "W6": (45, 85)}
    for c in ("W1", "W2", "W5", "W6"):
        if not have(c):
            notrun(f"SP1-SP8 {c}"); continue
        r = T[c]
        add(band(f"SP1 naive loss {c}", r["naive_delta_mean"], *sp1[c], 1))
        add(band(f"SP2 RDS-II passed on {c} (%)", r["rds2_passed"], 97, 103, 0))
        add(band(f"SP3 RDS-I passed on {c} (%)", r["rds1_passed"], *sp3[c], 0))
        add(band(f"SP4 Lu loss {c}", r["lu_full_delta_mean"], sp4d[c][0], sp4d[c][1], sp4d[c][2]))
        add(band(f"SP4 Lu passed on {c} (%)", r["lu_full_passed"], *sp4p[c], 0))
        if c in ("W1", "W2"):
            add(band(f"SP6 naive error, neutral {c}", r["naive_N1_err"], -3.3, -1.8, 1)); add(band(f"SP6 naive RMSE, neutral {c}", r["naive_N1_rmse"], 5.5, 7.0, 1))
            add(band(f"SP6 RDS-I error, neutral {c}", r["rds1_N1_err"], -2.0, -0.4, 1)); add(band(f"SP6 RDS-I RMSE, neutral {c}", r["rds1_N1_rmse"], 4.3, 5.8, 1))
            add(band(f"SP6 Lu error, neutral {c}", r["lu_full_N1_err"], -1.9, -0.7, 1)); add(band(f"SP6 Lu RMSE, neutral {c}", r["lu_full_N1_rmse"], 3.1, 4.3, 1))
            add(band(f"SP7 Lu RMSE under violation {c}", r["lu_full_dep_rmse"], 5.3, 7.0, 1))
        else:
            add(band(f"SP6 naive error, neutral {c}", r["naive_N1_err"], -7.5, -3.5, 1))
            add(band(f"SP6 Lu error, neutral {c}", r["lu_full_N1_err"], -4.5, -1.8, 1)); add(band(f"SP6 Lu RMSE, neutral {c}", r["lu_full_N1_rmse"], 3.6, 5.8, 1))
            add(band(f"SP6 RDS-I error, neutral {c}", r["rds1_N1_err"], -4.5, -1.0, 1)); add(band(f"SP6 RDS-I RMSE, neutral {c}", r["rds1_N1_rmse"], 4.5, 6.5, 1))
            add(band(f"SP8 reach {c}", r["reach_rate"], 0.60, 0.85, 2, 1.0))
        rm = {e: r[f"{e}_dep_rmse"] for e in FOUR}
        if c in ("W1", "W5"):
            add(dict(pred=f"SP7 Lu smallest RMSE under violation {c}", value=NAME[min(rm, key=rm.get)], band="Lu (eq. 10)", met=min(rm, key=rm.get) == "lu_full"))
        else:
            gap = round(100 * (rm["lu_full"] - min(rm.values())), 1)
            add(dict(pred=f"SP7 Lu RMSE minus smallest {c}", value=gap, band="at most 1.0", met=gap <= 1.0))
    for c, lim in (("W1", 0.6), ("W5", 0.3)):
        if have(c):
            d = round(100 * abs(T[c]["calc_lu_loss"] - T[c]["lu_simple_delta_mean"]), 1)
            add(dict(pred=f"SP9 calculated against simulated loss of Lu, simplified, {c}", value=d, band=f"within {lim}", met=d <= lim))
        else:
            notrun(f"SP9 {c}")
    for a, b, lim in (("W1", "W2", 0.5), ("W5", "W6", 0.3)):
        if have(a, b):
            d = round(100 * abs(T[a]["lu_full_delta_mean"] - T[b]["lu_full_delta_mean"]), 1 if lim == 0.5 else 2)
            add(dict(pred=f"SP5 Lu loss {a} against {b}", value=d, band=f"within {lim}", met=d <= lim))
        else:
            notrun(f"SP5 {a} {b}")
    # ---- K cells
    kp = {"K1": dict(naive=(-4.0, -3.0), rds1=(-2.9, -2.0), lu=(-1.45, -0.90), lup=(26, 42), more=23, ab=(8, 24), ina=(9, 26)),
          "K5": dict(naive=(-1.7, -0.8), rds1=(-1.3, -0.5), lu=(-0.60, -0.20), lup=(18, 50), more=18, ab=(28, 68), ina=(32, 72))}
    for c in ("K1", "K5"):
        if not have(c):
            notrun(f"KP1-KP6 {c}"); continue
        r = T[c]; k = kp[c]
        add(band(f"KP1 naive loss {c}", r["naive_delta_mean"], *k["naive"], 1))
        add(band(f"KP2 RDS-I loss {c}", r["rds1_delta_mean"], *k["rds1"], 1))
        add(band(f"KP3 Lu loss {c}", r["lu_full_delta_mean"], *k["lu"], 2))
        add(band(f"KP3 Lu passed on {c} (%)", r["lu_full_passed"], *k["lup"], 0))
        v = round(100 * r["lu_full_passed"], 0)
        add(dict(pred=f"KP3 Lu passed on {c}: at least {k['more']}%", value=v, band=f"at least {k['more']}", met=v >= k["more"]))
        rm = {e: r[f"{e}_dep_rmse"] for e in FOUR}
        add(dict(pred=f"KP4 Lu smallest RMSE under violation {c}", value=NAME[min(rm, key=rm.get)], band="Lu (eq. 10)", met=min(rm, key=rm.get) == "lu_full"))
        if c == "K1":
            add(band("KP4 Lu RMSE under violation K1", r["lu_full_dep_rmse"], 1.7, 2.3, 1))
        add(band(f"KP5 AB size {c} (%)", r["AB_N1_strat_mean_reject"], 3.0, 7.5, 1)); add(band(f"KP5 AB power {c} (%)", r["AB_dep_strat_mean_reject"], *k["ab"], 0))
        add(band(f"KP6 inA size {c} (%)", r["inA_N1_strat_mean_reject"], 3.0, 7.5, 1)); add(band(f"KP6 inA power {c} (%)", r["inA_dep_strat_mean_reject"], *k["ina"], 0))
        add(band(f"KP6 inB, neutral run {c} (%)", r["inB_N1_strat_mean_reject"], 3.0, 7.5, 1)); add(band(f"KP6 inB, run with violation {c} (%)", r["inB_dep_strat_mean_reject"], 3.0, 7.5, 1))
    # ---- M cells
    mp = {"M1": dict(naive=(-6.4, -5.4), rds1=(-4.8, -3.8), nrm=(6.5, 7.4)), "M2": dict(naive=(-3.6, -2.7), rds1=(-0.35, 0.35), nrm=(4.5, 5.4))}
    for c in ("M1", "M2"):
        if not have(c):
            notrun(f"MP1-MP4 {c}"); continue
        r = T[c]; k = mp[c]
        add(band(f"MP1 naive loss {c}", r["naive_delta_mean"], *k["naive"], 1))
        add(band(f"MP1 RDS-I loss {c}", r["rds1_delta_mean"], *k["rds1"], 1 if c == "M1" else 2))
        add(band(f"MP1 Lu loss {c}", r["lu_full_delta_mean"], -1.10, -0.70, 2))
        add(band(f"MP2 naive error, neutral {c}", r["naive_N1_err"], -0.35, 0.35, 2)); add(band(f"MP2 RDS-I error, neutral {c}", r["rds1_N1_err"], -0.30, 0.30, 2))
        add(band(f"MP2 Lu error, neutral {c}", r["lu_full_N1_err"], -0.15, 0.15, 2))
        add(band(f"MP2 naive RMSE, neutral {c}", r["naive_N1_rmse"], 3.4, 3.9, 1)); add(band(f"MP2 RDS-I RMSE, neutral {c}", r["rds1_N1_rmse"], 3.0, 3.5, 1))
        add(band(f"MP2 Lu RMSE, neutral {c}", r["lu_full_N1_rmse"], 1.25, 1.45, 2))
        add(band(f"MP3 naive RMSE under violation {c}", r["naive_dep_rmse"], *k["nrm"], 1)); add(band(f"MP3 Lu RMSE under violation {c}", r["lu_full_dep_rmse"], 1.50, 1.80, 2))
        for run in ("dep", "N1"):
            rm = {e: r[f"{e}_{run}_rmse"] for e in FOUR}
            add(dict(pred=f"MP4 Lu smallest RMSE {c} {run}", value=NAME[min(rm, key=rm.get)], band="Lu (eq. 10)", met=min(rm, key=rm.get) == "lu_full"))
    # ---- E1
    if have("E1"):
        r = T["E1"]
        ep = {"rds1_H7": dict(d=(-4.1, -3.0), dep=(5.2, 5.9), n1=(3.9, 4.7), ud=(450, 580), un=(370, 490), use=(99, 100)),
              "rds1_H895": dict(d=(-4.0, -2.6), dep=(5.2, 6.2), n1=(4.3, 5.6), use=(99, 100)),
              "rds1_H14": dict(d=(-3.4, -1.6), dep=(5.5, 6.6), n1=(5.8, 7.8), ud=(240, 370), un=(150, 260), use=(99, 100)),
              "rds1_H21": dict(d=(-4.5, -1.0), dep=(6.3, 9.5), n1=(9, 20), ud=(110, 230), un=(45, 130), use=(90, 100))}
        for e, k in ep.items():
            h = e.split("_")[1]
            add(band(f"EP1 loss {NAME[e]}", r[f"{e}_delta_mean"], *k["d"], 1))
            add(band(f"EP2 RMSE under violation {NAME[e]}", r[f"{e}_dep_rmse"], *k["dep"], 1))
            gap = round(100 * (r["rds1_dep_rmse"] - r[f"{e}_dep_rmse"]), 1)
            add(dict(pred=f"EP2 RDS-I's RMSE minus that of {NAME[e]}", value=gap, band="at most 0.3", met=gap <= 0.3))
            add(band(f"EP3 RMSE, neutral {NAME[e]}", r[f"{e}_N1_rmse"], *k["n1"], 1 if e != "rds1_H21" else 0))
            if "ud" in k:
                add(band(f"EP4 recruits counted, violation {NAME[e]}", r[f"n_used_{h}_dep_mean"], *k["ud"], 0, 1.0))
                add(band(f"EP4 recruits counted, neutral {NAME[e]}", r[f"n_used_{h}_N1_mean"], *k["un"], 0, 1.0))
            for run in ("dep", "N1"):
                add(band(f"EP5 usable {NAME[e]} {run} (%)", r[f"{e}_{run}_usable"] / r["reached"], *k["use"], 0))
    else:
        notrun("EP1-EP5 E1")
    return out


# ------------------------------------------------------------------------------------------------ rendering
def render(T, gates, scores):
    L = []
    pt = lambda x: f"{100 * x:+.2f}"
    cells = [c for c in ["L1", "L2"] + CELLS if c in T]
    L.append("Table A. Paired loss of each estimator (as run minus neutral; points; SE in brackets), over the studies in which both runs reached 807.\n")
    L.append("| Cell | studies | reached | naive | RDS-II | RDS-I | Lu (eq. 10) | Lu, simplified |"); L.append("|---|---|---|---|---|---|---|---|")
    for c in cells:
        r = T[c]
        L.append(f"| {c}: {DESC[c]} | {int(r['studies'])} | {int(r['reached'])} | " + " | ".join(f"{pt(r[e + '_delta_mean'])} ({100 * r[e + '_delta_se']:.2f})" for e in FOUR + ["lu_simple"]) + " |")
    L.append("\nTable B. Share of the naive loss passed on (per cent; bootstrap SE in brackets).\n")
    L.append("| Cell | RDS-II | RDS-I | Lu (eq. 10) | Lu, simplified |"); L.append("|---|---|---|---|---|")
    for c in cells:
        r = T[c]
        L.append(f"| {c} | " + " | ".join(f"{100 * r[e + '_passed']:.0f}% ({100 * r[e + '_passed_se']:.1f})" for e in ("rds2", "rds1", "lu_full", "lu_simple")) + " |")
    for run, lab in (("dep", "under the violation"), ("N1", "with no violation (the neutral runs)")):
        L.append(f"\nTable {'C' if run == 'dep' else 'D'}. Accuracy {lab}: mean error against the truth and RMSE (points).\n")
        L.append("| Cell | naive | RDS-II | RDS-I | Lu (eq. 10) | smallest RMSE |"); L.append("|---|---|---|---|---|---|")
        for c in cells:
            r = T[c]
            L.append(f"| {c} | " + " | ".join(f"{pt(r[f'{e}_{run}_err'])}, {100 * r[f'{e}_{run}_rmse']:.2f}" for e in FOUR) + f" | {NAME[r[f'smallest_rmse_{run}']]} |")
    L.append("\nTable E. Structure and the ingredients of Lu's estimator (means over reached studies).\n")
    L.append("| Cell | seeds from A | same-group recruiting, dep / N1 | stop, dep / N1 (days) | A share of sampled B members' contacts: N1, change | B share of sampled A members' contacts: N1, change | loss of Lu simplified: calculated (Appendix I.3) / simulated |"); L.append("|---|---|---|---|---|---|---|")
    for c in cells:
        r = T[c]
        L.append(f"| {c} | {r.get('seeds_group1_mean', float('nan')):.1f} | {r['same_group_dep_mean']:.3f} / {r['same_group_N1_mean']:.3f} | {r['stop_time_dep_mean']:.1f} / {r['stop_time_N1_mean']:.1f} | "
                 f"{r['cA_N1_mean']:.4f}, {r['cA_delta_mean']:+.4f} ({r['cA_delta_se']:.4f}) | {r['cB_N1_mean']:.4f}, {r['cB_delta_mean']:+.4f} ({r['cB_delta_se']:.4f}) | "
                 f"{pt(r.get('calc_lu_loss', float('nan')))} / {pt(r['lu_simple_delta_mean'])} |")
    for c in ("K1", "K5"):
        if c not in T:
            continue
        r = T[c]
        L.append(f"\nTable F-{c}. Timing tests in {c}: rejection rates at 5% (per cent of reached studies in which the test could be computed).\n")
        L.append("| Test | run | studies | recruits compared (first set / second set) | time slots with both | mean share of contacts in the other group (first / second) | stratified mean | late share | rank | mean difference in mean delay (days) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for t in TESTS:
            for run in ("N1", "dep"):
                sh = f"{r[f'{t}_{run}_share_low_mean']:.3f} / {r[f'{t}_{run}_share_high_mean']:.3f}" if t != "AB" else "–"
                L.append(f"| {t} | {'neutral' if run == 'N1' else 'with the violation'} | {r[f'{t}_{run}_strat_mean_n']} | {r[f'{t}_{run}_n_low_mean']:.0f} / {r[f'{t}_{run}_n_high_mean']:.0f} | {r[f'{t}_{run}_n_slots_mean']:.1f} | {sh} | "
                         + " | ".join(f"{100 * r[f'{t}_{run}_{s}_reject']:.1f}" for s in STATS) + f" | {r[f'{t}_{run}_strat_mean_obs_mean']:+.3f} |")
        L.append(f"\nShare of sampled group A members who are in the slow half: {r['slow_share_of_A_N1_mean']:.3f} in the neutral runs, {r['slow_share_of_A_dep_mean']:.3f} with the violation (0.500 in the population).")
    if "E1" in T:
        r = T["E1"]
        L.append("\nTable G. RDS-I from early recruiters (cell E1 = L1): paired loss, accuracy, recruits counted, usable studies.\n")
        L.append("| Estimator | loss (SE) | passed on | under the violation: error, RMSE | neutral: error, RMSE | recruits counted, violation / neutral | usable, violation / neutral |"); L.append("|---|---|---|---|---|---|---|")
        for e, h in (("rds1", "H0"), ("rds1_H7", "H7"), ("rds1_H895", "H895"), ("rds1_H14", "H14"), ("rds1_H21", "H21")):
            L.append(f"| {NAME[e]} | {pt(r[e + '_delta_mean'])} ({100 * r[e + '_delta_se']:.2f}) | {100 * r[e + '_passed']:.0f}% | {pt(r[e + '_dep_err'])}, {100 * r[e + '_dep_rmse']:.2f} | {pt(r[e + '_N1_err'])}, {100 * r[e + '_N1_rmse']:.2f} | "
                     f"{r[f'n_used_{h}_dep_mean']:.0f} / {r[f'n_used_{h}_N1_mean']:.0f} | {r[e + '_dep_usable']} / {r[e + '_N1_usable']} of {r['reached']} |")
    L.append("\nGates on the records.\n")
    for g in gates:
        L.append(f"- {g}")
    L.append("\nPredictions.\n")
    L.append("| Prediction | value | band | met |"); L.append("|---|---|---|---|")
    for s in scores:
        L.append(f"| {s['pred']} | {'' if s['value'] is None else s['value']} | {s['band']} | {'not run' if s['met'] is None else ('yes' if s['met'] else 'NO')} |")
    done = [s for s in scores if s["met"] is not None]
    L.append(f"\nScored: {len(done)}; met {sum(s['met'] for s in done)}; missed {sum(not s['met'] for s in done)}; not run {len(scores) - len(done)} lines.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "out")); ap.add_argument("--tag", default="v1"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    T = {}; raw = {}
    for c in CELLS:
        p = os.path.join(a.out_dir, f"{c}.jsonl")
        if os.path.exists(p):
            raw[c] = load(p)
            if len(raw[c]) < 1000:
                print(f"note: {c} has {len(raw[c])} studies so far")
            T[c] = summarise(c, raw[c])
    for c in ("L1", "L2"):
        p = os.path.join(a.out_dir, f"gate_{c}_temp99.jsonl")
        if os.path.exists(p):
            raw[c] = load(p); T[c] = summarise(c, raw[c])
    gates = []
    if "E1" in raw and "L1" in raw:
        n, bad = same_records(raw["E1"], raw["L1"], ("dep", "N1"))
        gates.append(f"E1 against gate_L1_temp99.jsonl: {n} studies compared, both runs, five estimators; studies that differ: {bad}")
    if "K1" in raw and "L1" in raw:
        n, bad = same_records(raw["K1"], raw["L1"], ("N1",))
        gates.append(f"K1 neutral runs against gate_L1_temp99.jsonl: {n} studies compared, five estimators; studies that differ: {bad}")
    scores = score({c: T[c] for c in T if c in CELLS})
    text = render(T, gates, scores)
    if not a.dry:
        rows = [dict(T[c], cell=c) for c in ["L1", "L2"] + CELLS if c in T]
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, f"c20_phase7_table_{a.tag}.csv"), index=False)
        open(os.path.join(a.out_dir, "table_p7_output.md"), "w", encoding="utf-8").write(text)
        pd.DataFrame(scores).to_csv(os.path.join(a.out_dir, f"c20_phase7_scores_{a.tag}.csv"), index=False)
    print(text)


if __name__ == "__main__":
    main()
