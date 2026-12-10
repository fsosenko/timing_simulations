#!/usr/bin/env python3
"""score_p8.py -- reads the nine cells of phase 8 and scores predictions P8.1 to P8.14 of c20_phase8_registration_v1.md.

Written 25 November 2026, 13:58, after the archive was checked against its manifest and its gate log, and BEFORE any study
record of phase 8 was read.  The rules below were fixed at that moment.

  * Z1 to Z7: figures from read_p8.read_cell, unchanged.  Rates are per cent of the studies in which the run as made reached
    807 and the statistic could be computed; the paired loss is over the studies in which both runs reached 807.
  * U1 and U2: figures from read_p3l.summarise, called through read_p7.summarise, unchanged.  The records carry the cell names
    M1 and M2 (the cells of phase7_cells.py); the files say which is U1 and which is U2.  Every figure is over the studies in
    which both runs of the pair reached 807, as for W1, W2, M1 and M2 in phase 7.
  * A figure is scored after rounding to the digits of its band, ends included.  This is the rule of phases 3l to 7; the
    registration of phase 8 does not restate it.  The verdict on the unrounded figure is kept beside it, and every figure for
    which the two verdicts differ is flagged in the output.
  * P8.13 is scored in U1 and in U2 (as SP6 was scored in W1 and W2): six figures.
  * P8.14: "smallest RMSE of the four estimators" is read_p3l's smallest_rmse_dep (naive share, RDS-II, RDS-I, Lu's eq. 10; each
    over its usable studies).  The version on the common set of studies is kept beside it.
  * P8.6, the ratio: the rate of the pooled mean over all recruits divided by the rate of the stratified mean with day slots,
    both in Z5, unrounded.  A zero denominator counts as met.
  * The loss of P8.9 and P8.11 is minus the paired contrast (run as made minus neutral run), in points.

Usage: python3 -I score_p8.py <folder with the nine .jsonl files> <folder for the tables>
"""
import csv, json, math, os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)                                             # read_p8.py
sys.path.insert(0, os.path.join(ROOT, "..", "c20_phase5", "src"))    # read_p3l.py (md5 28edef2162924dd19873d549fe92dc90)
sys.path.insert(0, os.path.join(ROOT, "..", "c20_phase7", "code"))   # read_p7.py  (md5 606e84bb2987d30f52edc23c12b02e07)
import read_p8
import read_p7

ZCELLS = ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7"]
UFILES = {"U1": ("p8_U1_spread_n807.jsonl", "M1"), "U2": ("p8_U2_spread_n807.jsonl", "M2")}
FOUR = ["naive", "rds2", "rds1", "lu_full"]


def band(pred, what, cell, value, lo, hi, digits):
    """value in the units of the band; lo or hi may be None (one-sided)"""
    ok = value == value
    v = round(value, digits) if ok else float("nan")
    inside = lambda x: ok and (lo is None or x >= lo) and (hi is None or x <= hi)
    txt = (f"at most {hi}" if lo is None else f"at least {lo}" if hi is None else f"{lo} to {hi}")
    return dict(pred=pred, figure=what, cell=cell, value=v, unrounded=value, band=txt, met=bool(inside(v)), met_unrounded=bool(inside(value)))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    # ---------------------------------------------------------------- read
    Z = {}
    for c in ZCELLS:
        r = read_p8.read_cell(os.path.join(src, f"p8_{c}_temp99_n807.jsonl"))
        assert r["cell"] == c, (c, r["cell"])
        Z[c] = r
    U = {}
    for u, (fn, m) in UFILES.items():
        rows = read_p7.load(os.path.join(src, fn))
        assert all(o["cell"] == m for o in rows), (u, m)
        assert all(o["pop"] == "temp99_spread_v1.csv" for o in rows)
        r = read_p7.summarise(m, rows)
        r["cell"] = u; r["cell_in_records"] = m; r["desc"] = {"U1": "tenth population, growing, recruits slow, three seeds from each group",
                                                              "U2": "tenth population, growing, recruiters slow, three seeds from each group"}[u]
        U[u] = r
    # ---------------------------------------------------------------- tables
    with open(os.path.join(dst, "c20_phase8_table_v1.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(Z["Z1"].keys())); w.writeheader(); w.writerows(Z[c] for c in ZCELLS)
    keys = list(U["U1"].keys())
    with open(os.path.join(dst, "c20_phase8_seed_table_v1.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(U[u] for u in ("U1", "U2"))
    # ---------------------------------------------------------------- score
    S = []
    add = S.append
    own = {"Z1": "d1", "Z2": "d1", "Z3": "h6", "Z4": "h6"}
    for c in ("Z1", "Z2", "Z3", "Z4"):
        add(band("P8.1", f"stratified mean, {own[c]}", c, Z[c][f"strat_mean_{own[c]}"], None, 8.0, 1))
    for c in ("Z1", "Z2", "Z3", "Z4"):
        for s in ("h6", "h12", "d1", "d1s", "d2"):
            if s != own[c]:
                add(band("P8.2", f"stratified mean, {s}", c, Z[c][f"strat_mean_{s}"], None, 8.5, 1))
    for c in ("Z1", "Z2", "Z3", "Z4"):
        for s in ("h6", "d1"):
            add(band("P8.3", f"bootstrap form, {s}", c, Z[c][f"strat_mean_boot_{s}"], None, 8.5, 1))
    for c in ("Z1", "Z2", "Z3", "Z4"):
        for st, nm in (("strat_late", "late share"), ("strat_rank", "rank")):
            for s in ("h6", "d1"):
                add(band("P8.4", f"stratified {nm}, {s}", c, Z[c][f"{st}_{s}"], None, 9.0, 1))
    add(band("P8.5", "stratified mean, h6", "Z5", Z["Z5"]["strat_mean_h6"], None, 9.0, 1))
    add(band("P8.5", "stratified mean, d1", "Z5", Z["Z5"]["strat_mean_d1"], None, 9.0, 1))
    add(band("P8.5", "stratified mean, d2", "Z5", Z["Z5"]["strat_mean_d2"], None, 12.0, 1))
    add(band("P8.6", "pooled mean, all recruits", "Z5", Z["Z5"]["pooled_mean_all"], 45, None, 0))
    add(band("P8.6", "pooled mean, all recruits", "Z2", Z["Z2"]["pooled_mean_all"], 20, 40, 0))
    add(band("P8.6", "pooled mean, all recruits", "Z1", Z["Z1"]["pooled_mean_all"], None, 9, 0))
    den = Z["Z5"]["strat_mean_d1"]
    ratio = (Z["Z5"]["pooled_mean_all"] / den) if den > 0 else float("inf")
    add(band("P8.6", "pooled mean over stratified mean (d1), ratio", "Z5", ratio, 5, None, 1))
    for c in ("Z1", "Z2", "Z3", "Z4", "Z5"):
        add(band("P8.7", "within-family D5", c, Z[c]["wf_D5"], None, 8.5, 1))
    add(band("P8.8", "stratified mean, d1", "Z6", Z["Z6"]["strat_mean_d1"], 28, 46, 0))
    add(band("P8.8", "stratified mean, h6", "Z6", Z["Z6"]["strat_mean_h6"], 20, 40, 0))
    add(band("P8.8", "stratified mean, h6", "Z7", Z["Z7"]["strat_mean_h6"], 85, 96, 0))
    add(band("P8.8", "stratified mean, d1", "Z7", Z["Z7"]["strat_mean_d1"], 85, 97, 0))
    add(band("P8.9", "loss, naive share (points)", "Z6", -100 * Z["Z6"]["delta_N1"], 5.0, 6.5, 1))
    add(band("P8.9", "loss, naive share (points)", "Z7", -100 * Z["Z7"]["delta_N1"], 1.5, 2.4, 1))
    for c in ("Z1", "Z2", "Z5", "Z6"):
        add(band("P8.10", "reached 807, run as made (%)", c, 100.0 * Z[c]["reached_dep"] / Z[c]["studies"], 93, None, 0))
    for c in ("Z3", "Z4", "Z7"):
        add(band("P8.10", "reached 807, run as made (%)", c, 100.0 * Z[c]["reached_dep"] / Z[c]["studies"], 60, 80, 0))
    add(band("P8.11", "loss, naive share (points)", "U1", -100 * U["U1"]["naive_delta_mean"], 7.6, 9.2, 1))
    add(band("P8.11", "loss, naive share (points)", "U2", -100 * U["U2"]["naive_delta_mean"], 5.0, 6.4, 1))
    add(band("P8.11", "loss, Lu's estimator (points)", "U1", -100 * U["U1"]["lu_full_delta_mean"], 3.2, 4.3, 1))
    add(band("P8.11", "loss, Lu's estimator (points)", "U2", -100 * U["U2"]["lu_full_delta_mean"], 3.2, 4.3, 1))
    add(band("P8.12", "Lu's estimator, passed on (%)", "U1", 100 * U["U1"]["lu_full_passed"], 38, 51, 0))
    add(band("P8.12", "Lu's estimator, passed on (%)", "U2", 100 * U["U2"]["lu_full_passed"], 58, 72, 0))
    add(band("P8.12", "RDS-I, passed on (%)", "U1", 100 * U["U1"]["rds1_passed"], 77, 92, 0))
    add(band("P8.12", "RDS-I, passed on (%)", "U2", 100 * U["U2"]["rds1_passed"], 40, 60, 0))
    for u in ("U1", "U2"):
        for e, nm in (("naive", "naive share"), ("rds1", "RDS-I"), ("lu_full", "Lu's estimator")):
            add(band("P8.13", f"mean error with no timing difference, {nm} (points)", u, 100 * U[u][f"{e}_N1_err"], -0.4, 0.4, 1))
    for u in ("U1", "U2"):
        sm = U[u]["smallest_rmse_dep"]
        add(dict(pred="P8.14", figure="smallest RMSE under the violation is Lu's", cell=u, value=sm, unrounded=U[u]["smallest_rmse_dep_common"], band="lu_full",
                 met=bool(sm == "lu_full"), met_unrounded=bool(U[u]["smallest_rmse_dep_common"] == "lu_full")))
        add(band("P8.14", "RMSE of Lu's estimator under the violation (points)", u, 100 * U[u]["lu_full_dep_rmse"], 4.3, 5.7, 1))
    with open(os.path.join(dst, "c20_phase8_scores_v1.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(S[0].keys())); w.writeheader(); w.writerows(S)
    # ---------------------------------------------------------------- print
    print(f"{'pred':<6} {'cell':<4} {'figure':<58} {'value':>8} {'band':<12} met  (unrounded)")
    for s in S:
        v = s["value"]; vs = f"{v:8.1f}" if isinstance(v, float) else f"{v!s:>8}"
        us = f"{s['unrounded']:.4f}" if isinstance(s["unrounded"], float) else str(s["unrounded"])
        flag = "" if s["met"] == s["met_unrounded"] else "   <-- verdict depends on rounding"
        print(f"{s['pred']:<6} {s['cell']:<4} {s['figure']:<58} {vs} {s['band']:<12} {'yes' if s['met'] else 'NO '}  ({us}){flag}")
    preds = []
    for s in S:
        if s["pred"] not in preds:
            preds.append(s["pred"])
    print()
    nmet = 0
    for p in preds:
        F = [s for s in S if s["pred"] == p]; k = sum(s["met"] for s in F)
        nmet += (k == len(F))
        print(f"{p:<6} {k} of {len(F)} figures inside -> {'met' if k == len(F) else 'MISSED'}")
    print(f"\nfigures: {sum(s['met'] for s in S)} of {len(S)} inside; predictions: {nmet} of {len(preds)} met; "
          f"figures whose verdict depends on rounding: {sum(s['met'] != s['met_unrounded'] for s in S)}")


if __name__ == "__main__":
    main()
