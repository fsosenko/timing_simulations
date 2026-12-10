#!/usr/bin/env python3
"""
make_tables.py -- the 14 tables of the paper, made from the result tables in results/.

    python3 tables/make_tables.py                 writes tables_made/<table>.md and compares each with tables/expected/<table>.md
    python3 tables/make_tables.py --show "Table 3"    prints one table

This is the part of the program that built the manuscript which makes its tables, cut out of it by a script and not
rewritten: every function below is the one that put the figure into the paper.  A table is a template (at the end of
this file) in which each figure is an expression between double braces, for example {{pc(C('A1','strat_mean_all'))}}:
the column strat_mean_all of the row A1 of the result table of the stratified comparison, printed as a per cent.

The short functions that fetch a figure (first lines below) name their result table by a key:
    g      c20_phase4_grid_table_v1.csv     the first simulator's own summary of each scenario
    P3     c20_phase4_p3_table_v1.csv       pooled comparisons
    B      c20_phase4_p3b_table_v1.csv      pooled mean
    C      c20_phase4_p3c_table_v1.csv      stratified comparison, growing model
    D      c20_phase4_p3d_table_v1.csv      stratified comparison, slowing model
    E      c20_phase4_p3e_table_v1.csv      fertile recruiters
    G      c20_phase4_p3g_table_v1.csv      recruiters who differ
    S, W   c20_phase4_p3h_table_v1.csv, c20_phase4_p3i_table_v1.csv     soft close; weights
    K      c20_phase4_p3k_table_v1.csv      selection
    L      c20_phase4_p3l_table_v1.csv      the four estimators
The other result tables are named in full where they are read.  cells.csv, beside this folder, says which runs made
each row of each result table.  Some functions end in a check (assert) that guards a sentence of the paper.
"""
import csv
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")

# ------------------------------------------------------------------------------------------------ loading the result tables
OLD = dict(grid=os.path.join(RESULTS, "c20_grid_table_v2.csv"), p1c=os.path.join(RESULTS, "c20_phase1c_table_v1.csv"), p2=os.path.join(RESULTS, "c20_phase2_table_v1.csv"),
           p3=os.path.join(RESULTS, "c20_phase3_table_v1.csv"), p3b=os.path.join(RESULTS, "c20_phase3b_table_v1.csv"), p3c=os.path.join(RESULTS, "c20_phase3c_table_v1.csv"),
           p3d=os.path.join(RESULTS, "c20_phase3d_table_v1.csv"), p3e=os.path.join(RESULTS, "c20_phase3e_table_v1.csv"),
           p3f=os.path.join(RESULTS, "c20_phase3f_table_v1.csv"), p3g=os.path.join(RESULTS, "c20_phase3g_table_v1.csv"),
           p3h=os.path.join(RESULTS, "c20_phase3h_table_v1.csv"), p3i=os.path.join(RESULTS, "c20_phase3i_table_v1.csv"),
           p3j=os.path.join(RESULTS, "c20_phase3j_table_v1.csv"), p3k=os.path.join(RESULTS, "c20_phase3k_table_v1.csv"),
           p3l=os.path.join(RESULTS, "c20_phase3l_table_v1.csv"))
NEW = dict(grid=os.path.join(RESULTS, "c20_phase4_grid_table_v1.csv"), p3=os.path.join(RESULTS, "c20_phase4_p3_table_v1.csv"), p3b=os.path.join(RESULTS, "c20_phase4_p3b_table_v1.csv"),
           p3c=os.path.join(RESULTS, "c20_phase4_p3c_table_v1.csv"), p3d=os.path.join(RESULTS, "c20_phase4_p3d_table_v1.csv"), p3e=os.path.join(RESULTS, "c20_phase4_p3e_table_v1.csv"),
           p3f=os.path.join(RESULTS, "c20_phase4_p3f_table_v1.csv"), p3g=os.path.join(RESULTS, "c20_phase4_p3g_table_v1.csv"), p3h=os.path.join(RESULTS, "c20_phase4_p3h_table_v1.csv"),
           p3i=os.path.join(RESULTS, "c20_phase4_p3i_table_v1.csv"), p3k=os.path.join(RESULTS, "c20_phase4_p3k_table_v1.csv"), p3l=os.path.join(RESULTS, "c20_phase4_p3l_table_v1.csv"))


def fl(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else None


class Missing(Exception):
    pass


class Tabs:
    def __init__(self, mode):
        assert mode in ("old", "new")
        self.mode = mode
        self.bal = "temp1" if mode == "old" else "temp99"
        self.old = {k: rows(v) for k, v in OLD.items()}
        self.new = {k: rows(v) for k, v in NEW.items()} if mode == "new" else {}

    # ---- row finders -------------------------------------------------------------------------------------------
    def _src(self, ph, balanced=True):
        """rows of a phase table: the phase 4 table for balanced cells in mode new, else the old table"""
        if self.mode == "new" and balanced:
            if ph == "p3j":            # phase 4 put S7, S8 in the p3i table
                ph = "p3i"
            t = self.new.get(ph)
            if t is None:
                raise Missing(f"new table {ph}")
            return t
        t = self.old.get(ph)
        if t is None:
            raise Missing(f"old table {ph}")
        return t

    def arm(self, ph, arm, n=807, pop=None):
        """row of an arm x pop x n table (grid, p3, p3b, p3c, p3d, p3e, p3k)"""
        pop = pop or self.bal
        balanced = pop in ("temp1", "temp99")
        for r in self._src(ph, balanced):
            if r["arm"] == arm and int(fl(r["n"])) == n and r.get("pop", pop) == pop:
                if ph == "p3k" and r.get("cell", "").endswith("first 1200"):
                    continue
                return r
        raise Missing(f"{ph} {arm} {pop} n{n}")

    def cell(self, ph, cell):
        """row of a cell table (p3f, p3g, p3h, p3i, p3j, p3l); p3l in mode new is the balanced-population table"""
        for r in self._src(ph, True):
            if r["cell"] == cell:
                return r
        raise Missing(f"{ph} {cell}")

    def cell_old(self, ph, cell):
        for r in self.old[ph]:
            if r["cell"] == cell:
                return r
        raise Missing(f"old {ph} {cell}")

    def v(self, ph, key, col, n=807, pop=None):
        if ph in ("p3f", "p3g", "p3h", "p3i", "p3j", "p3l"):
            return fl(self.cell(ph, key)[col])
        return fl(self.arm(ph, key, n, pop)[col])


a = type("Mode", (), {"mode": "new"})()        # the builder had two modes; the paper is built in the mode "new"
T = Tabs(a.mode)
NEWMODE = True
MINUS, EN = "\u2212", "\u2013"

# ------------------------------------------------------------------------------------------------ the builder's functions that the tables use
MINUS, EN = "−", "–"
# ------------------------------------------------------------------------------------------------ accessors
def g(arm, col, n=807, pop=None): return T.v("grid", arm, col, n, pop)
def P3(arm, col, n=807): return T.v("p3", arm, col, n)
def B(arm, col): return T.v("p3b", arm, col)
def C(arm, col, n=807): return T.v("p3c", arm, col, n)
def D(arm, col): return T.v("p3d", arm, col)
def E(arm, col, n=807): return T.v("p3e", arm, col, n)
def G(cell, col): return T.v("p3g", cell, col)
def S(cell, col): return T.v("p3h", cell, col)
def W(cell, col):
    if a.mode == "old" and cell in ("S7", "S8"):
        return T.v("p3j", cell, col)
    return T.v("p3i", cell, col)
def K(arm, col):
    for r in T._src("p3k"):
        if r["arm"] == arm and not r.get("cell", "").endswith("first 1200"):
            return fl(r[col])
    raise Missing(f"p3k {arm}")
def L(cell, col): return T.v("p3l", cell, col)           # balanced population in mode new; 25% population in mode old
def L25(cell, col): return fl(T.cell_old("p3l", cell)[col])
LC = ["L%d" % i for i in range(1, 9)]
LREC, LRER = ["L1", "L3", "L5", "L7"], ["L2", "L4", "L6", "L8"]      # recruits slow / recruiters slow
# ------------------------------------------------------------------------------------------------ formatters
def _f(x, d):
    s = f"{abs(x):.{d}f}"
    return s, (float(s) == 0.0)
def num(x, d=1):                      # plain number, minus sign if negative
    s, z = _f(x, d); return (MINUS + s) if (x < 0 and not z) else s
def pts(x, d=1): return _f(100 * x, d)[0]             # proportion -> points, unsigned
def mpts(x, d=1): return num(100 * x, d)              # proportion -> points, with minus sign
def pc(x, d=1): return num(x, d)                      # a per cent value
def pr(x, d=0): return num(100 * x, d)                # proportion -> per cent
def rg(vals, f=pc, *args):
    vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
    lo, hi = f(min(vals), *args), f(max(vals), *args)
    return lo if lo == hi else f"{lo}{EN}{hi}"
def Lr(cells, col, fn=L): return [fn(c, col) for c in cells]
# ------------------------------------------------------------------------------------------------ table rows
def t2row(cell, label, fn=L):
    v = lambda c: fn(cell, c)
    return (f"| {label} | {v('same_group_N1_mean'):.2f} | {abs(100 * v('naive_delta_mean')):.2f} | {pr(v('rds2_passed'))}% | {pr(v('rds1_passed'))}% | "
            f"{pr(v('lu_full_passed'))}% | {100 * v('rds2_dep_rmse'):.1f} | {100 * v('rds1_dep_rmse'):.1f} | {100 * v('lu_full_dep_rmse'):.1f} |")
HC = ["H1", "H2", "H3", "H4", "H5", "H6"]
# ------------------------------------------------------------------------------------------------ derived quantities
def null_strat_cells():
    """every stratified-mean rejection rate (per cent, permutation form) in a balanced-population null cell"""
    out = [C(x, "strat_mean_all") for x in ["A1", "A2", "A3", "A4"]] + [C("A1", "strat_mean_all", 2000), D("A1", "strat_mean_all")]
    out += [G(h, "strat_mean_all") for h in HC]
    return out
MAINPOP = "balanced population" if NEWMODE else "25% population"
LPREF = ["L3", "L4", "L7", "L8"]; NULLARMS5 = ["A0", "A1", "A2", "A3", "A4"]; LAGS = ["B1", "B1b", "B1c", "B1d"]
BAL_N = "49,999" if NEWMODE else "50,000"
_LAB = [("L1", "Growing model, recruits slow"), ("L2", "Growing model, recruiters slow"), ("L3", "Growing model, recruits slow"), ("L4", "Growing model, recruiters slow"),
        ("L5", "Slowing model, recruits slow"), ("L6", "Slowing model, recruiters slow"), ("L7", "Slowing model, recruits slow"), ("L8", "Slowing model, recruiters slow")]
def _t_passed(fn, pop):
    h = (f"**The estimators under a doubled delay on the {pop} at n = 807: the loss in the naive share, the part of it each estimator passed on, and RMSE under the violation "
         f"(as Table 2 of the main text).**\n\n"
         "| Delay model, and who is slow | Same-group recruiting | Naive loss (points) | Passed on, RDS-II | Passed on, RDS-I | Passed on, Lu's | RMSE, RDS-II | RMSE, RDS-I | RMSE, Lu's |\n"
         "|----------------|--------------|------------|----------|----------|----------|---------|---------|---------|\n")
    return h + "\n".join(t2row(c, lab, fn) for c, lab in _LAB)
# Figures that depend on the phase 4 results
# and on records outside the registered readers.  Every figure is computed here from the files named; nothing is typed.
import json as _json, csv as _csv, re as _re
# ================================================================ phase 5 (registered 16 November 2026: c20_phase5_registration_v1.md;
# results: c20_phase5_results_v1.md).
_P5T = RESULTS
_p5cache = {}
def _p5(name):
    if name not in _p5cache:
        p = f"{_P5T}/{name}"
        if not os.path.exists(p):
            raise Missing(f"phase 5 table {name}")
        _p5cache[name] = list(_csv.DictReader(open(p)))
    return _p5cache[name]
def P5D(arm, pop, col):                                   # slowing model, the five cells of phase 5
    for r in _p5("c20_phase5_p3d_table_v1.csv"):
        if r["arm"] == arm and r["pop"] == pop:
            return fl(r[col])
    raise Missing(f"phase 5 p3d {arm} {pop}")
def P5B(col): return fl(_p5("c20_phase5_p3b_table_v1.csv")[0][col])       # pooled mean at x1.3, growing model
def P5C(col): return fl(_p5("c20_phase5_p3c_table_v1.csv")[0][col])       # C2 under the stratified comparison
def P5H(cell, col):                                       # S7 and S8 under the soft close
    for r in _p5("c20_phase5_p3h_table_v1.csv"):
        if r["cell"] == cell:
            return fl(r[col])
    raise Missing(f"phase 5 p3h {cell}")
def P5L(cell, rule, est, col):                            # the estimators under each closing rule, over the studies of Table 2 (phase 3l)
    for r in _p5("c20_phase5_p5lu_table_120d_v1.csv"):
        if r["cell"] == cell and r.get("rule") == rule and r.get("est") == est:
            return fl(r[col])
    raise Missing(f"phase 5 estimators {cell} {rule} {est}")
# the two soft-close cells of phase 5 join the soft-close cells of phase 4
_S_p4 = S
def S(cell, col): return P5H(cell, col) if cell in ("S7", "S8") else _S_p4(cell, col)
for _c in LC:                                             # the hard-stop figures of the phase 5 table are those of Table 2, to rounding error
    for _e in ("naive", "rds2", "rds1", "lu_full"):
        assert abs(P5L(_c, "H", _e, "delta_mean") - L(_c, _e + "_delta_mean")) < 1e-9 and abs(P5L(_c, "H", _e, "dep_rmse") - L(_c, _e + "_dep_rmse")) < 1e-9, (_c, _e)
# ---------------------------------------------------------------- Table 1: losses and neutral-clock shares by population
def _grid_old(arm, pop, col):                             # growing model, phases 1 and 1c
    for p in (os.path.join(RESULTS, "c20_phase1c_table_v1.csv"), os.path.join(RESULTS, "c20_grid_table_v2.csv")):
        for r in _csv.DictReader(open(p)):
            if r["arm"] == arm and r["pop"] == pop and int(float(r["n"])) == 807:
                return fl(r[col])
    raise Missing(f"growing model {arm} {pop}")
def grow_loss(pop): return _grid_old("B1c", pop, "dN1_naive")
def grow_neutral(pop): return _grid_old("B1c", pop, "truth") + _grid_old("B1c", pop, "err_naive") - _grid_old("B1c", pop, "dN1_naive")
def _slow_old(pop, what):
    if pop == "temp95":                                   # phase 3d on the 3% population with few cross-group ties
        for r in _csv.DictReader(open(os.path.join(RESULTS, "c20_phase3d_table_v1.csv"))):
            if r["arm"] == "B1c" and r["pop"] == "temp95":
                return fl(r["delta_N1_mean"] if what == "loss" else r["share_N1_mean"])
    if pop == "temp76":                                   # cell L5 of phase 3l on the 25% population
        r = T.cell_old("p3l", "L5")
        return fl(r["naive_delta_mean"]) if what == "loss" else fl(r["truth"]) + fl(r["naive_N1_err"])
    raise Missing(f"slowing model {pop}")
def slow_loss(pop): return P5D("B1c", pop, "delta_N1_mean") if pop in ("temp75", "temp73", "temp72", "temp96") else _slow_old(pop, "loss")
def slow_neutral(pop): return P5D("B1c", pop, "share_N1_mean") if pop in ("temp75", "temp73", "temp72", "temp96") else _slow_old(pop, "neutral")
def t1one(pop): return f"{mpts(grow_loss(pop))} (of {pts(grow_neutral(pop))}) | {mpts(slow_loss(pop))} (of {pts(slow_neutral(pop))})"
def t1two(p1, p2):
    return (f"{mpts(grow_loss(p1))} / {mpts(grow_loss(p2))} (of {pts(grow_neutral(p1))} / {pts(grow_neutral(p2))}) | "
            f"{mpts(slow_loss(p1))} / {mpts(slow_loss(p2))} (of {pts(slow_neutral(p1))} / {pts(slow_neutral(p2))})")
# ---------------------------------------------------------------- the estimators on soft-closed studies (Section 7.3, Appendix I.3)
_LLAB = {"L1": "Growing model, recruits slow", "L2": "Growing model, recruiters slow", "L3": "Growing model, recruits slow", "L4": "Growing model, recruiters slow",
         "L5": "Slowing model, recruits slow", "L6": "Slowing model, recruiters slow", "L7": "Slowing model, recruits slow", "L8": "Slowing model, recruiters slow"}
def i3_rem(cell, est):
    if est == "rds1" and cell in LRER:
        return "—"
    return f"{pr(P5L(cell, 'O', est, 'removed'))} ({pr(P5L(cell, 'O', est, 'removed_lo'))} to {pr(P5L(cell, 'O', est, 'removed_hi'))})"
def i3_rmse_row(cell):
    r = lambda e: f"{100 * P5L(cell, 'H', e, 'dep_rmse'):.1f} / {100 * P5L(cell, 'O', e, 'dep_rmse'):.1f}"
    return (f"| {_LLAB[cell]}, {L(cell, 'same_group_N1_mean'):.2f} | {i3_rem(cell, 'naive')} | {i3_rem(cell, 'rds1')} | {i3_rem(cell, 'lu_full')} | "
            f"{r('rds2')} | {r('rds1')} | {r('lu_full')} |")
def i3_rds2_gap(): return max(abs(P5L(c, r, "rds2", "delta_mean") - P5L(c, r, "naive", "delta_mean")) for c in LC for r in ("H", "O", "Ua"))
def i3_ua_gap(est="lu_full"): return max(abs(P5L(c, "Ua", est, "delta_mean") - P5L(c, "O", est, "delta_mean")) for c in LC)
# ================================================================ phase 6 (registered 16 November 2026: c20_phase6_registration_v1.md;
# results: c20_phase6_results_v1.md).
_p6cache = {}
def _p6tab():
    if "t" not in _p6cache:
        p = f"{_P5T}/c20_phase6_table_v1.csv"
        if not os.path.exists(p):
            raise Missing("phase 6 table")
        _p6cache["t"] = {(r["cell"], r["weighting"], r["est"]): r for r in _csv.DictReader(open(p)) if r.get("weighting")}
    return _p6cache["t"]
def P6(cell, w, est, col):                                # cell S1...S9, weighting H or one of the eight, estimate naive, rds2, rds1, lu, rds1_t
    r = _p6tab().get((cell, w, est))
    if r is None or r.get(col) in (None, ""):
        raise Missing(f"phase 6 {cell} {w} {est} {col}")
    return fl(r[col])
P6C = ["S1", "S7", "S2", "S3", "S4", "S8", "S9", "S5"]                       # the eight cells of Table 2, in its order
_TWIN = {"S1": "L1", "S7": "L2", "S2": "L3", "S3": "L4", "S4": "L5", "S8": "L6", "S9": "L7", "S5": "L8"}
W8N = [f"{k}_{v}_{mo}" for mo in ("R", "P") for v in ("true", "est") for k in ("F", "C")]
# ---- the new cell S9 joins the weights cells of phases 3i, 3j and 4 (naive share and RDS-II), and gets a soft-close row from phase 5
_W_p4 = W
_P6WHAT = {"removed": ("naive", "removed"), "delta_mean": ("naive", "loss"), "delta_rds2_mean": ("rds2", "loss"), "null_sd": ("naive", "null_sd"),
           "null_mean": ("naive", "null_mean"), "sd_ratio": ("naive", "sd_ratio"), "share_sd": ("naive", "dep_sd")}
def _w6(cell, col):
    """a column of the phase 4 weights table, read from the phase 6 table"""
    if col == "H_delta_mean": return P6(cell, "H", "naive", "loss")
    if col == "H_delta_rds2_mean": return P6(cell, "H", "rds2", "loss")
    for w in W8N:
        if col.startswith(w + "_") and col[len(w) + 1:] in _P6WHAT:
            e, c = _P6WHAT[col[len(w) + 1:]]
            return P6(cell, w, e, c)
    raise Missing(f"phase 6 has no column {col} for {cell}")
def W(cell, col): return _w6(cell, col) if cell == "S9" else _W_p4(cell, col)
for _c in ["S1", "S7", "S2", "S3", "S4", "S8", "S5"]:      # where both tables hold a cell they agree (the phase 6 gates compared the weights study by study)
    for _col in ["H_delta_mean", "H_delta_rds2_mean"] + [f"{w}_{k}" for w in W8N for k in _P6WHAT]:
        assert abs(_w6(_c, _col) - _W_p4(_c, _col)) < 1e-9, (_c, _col, _w6(_c, _col), _W_p4(_c, _col))
_S_p5 = S
_S9MAP = {"same_group_share_mean": "same_group_share_dep", "H_delta_mean": "H_delta_mean", "O_delta_mean": "O_delta_mean", "O_removed": "O_removed", "O_repair_mean": "O_repair_mean"}
def _s9(col):
    p = f"{_P5T}/c20_phase6_s9_softclose_v1.csv"
    if not os.path.exists(p) or col not in _S9MAP:
        raise Missing(f"soft-close figures of S9: {col}")
    return fl(list(_csv.DictReader(open(p)))[0][_S9MAP[col]])
def S(cell, col): return _s9(col) if cell == "S9" else _S_p5(cell, col)
# ---------------------------------------------------------------- the weights on RDS-I and on Lu's estimator (Section 7.3, Appendix I.4)
_L6 = {c: _LLAB[_TWIN[c]] for c in P6C}
def p6lab(c): return f"{_L6[c]}, {L(_TWIN[c], 'same_group_N1_mean'):.2f}"
for _c in P6C:                                             # the unweighted figures of phase 6 against Table 2: the same scenarios, on the first 600 studies
    assert abs(P6(_c, "H", "rds1", "loss") - L(_TWIN[_c], "rds1_delta_mean")) < 0.004, (_c, P6(_c, "H", "rds1", "loss"), L(_TWIN[_c], "rds1_delta_mean"))
    assert abs(P6(_c, "H", "lu", "loss") - L(_TWIN[_c], "lu_full_delta_mean")) < 0.002, _c
def i4_rmse_row(c):
    r = lambda w: f"{100 * P6(c, w, 'rds2', 'dep_rmse'):.1f} / {100 * P6(c, w, 'rds1', 'dep_rmse'):.1f}"
    return f"| {p6lab(c)} | " + " | ".join(r(w) for w in ["H", "F_est_R", "C_est_R", "F_true_R", "C_true_R"]) + f" | {num(P6(c, 'F_est_R', 'rds1', 'sd_ratio'), 2)} / {num(P6(c, 'C_est_R', 'rds1', 'sd_ratio'), 2)} |"
# ================================================================ phase 7 (registered 23 November 2026: c20_phase7_registration_v1.md, with
# amendments 1 to 3; results: c20_phase7_results_v1.md).  The two tables are copies of the files of those names delivered with the results.
# The figure helpers below are named p7... because this file has its own pts, pc, W, S and L, with other meanings.
P7TAB = "c20_phase7_table_v1.csv"; P7SCORES = "c20_phase7_scores_v1.csv"
_p7cache = {}
def _p7tab():
    if "t" not in _p7cache:
        p = f"{_P5T}/{P7TAB}"
        if not os.path.exists(p):
            raise Missing("phase 7 table")
        _p7cache["t"] = {r["cell"]: r for r in _csv.DictReader(open(p))}
    return _p7cache["t"]
def p7v(c, k):                                            # cell W1, W2, W5, W6, K1, K5, M1, M2, E1, and the gate cells L1 and L2
    r = _p7tab().get(c)
    if r is None or r.get(k) in (None, ""):
        raise Missing(f"phase 7 {c} {k}")
    return fl(r[k])
def p7mi(s): return s.replace("-", MINUS)
def p7pts(c, k, d=2):                                     # signed points
    x = round(100 * p7v(c, k), d)
    return f"{0:.{d}f}" if x == 0 else p7mi(f"{x:+.{d}f}")
def p7up(c, k, d=1): return f"{abs(round(100 * p7v(c, k), d)):.{d}f}"      # unsigned points
def p7pc(c, k, d=0): return p7mi(f"{round(100 * p7v(c, k), d):.{d}f}")     # per cent
def p7n(c, k, d=0): return f"{p7v(c, k):,.{d}f}"
def p7loss(c, e): return f"{p7pts(c, e + '_delta_mean')} ({100 * p7v(c, e + '_delta_se'):.2f})"
def p7acc(c, e, run): return f"{p7pts(c, f'{e}_{run}_err')}, {p7up(c, f'{e}_{run}_rmse', 2)}"
P7K = ["K1", "K5"]                                        # the slow half of group A, growing and slowing model
# ---- table rows
def p7_h3_row(t, lab):
    """Table H3: rejection rates of one comparison (AB, inA, inB), mean / late share / rank, in K1 and K5 with neutral clocks and with the slow half"""
    return f"| {lab} | " + " | ".join(" / ".join(p7pc(c, f"{t}_{run}_{s}_reject", 1) for s in ("strat_mean", "strat_late", "strat_rank")) for c in P7K for run in ("N1", "dep")) + " |"
def p7_g5_passed_row(c, lab):
    return (f"| {lab} | {p7v(c, 'same_group_N1_mean'):.2f} | {p7up(c, 'naive_delta_mean', 2)} | {p7pc(c, 'rds2_passed')}% | {p7pc(c, 'rds1_passed')}% | {p7pc(c, 'lu_full_passed')}% | "
            f"{p7up(c, 'rds2_dep_rmse')} | {p7up(c, 'rds1_dep_rmse')} | {p7up(c, 'lu_full_dep_rmse')} |")
def p7_g5_k_row(c, lab):
    return (f"| {lab} | {p7n(c, 'reached')} | {p7loss(c, 'naive')} | {p7loss(c, 'rds2')} | {p7loss(c, 'rds1')} | {p7loss(c, 'lu_full')} | {p7pc(c, 'rds1_passed')}% | {p7pc(c, 'lu_full_passed')}% | "
            f"{p7up(c, 'rds2_dep_rmse')} | {p7up(c, 'rds1_dep_rmse')} | {p7up(c, 'lu_full_dep_rmse')} |")
def p7_g5_m_row(c, lab):
    return (f"| {lab} | {p7n(c, 'reached')} | {p7loss(c, 'naive')} | {p7loss(c, 'rds1')} | {p7loss(c, 'lu_full')} | {p7pc(c, 'rds1_passed')}% / {p7pc(c, 'lu_full_passed')}% | "
            f"{p7acc(c, 'naive', 'N1')} | {p7acc(c, 'rds1', 'N1')} | {p7acc(c, 'lu_full', 'N1')} | {p7up(c, 'naive_dep_rmse')} / {p7up(c, 'rds1_dep_rmse')} / {p7up(c, 'lu_full_dep_rmse')} |")
# ================================================================ intervals for the rejection rates of the cells with no timing difference
import math as _math
def _wilson(pct, n, z=1.96):
    """Wilson 95% interval, in per cent, for a rejection rate given in per cent over n studies"""
    p = pct / 100.0
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * _math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d
def _null_cells_n():
    """(label, rate in per cent, studies) for the null cells of null_strat_cells(), in the same order"""
    out = [(x, C(x, "strat_mean_all"), C(x, "strat_mean_all_n")) for x in ["A1", "A2", "A3", "A4"]]
    out += [("A1 at 2,000", C("A1", "strat_mean_all", 2000), C("A1", "strat_mean_all_n", 2000)), ("A1, slowing model", D("A1", "strat_mean_all"), D("A1", "strat_mean_all_n"))]
    out += [(h, G(h, "strat_mean_all"), G(h, "strat_mean_all_n")) for h in HC]
    assert [r for _, r, _ in out] == null_strat_cells(), "the null cells of Section 6.1 have changed"
    return out
def s61_wilson():
    """Section 6.1: how many null cells have a 95% Monte Carlo interval that includes 5%, and the one that does not"""
    cells = [(lab, r, int(round(n))) + _wilson(r, int(round(n))) for lab, r, n in _null_cells_n()]
    out_ = [c for c in cells if not (c[3] <= 5.0 <= c[4])]
    assert len(cells) == 12 and len(out_) == 1 and out_[0][0] == "H3", ("rewrite the sentence on intervals in Section 6.1", out_)
    lab, r, n, lo, hi = out_[0]
    assert r == max(null_strat_cells())
    return (f" In eleven of the twelve null cells the 95% Monte Carlo interval of the rate includes 5%. In the twelfth the rate was {pc(r)}% (interval "
            f"{pc(lo)}–{pc(hi)}%), so there the test rejected a little too often.")
def _cells(row):
    return [c.strip() for c in row.strip().strip("|").split("|")]
def _split_row(row, ncols, keep):
    x = _cells(row)
    assert len(x) == ncols, (ncols, x)
    return "| " + " | ".join(x[i] for i in keep) + " |"
def p7_g5_m_row_a(c, lab): return _split_row(p7_g5_m_row(c, lab), 10, [0, 1, 2, 3, 4, 5])
# ================================================================ phase 8 (registered 24 November 2026: c20_phase8_registration_v1.md, no amendment;
# results: c20_phase8_results_v1.md, 25 November 2026).  The three tables are copies of the files of those names delivered with the results:
# Z1 to Z7 from read_p8.py, U1 and U2 from read_p3l.py through read_p7.py (the columns of the phase 7 table), the scores from score_p8.py.
P8TAB = "c20_phase8_table_v1.csv"; P8SEED = "c20_phase8_seed_table_v1.csv"; P8SCORES = "c20_phase8_scores_v1.csv"
_p8cache = {}
def _p8(name):
    if name not in _p8cache:
        p = f"{_P5T}/{name}"
        if not os.path.exists(p):
            raise Missing("phase 8 table " + name)
        _p8cache[name] = {r["cell"]: r for r in _csv.DictReader(open(p))}
    return _p8cache[name]
_p7v_tab = p7v
def p7v(c, k):                                            # U1 and U2 have the columns of the phase 7 table, so the p7 helpers serve them too
    if c in ("U1", "U2"):
        r = _p8(P8SEED).get(c)
        if r is None or r.get(k) in (None, ""):
            raise Missing(f"phase 8 {c} {k}")
        return fl(r[k])
    return _p7v_tab(c, k)
# ================================================================ tables of the appendices.  These functions type no figure.
def v28_null_table():
    """Table G1: the twelve null cells of Section 6.1 -- the rate of the stratified mean by permutation, its Wilson 95% interval and, where it was run,
    the rate of the recruiter-cluster bootstrap form.  The cells and their order are those of _null_cells_n(); s61_wilson() checks the count of intervals."""
    cs = _null_cells_n()
    assert [c[0] for c in cs] == ["A1", "A2", "A3", "A4", "A1 at 2,000", "A1, slowing model"] + HC, [c[0] for c in cs]
    s61_wilson()
    labs = ["The main null scenario", "Low-degree recruiters slower", "Cross-group ties slower for everyone", "Later recruiters slower", "The main null scenario, n = 2,000",
            "The main null scenario"]
    info = [(l, m, s, None) for l, m, s in zip(labs, ["Growing"] * 5 + ["Slowing"], ["Day"] * 5 + ["Six hours"])]
    pref = {"1": "Random choice of contacts", "3": "Threefold preference", "20": "Twenty-fold preference"}
    sig = []
    for h in HC:
        m = _re.fullmatch(r"([CD]), psi (\d+), sigma_r ([\d.]+)", T.cell("p3g", h)["setting"])
        assert m, (h, T.cell("p3g", h)["setting"])
        sig.append(m.group(3))
        extra = "" if m.group(3) == "0.5" else f", σ_r {m.group(3)}"
        info.append((f"{pref[m.group(2)]} (same-group recruiting {G(h, 'same_group_share_mean'):.2f}){extra}", {"C": "Growing", "D": "Slowing"}[m.group(1)], "Six hours", h))
        assert int(round(G(h, "strat_mean_boot_all_n"))) == int(round(G(h, "strat_mean_all_n"))), h
    assert sig == ["0.5"] * 5 + ["1.0"], sig
    out = []; outside = 0
    for k, ((lab, model, slot, h), (_, r, n)) in enumerate(zip(info, cs)):
        if k == 0:
            out.append("| *Random choice of contacts; recruiters differ on the handover, if at all* | | | | |")
        if k == 6:
            out.append(f"| *Recruiters differ on the whole delay (σ_r {sig[0]} unless stated)* | | | | |")
        n = int(round(n)); lo, hi = _wilson(r, n)
        outside += not (lo <= 5.0 <= hi)
        boot = pc(G(h, "strat_mean_boot_all")) if h else "not run"
        out.append(f"| {lab} | {model}, {slot.lower()} | {n:,} | {pc(r)} ({pc(lo)}–{pc(hi)}) | {boot} |")
    assert len(out) == 14 and outside == 1, outside
    return "\n".join(out)
def v28_t_passed_25():
    """Table F1: Table 2 on the 25% population (the table of _t_passed, with its number)"""
    s = _t_passed(L25, "25% population"); a = "**The estimators under a doubled delay on the 25% population"
    assert s.startswith(a), s[:80]
    return "**Table F1. " + s[2:]
def v28_k_row(c, lab):
    """Table F3: the slow half of group A -- the paired loss of the naive share, the parts passed on and the RMSE (cells of p7_g5_k_row)"""
    return _split_row(p7_g5_k_row(c, lab), 11, [0, 2, 6, 7, 8, 9, 10])
# ================================================================ the reading of stored studies
# The reading (read_lu_full_v1.py, run on the cluster on 3 December; registration c20_lu_full_reading_registration_v1.md) gives, for eleven cells of the
# first simulator at n = 807 under the growing model, every figure on two bases: "a", all pairs, as the first simulator's tables; "b", the pairs in which
# both runs reached 807, which is what the caption of Table 1 and Appendix B state.  The paper prints basis b.
V31TAB = "c20_lu_full_reading_table_v1.csv"; V31POPS = "c20_lu_full_reading_pops_v1.csv"
# ================================================================ the reading of stored studies
# The reading (read_lu_full_v1.py, run on the cluster on 3 December; registration c20_lu_full_reading_registration_v1.md) gives, for eleven cells of the
# first simulator at n = 807 under the growing model, every figure on two bases: "a", all pairs, as the first simulator's tables; "b", the pairs in which
# both runs reached 807, which is what the caption of Table 1 and Appendix B state.  The paper prints basis b.
V31TAB = "c20_lu_full_reading_table_v1.csv"; V31POPS = "c20_lu_full_reading_pops_v1.csv"
_v31cache = {}
_V31_SEVEN = ("temp99", "temp76", "temp75", "temp73", "temp72", "temp96", "temp95")       # balanced, 25%, 10%, 5% mixed, 5% few, 3% mixed, 3% few
_V31_BAL = ("B1", "B1b", "B1c", "B1d", "B6b")                                             # response time x1.3, x1.6, x2, x3; late share
def _v31tab():
    if "t" not in _v31cache:
        p, q = f"{_P5T}/{V31TAB}", f"{_P5T}/{V31POPS}"
        if not (os.path.exists(p) and os.path.exists(q)):
            raise Missing("the reading of the stored studies")
        _v31cache["t"] = {(r["arm"], r["pop"], r["basis"]): r for r in _csv.DictReader(open(p))}
        _v31cache["p"] = {r["pop"]: r for r in _csv.DictReader(open(q))}
    return _v31cache["t"]
def v31r(arm, pop, col, basis="b"):
    r = _v31tab().get((arm, pop, basis))
    if r is None or r.get(col) in (None, ""):
        raise Missing(f"reading {arm} {pop} {basis} {col}")
    return fl(r[col])
def v31_grow(arm):
    """Table 1 and Sections 5.1, 6.2 and 6.4: the paired loss of the naive share on the balanced population under the growing model, over the pairs in which
    both runs reached 807"""
    assert arm in _V31_BAL, arm
    return v31r(arm, "temp99", "naive_delta")
def grow_loss(pop): return v31r("B1c", pop, "naive_delta")                 # the six other populations of Table 1
def grow_neutral(pop): return v31r("B1c", pop, "naive_n1_mean")            # group A's share of the sample under neutral clocks, the same pairs
def v31_N(pop):
    _v31tab()
    return f"{int(_v31cache['p'][pop]['N']):,}"
def v31_guard_pops():
    """Table C1: the four sizes recorded before the reading are the ones it found, and group A has its planned share in every population"""
    _v31tab(); p = _v31cache["p"]
    assert [v31_N(x) for x in ("temp99", "temp76", "temp96", "temp95")] == [BAL_N, "49,998", "49,995", "49,993"], "a typed N of Table C1 is not the one read"
    for x, share in zip(_V31_SEVEN, (0.50, 0.25, 0.10, 0.05, 0.05, 0.03, 0.03)):
        assert abs(int(p[x]["group_A"]) / int(p[x]["N"]) - share) < 0.0005, x
        assert 49990 <= int(p[x]["N"]) <= 49999, x                          # "N falls just short of 50,000"
def v31_guard_table1():
    """Table 1, growing model.  (1) Every file of the reading had the md5 of its manifest and gave back the first simulator's table.  (2) On basis a the
    reading is that table.  (3) The pairs that stopped short lose nothing, in both runs together, so basis b is basis a over fewer
    pairs.  (4) Each share under neutral clocks is below the group's share of the population, as the note of the table says."""
    t = _v31tab()
    assert len(t) == 22 and all(r["md5_ok"] == "1" and r["gate_ok"] == "1" and r["n"] == "807" for r in t.values())
    for arm in _V31_BAL:
        assert abs(v31r(arm, "temp99", "naive_delta", "a") - g(arm, "dN1_naive")) < 0.5e-4 + 1e-9, arm
    for pop in _V31_SEVEN[1:]:
        assert abs(v31r("B1c", pop, "naive_delta", "a") - _grid_old("B1c", pop, "dN1_naive")) < 0.5e-4 + 1e-9, pop
        assert grow_neutral(pop) < v31r("B1c", pop, "truth"), pop
    for (arm, pop, b), r in t.items():
        if b != "a":
            continue
        s = int(r["short_both"])
        assert s == int(r["short_dep"]) == int(r["short_n1"]) == int(r["short_either"]) and fl(r["short_delta_naive"]) == 0.0, (arm, pop)
        assert int(t[(arm, pop, "b")]["studies"]) == int(r["studies"]) - s == 1000 - s, (arm, pop)
        assert abs(v31r(arm, pop, "naive_delta", "b") / v31r(arm, pop, "naive_delta", "a") - 1000 / (1000 - s)) < 1e-9, (arm, pop)
V32TAB = "c20_reached_reading_table_v1.csv"                        # the second reading of the stored studies (read_reached_v1.py on the cluster, 3 December 2026)
_v32cache = {}
def _v32tab():
    if "t" not in _v32cache:
        p = f"{_P5T}/{V32TAB}"
        if not os.path.exists(p):
            raise Missing("the second reading of the stored studies")
        _v32cache["t"] = {(r["arm"], int(r["n"])): r for r in _csv.DictReader(open(p))}
    return _v32cache["t"]
def v32r(arm, col, n=807):
    r = _v32tab().get((arm, n))
    if r is None or r.get(col) in (None, ""):
        raise Missing(f"second reading {arm} {n} {col}")
    return fl(r[col])
_V32_T4 = ("A1", "C1", "C2", "C5", "C3")                           # the five rows of Table 4 that come from the first simulator, in the order of the table
def v32_t4(arm):
    """Table 4, last column: how far the naive share is below the truth (a proportion), over the studies whose own run reached 807"""
    return -v32r(arm, "reached_err")
def v32_t4_reached():
    """note of Table 4: how many of the 1,000 studies of a row reached 807"""
    low = int(v32r("C3", "reached_studies")); rest = [int(v32r(x, "reached_studies")) for x in _V32_T4 if x != "C3"] + [int(E("F2", "reached"))]
    assert low < 900 < min(rest) and max(rest) < 1000
    return f"{low} under lower uptake, and {min(rest)}{EN}{max(rest)} in the other rows"
def v32_guard_table4():
    """Table 4, last column.  Every file of the second reading has the manifest's md5 and gave back the stored table; the figure over all 1,000 studies
    is the stored one, and the figure over the studies that reached 807 is smaller; the studies that reached 807 and the short ones add up to 1,000 and
    the short ones are as many as the stored table counts; the row with no selection is the neutral-clock run behind Table 1 (first reading); in the
    four rows with no difference in uptake the two runs of every pair are the same run; the largest of the three figures of the sentence of Section 6.6
    is the twenty-fold preference's; the sixth row counts the studies that reached 807 already."""
    for x in _V32_T4:
        assert int(v32r(x, "gate_ok")) == 1 and int(v32r(x, "md5_ok")) == 1 and int(v32r(x, "over_target")) == 0, x
        assert int(v32r(x, "reached_studies")) + int(v32r(x, "short_studies")) == 1000 == int(v32r(x, "studies")), x
        assert int(v32r(x, "short_studies")) == int(g(x, "short")), x
        assert abs(v32r(x, "all_err") - g(x, "err_naive")) < 0.5e-4 + 1e-6, x
        assert 0 < v32_t4(x) < abs(g(x, "err_naive")), x
    assert abs(v32r("A1", "reached_err") - v31r("B1c", "temp99", "naive_n1_err")) < 1e-12
    assert all(int(v32r(x, "identical")) == 1000 for x in ("A1", "C1", "C2", "C5")) and int(v32r("C3", "identical")) < 50
    assert max(v32_t4(x) for x in ("C1", "C5", "C3")) == v32_t4("C5")
    assert int(E("F2", "reached")) == int(E("F2", "strat_mean_all_n")) == int(E("F2", "strat_late_all_n"))
_V32_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
def _v32_t3_cells():
    """(studies with the statistic, studies of the cell that died out before 807) for every growing-model entry of Table 3"""
    out = []
    for x in ("A1", "B1", "B1c", "B1d", "B6b"):
        s = int(g(x, "short"))
        out += [(int(C(x, "strat_mean_all_n")), s), (int(C(x, "strat_late_all_n")), s), (int(P3(x, "pooled_win_n")), s)]
        out.append((int(P5B("mean_win_n")) if x == "B1" else int(B(x, "mean_win_n")), s))
    for x in list(NULLARMS5) + ["B1", "B1c", "B1d", "B6b"]:
        out.append((int(g(x, "D5_n")), int(g(x, "short"))))
    return out
def v32_t3_basis():
    """note of Table 3: which studies the growing-model rates count.  What is stored is the number of studies with each statistic and the number that
    reached 807; every rate therefore counts at least (studies with the statistic) - (studies that reached 807) studies that died out."""
    cells = _v32_t3_cells()
    n = [k for k, _ in cells]; short = sorted(set(s for _, s in cells)); least = [k - (1000 - s) for k, s in cells]
    assert len(cells) == 29 and len(short) == 1 and 0 < min(least) <= max(least) <= short[0]
    reached = 1000 - short[0]
    assert reached == int(v32r("A1", "reached_studies"))
    return (f"All growing-model rates are over the {min(n)}{EN}{max(n)} studies in 1,000 in which the statistic could be computed. Only {reached} reached 807, so each rate "
            f"counts at least {_V32_WORDS[min(least)]} studies that died out early.")
# ---- the tables of the main text
def chk(fn, *args):
    """run a wording guard (its assertions) and add nothing to the text"""
    fn(*args)
    return ""
def t4row(label, mean, late, err):
    return f"| {label} | {pc(mean)} | {pc(late)} | {pts(err)} |"
_SGMAP = {"S7": "S1", "S8": "S4"}                     # S7 and S8 have the contact choice of S1 and S4 (random choice of contacts)
def t5row(cell, model, who):
    """Table 5: the soft close only -- loss, points recovered within 21 days, share of the loss"""
    sgr = num(S(_SGMAP.get(cell, cell), "same_group_share_mean"), 2)
    assert abs(S(cell, "H_delta_mean") - W(cell, "H_delta_mean")) < 1e-9, cell          # the soft-close cells and the weights cells are the same studies
    assert abs(S(cell, "O_repair_mean") / abs(S(cell, "H_delta_mean")) - S(cell, "O_removed")) < 0.02, cell
    return f"| {model}, {who} | {sgr} | {pts(S(cell, 'H_delta_mean'))} | {pts(S(cell, 'O_repair_mean'))} | {pr(S(cell, 'O_removed'))}% |"


# ------------------------------------------------------------------------------------------------ the templates of the 14 tables
TABLES = [
 [
  "Table 1",
  [
   "**Table 1. The cost of a timing difference: Δ, in percentage points of group A's share, mean over studies of 807.**",
   "| Scenario | Δ, growing model | Δ, slowing model |\n|------------------------------------------------|-------------|-------------|\n| *Balanced population* | | |\n| Group A's response time ×1.3 | {{mpts(v31_grow('B1'))}} | {{mpts(D('B1','delta_N1_mean'))}} |\n| Response time ×1.6 | {{mpts(v31_grow('B1b'))}} | {{mpts(P5D('B1b','temp99','delta_N1_mean'))}} |\n| Response time ×2 | {{mpts(v31_grow('B1c'))}} | {{mpts(D('B1c','delta_N1_mean'))}} |\n| Response time ×3 | {{mpts(v31_grow('B1d'))}} | {{mpts(D('B1d','delta_N1_mean'))}} |\n| Share of group A who respond late (after more than a day) raised by 20 points | {{mpts(v31_grow('B6b'))}} | {{mpts(D('B6c','delta_N1_mean'))}} |\n| Response time ×2, where recruiters prefer their own group threefold (same-group recruiting {{num(G('Y1','same_group_share_mean'),2)}}) | {{mpts(G('Y1','delta_N1_mean'))}} (of {{pts(G('Y1','share_N1_mean'))}}) | {{mpts(L('L7','naive_delta_mean'))}} (of {{pts(L('L7','truth') + L('L7','naive_N1_err'))}}) |\n| Every recruit of a group A recruiter twice as slow, whatever the recruit's group, with the same threefold preference | {{mpts(G('V1','delta_N1_mean'))}} | {{mpts(G('V2','delta_N1_mean'))}} |\n| *Group A a minority, response time ×2* | | |\n| 25% of the population | {{t1one('temp76')}} |\n| 10% of the population | {{t1one('temp75')}} |\n| 5% of the population (ties crossing 40% / 15%) | {{t1two('temp73','temp72')}} |\n| 3% of the population (ties crossing 40% / 15%) | {{t1two('temp96','temp95')}} |{{chk(v31_guard_table1)}}",
   "*Notes: A minus sign means that group A lost its share. \"(of {{pts(G('Y1','share_N1_mean'))}})\" and the like give group A's share of the sample under neutral clocks. That share is below the group's share of the population, because all six seeds come from group B. In the two rows with a threefold preference, recruiters also differ from one another in speed (σ_r = 0.5; Appendix D). The figures at ×2 differ a little between sets of runs.*"
  ]
 ],
 [
  "Table 2",
  [
   "**Table 2. The estimators under a doubled delay on the {{MAINPOP}} at n = 807: the loss in the naive share, the part of it each estimator passed on, and RMSE under the violation.**",
   "| Delay model, and who is slow | Same-group recruiting | Naive loss (points) | Passed on, RDS-II | Passed on, RDS-I | Passed on, Lu's | RMSE, RDS-II | RMSE, RDS-I | RMSE, Lu's |\n|----------------|--------------|------------|----------|----------|----------|---------|---------|---------|\n{{t2row('L1','Growing model, recruits slow')}}\n{{t2row('L2','Growing model, recruiters slow')}}\n{{t2row('L3','Growing model, recruits slow')}}\n{{t2row('L4','Growing model, recruiters slow')}}\n{{t2row('L5','Slowing model, recruits slow')}}\n{{t2row('L6','Slowing model, recruiters slow')}}\n{{t2row('L7','Slowing model, recruits slow')}}\n{{t2row('L8','Slowing model, recruiters slow')}}",
   "*Notes: 1,000 paired studies per cell; figures are over the studies in which both runs reached 807 (Appendix B). \"Recruits slow\": group A's response time doubled. \"Recruiters slow\": the whole delay of every recruit of a group A recruiter doubled. \"Passed on\": the estimator's mean paired loss as a share of the naive share's; its standard error is at most {{pts(max(Lr(LC,'rds2_passed_se')))}} points for RDS-II, {{pts(max(Lr(LC,'rds1_passed_se')))}} for RDS-I and {{pts(max(Lr(LC,'lu_full_passed_se')))}} for Lu's estimator. RMSE is the root mean squared error, in points. \"Lu's\" is Lu's estimator (Lu 2013, equation 10) from the true composition of contacts.*"
  ]
 ],
 [
  "Table 3",
  [
   "**Table 3. Rejection rates at the 5% level (per cent) on the balanced population at n = 807.**",
   "| Statistic | No timing difference | Response time ×1.3 | ×2 | ×3 | Late share raised by 20 points |\n|--------------------------------|------------|-----------|-------|-------|--------------|\n| *Growing model* | | | | | |\n| Stratified mean | {{pc(C('A1','strat_mean_all'))}} | {{pc(C('B1','strat_mean_all'))}} | {{pc(C('B1c','strat_mean_all'))}} | {{pc(C('B1d','strat_mean_all'))}} | {{pc(C('B6b','strat_mean_all'))}} |\n| Stratified late share | {{pc(C('A1','strat_late_all'))}} | {{pc(C('B1','strat_late_all'))}} | {{pc(C('B1c','strat_late_all'))}} | {{pc(C('B1d','strat_late_all'))}} | {{pc(C('B6b','strat_late_all'))}} |\n| Pooled median, followed recruiters | {{pr(P3('A1','pooled_win'),1)}} | {{pr(P3('B1','pooled_win'),1)}} | {{pr(P3('B1c','pooled_win'),1)}} | {{pr(P3('B1d','pooled_win'),1)}} | {{pr(P3('B6b','pooled_win'),1)}} |\n| Pooled mean, followed recruiters (not correctly sized) | {{pc(B('A1','mean_win'))}} | {{pc(P5B('mean_win'))}} | {{pc(B('B1c','mean_win'))}} | {{pc(B('B1d','mean_win'))}} | {{pc(B('B6b','mean_win'))}} |\n| Within-family mean | {{rg([g(x,'D5') for x in NULLARMS5], pr, 1)}} | {{pr(g('B1','D5'),1)}} | {{pr(g('B1c','D5'),1)}} | {{pr(g('B1d','D5'),1)}} | {{pr(g('B6b','D5'),1)}} |\n| *Slowing model (reached studies)* | | | | | |\n| Stratified mean | {{pc(D('A1','strat_mean_all'))}} | {{pc(D('B1','strat_mean_all'))}} | {{pc(D('B1c','strat_mean_all'))}} | {{pc(D('B1d','strat_mean_all'))}} | {{pc(D('B6c','strat_mean_all'))}} |\n| Stratified late share | {{pc(D('A1','strat_late_all'))}} | {{pc(D('B1','strat_late_all'))}} | {{pc(D('B1c','strat_late_all'))}} | {{pc(D('B1d','strat_late_all'))}} | {{pc(D('B6c','strat_late_all'))}} |\n| Stratified rank | {{pc(D('A1','strat_rank_all'))}} | {{pc(D('B1','strat_rank_all'))}} | {{pc(D('B1c','strat_rank_all'))}} | {{pc(D('B1d','strat_rank_all'))}} | {{pc(D('B6c','strat_rank_all'))}} |\n| Pooled median, followed recruiters | {{pc(D('A1','pooled_median_win'))}} | {{pc(D('B1','pooled_median_win'))}} | {{pc(D('B1c','pooled_median_win'))}} | {{pc(D('B1d','pooled_median_win'))}} | {{pc(D('B6c','pooled_median_win'))}} |\n| Within-family mean | {{pc(D('A1','p5'))}} | {{pc(D('B1','p5'))}} | {{pc(D('B1c','p5'))}} | {{pc(D('B1d','p5'))}} | {{pc(D('B6c','p5'))}} |",
   "*Notes: The stratified statistics are those of Section 3.2, with time slots of a day under the growing model and of six hours under the slowing model. The pooled statistics are those of Section 3.1, over the recruits of followed recruiters (Section 4.5). The within-family mean is that of Section 3.3; under the growing model its first entry is the range over five null scenarios. Growing-model rates at ×2 vary by a point or two between sets of runs. {{v32_t3_basis()}}*"
  ]
 ],
 [
  "Table 4",
  [
   "**Table 4. Selection with no timing difference, on the balanced population at n = 807 under the growing model: rejection rates of the stratified comparison at the 5% level (per cent), and how far the naive share fell below the truth (points).**",
   "| Scenario | Stratified mean | Stratified late share | Naive share below the truth |\n|------------------------------------------------|-----------|-----------|-----------|\n{{t4row(\"No selection\", C('A1','strat_mean_all'), C('A1','strat_late_all'), v32_t4('A1'))}}\n{{t4row(\"Recruiters prefer their own group threefold\", K('C1','strat_mean_all'), K('C1','strat_late_all'), v32_t4('C1'))}}\n{{t4row(\"The same threefold preference, with the recruiter's own group asked first\", P5C('strat_mean_all'), P5C('strat_late_all'), v32_t4('C2'))}}\n{{t4row(\"Recruiters prefer their own group twenty-fold\", C('C5','strat_mean_all'), C('C5','strat_late_all'), v32_t4('C5'))}}\n{{t4row(\"Group A takes up the codes it is offered 30% less often\", K('C3','strat_mean_all'), K('C3','strat_late_all'), v32_t4('C3'))}}\n{{t4row(\"Group B's recruiters twice as fertile, three codes each\", E('F2','strat_mean_all'), E('F2','strat_late_all'), 0.5 - E('F2','share_dep_mean'))}}",
   "*Notes: 1,000 studies per cell. The last column is over the studies that reached 807 ({{v32_t4_reached()}}). The rates are over the studies in which the statistic could be computed (Appendix G.3). With no selection the naive share is already a little below the truth, because all six seeds come from group B.*{{chk(v32_guard_table4)}}"
  ]
 ],
 [
  "Table 5",
  [
   "**Table 5. What a soft close of 21 days recovered, on the balanced population at n = 807, with the slow group twice as slow.**",
   "| Delay model, and who is slow | Same-group recruiting | Loss (points) | Recovered (points) | Share of the loss recovered |\n|---------------------------------|-------------|----------|--------------|----------------|\n{{t5row('S1','Growing model','recruits slow')}}\n{{t5row('S7','Growing model','recruiters slow')}}\n{{t5row('S2','Growing model','recruits slow')}}\n{{t5row('S3','Growing model','recruiters slow')}}\n{{t5row('S4','Slowing model','recruits slow')}}\n{{t5row('S8','Slowing model','recruiters slow')}}\n{{t5row('S9','Slowing model','recruits slow')}}\n{{t5row('S5','Slowing model','recruiters slow')}}\n{{t5row('S6','Growing model','recruits slow, recruiters lean towards the other group')}}\n{{t5row('S6b','Growing model','recruits slow, lineages carry no group')}}",
   "*Notes: 600 paired studies per cell; figures are over the studies that reached 807. \"Recovered\": the part of the loss that came back when the codes already out were honoured for 21 days. \"Recruits slow\" and \"recruiters slow\" are as in Table 2. The soft close is the oracle version. Appendix H.1 compares the versions of the close.*"
  ]
 ],
 [
  "Table C1",
  [
   "**Table C1. The eight populations.**",
   "| Population | N | Group A's share | Share of group A's ties crossing groups, as planned |\n|---------------|-------------|-----------|--------------|\n| Balanced | {{BAL_N}} | 50% | 23% |\n| Balanced, cross-group ties re-spread | {{BAL_N}} | 50% | 23% |\n| 25% | 49,998 | 25% | 40% |\n| 10% | {{v31_N('temp75')}} | 10% | 40% |\n| 5%, mixed ties | {{v31_N('temp73')}} | 5% | 40% |\n| 5%, few ties | {{v31_N('temp72')}} | 5% | 15% |{{chk(v31_guard_pops)}}\n| 3%, mixed ties | 49,995 | 3% | 40% |\n| 3%, few ties | 49,993 | 3% | 15% |"
  ]
 ],
 [
  "Table F1",
  [
   "{{v28_t_passed_25()}}",
   "*Notes: Figures are over the studies in which both runs reached 807; all four estimators could be computed in every one of them.*"
  ]
 ],
 [
  "Table F2",
  [
   "**Table F2. The estimators under a doubled delay on the re-spread population at n = 807: the loss in the naive share, the part of it each estimator passed on, and RMSE under the violation (as Table 2 of the main text).**",
   "| Delay model, and who is slow | Same-group recruiting | Naive loss (points) | Passed on, RDS-II | Passed on, RDS-I | Passed on, Lu's | RMSE, RDS-II | RMSE, RDS-I | RMSE, Lu's |\n|----------------|--------------|------------|----------|----------|----------|---------|---------|---------|\n{{p7_g5_passed_row('W1', 'Growing model, recruits slow')}}\n{{p7_g5_passed_row('W2', 'Growing model, recruiters slow')}}\n{{p7_g5_passed_row('W5', 'Slowing model, recruits slow')}}\n{{p7_g5_passed_row('W6', 'Slowing model, recruiters slow')}}",
   "*Notes: Figures are over the studies in which both runs reached 807; all four estimators could be computed in every one of them.*"
  ]
 ],
 [
  "Table F3",
  [
   "**Table F3. The slow half of group A on the balanced population at n = 807: paired loss of the naive share (points; SE in brackets), the part of the loss passed on, and RMSE under the violation (points).**",
   "| Delay model, and who is slow | Naive loss | Passed on, RDS-I | Passed on, Lu's | RMSE, RDS-II | RMSE, RDS-I | RMSE, Lu's |\n|----------------------------------|-------------|-------------|-------------|-------------|-------------|-------------|\n{{v28_k_row('L1', \"Growing model, all of group A's recruits (Table 2)\")}}\n{{v28_k_row('K1', 'Growing model, the half of group A with the fewest contacts in group B')}}\n{{v28_k_row('K5', 'Slowing model, the same half')}}",
   "*Notes: The slow half is the 12,500 members of group A with the smallest share of contacts in group B (at most 0.22; mean 0.12, against 0.34 in the other half); their response time is doubled.*"
  ]
 ],
 [
  "Table F4",
  [
   "**Table F4. Seeds from both groups on the balanced and the re-spread population at n = 807 under the growing model: paired loss (points; SE in brackets), and the part passed on.**",
   "| Who is slow, and the seeds | Studies | Loss, naive share | Loss, RDS-I | Loss, Lu's | Passed on, RDS-I / Lu's |\n|----------------------------|-----------|---------------|---------------|---------------|---------------|\n| *Balanced population* | | | | | |\n{{p7_g5_m_row_a('L1', 'Recruits slow, six seeds from group B (Table 2)')}}\n{{p7_g5_m_row_a('M1', 'Recruits slow, three seeds from each group')}}\n{{p7_g5_m_row_a('L2', 'Recruiters slow, six seeds from group B (Table 2)')}}\n{{p7_g5_m_row_a('M2', 'Recruiters slow, three seeds from each group')}}\n| *Re-spread population* | | | | | |\n{{p7_g5_m_row_a('W1', 'Recruits slow, six seeds from group B')}}\n{{p7_g5_m_row_a('U1', 'Recruits slow, three seeds from each group')}}\n{{p7_g5_m_row_a('W2', 'Recruiters slow, six seeds from group B')}}\n{{p7_g5_m_row_a('U2', 'Recruiters slow, three seeds from each group')}}"
  ]
 ],
 [
  "Table G1",
  [
   "**Table G1. The stratified mean in the twelve null cells of Section 6.1, on the balanced population: rejection rates at the 5% level (per cent).**",
   "| Null cell | Delay model, time slot | Studies | Rejected by permutation (95% Monte Carlo interval) | Rejected by recruiter-cluster bootstrap |\n|----------------------------------|---------------|-------------|--------------------|------------------|\n{{v28_null_table()}}",
   "*Notes: n = 807 except where stated. \"Studies\" are those in which the statistic could be computed. The interval is a Wilson interval for the rate by permutation. The bootstrap form (Appendix E) was run in the last six cells only; in those cells the late share rejected {{rg([G(h,'strat_late_all') for h in HC], pc)}}% and the rank statistic {{rg([G(h,'strat_rank_all') for h in HC], pc)}}%. The cells of Section 6.5 also use six-hour blocks.*"
  ]
 ],
 [
  "Table G2",
  [
   "**Table G2. Rejection rates at the 5% level (per cent) where the half of group A with the fewest contacts in group B is twice as slow, on the balanced population at n = 807: stratified mean / late share / rank.**",
   "| Comparison | Growing model, neutral clocks | Growing model, slow half | Slowing model, neutral clocks | Slowing model, slow half |\n|-----------------------------------|--------------|--------------|--------------|--------------|\n{{p7_h3_row('AB', \"Group A's recruits against group B's\")}}\n{{p7_h3_row('inA', 'Inside group A: fewer contacts in group B against the rest')}}\n{{p7_h3_row('inB', 'Inside group B: fewer contacts in group A against the rest')}}",
   "*Notes: 1,000 paired studies per cell; figures are over the studies in which both runs reached 807 ({{p7n('K1', 'reached')}} and {{p7n('K5', 'reached')}}). 200 permutations within time slots, which are days under the growing model and days × six-hour blocks under the slowing model.*"
  ]
 ],
 [
  "Table H1",
  [
   "**Table H1. Share of the hard-stop loss that the oracle soft close removed (per cent, with 95% interval), and RMSE under the violation at the hard stop / under the soft close (points).**",
   "| Delay model, who is slow, same-group recruiting | Removed, naive share | Removed, RDS-I | Removed, Lu's | RMSE, RDS-II | RMSE, RDS-I | RMSE, Lu's |\n|----------------------|---------------|---------------|---------------|------------|------------|------------|\n{{i3_rmse_row('L1')}}\n{{i3_rmse_row('L2')}}\n{{i3_rmse_row('L3')}}\n{{i3_rmse_row('L4')}}\n{{i3_rmse_row('L5')}}\n{{i3_rmse_row('L6')}}\n{{i3_rmse_row('L7')}}\n{{i3_rmse_row('L8')}}",
   "*Notes: 1,000 paired studies per cell; figures are over the studies of Table 2. Intervals are bootstrap intervals over studies. RDS-II was within {{pts(i3_rds2_gap(),2)}} points of the naive share in every paired loss. \"—\": RDS-I lost almost nothing at the hard stop in these cells, so a share removed has no meaning. Under the nowcast that aims low, Lu's loss was within {{pts(i3_ua_gap(),2)}} points of its loss under the oracle close in every cell, and RDS-I's within {{pts(i3_ua_gap('rds1'),2)}}.*"
  ]
 ],
 [
  "Table H2",
  [
   "**Table H2. RMSE under the violation (points), RDS-II / RDS-I, with weights by the recruit's group; and the spread that the weights add to RDS-I.**",
   "| Delay model, who is slow, same-group recruiting | No weights | First-order, estimated | Chain-sum, estimated | First-order, known | Chain-sum, known | SD ratio: first-order / chain-sum |\n|----------------------|-------------|-------------|-------------|-------------|-------------|-------------|\n{{i4_rmse_row('S1')}}\n{{i4_rmse_row('S7')}}\n{{i4_rmse_row('S2')}}\n{{i4_rmse_row('S3')}}\n{{i4_rmse_row('S4')}}\n{{i4_rmse_row('S8')}}\n{{i4_rmse_row('S9')}}\n{{i4_rmse_row('S5')}}",
   "*Notes: 600 paired studies per cell; figures are over the pairs in which both runs reached 807. \"Known\" and \"estimated\": the two groups' delay distributions are the true ones, or are estimated from the study. \"SD ratio\": the standard deviation across studies of the weighted RDS-I over that of the unweighted RDS-I, with the delays estimated. The unweighted figures differ a little from those of Table 2, which are over 1,000 studies per cell.*"
  ]
 ]
]


def render(text):
    def sub(m):
        try:
            val = eval(m.group(1), globals())
        except Exception as e:
            raise RuntimeError(f"expression failed: {m.group(1)!r}: {e!r}")
        return val if isinstance(val, str) else str(val)
    return re.sub(r"\{\{(.+?)\}\}", sub, text)


def make(name):
    """the text of one table: its title, its rows and its notes.  A template can hold a function that returns more than
    one table (a title, rows, notes, and the next title ...): the paragraphs of this table are taken from the title on."""
    parts = dict(TABLES)[name]
    paragraphs = [x for part in parts for x in re.split(r"\n\s*\n", render(part)) if x.strip()]
    start = next(i for i, x in enumerate(paragraphs) if x.startswith("**" + name + "."))
    out = [paragraphs[start]]
    for x in paragraphs[start + 1:]:
        if x.lstrip().startswith("|") or x.lstrip().startswith("*Notes:"):
            out.append(x)
        else:
            break
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    if "--show" in sys.argv:
        print(make(sys.argv[sys.argv.index("--show") + 1]))
        sys.exit(0)
    out = os.path.join(HERE, "tables_made")
    os.makedirs(out, exist_ok=True)
    bad = 0
    for name, _ in TABLES:
        text = make(name)
        fn = name.replace(" ", "_") + ".md"
        open(os.path.join(out, fn), "w", encoding="utf-8").write(text)
        want = open(os.path.join(HERE, "expected", fn), encoding="utf-8").read()
        same = text == want
        bad += not same
        print(f"{name:9s} {'the same as in the paper' if same else 'DIFFERS from the paper'}   ({text.count(chr(10) + '|') - 1} rows)")
    print("all 14 tables are the same as in the paper" if not bad else f"{bad} tables differ")
    sys.exit(1 if bad else 0)
