"""p6lib.py -- accessors and formatters for the phase 6 table (c20_phase6_table_v1.csv), shared by the results document and checks."""
import csv, math
MINUS, EN = "−", "–"
CELLS = ["S1", "S7", "S2", "S3", "S4", "S8", "S9", "S5"]
REC = ["S1", "S2", "S4", "S9"]; RER = ["S7", "S3", "S8", "S5"]
GROW = ["S1", "S7", "S2", "S3"]; SLOW = ["S4", "S8", "S9", "S5"]
W_R = ["F_true_R", "C_true_R", "F_est_R", "C_est_R"]; W_P = ["F_true_P", "C_true_P", "F_est_P", "C_est_P"]
W_EST = ["F_est_R", "C_est_R", "F_est_P", "C_est_P"]; W_TRUE = ["F_true_R", "C_true_R", "F_true_P", "C_true_P"]; W8 = W_R + W_P
LAB = {"S1": "Growing model, recruits slow, 0.77", "S7": "Growing model, recruiters slow, 0.77", "S2": "Growing model, recruits slow, 0.89",
       "S3": "Growing model, recruiters slow, 0.89", "S4": "Slowing model, recruits slow, 0.77", "S8": "Slowing model, recruiters slow, 0.77",
       "S9": "Slowing model, recruits slow, 0.89", "S5": "Slowing model, recruiters slow, 0.89"}
WLAB = {"H": "no weights", "F_true_R": "first-order, recruit's group, delays known", "C_true_R": "chain-sum, recruit's group, delays known",
        "F_est_R": "first-order, recruit's group, delays estimated", "C_est_R": "chain-sum, recruit's group, delays estimated",
        "F_true_P": "first-order, recruiter's group, delays known", "C_true_P": "chain-sum, recruiter's group, delays known",
        "F_est_P": "first-order, recruiter's group, delays estimated", "C_est_P": "chain-sum, recruiter's group, delays estimated"}
class Tab:
    def __init__(self, path):
        self.rows = list(csv.DictReader(open(path)))
        self.I = {(r["cell"], r.get("weighting", ""), r.get("est", "")): r for r in self.rows}
    def v(self, cell, w, est, col):
        x = self.I[(cell, w, est)].get(col)
        if x in (None, ""):
            raise KeyError((cell, w, est, col))
        return float(x)
def _f(x, d):
    s = f"{abs(x):.{d}f}"
    return s, (float(s) == 0.0)
def num(x, d=1):
    s, z = _f(x, d); return (MINUS + s) if (x < 0 and not z) else s
def sg(x, d=2):
    s, z = _f(x, d); return s if z else ((MINUS if x < 0 else "+") + s)
def pts(x, d=2): return num(100 * x, d)            # proportion -> points, minus sign if negative
def spts(x, d=2): return sg(100 * x, d)            # signed points
def pc(x, d=0): return num(100 * x, d)             # proportion -> per cent
def rg(vals, f=pc, *a):
    lo, hi = f(min(vals), *a), f(max(vals), *a)
    return lo if lo == hi else f"{lo} to {hi}"
