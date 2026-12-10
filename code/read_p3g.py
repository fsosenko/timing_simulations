"""read_p3g.py -- read the phase 3g cells (phase3g_hetero.py output) against c20_phase3g_registration_v1.md (G1-G7).
Rates are over the studies that reached n.  The two bootstrap columns count a study as a rejection when the 95% recruiter-
cluster bootstrap interval excludes zero.
Usage: python3 read_p3g.py output/*.jsonl [--csv table.csv]"""
import argparse, glob, json
import numpy as np, pandas as pd

ALPHA = 0.05
WF = ["p1", "p3", "p5", "p2"]
LISTS = ["strat_mean_all", "strat_late_all", "strat_rank_all", "pooled_median_win", "pooled_mean_win", "pooled_median_all"]
BOOT = ["strat_mean_boot_all", "strat_late_boot_all"]
LABEL = dict(p1="D1 within", p3="D3 within", p5="D5 within", p2="D2f within", strat_mean_all="strat mean (perm)", strat_late_all="strat late (perm)",
             strat_rank_all="strat rank (perm)", strat_mean_boot_all="strat mean (cluster boot)", strat_late_boot_all="strat late (cluster boot)",
             pooled_median_win="pooled median win", pooled_mean_win="pooled mean win", pooled_median_all="pooled median all")
ORDER = ["H1", "H2", "H3", "H4", "H5", "H6", "V1", "V2", "X1"]
SETTING = {"H1": "C, psi 1, sigma_r 0.5", "H2": "C, psi 3, sigma_r 0.5", "H3": "C, psi 20, sigma_r 0.5", "H4": "D, psi 3, sigma_r 0.5",
           "H5": "D, psi 20, sigma_r 0.5", "H6": "C, psi 20, sigma_r 1.0", "V1": "C, psi 3, sigma_r 0.5, minority recruiters x2",
           "V2": "D, psi 3, sigma_r 0.5, minority recruiters x2", "X1": "C, psi 3, sigma_r 0.5, minority recruits x2, minority recruiters x0.5"}


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return pd.json_normalize(rows)


def pv(df, key):
    if key in WF:
        return pd.to_numeric(df[key], errors="coerce")
    return df[key].apply(lambda v: v[1] if isinstance(v, list) and len(v) > 1 else np.nan).astype(float)


def boot_reject(df, key):
    def f(v):
        if not (isinstance(v, list) and len(v) == 3) or any(x is None or (isinstance(x, float) and np.isnan(x)) for x in v):
            return np.nan
        return float(v[1] > 0 or v[2] < 0)
    return df[key].apply(f).astype(float)


def summarise(df):
    allr = len(df); df = df[df["reached"] == True]
    r = {"cell": df["cell"].iloc[0], "setting": SETTING.get(df["cell"].iloc[0], ""), "studies_all": allr, "reached": len(df), "reach_rate": len(df) / allr}
    for key in WF + LISTS:
        p = pv(df, key).dropna()
        r[key] = float((p <= ALPHA).mean() * 100) if len(p) else np.nan; r[key + "_n"] = int(len(p))
    for key in BOOT:
        b = boot_reject(df, key).dropna()
        r[key] = float(b.mean() * 100) if len(b) else np.nan; r[key + "_n"] = int(len(b))
    for key in ("delta_N1", "share_dep", "share_N1", "n_mixed", "n_pairs", "n_strata_all", "same_group_share", "cal_stop_time", "cal_cum24", "cal_n_followed", "d5", "d3", "d1"):
        v = pd.to_numeric(df[key], errors="coerce") if key in df else pd.Series(np.nan, index=df.index)
        r[key + "_mean"] = float(np.nanmean(v)); r[key + "_sd"] = float(np.nanstd(v))
    sm = df["strat_mean_all"].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)
    r["strat_mean_est_mean"] = float(np.nanmean(sm)); r["strat_mean_est_sd"] = float(np.nanstd(sm))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    paths = a.paths or sorted(glob.glob("output/*.jsonl"))
    t = pd.DataFrame([summarise(load(p)) for p in paths])
    t["cell"] = pd.Categorical(t["cell"], ORDER, ordered=True); t = t.sort_values("cell").reset_index(drop=True)
    if a.csv:
        t.to_csv(a.csv, index=False); print(f"-> {a.csv}")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
    print("\n== rejection rates at 5% among reached studies (percent)")
    out = t[["cell", "setting", "studies_all", "reached"]].copy(); out["reach"] = t["reach_rate"].round(2)
    for key in WF + LISTS[:3] + BOOT + LISTS[3:]:
        out[LABEL[key]] = t[key].round(1)
    out["n_boot"] = t["strat_mean_boot_all_n"]
    print(out.to_string(index=False))
    print("\n== composition cost and structure (means over reached studies)")
    out = t[["cell"]].copy()
    out["delta_N1 pts"] = (t["delta_N1_mean"] * 100).round(2); out["delta sd"] = (t["delta_N1_sd"] * 100).round(2)
    out["share_dep"] = t["share_dep_mean"].round(3); out["share_N1"] = t["share_N1_mean"].round(3)
    for key in ("same_group_share", "n_mixed", "n_pairs", "n_strata_all", "cal_stop_time", "cal_cum24", "cal_n_followed", "d1", "d5", "d3"):
        out[key.replace("cal_", "")] = t[key + "_mean"].round(3)
    out["strat_mean_est"] = t["strat_mean_est_mean"].round(3); out["strat_mean_est_sd"] = t["strat_mean_est_sd"].round(3)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
