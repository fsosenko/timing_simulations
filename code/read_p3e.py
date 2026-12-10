"""read_p3e.py -- read the phase 3e cells (phase3e_fert.py output) against c20_phase3e_registration_v1.md (E1-E7).
Rates are over the studies that reached n; the count with a defined statistic is given beside each.  Usage: python3 read_p3e.py output/*.jsonl [--csv table.csv]"""
import argparse, glob, json, re
import numpy as np, pandas as pd

ALPHA = 0.05
WF = ["p1", "p3", "p5", "p2", "p4_maj", "p4_min"]
LISTS = ["strat_mean_all", "strat_late_all", "strat_rank_all", "pooled_median_win", "pooled_mean_win", "pooled_median_all"]
LABEL = dict(p1="D1 within", p3="D3 within", p5="D5 within", p2="D2f within", p4_maj="D4 maj rec", p4_min="D4 min rec",
             strat_mean_all="strat mean", strat_late_all="strat late", strat_rank_all="strat rank",
             pooled_median_win="pooled median win", pooled_mean_win="pooled mean win", pooled_median_all="pooled median all")


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.json_normalize(rows)
    m = re.search(r"(\w+?)_(temp\d+)_n(\d+)\.jsonl$", path)
    df["cell_arm"], df["cell_pop"], df["cell_n"] = m.group(1), m.group(2), int(m.group(3))
    return df


def pv(df, key):
    if key in WF:
        return pd.to_numeric(df[key], errors="coerce") if key in df else pd.Series(np.nan, index=df.index)
    return df[key].apply(lambda v: v[1] if isinstance(v, list) and len(v) > 1 else np.nan).astype(float)


def summarise(df):
    allr = len(df); df = df[df["reached"] == True]
    r = {"arm": df["cell_arm"].iloc[0], "pop": df["cell_pop"].iloc[0], "n": int(df["cell_n"].iloc[0]), "studies_all": allr, "reached": len(df)}
    for key in WF + LISTS:
        p = pv(df, key).dropna()
        r[key] = float((p <= ALPHA).mean() * 100) if len(p) else np.nan; r[key + "_n"] = int(len(p))
    for key in ("share_dep", "n_mixed", "n_pairs", "d1", "d3", "d5", "stop_time", "cal_diff_all", "n_strata_all", "prob_index_all", "n_recruits", "n_min_recruits"):
        v = pd.to_numeric(df[key], errors="coerce") if key in df else pd.Series(np.nan, index=df.index)
        r[key + "_mean"] = float(np.nanmean(v)); r[key + "_sd"] = float(np.nanstd(v))
    for key in ("strat_mean_all", "strat_late_all"):
        r[key + "_obs"] = float(np.nanmean(df[key].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    paths = a.paths or sorted(glob.glob("output/*.jsonl"))
    t = pd.DataFrame([summarise(load(p)) for p in paths])
    order = ["F1", "F2", "F1r"]
    t["arm"] = pd.Categorical(t["arm"], order, ordered=True); t = t.sort_values(["n", "arm"]).reset_index(drop=True)
    if a.csv:
        t.to_csv(a.csv, index=False); print(f"-> {a.csv}")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print("\n== rejection rates at 5% among reached studies (percent) with the number of studies carrying each statistic")
    out = t[["pop", "n", "arm", "studies_all", "reached"]].copy()
    for key in WF + LISTS:
        out[LABEL[key]] = t[key].round(1); out[LABEL[key] + " n"] = t[key + "_n"]
    print(out.to_string(index=False))
    print("\n== structure (means over reached studies): minority share, mixed families, pairs, mean D1 statistic (share of pairs with the minority first), mean D5 and D3, stop day")
    out = t[["pop", "n", "arm"]].copy()
    for key in ("share_dep", "n_mixed", "n_pairs", "d1", "d5", "d3", "stop_time", "cal_diff_all", "n_strata_all", "prob_index_all", "strat_mean_all_obs", "strat_late_all_obs"):
        out[key] = t[key + "_mean" if key + "_mean" in t else key].round(3)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
