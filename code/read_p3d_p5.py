"""read_p3d.py -- read the phase 3d cells (phase3d_cycle.py output) against c20_phase3d_registration_v1.md (T1-T8).
Rates are over the studies that reached the target n.  Usage: python3 read_p3d.py output/*.jsonl [--csv table.csv]"""
import argparse, glob, json, re
import numpy as np, pandas as pd

ALPHA = 0.05
WF = ["p1", "p3", "p5", "p2"]
LISTS = ["strat_mean_all", "strat_late_all", "strat_rank_all", "pooled_median_win", "pooled_mean_win", "pooled_median_all"]
LABEL = dict(p1="D1 within", p3="D3 within", p5="D5 within", p2="D2f within", strat_mean_all="strat mean", strat_late_all="strat late",
             strat_rank_all="strat rank", pooled_median_win="pooled median win", pooled_mean_win="pooled mean win", pooled_median_all="pooled median all")


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.json_normalize(rows)
    m = re.search(r"(\w+?)_(temp\d+)_n(\d+)\.jsonl$", path)
    df["cell_arm"], df["cell_pop"], df["cell_n"] = m.group(1), m.group(2), int(m.group(3))
    return df


def pv(df, key):
    if key in WF:
        return pd.to_numeric(df[key], errors="coerce")
    return df[key].apply(lambda v: v[1] if isinstance(v, list) and len(v) > 1 else np.nan).astype(float)


def summarise(df):
    allr = len(df); df = df[df["reached"] == True]
    r = {"arm": df["cell_arm"].iloc[0], "pop": df["cell_pop"].iloc[0], "n": int(df["cell_n"].iloc[0]), "studies_all": allr, "reached": len(df), "reach_rate": len(df) / allr}
    for key in WF + LISTS:
        p = pv(df, key).dropna()
        r[key] = float((p <= ALPHA).mean() * 100) if len(p) else np.nan; r[key + "_n"] = int(len(p))
    for key in ("delta_N1", "share_dep", "share_N1", "n_mixed", "n_pairs", "prob_index_all", "n_strata_all", "n_min_win", "n_maj_win",
                "cal_stop_time", "cal_cum7", "cal_cum12", "cal_cum24", "cal_n_followed", "cal_mean_followed", "cal_late_share_followed", "cal_night_share_before6"):
        v = pd.to_numeric(df[key], errors="coerce"); r[key + "_mean"] = float(np.nanmean(v)); r[key + "_sd"] = float(np.nanstd(v))
    for key in ("strat_mean_all", "strat_late_all"):
        r[key + "_obs"] = float(np.nanmean(df[key].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)))
    r["d5_obs"] = float(np.nanmean(pd.to_numeric(df["d5"], errors="coerce"))); r["d3_obs"] = float(np.nanmean(pd.to_numeric(df["d3"], errors="coerce")))
    kids = np.array([k for k in df["cal_kids_share"] if isinstance(k, list)]); r["kids_share"] = kids.mean(0).round(3).tolist() if len(kids) else None
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    paths = a.paths or sorted(glob.glob("output/*.jsonl"))
    t = pd.DataFrame([summarise(load(p)) for p in paths])
    order = ["A1", "B1", "B1b", "B1c", "B1d", "B6c", "C5"]
    t["arm"] = pd.Categorical(t["arm"], order, ordered=True); t = t.sort_values(["pop", "n", "arm"]).reset_index(drop=True)
    if a.csv:
        t.to_csv(a.csv, index=False); print(f"-> {a.csv}")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print("\n== rejection rates at 5% among reached studies (percent); Monte Carlo SE about 0.8 points near 5%, 1.8 near 50%")
    out = t[["pop", "arm", "studies_all", "reached"]].copy(); out["reach"] = t["reach_rate"].round(2)
    for key in WF + LISTS:
        out[LABEL[key]] = t[key].round(1)
    print(out.to_string(index=False))
    print("\n== composition cost and structure (means over reached studies)")
    out = t[["pop", "arm"]].copy()
    out["delta_N1 pts"] = (t["delta_N1_mean"] * 100).round(2); out["delta sd pts"] = (t["delta_N1_sd"] * 100).round(2)
    for key in ("n_mixed", "n_pairs", "prob_index_all", "n_strata_all", "cal_stop_time", "cal_cum7", "cal_cum12", "cal_cum24", "cal_n_followed", "cal_mean_followed", "cal_late_share_followed"):
        out[key.replace("cal_", "")] = t[key + "_mean"].round(3)
    out["kids 0/1/2/3"] = t["kids_share"]
    print(out.to_string(index=False))
    print("\n== observed within-family and stratified differences (minority - majority), means over reached studies")
    print(t[["pop", "arm", "d5_obs", "d3_obs", "strat_mean_all_obs", "strat_late_all_obs"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
