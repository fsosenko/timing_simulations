"""
read_c20_p3.py -- read the phase 3 cells (phase3_c20.py output) against c20_phase3_registration_v1.md (R1-R8).

Usage: python3 read_c20_p3.py output/*.jsonl [--csv c20_phase3_table_v1.csv]
"""
import argparse, glob, json, re
import numpy as np
import pandas as pd

ALPHA = 0.05


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.json_normalize(rows)
    m = re.search(r"(\w+?)_(temp\d+)_n(\d+)\.jsonl$", path)
    df["cell_arm"], df["cell_pop"], df["cell_n"] = m.group(1), m.group(2), int(m.group(3))
    return df


def rate(col):
    p = pd.to_numeric(col, errors="coerce").dropna()
    return (float((p <= ALPHA).mean()) if len(p) else np.nan), int(len(p))


def summarise(df):
    r = {"arm": df["cell_arm"].iloc[0], "pop": df["cell_pop"].iloc[0], "n": int(df["cell_n"].iloc[0]), "studies": len(df)}
    for key in ("pooled_all", "pooled_win", "lateshare_all", "lateshare_win", "strat_maj_win", "strat_min_win", "single_win", "strat_maj_all", "strat_min_all", "single_all"):
        obs = df[key].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)
        pv = df[key].apply(lambda v: v[1] if isinstance(v, list) else np.nan).astype(float)
        r[key], r[key + "_n"] = rate(pv); r[key + "_obs"] = float(np.nanmean(obs))
    for key in ("n_min_all", "n_min_win", "n_maj_win", "med_min_all", "med_maj_all", "med_min_win", "med_maj_win", "late_min_all", "late_maj_all", "late_min_win", "late_maj_win",
                "cal_diff_all", "cal_diff_win", "r_W", "r_F", "n_pairs_recruits", "delta_N1", "share_dep", "share_N1", "stop_time", "mixed_families", "g_r_true"):
        v = pd.to_numeric(df[key], errors="coerce")
        r[key + "_mean"] = float(np.nanmean(v)); r[key + "_sd"] = float(np.nanstd(v))
    for key in ("r_W", "r_F"):
        v = pd.to_numeric(df[key], errors="coerce").dropna()
        r[key + "_median"] = float(v.median()); r[key + "_q25"] = float(v.quantile(0.25)); r[key + "_q75"] = float(v.quantile(0.75))
        r[key + "_gt1"] = float((v > 1).mean()); r[key + "_n"] = int(len(v))
    # calendar correlation with the pooled difference (R8)
    pw = df["pooled_win"].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)
    pa = df["pooled_all"].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)
    for lab, x, y in (("corr_cal_pooled_all", df["cal_diff_all"], pa), ("corr_cal_pooled_win", df["cal_diff_win"], pw)):
        x = pd.to_numeric(x, errors="coerce"); ok = x.notna() & y.notna()
        r[lab] = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 3 else np.nan
    # the correction (R6)
    err_unc = df["share_dep"] - df["share_N1"]
    r["rmse_uncorrected"] = float(np.sqrt(np.nanmean(err_unc ** 2))); r["mean_err_uncorrected"] = float(np.nanmean(err_unc))
    true_def = df["share_N1"] - df["share_dep"]
    for tag in ("oracle", "W", "F"):
        sc = pd.to_numeric(df[f"share_corr_{tag}"], errors="coerce")
        corr = sc - df["share_dep"]
        err = sc - df["share_N1"]
        r[f"corr_{tag}_mean"] = float(np.nanmean(corr)); r[f"corr_{tag}_sd"] = float(np.nanstd(corr))
        r[f"rmse_corr_{tag}"] = float(np.sqrt(np.nanmean(err ** 2))); r[f"mean_err_corr_{tag}"] = float(np.nanmean(err))
        r[f"recovered_{tag}"] = float(np.nanmean(corr) / np.nanmean(true_def)) if abs(np.nanmean(true_def)) > 1e-6 else np.nan
        ok = corr.notna() & true_def.notna()
        r[f"corr_vs_truth_{tag}"] = float(np.corrcoef(corr[ok], true_def[ok])[0, 1]) if ok.sum() > 3 and np.nanstd(corr[ok]) > 0 and np.nanstd(true_def[ok]) > 0 else np.nan
        r[f"usable_{tag}"] = int(sc.notna().sum())
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    paths = a.paths or sorted(glob.glob("output/*.jsonl"))
    rows = [summarise(load(p)) for p in paths]
    t = pd.DataFrame(rows)
    order = ["A1", "A2", "A4", "B1", "B1b", "B1c", "B1d", "B2c", "B6b", "C5"]
    t["arm"] = pd.Categorical(t["arm"], order, ordered=True); t = t.sort_values(["pop", "n", "arm"]).reset_index(drop=True)
    if a.csv:
        t.to_csv(a.csv, index=False); print(f"-> {a.csv}")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 80)
    pct = lambda c: (t[c] * 100).round(1)
    print("\n== rejection rates at 5% (percent): pooled median and late-share tests, all recruits and windowed (R1-R4)")
    out = t[["pop", "n", "arm", "studies"]].copy()
    for c in ("pooled_all", "pooled_win", "lateshare_all", "lateshare_win", "strat_maj_win", "strat_min_win", "single_win"):
        out[c] = pct(c)
    out["n_win"] = (t["n_min_win_mean"] + t["n_maj_win_mean"]).round(0); out["n_all"] = (t["n_min_all_mean"] + t["n_maj_all_mean"]).round(0) if "n_maj_all_mean" in t else np.nan
    print(out.to_string(index=False))
    print("\n== observed differences (minority - majority): medians and late shares, all and windowed; calendar (R8)")
    out = t[["pop", "n", "arm"]].copy()
    for c in ("med_min_all_mean", "med_maj_all_mean", "med_min_win_mean", "med_maj_win_mean", "late_min_win_mean", "late_maj_win_mean", "cal_diff_all_mean", "cal_diff_win_mean", "corr_cal_pooled_all", "corr_cal_pooled_win", "stop_time_mean"):
        out[c] = t[c].round(3)
    print(out.to_string(index=False))
    print("\n== lag estimates (R5) and the truth (R7)")
    out = t[["pop", "n", "arm", "g_r_true_mean", "r_W_median", "r_W_q25", "r_W_q75", "r_W_gt1", "r_F_median", "r_F_q25", "r_F_q75", "r_F_gt1", "n_pairs_recruits_mean", "delta_N1_mean", "delta_N1_sd", "share_dep_mean", "share_N1_mean"]].copy()
    print(out.round(4).to_string(index=False))
    print("\n== the correction (R6): mean correction and SD (points), share of the true deficit recovered, RMSE against the counterfactual share")
    out = t[["pop", "n", "arm"]].copy()
    out["true_deficit_pts"] = (-(t["delta_N1_mean"]) * 100).round(2)
    for tag in ("oracle", "W", "F"):
        out[f"corr_{tag}_pts"] = (t[f"corr_{tag}_mean"] * 100).round(2); out[f"sd_{tag}_pts"] = (t[f"corr_{tag}_sd"] * 100).round(2)
        out[f"recov_{tag}"] = t[f"recovered_{tag}"].round(2); out[f"rmse_{tag}_pts"] = (t[f"rmse_corr_{tag}"] * 100).round(2); out[f"r_truth_{tag}"] = t[f"corr_vs_truth_{tag}"].round(2)
    out["rmse_unc_pts"] = (t["rmse_uncorrected"] * 100).round(2)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
