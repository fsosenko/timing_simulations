"""read_p3b.py -- rejection rates at 5% for the phase 3b cells (phase3b_pooled_mean.py output), against the predictions.
Usage: python3 read_p3b.py output/*.jsonl [--csv c20_phase3b_table_v1.csv]"""
import argparse, glob, json, re
import numpy as np, pandas as pd

ALPHA = 0.05
TESTS = ["p1", "p3", "p5", "mean_all", "mean_mixed", "mean_win", "meancap_win", "mean_single_win", "median_win"]
LABEL = {"p1": "D1 within", "p3": "D3 within", "p5": "D5 within", "mean_all": "mean all", "mean_mixed": "mean mixed-fam pooled",
         "mean_win": "mean window", "meancap_win": "mean window capped", "mean_single_win": "mean lone window", "median_win": "median window"}


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.json_normalize(rows)
    m = re.search(r"(\w+?)_(temp\d+)_n(\d+)\.jsonl$", path)
    df["cell_arm"], df["cell_pop"], df["cell_n"] = m.group(1), m.group(2), int(m.group(3))
    return df


def pval(df, key):
    if key in ("p1", "p3", "p5"):
        return pd.to_numeric(df[key], errors="coerce")
    return df[key].apply(lambda v: v[1] if isinstance(v, list) else np.nan).astype(float)


def obs(df, key):
    if key in ("p1", "p3", "p5"):
        return pd.to_numeric(df[key.replace("p", "d")], errors="coerce")
    return df[key].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)


def summarise(df):
    r = {"arm": df["cell_arm"].iloc[0], "pop": df["cell_pop"].iloc[0], "n": int(df["cell_n"].iloc[0]), "studies": len(df)}
    for key in TESTS:
        pv = pval(df, key).dropna()
        r[key] = float((pv <= ALPHA).mean() * 100) if len(pv) else np.nan
        r[key + "_n"] = int(len(pv)); r[key + "_obs"] = float(np.nanmean(obs(df, key)))
    for key in ("n_mixed", "n_pairs", "n_recruits", "n_win", "n_mixed_recruits", "mean_win_nmin", "mean_win_nmaj", "mean_single_win_nmin", "mean_single_win_nmaj", "stop_time"):
        r[key + "_mean"] = float(pd.to_numeric(df[key], errors="coerce").mean())
    # agreement between D5 and the pooled mean on the same studies (both reject / either)
    a = pval(df, "p5") <= ALPHA; b = pval(df, "mean_win") <= ALPHA; c = pval(df, "mean_mixed") <= ALPHA
    r["both_D5_meanwin"] = float((a & b).mean() * 100); r["either_D5_meanwin"] = float((a | b).mean() * 100)
    r["both_D5_meanmixed"] = float((a & c).mean() * 100)
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    paths = a.paths or sorted(glob.glob("output/*.jsonl"))
    t = pd.DataFrame([summarise(load(p)) for p in paths])
    order = ["A1", "B1", "B1c", "B1d", "B6b", "C5"]
    t["arm"] = pd.Categorical(t["arm"], order, ordered=True); t = t.sort_values(["pop", "n", "arm"]).reset_index(drop=True)
    if a.csv:
        t.to_csv(a.csv, index=False); print(f"-> {a.csv}")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print("\n== rejection rates at 5% (percent); Monte Carlo SE about 0.7 points near 5%, 1.6 near 50%")
    out = t[["pop", "n", "arm", "studies"]].copy()
    for key in TESTS:
        out[LABEL[key]] = t[key].round(1)
    print(out.to_string(index=False))
    print("\n== observed differences (minority - majority, days) and sizes")
    out = t[["pop", "n", "arm"]].copy()
    for key in ("p5", "mean_all", "mean_mixed", "mean_win", "meancap_win", "mean_single_win", "median_win"):
        out[LABEL[key] + " obs"] = t[key + "_obs"].round(3)
    for key in ("n_recruits", "n_mixed", "n_mixed_recruits", "n_win", "mean_single_win_nmin", "mean_single_win_nmaj", "stop_time"):
        out[key] = t[key + "_mean"].round(1)
    print(out.to_string(index=False))
    print("\n== agreement on the same studies (percent): D5 and mean-window both reject / either; D5 and mean-mixed both")
    print(t[["pop", "arm", "both_D5_meanwin", "either_D5_meanwin", "both_D5_meanmixed"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
