"""read_p3c.py -- rejection rates at 5% for the phase 3c cells (phase3c_strat_perm.py output), against S1-S9 of
c20_phase3c_registration_v1.md; joins the within-family D5 and the phase 3b pooled mean by seed where phase 3b ran.
Usage: python3 read_p3c.py output/*.jsonl [--csv c20_phase3c_table_v1.csv] [--p3b ../c20_phase3b/output]"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd

ALPHA = 0.05
TESTS = ["strat_mean_all", "condperm_mean_all", "strat_late_all", "strat_mean_win", "condperm_mean_win", "strat_late_win"]


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.json_normalize(rows)
    m = re.search(r"(\w+?)_(temp\d+)_n(\d+)\.jsonl$", path)
    df["cell_arm"], df["cell_pop"], df["cell_n"] = m.group(1), m.group(2), int(m.group(3))
    return df


def pv(df, key):
    return df[key].apply(lambda v: v[1] if isinstance(v, list) and len(v) > 1 else np.nan).astype(float)


def ob(df, key):
    return df[key].apply(lambda v: v[0] if isinstance(v, list) else np.nan).astype(float)


def summarise(df, p3b_dir):
    r = {"arm": df["cell_arm"].iloc[0], "pop": df["cell_pop"].iloc[0], "n": int(df["cell_n"].iloc[0]), "studies": len(df)}
    for key in TESTS:
        p = pv(df, key).dropna()
        r[key] = float((p <= ALPHA).mean() * 100) if len(p) else np.nan
        r[key + "_n"] = int(len(p)); r[key + "_obs"] = float(np.nanmean(ob(df, key)))
    for key in ("n_strata_all", "n_strata_win", "n_min_all", "n_maj_all", "n_min_win", "n_maj_win", "n_recruits", "n_win", "n_days", "stop_time"):
        r[key + "_mean"] = float(pd.to_numeric(df[key], errors="coerce").mean())
    # join phase 3b (same seeds) for D5 and the pooled mean, where that cell was run
    f = os.path.join(p3b_dir, f"{r['arm']}_{r['pop']}_n{r['n']}.jsonl") if p3b_dir else None
    if f and os.path.exists(f):
        b = pd.json_normalize([json.loads(l) for l in open(f) if l.strip()])
        m = df[["seed"]].merge(b[["seed", "p5", "mean_win"]], on="seed", how="left")
        p5 = pd.to_numeric(m["p5"], errors="coerce"); pm = m["mean_win"].apply(lambda v: v[1] if isinstance(v, list) else np.nan).astype(float)
        r["D5_same_studies"] = float((p5 <= ALPHA).mean() * 100); r["p3b_mean_win_same_studies"] = float((pm <= ALPHA).mean() * 100)
        a = pv(df, "strat_mean_all") <= ALPHA
        r["both_D5_strat"] = float((a & (p5 <= ALPHA)).mean() * 100); r["either_D5_strat"] = float((a | (p5 <= ALPHA)).mean() * 100)
    else:
        r["D5_same_studies"] = np.nan; r["p3b_mean_win_same_studies"] = np.nan; r["both_D5_strat"] = np.nan; r["either_D5_strat"] = np.nan
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--csv", default=None)
    ap.add_argument("--p3b", default="/home/claude/c20_phase3b/output")
    a = ap.parse_args()
    paths = a.paths or sorted(glob.glob("output/*.jsonl"))
    t = pd.DataFrame([summarise(load(p), a.p3b) for p in paths])
    order = ["A1", "A2", "A3", "A4", "B1", "B1c", "B1d", "B6b", "C5", "B2c", "C2"]
    t["arm"] = pd.Categorical(t["arm"], order, ordered=True); t = t.sort_values(["pop", "n", "arm"]).reset_index(drop=True)
    if a.csv:
        t.to_csv(a.csv, index=False); print(f"-> {a.csv}")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print("\n== rejection rates at 5% (percent); Monte Carlo SE about 0.7 points near 5%, 1.6 near 50%")
    out = t[["pop", "n", "arm", "studies"]].copy()
    for key in TESTS:
        out[key] = t[key].round(1)
    out["D5 (3b, same studies)"] = t["D5_same_studies"].round(1); out["pooled mean win (3b)"] = t["p3b_mean_win_same_studies"].round(1)
    print(out.to_string(index=False))
    print("\n== observed statistics (minority - majority, days or share) and sizes")
    out = t[["pop", "n", "arm"]].copy()
    for key in ("strat_mean_all", "condperm_mean_all", "strat_late_all", "strat_mean_win"):
        out[key + " obs"] = t[key + "_obs"].round(3)
    for key in ("n_strata_all", "n_strata_win", "n_min_all", "n_maj_all", "n_min_win", "n_recruits", "n_win", "n_days", "stop_time"):
        out[key] = t[key + "_mean"].round(1)
    print(out.to_string(index=False))
    print("\n== agreement with D5 on the same studies (percent): both reject / either")
    print(t[["pop", "n", "arm", "both_D5_strat", "either_D5_strat"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
