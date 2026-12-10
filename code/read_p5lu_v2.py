"""read_p5lu_v2.py -- read_p5lu.py (md5 fc4081a15276e86e8e38a6a33406abd9) with two options added on 16 November 2026, after the
phase 5 results were read (c20_phase5_results_v1.md, amendment 1).  Without the options the output is that of read_p5lu.py.
  --max-hard-stop D   keep only the pairs in which both runs reached the target by study day D (phase 3l stopped a study at day 120;
                      the soft-close simulator, on which the phase 5 driver is built, stops it at day 150)
  --first N           keep only the first N studies of each cell (seeds 1,000,000 to 1,000,000 + N - 1)
The text below is that of read_p5lu.py.

read_p5lu.py -- read the phase 5 records of p5_lu_softclose.py (output/p5lu_L1_temp99_n807.jsonl ... L8) into
c20_phase5_p5lu_table_v1.csv: every estimator of phase 3l on three samples of each study.

Written 16 November 2026, before any phase 5 output existed.  Conventions fixed here, before reading (those of read_p3l.py):

  * Every figure is over the studies in which BOTH runs of the pair (dep and N1) reached the target size.
  * Rules: H the hard stop (the first n arrivals), O the oracle soft close with a 21-day horizon, Ua the adjusted nowcast aiming low.
  * An estimator is "usable" in a run under a rule if it is a finite number there.  The paired loss of an estimator under a rule
    (dep minus N1, both closed by that rule) is over the reached studies in which it is usable in both runs.
  * "Removed by the close" for an estimator and a rule r in (O, Ua) = 1 - (mean paired loss under r) / (mean paired loss under H),
    both over the SAME studies (those in which the estimator's loss exists under both rules); 95% interval by bootstrap over
    studies (2,000 resamples, fixed seed), percentile method.  "Change" = mean paired loss under r minus mean paired loss under H,
    with the standard error of the paired difference.
  * "Passed on" under a rule = mean paired loss of the estimator / mean paired loss of the naive share, same rule, same studies.
  * Mean error and RMSE against the truth are over each estimator's own usable reached studies, run by run and rule by rule.
  * The paper's "Lu's estimator" is lu_full (Lu 2013, equation 10).  "The four estimators": naive, rds2, rds1, lu_full.

Checks printed with the table (reading gates of c20_phase5_registration_v1.md): the H columns against c20_phase4_p3l_table_v1.csv.

Usage: python3 read_p5lu.py --out-dir <folder with the jsonl files> --csv c20_phase5_p5lu_table_v1.csv [--p3l c20_phase4_p3l_table_v1.csv]
"""
import argparse, csv, json, math, os
import numpy as np

CELLS = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"]
DESC = {"L1": "growing, recruits x2, psi 1", "L2": "growing, recruiters x2, psi 1", "L3": "growing, recruits x2, psi 3, sigma_r 0.5",
        "L4": "growing, recruiters x2, psi 3, sigma_r 0.5", "L5": "slowing, recruits x2, psi 1", "L6": "slowing, recruiters x2, psi 1",
        "L7": "slowing, recruits x2, psi 3, sigma_r 0.5", "L8": "slowing, recruiters x2, psi 3, sigma_r 0.5"}
EST = ["naive", "rds2", "rds1", "lu_full", "lu_simple", "lu_full_noseed"]
RULES = ["H", "O", "Ua"]
NBOOT = 2000


def val(x):
    if x is None:
        return np.nan
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if math.isfinite(x) else np.nan


def col(rows, run, rule, key):
    return np.array([val(r[run][rule].get(key)) for r in rows], dtype=float)


def summarise(cell, rows, cap=None):
    out = []
    R = [o for o in rows if o["reached"] and (cap is None or (o["dep"]["t_hard"] <= cap and o["N1"]["t_hard"] <= cap))]
    base = {"cell": cell, "desc": DESC.get(cell, cell), "studies": len(rows), "reached_dep": int(sum(bool(o["dep"]["reached"]) for o in rows)),
            "reached_N1": int(sum(bool(o["N1"]["reached"]) for o in rows)), "reached": len(R)}
    if not R:
        return [base]
    truth = float(R[0]["truth"]); base["truth"] = truth
    base["horizon_ok"] = int(sum(bool(o["dep"]["horizon_ok"]) and bool(o["N1"]["horizon_ok"]) for o in R))
    rng = np.random.default_rng(20261116)
    idx = rng.integers(0, len(R), size=(NBOOT, len(R)))
    D = {(r, e): col(R, "dep", r, e) for r in RULES for e in EST}
    N = {(r, e): col(R, "N1", r, e) for r in RULES for e in EST}
    for r in RULES:
        for e in EST:
            row = dict(base); row.update(rule=r, est=e)
            d = D[(r, e)] - N[(r, e)]; ok = np.isfinite(d)
            row["delta_n"] = int(ok.sum())
            if ok.sum():
                row["delta_mean"] = float(d[ok].mean()); row["delta_sd"] = float(d[ok].std(ddof=1)) if ok.sum() > 1 else np.nan
                row["delta_se"] = row["delta_sd"] / math.sqrt(ok.sum())
                dn = D[(r, "naive")] - N[(r, "naive")]
                row["passed"] = float(d[ok].mean() / dn[ok].mean()) if dn[ok].mean() != 0 else np.nan
            for run, X in (("dep", D), ("N1", N)):
                x = X[(r, e)]; u = np.isfinite(x)
                row[f"{run}_usable"] = int(u.sum())
                if u.sum():
                    row[f"{run}_err"] = float(x[u].mean() - truth); row[f"{run}_rmse"] = float(math.sqrt(np.mean((x[u] - truth) ** 2)))
                    row[f"{run}_sd"] = float(x[u].std(ddof=1)) if u.sum() > 1 else np.nan
            row["n_dep_mean"] = float(np.nanmean(col(R, "dep", r, "n"))); row["n_N1_mean"] = float(np.nanmean(col(R, "N1", r, "n")))
            if r != "H":
                dh = D[("H", e)] - N[("H", e)]; both = np.isfinite(d) & np.isfinite(dh)
                row["vsH_n"] = int(both.sum())
                if both.sum() > 1 and dh[both].mean() != 0:
                    row["delta_H_same"] = float(dh[both].mean()); row["delta_r_same"] = float(d[both].mean())
                    row["change"] = float((d[both] - dh[both]).mean()); row["change_se"] = float((d[both] - dh[both]).std(ddof=1) / math.sqrt(both.sum()))
                    row["removed"] = float(1.0 - d[both].mean() / dh[both].mean())
                    db = np.where(both, d, np.nan)[idx]; hb = np.where(both, dh, np.nan)[idx]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rem = 1.0 - np.nanmean(db, axis=1) / np.nanmean(hb, axis=1)
                    rem = rem[np.isfinite(rem)]
                    if len(rem):
                        row["removed_lo"] = float(np.percentile(rem, 2.5)); row["removed_hi"] = float(np.percentile(rem, 97.5))
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--p3l", default=None)
    ap.add_argument("--cells", nargs="*", default=CELLS); ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--max-hard-stop", type=float, default=None); ap.add_argument("--first", type=int, default=None)
    a = ap.parse_args()
    table = []
    for c in a.cells:
        path = os.path.join(a.out_dir, f"p5lu_{c}_temp99_n807.jsonl")
        if not os.path.exists(path):
            print(f"missing: {path}"); continue
        rows = [json.loads(l) for l in open(path)]
        if a.first is not None:
            rows = [o for o in rows if o["seed"] < 1000000 + a.first]
        table += summarise(c, rows, a.max_hard_stop)
    keys = []
    for row in table:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for row in table:
            w.writerow(row)
    print(f"wrote {a.csv}: {len(table)} rows")
    if a.p3l and os.path.exists(a.p3l):          # reading gate: the hard-stop columns against the phase 3l table
        ref = {r["cell"]: r for r in csv.DictReader(open(a.p3l))}
        worst = 0.0; n = 0
        for row in table:
            if row.get("rule") != "H" or row["est"] not in ("naive", "rds2", "rds1", "lu_full") or row["cell"] not in ref:
                continue
            for mine, theirs in (("delta_mean", f"{row['est']}_delta_mean"), ("dep_rmse", f"{row['est']}_dep_rmse"), ("N1_err", f"{row['est']}_N1_err")):
                if mine in row and ref[row["cell"]].get(theirs) not in (None, ""):
                    worst = max(worst, abs(row[mine] - float(ref[row["cell"]][theirs]))); n += 1
        print(f"reading gate: {n} hard-stop figures against {os.path.basename(a.p3l)}, largest difference {worst:.2e} "
              f"({'PASS' if worst < 1e-9 else 'FAIL'})")
    if a.quiet:
        return
    pc = lambda x: "   n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{100 * x:6.2f}"
    for row in table:
        if "est" not in row or row["est"] not in ("naive", "rds2", "rds1", "lu_full"):
            continue
        extra = ""
        if row["rule"] != "H" and "removed" in row:
            extra = f"  removed {100 * row['removed']:5.1f}% [{100 * row.get('removed_lo', float('nan')):.1f}, {100 * row.get('removed_hi', float('nan')):.1f}]  change {pc(row['change'])} (se {pc(row['change_se'])})"
        print(f"{row['cell']} {row['rule']:2s} {row['est']:8s} n {row['delta_n']:4d}  loss {pc(row.get('delta_mean'))} (se {pc(row.get('delta_se'))})  passed {pc(row.get('passed'))}"
              f"  dep err {pc(row.get('dep_err'))} rmse {pc(row.get('dep_rmse'))}  N1 err {pc(row.get('N1_err'))} rmse {pc(row.get('N1_rmse'))}{extra}")


if __name__ == "__main__":
    main()
