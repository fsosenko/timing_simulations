"""read_p6.py -- read the phase 6 records of p6_weights.py (p6_<cell>_temp99_n807.jsonl) into c20_phase6_table_v1.csv:
four estimators (and one variant) under nine weightings in eight cells, one row per cell, weighting and estimator.

Written 16 November 2026, before any phase 6 output existed.  Conventions fixed here, before reading:

  * Every figure is over the studies in which BOTH runs of the pair (dep and N1) reached the target size.
  * Weightings: H (none: the hard-stop sample as it is) and the eight of phases 3i, 3j and 4: {F first-order, C chain-sum} x
    {true: delay distributions known, est: estimated from the study} x {R by the recruit's group, P by the recruiter's group}.
  * Estimators: naive (group A's share), rds2 (RDS-II), rds1 (RDS-I), lu (Lu 2013, eq. 10, true composition of contacts), each
    computed from the weighted sample; rds1_t (RDS-I with the weights in the table of recruitments only) is a variant.
  * A study is USABLE for an estimator under a weighting if the estimator is a finite number in both runs, under that weighting
    and with no weighting.  (So the hard-stop loss exists on the same studies.)
  * Paired loss under a weighting = mean over usable studies of [estimate(dep) - estimate(N1)], both runs weighted by the same
    rule; "loss_H" is the unweighted paired loss over the same studies.
  * "Removed" = 1 - loss / loss_H, over the same studies; 95% interval by bootstrap over studies (2,000 resamples, fixed seed,
    percentile method).  "Change" = loss - loss_H, with the standard error of the paired difference.
  * "Null shift" = estimate(N1, weighted) - estimate(N1, unweighted): what the weighting does to a study with nothing wrong.
  * Error, SD and RMSE against the truth are for the dep run (the study with the violation) and for the N1 run, each over the
    usable studies.  "rmse_common" is the dep RMSE over the studies usable for all four estimators under all nine weightings.
  * "sd_ratio" = SD of the weighted estimate over SD of the unweighted estimate, dep run, same studies.
  * For rds1: its dep RMSE minus that of rds2 under the same weighting, and minus that of the unweighted rds1, each over the
    studies usable for both, with a bootstrap interval.

Reading gates (c20_phase6_registration_v1.md): with --p3i, the naive and rds2 rows against c20_phase4_p3i_table_v1.csv.

Usage: python3 read_p6.py --out-dir <folder with the jsonl files> --csv c20_phase6_table_v1.csv [--p3i c20_phase4_p3i_table_v1.csv]
"""
import argparse, csv, json, math, os
import numpy as np

CELLS = ["S1", "S7", "S2", "S3", "S4", "S8", "S9", "S5"]
DESC = {"S1": "growing, recruits x2, psi 1", "S7": "growing, recruiters x2, psi 1", "S2": "growing, recruits x2, psi 3, sigma_r 0.5",
        "S3": "growing, recruiters x2, psi 3, sigma_r 0.5", "S4": "slowing, recruits x2, psi 1", "S8": "slowing, recruiters x2, psi 1",
        "S9": "slowing, recruits x2, psi 3, sigma_r 0.5", "S5": "slowing, recruiters x2, psi 3, sigma_r 0.5"}
WHO = {"S1": "recruits", "S7": "recruiters", "S2": "recruits", "S3": "recruiters", "S4": "recruits", "S8": "recruiters", "S9": "recruits", "S5": "recruiters"}
W8 = [f"{k}_{v}_{mo}" for mo in ("R", "P") for v in ("true", "est") for k in ("F", "C")]
WS = ["H"] + W8
EST = {"naive": "share", "rds2": "rds2", "rds1": "rds1", "lu": "lu", "rds1_t": "rds1_t"}
MAIN = ("naive", "rds2", "rds1", "lu")
NBOOT = 2000


def val(x):
    if x is None:
        return np.nan
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if math.isfinite(x) else np.nan


def get(rec, run, w, key):
    d = rec[run] if w == "H" else rec[run].get(w)
    return np.nan if d is None else val(d.get(key))


def rmse(x, truth):
    return float(math.sqrt(np.mean((x - truth) ** 2)))


def summarise(cell, rows):
    R = [o for o in rows if o.get("reached")]
    base = {"cell": cell, "desc": DESC.get(cell, cell), "slow": WHO.get(cell, ""), "studies": len(rows), "reached": len(R)}
    if not R:
        return [base]
    truth = float(R[0]["truth"]); base["truth"] = truth
    n = len(R)
    rng = np.random.default_rng(20261116)
    idx = rng.integers(0, n, size=(NBOOT, n))
    X = {(w, e, run): np.array([get(o, run, w, key) for o in R], dtype=float) for w in WS for e, key in EST.items() for run in ("dep", "N1")}
    use = {}
    for w in WS:
        for e in EST:
            use[(w, e)] = np.isfinite(X[(w, e, "dep")]) & np.isfinite(X[(w, e, "N1")]) & np.isfinite(X[("H", e, "dep")]) & np.isfinite(X[("H", e, "N1")])
    common = np.ones(n, dtype=bool)
    for w in WS:
        for e in MAIN:
            common &= use[(w, e)]
    base["common"] = int(common.sum())

    def boot_rmse_diff(x, y, ok):
        """RMSE(x) - RMSE(y) over the studies in ok, with a percentile interval"""
        if ok.sum() < 2:
            return np.nan, np.nan, np.nan
        d = rmse(x[ok], truth) - rmse(y[ok], truth)
        sx = np.where(ok, (x - truth) ** 2, np.nan)[idx]; sy = np.where(ok, (y - truth) ** 2, np.nan)[idx]
        with np.errstate(invalid="ignore"):
            b = np.sqrt(np.nanmean(sx, axis=1)) - np.sqrt(np.nanmean(sy, axis=1))
        b = b[np.isfinite(b)]
        return float(d), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    out = []
    for w in WS:
        for e in EST:
            row = dict(base); row.update(weighting=w, est=e)
            ok = use[(w, e)]; row["usable"] = int(ok.sum())
            if ok.sum() < 2:
                out.append(row); continue
            xd = X[(w, e, "dep")]; xn = X[(w, e, "N1")]; hd = X[("H", e, "dep")]; hn = X[("H", e, "N1")]
            d = (xd - xn)[ok]; dh = (hd - hn)[ok]
            row["loss"] = float(d.mean()); row["loss_se"] = float(d.std(ddof=1) / math.sqrt(len(d)))
            row["loss_H"] = float(dh.mean()); row["loss_H_se"] = float(dh.std(ddof=1) / math.sqrt(len(dh)))
            row["change"] = float((d - dh).mean()); row["change_se"] = float((d - dh).std(ddof=1) / math.sqrt(len(d)))
            row["vs_neutral"] = float((xd - hn)[ok].mean())
            if w != "H" and dh.mean() != 0:
                row["removed"] = float(1.0 - d.mean() / dh.mean())
                db = np.where(ok, xd - xn, np.nan)[idx]; hb = np.where(ok, hd - hn, np.nan)[idx]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rem = 1.0 - np.nanmean(db, axis=1) / np.nanmean(hb, axis=1)
                rem = rem[np.isfinite(rem)]
                if len(rem):
                    row["removed_lo"] = float(np.percentile(rem, 2.5)); row["removed_hi"] = float(np.percentile(rem, 97.5))
            ns = (xn - hn)[ok]
            row["null_mean"] = float(ns.mean()); row["null_sd"] = float(ns.std(ddof=1))
            for run, x in (("dep", xd), ("N1", xn)):
                row[f"{run}_err"] = float(x[ok].mean() - truth); row[f"{run}_sd"] = float(x[ok].std(ddof=1)); row[f"{run}_rmse"] = rmse(x[ok], truth)
            row["sd_ratio"] = float(xd[ok].std(ddof=1) / hd[ok].std(ddof=1)) if hd[ok].std(ddof=1) > 0 else np.nan
            if common.sum() > 1 and e in MAIN:
                row["rmse_common"] = rmse(xd[common], truth); row["err_common"] = float(xd[common].mean() - truth)
            if e in ("rds1", "rds1_t", "lu"):
                both = ok & use[(w, "rds2")]
                row["n_vs_rds2"] = int(both.sum())
                row["rmse_minus_rds2"], row["rmse_minus_rds2_lo"], row["rmse_minus_rds2_hi"] = boot_rmse_diff(xd, X[(w, "rds2", "dep")], both)
            if w != "H":
                row["rmse_minus_unweighted"], row["rmse_minus_unweighted_lo"], row["rmse_minus_unweighted_hi"] = boot_rmse_diff(xd, hd, ok)
                ww = [o["dep"].get(w) for o in R]
                mw = np.array([val(q["max_w"]) if q else np.nan for q in ww]); sw = np.array([val(q["sum_w"]) if q else np.nan for q in ww])
                cap = np.array([val(q["at_cap"]) if q else np.nan for q in ww])
                row["maxw_mean"] = float(np.nanmean(mw)); row["sumw_mean"] = float(np.nanmean(sw)); row["cap_rate"] = float(np.nanmean(cap > 0))
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--p3i", default=None)
    ap.add_argument("--cells", nargs="*", default=CELLS); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    table = []
    for c in a.cells:
        path = os.path.join(a.out_dir, f"p6_{c}_temp99_n807.jsonl")
        if not os.path.exists(path):
            print(f"missing: {path}"); continue
        table += summarise(c, [json.loads(l) for l in open(path)])
    keys = []
    for row in table:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(a.csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader()
        for row in table:
            wr.writerow(row)
    print(f"wrote {a.csv}: {len(table)} rows")
    if a.p3i and os.path.exists(a.p3i):          # reading gate: the naive share and RDS-II against the phase 4 weights table
        ref = {r["cell"]: r for r in csv.DictReader(open(a.p3i))}
        worst = 0.0; cnt = 0
        for row in table:
            c = row["cell"]
            if c not in ref or "loss" not in row or row["est"] not in ("naive", "rds2"):
                continue
            w = row["weighting"]; r = ref[c]
            if row["est"] == "naive":
                cmp = [("loss", "H_delta_mean")] if w == "H" else [("loss", f"{w}_delta_mean"), ("removed", f"{w}_removed"), ("null_sd", f"{w}_null_sd"), ("dep_sd", f"{w}_share_sd")]
            else:
                cmp = [("loss", "H_delta_rds2_mean")] if w == "H" else [("loss", f"{w}_delta_rds2_mean")]
            for mine, theirs in cmp:
                if mine in row and r.get(theirs) not in (None, ""):
                    worst = max(worst, abs(row[mine] - float(r[theirs]))); cnt += 1
        print(f"reading gate: {cnt} figures for the naive share and RDS-II against {os.path.basename(a.p3i)}, largest difference {worst:.2e} "
              f"({'PASS' if worst < 1e-9 else 'FAIL'})")
    if a.quiet:
        return
    pc = lambda x: "    n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{100 * x:7.2f}"
    for row in table:
        if "loss" not in row or row["est"] not in MAIN:
            continue
        extra = f"  removed {pc(row.get('removed'))}%  null sd {pc(row.get('null_sd'))}  sd ratio {row.get('sd_ratio', float('nan')):.2f}" if row["weighting"] != "H" else ""
        print(f"{row['cell']:3s} {row['weighting']:9s} {row['est']:6s} n {row['usable']:4d}  loss {pc(row['loss'])} (se {pc(row['loss_se'])})  dep err {pc(row['dep_err'])} sd {pc(row['dep_sd'])} rmse {pc(row['dep_rmse'])}{extra}")


if __name__ == "__main__":
    main()
