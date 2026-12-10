"""read_p3l.py -- read the phase 3l output (output/L1.jsonl ... output/L8.jsonl) into c20_phase3l_table_v1.csv and render the
tables of the results document (table_p3l_output.md).

Written 13 November 2026 after the runs started and before any output file was read.  Conventions fixed here, before reading:

  * Every figure is over the studies in which BOTH runs of the pair (dep and N1) reached the target size.
  * An estimator is "usable" in a run if it is a finite number there.  The paired contrast of an estimator (dep minus N1) is
    over the reached studies in which it is usable in both runs.
  * "Passed on" = mean paired contrast of the estimator / mean paired contrast of the naive share, both over the SAME studies
    (those in which the estimator's contrast exists); SE by bootstrap over studies (2,000 resamples, fixed seed).
  * Mean error and RMSE against the truth are over each estimator's own usable reached studies, run by run (the campaign's
    convention, parse_c20.py).  The same figures over the studies in which all four estimators are usable in both runs are
    computed as a check ("common" columns); predictions are scored on the first.
  * "The four estimators" of prediction LP7 are the naive share, RDS-II, RDS-I and Lu's estimator in full (equation 10).

Usage: python3 -I read_p3l.py [--out-dir output] [--cells L1 L2 ...] [--tag v1]
"""
import argparse, json, math
import numpy as np, pandas as pd

HERE = "/home/claude/c20_phase4/tables"
CELLS = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"]
DESC = {"L1": "C, recruits ×2, ψ 1", "L2": "C, recruiters ×2, ψ 1", "L3": "C, recruits ×2, ψ 3, σ_r 0.5", "L4": "C, recruiters ×2, ψ 3, σ_r 0.5",
        "L5": "D, recruits ×2, ψ 1", "L6": "D, recruiters ×2, ψ 1", "L7": "D, recruits ×2, ψ 3, σ_r 0.5", "L8": "D, recruiters ×2, ψ 3, σ_r 0.5"}
EST = ["naive", "rds2", "rds1", "lu_full", "lu_simple", "lu_full_noseed"]
FOUR = ["naive", "rds2", "rds1", "lu_full"]
NAME = {"naive": "naive share", "rds2": "RDS-II", "rds1": "RDS-I", "lu_full": "Lu (eq. 10)", "lu_simple": "Lu, simplified", "lu_full_noseed": "Lu (eq. 10), seeds out"}
NBOOT = 2000


def val(x):
    """a finite float or nan"""
    if x is None:
        return np.nan
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if math.isfinite(x) else np.nan


def col(rows, run, key):
    return np.array([val(r[run].get(key)) for r in rows], dtype=float)


def summarise(cell, rows):
    r = {"cell": cell, "desc": DESC.get(cell, cell), "studies": len(rows)}
    r["reached_dep"] = int(sum(bool(o["reached_dep"]) for o in rows)); r["reached_N1"] = int(sum(bool(o["reached_N1"]) for o in rows))
    R = [o for o in rows if o["reached"]]
    r["reached"] = len(R); r["reach_rate"] = len(R) / len(rows) if rows else np.nan
    if not R:
        return r
    truth = float(R[0]["truth"]); r["truth"] = truth
    rng = np.random.default_rng(20261113)
    idx_all = rng.integers(0, len(R), size=(NBOOT, len(R)))
    D = {e: col(R, "dep", e) for e in EST}; N = {e: col(R, "N1", e) for e in EST}
    dn = D["naive"] - N["naive"]
    for e in EST:
        d = D[e] - N[e]; ok = np.isfinite(d)
        r[f"{e}_delta_n"] = int(ok.sum())
        r[f"{e}_delta_mean"] = float(np.mean(d[ok])); r[f"{e}_delta_se"] = float(np.std(d[ok], ddof=1) / math.sqrt(ok.sum()))
        r[f"{e}_delta_sd"] = float(np.std(d[ok], ddof=1))
        # share of the naive loss passed on, over the same studies
        num = np.where(ok, d, np.nan); den = np.where(ok, dn, np.nan)
        r[f"{e}_passed"] = float(np.nanmean(num) / np.nanmean(den))
        b = np.nanmean(num[idx_all], axis=1) / np.nanmean(den[idx_all], axis=1)
        r[f"{e}_passed_se"] = float(np.std(b, ddof=1))
        r[f"{e}_naive_delta_same_studies"] = float(np.nanmean(den))
        for run, X in (("dep", D[e]), ("N1", N[e])):
            u = np.isfinite(X)
            r[f"{e}_{run}_usable"] = int(u.sum())
            r[f"{e}_{run}_err"] = float(np.mean(X[u] - truth)); r[f"{e}_{run}_rmse"] = float(np.sqrt(np.mean((X[u] - truth) ** 2)))
            r[f"{e}_{run}_sd"] = float(np.std(X[u], ddof=1))
    # the common set: all four estimators usable in both runs
    com = np.ones(len(R), dtype=bool)
    for e in FOUR:
        com &= np.isfinite(D[e]) & np.isfinite(N[e])
    r["common_n"] = int(com.sum())
    for e in FOUR:
        for run, X in (("dep", D[e]), ("N1", N[e])):
            r[f"{e}_{run}_rmse_common"] = float(np.sqrt(np.mean((X[com] - truth) ** 2)))
        d = (D[e] - N[e])[com]
        r[f"{e}_delta_mean_common"] = float(np.mean(d)); r[f"{e}_passed_common"] = float(np.mean(d) / np.mean(dn[com]))
    for run in ("dep", "N1"):
        rm = {e: r[f"{e}_{run}_rmse"] for e in FOUR}
        r[f"smallest_rmse_{run}"] = min(rm, key=rm.get)
        rc = {e: r[f"{e}_{run}_rmse_common"] for e in FOUR}
        r[f"smallest_rmse_{run}_common"] = min(rc, key=rc.get)
    # the two forms of Lu's estimator, and the seeds
    r["lu_full_minus_simple_delta_points"] = 100 * (r["lu_full_delta_mean"] - r["lu_simple_delta_mean"])
    for run, X in (("dep", D), ("N1", N)):
        r[f"lu_rmse_ratio_full_to_simple_{run}"] = r[f"lu_full_{run}_rmse"] / r[f"lu_simple_{run}_rmse"]
        both = np.isfinite(X["lu_full"]) & np.isfinite(X["lu_full_noseed"])
        r[f"lu_noseed_minus_full_{run}_points"] = 100 * float(np.mean(X["lu_full_noseed"][both] - X["lu_full"][both]))
        r[f"lu_rmse_over_rds2_{run}"] = r[f"lu_full_{run}_rmse"] / r[f"rds2_{run}_rmse"]
    # structure and the ingredients of Lu's estimator
    for k in ("cA", "cB", "DA", "DB", "same_group", "minority_recruiter_share_of_minority", "minority_recruiter_share_of_majority", "stop_time", "mixed_families"):
        for run in ("dep", "N1"):
            x = col(R, run, k); r[f"{k}_{run}_mean"] = float(np.nanmean(x))
    for k in ("cA", "cB", "DA", "DB"):
        d = col(R, "dep", k) - col(R, "N1", k); ok = np.isfinite(d)
        r[f"{k}_delta_mean"] = float(np.mean(d[ok])); r[f"{k}_delta_se"] = float(np.std(d[ok], ddof=1) / math.sqrt(ok.sum()))
    return r


def render(t):
    L = []
    pt = lambda x: f"{100 * x:+.2f}"
    L.append("Table 1. Paired contrast Δ of each estimator (dep minus N1; points; SE in brackets), over the studies in which both runs reached 807. "
             "C: campaign delay model; D: second delay model. Estimators in the order naive share, RDS-II, RDS-I, Lu.\n")
    L.append("| Cell | studies | reached | Δ naive | Δ RDS-II | Δ RDS-I | Δ Lu (eq. 10) |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        L.append(f"| {r['cell']}: {r['desc']} | {int(r['studies'])} | {int(r['reached'])} | " +
                 " | ".join(f"{pt(r[e + '_delta_mean'])} ({100 * r[e + '_delta_se']:.2f})" for e in FOUR) + " |")
    L.append("\nTable 2. Share of the naive loss passed on (per cent; bootstrap SE over studies in brackets; n = studies in which the estimator is usable in both runs).\n")
    L.append("| Cell | RDS-II | RDS-I | Lu (eq. 10) | Lu, simplified | n RDS-II / RDS-I / Lu |")
    L.append("|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        L.append(f"| {r['cell']}: {r['desc']} | " + " | ".join(f"{100 * r[e + '_passed']:.0f}% ({100 * r[e + '_passed_se']:.0f})" for e in ("rds2", "rds1", "lu_full", "lu_simple")) +
                 f" | {int(r['rds2_delta_n'])} / {int(r['rds1_delta_n'])} / {int(r['lu_full_delta_n'])} |")
    for run, lab in (("dep", "under the violation (the dep runs)"), ("N1", "with no violation (the N1 runs)")):
        L.append(f"\nTable {3 if run == 'dep' else 4}. Accuracy {lab}: mean error against the truth and RMSE (points), each estimator over its own usable studies.\n")
        L.append("| Cell | naive: error, RMSE | RDS-II: error, RMSE | RDS-I: error, RMSE | Lu (eq. 10): error, RMSE | smallest RMSE | usable naive / RDS-II / RDS-I / Lu | Lu RMSE over RDS-II's |")
        L.append("|---|---|---|---|---|---|---|---|")
        for _, r in t.iterrows():
            L.append(f"| {r['cell']}: {r['desc']} | " + " | ".join(f"{pt(r[f'{e}_{run}_err'])}, {100 * r[f'{e}_{run}_rmse']:.2f}" for e in FOUR) +
                     f" | {NAME[r[f'smallest_rmse_{run}']]} | " + " / ".join(str(int(r[f'{e}_{run}_usable'])) for e in FOUR) + f" | {r[f'lu_rmse_over_rds2_{run}']:.2f} |")
    L.append("\nTable 5. The forms of Lu's estimator: paired Δ (points), RMSE (points) and the effect of leaving the six seeds out.\n")
    L.append("| Cell | Δ eq. 10 | Δ simplified | difference | RMSE dep: eq. 10 / simplified (ratio) | RMSE N1: eq. 10 / simplified (ratio) | seeds out minus all, dep | seeds out minus all, N1 | Δ seeds out |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        L.append(f"| {r['cell']} | {pt(r['lu_full_delta_mean'])} | {pt(r['lu_simple_delta_mean'])} | {r['lu_full_minus_simple_delta_points']:+.3f} | "
                 f"{100 * r['lu_full_dep_rmse']:.2f} / {100 * r['lu_simple_dep_rmse']:.2f} ({r['lu_rmse_ratio_full_to_simple_dep']:.2f}) | "
                 f"{100 * r['lu_full_N1_rmse']:.2f} / {100 * r['lu_simple_N1_rmse']:.2f} ({r['lu_rmse_ratio_full_to_simple_N1']:.2f}) | "
                 f"{r['lu_noseed_minus_full_dep_points']:+.3f} | {r['lu_noseed_minus_full_N1_points']:+.3f} | {pt(r['lu_full_noseed_delta_mean'])} |")
    L.append("\nTable 6. Structure of the cells and the ingredients of Lu's estimator (means over reached studies). s(maj→min): mean share of sampled majority members' contacts "
             "who are minority; s(min→maj): mean share of sampled minority members' contacts who are majority (population values 0.133 and 0.400).\n")
    L.append("| Cell | same-group recruiting, dep / N1 | minority recruiter: of minority / of majority recruits (dep) | stop, dep / N1 (days) | mixed families, dep | s(maj→min) N1, Δ | s(min→maj) N1, Δ | harmonic degree maj / min (dep) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        L.append(f"| {r['cell']} | {r['same_group_dep_mean']:.3f} / {r['same_group_N1_mean']:.3f} | {r['minority_recruiter_share_of_minority_dep_mean']:.2f} / {r['minority_recruiter_share_of_majority_dep_mean']:.2f} | "
                 f"{r['stop_time_dep_mean']:.1f} / {r['stop_time_N1_mean']:.1f} | {r['mixed_families_dep_mean']:.0f} | "
                 f"{r['cA_N1_mean']:.4f}, {r['cA_delta_mean']:+.4f} ({r['cA_delta_se']:.4f}) | {r['cB_N1_mean']:.4f}, {r['cB_delta_mean']:+.4f} ({r['cB_delta_se']:.4f}) | "
                 f"{r['DA_dep_mean']:.2f} / {r['DB_dep_mean']:.2f} |")
    L.append("\nTable 7. Check: the same figures over the studies in which all four estimators are usable in both runs.\n")
    L.append("| Cell | n | passed on: RDS-II / RDS-I / Lu | RMSE dep: naive / RDS-II / RDS-I / Lu | smallest, dep | RMSE N1: naive / RDS-II / RDS-I / Lu | smallest, N1 |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        L.append(f"| {r['cell']} | {int(r['common_n'])} | " + " / ".join(f"{100 * r[e + '_passed_common']:.0f}%" for e in ("rds2", "rds1", "lu_full")) + " | " +
                 " / ".join(f"{100 * r[e + '_dep_rmse_common']:.2f}" for e in FOUR) + f" | {NAME[r['smallest_rmse_dep_common']]} | " +
                 " / ".join(f"{100 * r[e + '_N1_rmse_common']:.2f}" for e in FOUR) + f" | {NAME[r['smallest_rmse_N1_common']]} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=f"{HERE}/output"); ap.add_argument("--cells", nargs="*", default=CELLS)
    ap.add_argument("--pattern", default="{cell}.jsonl"); ap.add_argument("--tag", default="v1"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rows = []
    for c in a.cells:
        raw = [json.loads(l) for l in open(f"{a.out_dir}/{a.pattern.format(cell=c)}") if l.strip()]
        rows.append(summarise(c, raw))
    t = pd.DataFrame(rows)
    text = render(t)
    if not a.dry:
        t.to_csv(f"{HERE}/c20_phase4_p3l_table_{a.tag}.csv", index=False)
        open(f"{HERE}/table_p3l_p4_output.md", "w", encoding="utf-8").write(text)
    print(text)
    print("columns in the table:", len(t.columns))


if __name__ == "__main__":
    main()
