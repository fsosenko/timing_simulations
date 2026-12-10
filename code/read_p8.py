#!/usr/bin/env python3
"""read_p8.py -- reads the study records of the drift cells of phase 8 (phase8_drift.py) into one line per cell.

usage: python3 -I read_p8.py <folder with Z*.jsonl or p8_Z*.jsonl> [--csv out.csv]

Per cell, over the studies in which the run as made ("dep") reached the target (and, for the paired figures, both runs did):
  rejection rates at the 5% level (per cent) of the stratified mean, late share and rank statistics for the five ways of cutting
  the time of issue into slots (h6, h12, d1, d1s, d2), by permutation; of the recruiter-cluster bootstrap form for h6 and d1; of
  the pooled mean and median over followed recruiters and over all recruits; of the within-family D5;
  the mean number of time slots holding both groups; the mean difference in time of issue between the groups' recruits (cal_diff);
  the mean drift multiplier met by each group's recruits; group A's share and the paired loss; the day of the stop.
Wilson 95% intervals are given for the rates of the stratified mean.
"""
import csv, glob, json, math, os, sys


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d


def rate(vals):
    """vals: p-values (None/nan where the statistic could not be computed) -> (per cent rejected, studies with a result, rejections)"""
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    k = sum(1 for x in v if x <= 0.05)
    return (100.0 * k / len(v) if v else float("nan")), len(v), k


def boot_rej(triples):
    v = [t for t in triples if t is not None and all(x is not None and not (isinstance(x, float) and math.isnan(x)) for x in t)]
    k = sum(1 for est, lo, hi in v if lo > 0 or hi < 0)
    return (100.0 * k / len(v) if v else float("nan")), len(v), k


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def pval(t, key):
    x = t.get(key)
    return x[1] if isinstance(x, list) and len(x) > 1 else None


def read_cell(path):
    R = [json.loads(l) for l in open(path) if l.strip()]
    cell = R[0]["cell"]
    dep = [r for r in R if r["reached_dep"]]
    both = [r for r in R if r["reached"]]
    out = dict(cell=cell, base=R[0]["settings"]["base"], arm=R[0]["settings"]["arm"], psi=R[0]["settings"]["psi"], drift=R[0]["settings"]["drift"],
               pop=R[0].get("pop"), studies=len(R), reached_dep=len(dep), reached_N1=sum(1 for r in R if r["reached_N1"]), reached=len(both))
    for sch in ("h6", "h12", "d1", "d1s", "d2"):
        for stat in ("strat_mean", "strat_late", "strat_rank"):
            pct, n, k = rate([pval(r["tests"][sch], stat) for r in dep])
            out[f"{stat}_{sch}"] = pct
            if stat == "strat_mean":
                out[f"{stat}_{sch}_n"] = n; lo, hi = wilson(k, n); out[f"{stat}_{sch}_lo"] = lo; out[f"{stat}_{sch}_hi"] = hi
        out[f"n_slots_{sch}"] = mean([r["tests"][sch].get("n_strata") for r in dep])
        out[f"mean_diff_{sch}"] = mean([(r["tests"][sch].get("strat_mean") or [None])[0] for r in dep])
    for sch in ("h6", "d1"):
        out[f"strat_mean_boot_{sch}"], out[f"strat_mean_boot_{sch}_n"], _ = boot_rej([r["boot"][sch]["strat_mean_boot"] for r in dep])
        out[f"strat_late_boot_{sch}"], _, _ = boot_rej([r["boot"][sch]["strat_late_boot"] for r in dep])
    for key in ("mean_win", "median_win", "mean_all", "median_all"):
        out[f"pooled_{key}"], out[f"pooled_{key}_n"], _ = rate([r["pooled"][key][1] for r in dep])
        out[f"pooled_{key}_diff"] = mean([r["pooled"][key][0] for r in dep])
    out["wf_D5"], out["wf_D5_n"], _ = rate([r["wf"]["p5"] for r in dep])
    out["n_mixed"] = mean([r["wf"]["n_mixed"] for r in dep])
    for key in ("cal_diff", "drift_mean_A", "drift_mean_B", "same_group_share", "stop_day", "n_A_recruits"):
        out[key] = mean([r[key] for r in dep])
    out["share_dep"] = mean([r["share_dep"] for r in both]); out["share_N1"] = mean([r["share_N1"] for r in both])
    d = [r["delta_N1"] for r in both]
    out["delta_N1"] = mean(d)
    out["delta_N1_se"] = (math.sqrt(sum((x - out["delta_N1"]) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else float("nan"))
    return out


def main():
    folder = sys.argv[1]
    files = sorted(glob.glob(os.path.join(folder, "*Z[0-9]*.jsonl")))
    rows = [read_cell(f) for f in files]
    if "--csv" in sys.argv:
        path = sys.argv[sys.argv.index("--csv") + 1]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"wrote {path}: {len(rows)} cells")
    f1 = lambda x: "  nan" if x != x else f"{x:5.1f}"
    print("cell base arm  psi drift    studies reached | stratified mean, per cent rejected (permutation)            | boot h6  d1 | pooled mean  median      | D5")
    print("                                             |    h6   h12    d1   d1s    d2   (95% interval for d1)       |             | followed all  foll.  all |")
    for r in rows:
        print(f"{r['cell']:<4} {r['base']:<4} {r['arm']:<4} {r['psi']:>3.0f} {r['drift']:<8} {r['studies']:>7} {r['reached_dep']:>7} | "
              + " ".join(f1(r[f'strat_mean_{s}']) for s in ("h6", "h12", "d1", "d1s", "d2"))
              + f"   ({f1(r['strat_mean_d1_lo'])}-{f1(r['strat_mean_d1_hi']).strip()})".ljust(26)
              + f" | {f1(r['strat_mean_boot_h6'])} {f1(r['strat_mean_boot_d1'])} | {f1(r['pooled_mean_win'])} {f1(r['pooled_mean_all'])} {f1(r['pooled_median_win'])} {f1(r['pooled_median_all'])} | {f1(r['wf_D5'])}")
    print()
    print("cell | late share h6  d1 | rank h6   d1 | slots h6   d1   d2 | cal_diff | drift met by A / B | same-group | A recruits | stop day | share dep / N1 | loss (points, SE)")
    for r in rows:
        print(f"{r['cell']:<4} | {f1(r['strat_late_h6'])} {f1(r['strat_late_d1'])}      | {f1(r['strat_rank_h6'])} {f1(r['strat_rank_d1'])} | "
              f"{r['n_slots_h6']:6.1f} {r['n_slots_d1']:5.1f} {r['n_slots_d2']:5.1f} | {r['cal_diff']:8.2f} | {r['drift_mean_A']:6.3f} / {r['drift_mean_B']:5.3f}   | "
              f"{r['same_group_share']:10.3f} | {r['n_A_recruits']:10.1f} | {r['stop_day']:8.1f} | {r['share_dep']:.4f} / {r['share_N1']:.4f} | "
              f"{100 * r['delta_N1']:6.2f} ({100 * r['delta_N1_se']:.2f})")


if __name__ == "__main__":
    main()
