"""
parse_c20.py — summarise timing_sim.py replicate files (one JSON per line) per cell.

Per cell: replicates, short runs, zero-minority runs; rejection rates at 5% for the within-family tests
(D1 order, D3 late share, D5 mean delay, D2f fixed-discount growth scale, D4 same-group-first by recruiter
group), the pooled, stratified and single-recruit comparisons with the calendar-position diagnostic, and the
composition tests (minority-signed and homophily-signed; true, noisy and mean-corrected noisy composition); mean and SD of the paired contrasts Delta_n(N1) and Delta_n(N2) for
the naive share and the estimators; mean total error per estimator; mixed families; lineage index and
its within-cell correlation with the naive error.  Tolerates files from pilot run 1 (no D5/D2f/homophily).  v2 (18 Oct): the short count uses the cell's own n (the
v1 constant 807 marked every study of an n = 400 cell as short); adds the minority-participant distribution and the
mean D1 statistic (the stopping-rule check of P13/Q10).

Usage: python -I parse_c20.py out/*.jsonl
"""
import json, sys, glob
import numpy as np


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rate(ps, alpha=0.05):
    ps = np.array([p for p in ps if p is not None and p == p], dtype=float)
    if len(ps) == 0:
        return float("nan"), 0
    return float(np.mean(ps <= alpha)), len(ps)


def summarise(rows, label):
    n = len(rows)
    n_target = max(r["dep"]["n"] for r in rows)          # the cell's n (v2: was hard-coded 807, which marked every n = 400 study short)
    short = sum(1 for r in rows if r["dep"]["n"] < n_target)
    zero = sum(1 for r in rows if r["dep"]["share_min"] == 0)
    truth = rows[0]["truth"]
    print(f"=== {label}: {n} replicates, n {n_target}, short {short}, zero-minority {zero}, truth {truth:.4f}")
    mixed = np.array([r["within"]["n_mixed"] for r in rows]); pairs = np.array([r["within"]["n_pairs"] for r in rows])
    print(f"  mixed families mean {mixed.mean():.1f} (min {mixed.min()}, max {mixed.max()}); sibling pairs mean {pairs.mean():.1f}")
    nmin = np.array([r["dep"]["share_min"] * r["dep"]["n"] for r in rows]); share = np.array([r["dep"]["share_min"] for r in rows], float)
    print(f"  minority participants mean {nmin.mean():.1f}; studies with >= 50: {np.mean(nmin >= 50):.3f}; minority share mean {share.mean():.4f}, "
          f"median {np.median(share):.4f}, max {share.max():.4f}")
    d1 = np.array([r["within"]["d1"] for r in rows], float)
    print(f"  D1 concordance statistic mean {np.nanmean(d1):.4f} (SD {np.nanstd(d1):.4f}; null 0.5; n = {np.isfinite(d1).sum()})")
    for key, name in (("p1", "within D1 order"), ("p3", "within D3 late"), ("p5", "within D5 mean delay"), ("p2", "within D2f growth scale")):
        if key not in rows[0]["within"]:
            continue
        rt, k = rate([r["within"][key] for r in rows]); print(f"  {name:28} reject at 5%: {rt:6.3f}  (n = {k})")
    if "p4_maj" in rows[0]["within"]:
        for key, dkey, name in (("p4_maj", "d4_maj", "within D4 same-first, maj rec"), ("p4_min", "d4_min", "within D4 same-first, min rec")):
            rt, k = rate([r["within"][key] for r in rows]); d4 = np.array([r["within"][dkey] for r in rows], float)
            print(f"  {name:28} reject at 5%: {rt:6.3f}  (n = {k}); mean same-group-first share {np.nanmean(d4):.3f}")
    for key, name in (("pooled", "pooled median diff"), ("strat_rec0", "stratified, maj recruiters"), ("strat_rec1", "stratified, min recruiters"), ("single", "single-recruit families")):
        rt, k = rate([r["pooled"][key][1] for r in rows]); obs = np.array([r["pooled"][key][0] for r in rows if r["pooled"][key][0] is not None], float)
        md = np.nanmean(obs) if len(obs) and np.any(np.isfinite(obs)) else float("nan")
        print(f"  {name:28} reject at 5%: {rt:6.3f}  (n = {k}); mean diff (min - maj) {md:+.3f} d")
    if "cal_diff" in rows[0]["pooled"]:
        cd = np.array([r["pooled"]["cal_diff"] for r in rows], float); st_ = np.array([r["pooled"]["stop_time"] for r in rows], float)
        print(f"  calendar position: recruiters of minority recruits finished {np.nanmean(cd):+.2f} d later than those of majority recruits "
              f"(mean over studies; study length {np.nanmean(st_):.1f} d)")
    comp_keys = [("composition_true", "true"), ("composition_noisy", "noisy")]
    if "composition_noisy_mz" in rows[0]:
        comp_keys.append(("composition_noisy_mz", "noisy, mean-corrected"))
    for key, tag in comp_keys:
        rt, k = rate([r[key]["p"] for r in rows]); print(f"  {'composition (minority-signed), ' + tag:46} reject at 5%: {rt:6.3f}  (n = {k})")
    if "p_h" in rows[0]["composition_true"]:
        for key, tag in comp_keys:
            rt, k = rate([r[key]["p_h"] for r in rows]); st = np.array([r[key]["stat_h"] for r in rows], float)
            print(f"  {'composition (homophily-signed), ' + tag:46} reject at 5%: {rt:6.3f}  (n = {k}); mean statistic {np.nanmean(st):+.3f}")
    print("  paired contrasts (dep minus counterfactual), minority share / estimators:")
    for est in ("naive", "rds2", "rds1", "lu"):
        d1 = np.array([r.get(f"delta_N1_{est}") for r in rows], dtype=float); d2 = np.array([r.get(f"delta_N2_{est}") for r in rows], dtype=float)
        print(f"    {est:6} Delta(N1) {np.nanmean(d1):+.4f} (SD {np.nanstd(d1):.4f})   Delta(N2) {np.nanmean(d2):+.4f} (SD {np.nanstd(d2):.4f})")
    print("  total error (dep run, mean over replicates):")
    for est in ("naive", "rds2", "rds1", "lu"):
        v = np.array([r["dep"][est] for r in rows], dtype=float)
        print(f"    {est:6} {np.nanmean(v) - truth:+.4f}  (RMSE {np.sqrt(np.nanmean((v - truth) ** 2)):.4f}; usable {np.sum(np.isfinite(v))})")
    lin_n = np.array([r["dep"]["lineage"]["n_crossings"] for r in rows]); lin_s = np.array([r["dep"]["lineage"]["largest_share"] for r in rows], dtype=float)
    err = np.array([r["dep"]["naive"] for r in rows], float) - truth
    ok = np.isfinite(lin_s) & np.isfinite(err)
    corr = np.corrcoef(lin_s[ok], err[ok])[0, 1] if ok.sum() > 3 and np.std(lin_s[ok]) > 0 and np.std(err[ok]) > 0 else float("nan")
    print(f"  lineage: crossings mean {lin_n.mean():.1f}; largest-crossing share mean {np.nanmean(lin_s):.3f}; "
          f"within-cell corr(largest share, naive error) {corr:+.3f} (n = {ok.sum()})")
    dur = np.array([r["dep"]["stop_time"] for r in rows], dtype=float)
    print(f"  study duration mean {np.nanmean(dur):.1f} d")


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob("c20_pilot/*.jsonl"))
    for p in paths:
        rows = load(p)
        if rows:
            summarise(rows, p)
