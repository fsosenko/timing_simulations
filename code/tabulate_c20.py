"""
tabulate_c20.py — turn the parsed per-cell summaries written by parse_c20.py (the *_results_raw.txt file from
assemble_c20_results.sh) into one table, one row per cell, and write it as CSV.  Used to read the campaign against
the registered predictions.

v2 (18 Oct): reads both parse_c20.py formats (v1 header "N replicates, short S, ..." and v2 header
"N replicates, n 807, short S, ...") and adds the v2 lines: minority participants (mean, share of studies with
at least 50, share mean/median/max) and the D1 statistic's mean and SD.

Usage: python3 tabulate_c20.py c20_commands_results_raw.txt c20_grid_table_v2.csv
"""
import re, sys
import pandas as pd

NUM = r"([+\-]?\d+\.?\d*|nan)"


def f(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def parse(path):
    txt = open(path).read()
    blocks = re.split(r"^=== ", txt, flags=re.M)[1:]
    rows = []
    for b in blocks:
        r = {}
        m = re.match(r"output/(\w+?)_(temp\d+)_n(\d+)\.jsonl: (\d+) replicates,(?: n (\d+),)? short (\d+), zero-minority (\d+), truth ([\d.]+)", b)
        if not m:
            continue
        r["arm"], r["pop"], r["n"] = m.group(1), m.group(2), int(m.group(3))
        r["reps"], r["short"], r["zero_min"], r["truth"] = int(m.group(4)), int(m.group(6)), int(m.group(7)), float(m.group(8))
        r["parse_version"] = 2 if m.group(5) else 1
        m = re.search(r"mixed families mean ([\d.]+) \(min (\d+), max (\d+)\); sibling pairs mean ([\d.]+)", b)
        r["mixed"], r["mixed_min"], r["mixed_max"], r["pairs"] = f(m.group(1)), int(m.group(2)), int(m.group(3)), f(m.group(4))
        m = re.search(r"minority participants mean ([\d.]+); studies with >= 50: ([\d.]+); minority share mean ([\d.]+), median ([\d.]+), max ([\d.]+)", b)
        r["nmin_mean"], r["p_ge50"], r["share_mean"], r["share_median"], r["share_max"] = (f(m.group(1)), f(m.group(2)), f(m.group(3)), f(m.group(4)), f(m.group(5))) if m else (float("nan"),) * 5
        m = re.search(r"D1 concordance statistic mean " + NUM + r" \(SD " + NUM, b)
        r["d1_mean"], r["d1_sd"] = (f(m.group(1)), f(m.group(2))) if m else (float("nan"), float("nan"))
        for key, lab in (("D1", "within D1 order"), ("D3", "within D3 late"), ("D5", "within D5 mean delay"), ("D2f", "within D2f growth scale")):
            m = re.search(re.escape(lab) + r"\s+reject at 5%:\s+" + NUM + r"\s+\(n = (\d+)\)", b)
            r[key] = f(m.group(1)) if m else float("nan"); r[key + "_n"] = int(m.group(2)) if m else 0
        for key, lab in (("D4maj", "within D4 same-first, maj rec"), ("D4min", "within D4 same-first, min rec")):
            m = re.search(re.escape(lab) + r"\s+reject at 5%:\s+" + NUM + r"\s+\(n = (\d+)\); mean same-group-first share " + NUM, b)
            r[key] = f(m.group(1)) if m else float("nan"); r[key + "_n"] = int(m.group(2)) if m else 0; r[key + "_mean"] = f(m.group(3)) if m else float("nan")
        for key, lab in (("pooled", "pooled median diff"), ("strat_maj", "stratified, maj recruiters"), ("strat_min", "stratified, min recruiters"), ("single", "single-recruit families")):
            m = re.search(re.escape(lab) + r"\s+reject at 5%:\s+" + NUM + r"\s+\(n = (\d+)\); mean diff \(min - maj\) " + NUM + " d", b)
            r[key] = f(m.group(1)) if m else float("nan"); r[key + "_n"] = int(m.group(2)) if m else 0; r[key + "_diff"] = f(m.group(3)) if m else float("nan")
        m = re.search(r"calendar position: recruiters of minority recruits finished " + NUM + r" d later", b)
        r["cal_diff"] = f(m.group(1)) if m else float("nan")
        for key, lab in (("cmpM_true", "composition (minority-signed), true"), ("cmpM_noisy", "composition (minority-signed), noisy"),
                         ("cmpM_mz", "composition (minority-signed), noisy, mean-corrected")):
            m = re.search(re.escape(lab) + r"\s+reject at 5%:\s+" + NUM, b); r[key] = f(m.group(1)) if m else float("nan")
        for key, lab in (("cmpH_true", "composition (homophily-signed), true"), ("cmpH_noisy", "composition (homophily-signed), noisy"),
                         ("cmpH_mz", "composition (homophily-signed), noisy, mean-corrected")):
            m = re.search(re.escape(lab) + r"\s+reject at 5%:\s+" + NUM + r"\s+\(n = \d+\); mean statistic " + NUM, b)
            r[key] = f(m.group(1)) if m else float("nan"); r[key + "_stat"] = f(m.group(2)) if m else float("nan")
        for est in ("naive", "rds2", "rds1", "lu"):
            m = re.search(r"^\s+" + est + r"\s+Delta\(N1\) " + NUM + r" \(SD " + NUM + r"\)\s+Delta\(N2\) " + NUM + r" \(SD " + NUM + r"\)", b, re.M)
            r[f"dN1_{est}"], r[f"dN1_{est}_sd"], r[f"dN2_{est}"], r[f"dN2_{est}_sd"] = (f(m.group(1)), f(m.group(2)), f(m.group(3)), f(m.group(4))) if m else (float("nan"),) * 4
            m = re.search(r"^\s+" + est + r"\s+" + NUM + r"\s+\(RMSE " + NUM + r"; usable (\d+)\)", b, re.M)
            r[f"err_{est}"], r[f"rmse_{est}"], r[f"usable_{est}"] = (f(m.group(1)), f(m.group(2)), int(m.group(3))) if m else (float("nan"), float("nan"), 0)
        m = re.search(r"lineage: crossings mean ([\d.]+); largest-crossing share mean " + NUM + r"; within-cell corr\(largest share, naive error\) " + NUM, b)
        r["crossings"], r["largest"], r["lin_corr"] = (f(m.group(1)), f(m.group(2)), f(m.group(3))) if m else (float("nan"),) * 3
        m = re.search(r"study duration mean ([\d.]+) d", b); r["duration"] = f(m.group(1)) if m else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = parse(sys.argv[1])
    df.to_csv(sys.argv[2], index=False)
    print(f"{len(df)} cells -> {sys.argv[2]}")
