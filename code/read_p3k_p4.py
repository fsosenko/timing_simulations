"""read_p3k.py -- read the phase 3k output into c20_phase3k_table_v1.csv and render the tables of the results document
(table_p3k_output.md).  The campaign-model cells (C1, C3, C4) are summarised by summarise() of read_p3c.py and the real-study-model
cell (D_C3) by summarise() of read_p3d.py, both imported unchanged, so the rates are computed exactly as in phases 3c and 3d
(a rejection is a two-sided p <= 0.05).  The reference rows (null and C5) are read from the phase 3c and 3d tables.
Written after the runs started (13 November 2026).  Usage: python3 read_p3k.py"""
import json, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/home/claude/c20_phase3c"); sys.path.insert(0, "/home/claude/c20_phase3d")
import read_p3c as r3c
import read_p3d as r3d

OUT = "/home/claude/c20_phase4/out/p3k"
CAMP = ["C1", "C3", "C4"]
DESC = {"C1": "K-C1: preference ψ = 3, simultaneous handout", "C3": "K-C3: minority uptake 0.7", "C4": "K-C4: code race, minority clocks at half rate",
        "A1": "null (phase 3c)", "C5": "preference ψ = 20 (phase 3c)"}
TESTS = ["strat_mean_all", "condperm_mean_all", "strat_late_all", "strat_mean_win", "condperm_mean_win", "strat_late_win"]


def se(p, n):
    return float(np.sqrt(max(p, 0) * max(100 - p, 0) / n)) if n else float("nan")


def main():
    L = []
    # ---------------- campaign model
    rows = []
    for arm in CAMP:
        df = r3c.load(f"{OUT}/{arm}_temp99_n807.jsonl")
        r = r3c.summarise(df, None)
        nm = pd.to_numeric(df["n_min_all"], errors="coerce"); nj = pd.to_numeric(df["n_maj_all"], errors="coerce")
        r["min_share_recruits_mean"] = float((nm / (nm + nj)).mean()); r["min_share_recruits_sd"] = float((nm / (nm + nj)).std(ddof=1))
        r["model"] = "campaign"; r["cell"] = "K-" + arm
        for k in TESTS:
            r[k + "_se"] = se(r[k], r[k + "_n"])
        rows.append(r)
    tc = pd.DataFrame(rows)
    ref = pd.read_csv("/home/claude/c20_phase4/tables/c20_phase4_p3c_table_v1.csv")
    ref = ref[(ref["pop"] == "temp99") & (ref["n"] == 807) & (ref["arm"].isin(["A1", "C5"]))]
    L.append("Table 1. Campaign model, balanced population, n = 807: rejection rates at 5% (per cent; Monte Carlo SE in brackets; 1,000 studies per cell). "
             "Strata are the recruiter's finish day. The rows marked (phase 3c) are read from `c20_phase3c_table_v1.csv`.\n")
    L.append("| Cell | tests computed | strat. mean, all | cond. perm. mean, all | strat. late, all | strat. mean, window | strat. late, window | minority share of recruits | observed strat. mean (days) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in tc.iterrows():
        a = str(r["arm"])
        L.append(f"| {DESC[a]} | {int(r['strat_mean_all_n'])} | {r['strat_mean_all']:.1f} ({r['strat_mean_all_se']:.1f}) | {r['condperm_mean_all']:.1f} ({r['condperm_mean_all_se']:.1f}) | "
                 f"{r['strat_late_all']:.1f} ({r['strat_late_all_se']:.1f}) | {r['strat_mean_win']:.1f} ({r['strat_mean_win_se']:.1f}) | {r['strat_late_win']:.1f} ({r['strat_late_win_se']:.1f}) | "
                 f"{r['min_share_recruits_mean']:.3f} | {r['strat_mean_all_obs']:+.3f} |")
    for _, r in ref.iterrows():
        a = str(r["arm"])
        L.append(f"| {DESC[a]} | {int(r['strat_mean_all_n'])} | {r['strat_mean_all']:.1f} | {r['condperm_mean_all']:.1f} | {r['strat_late_all']:.1f} | {r['strat_mean_win']:.1f} | {r['strat_late_win']:.1f} | "
                 f"{r['n_min_all_mean'] / (r['n_min_all_mean'] + r['n_maj_all_mean']):.3f} | {r['strat_mean_all_obs']:+.3f} |")
    L.append("\nTable 2. Campaign model: structure of the new cells (means per study).\n")
    L.append("| Cell | strata with both groups | minority recruits | majority recruits | recruits in window | stop (days) |")
    L.append("|---|---|---|---|---|---|")
    for _, r in tc.iterrows():
        L.append(f"| K-{r['arm']} | {r['n_strata_all_mean']:.1f} | {r['n_min_all_mean']:.0f} | {r['n_maj_all_mean']:.0f} | {r['n_win_mean']:.0f} | {r['stop_time_mean']:.1f} |")
    # ---------------- real-study model
    dfd = r3d.load(f"{OUT}/D_C3_temp99_n807.jsonl")
    rd = r3d.summarise(dfd)
    rd["model"] = "real-study"; rd["cell"] = "K-D-C3"
    for k in r3d.WF + r3d.LISTS:
        rd[k + "_se"] = se(rd[k], rd[k + "_n"])
    # the first 1,200 studies alone (the studies the registration named before amendment 1)
    first = dfd[dfd["seed"] < 1_000_000 + 1200]
    rf = r3d.summarise(first)
    refd = pd.read_csv("/home/claude/c20_phase4/tables/c20_phase4_p3d_table_v1.csv")
    refd = refd[(refd["pop"] == "temp99") & (refd["arm"].isin(["A1", "C5"]))]
    L.append("\nTable 3. Real-study model, balanced population, n = 807: rejection rates at 5% among reached studies (per cent; Monte Carlo SE in brackets). "
             "Strata are the recruiter's finish day and six-hour block. The rows marked (phase 3d) are read from `c20_phase3d_table_v1.csv`.\n")
    L.append("| Cell | studies | reached | reach rate | strat. mean | strat. late | strat. rank | D1 | D3 | D5 | D2f | pooled median (window) | pooled mean (window) | Δ(N1), points |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    def line(lab, r, with_se):
        f = (lambda k: f"{r[k]:.1f} ({se(r[k], r[k + '_n']):.1f})") if with_se else (lambda k: f"{r[k]:.1f}")
        return (f"| {lab} | {int(r['studies_all'])} | {int(r['reached'])} | {r['reach_rate']:.2f} | {f('strat_mean_all')} | {f('strat_late_all')} | {f('strat_rank_all')} | "
                f"{f('p1')} | {f('p3')} | {f('p5')} | {f('p2')} | {f('pooled_median_win')} | {f('pooled_mean_win')} | {r['delta_N1_mean'] * 100:+.2f} |")
    L.append(line("K-D-C3: minority uptake 0.7 (2,400 studies, amendment 1)", rd, True))
    L.append(line("K-D-C3, the first 1,200 studies only", rf, True))
    for _, r in refd.iterrows():
        L.append(line("null (phase 3d)" if str(r["arm"]) == "A1" else "preference ψ = 20 (phase 3d)", r, False))
    L.append("\nTable 4. Real-study model: structure of the new cell (means over reached studies).\n")
    L.append("| Cell | mixed families | sibling pairs | cells with both groups | minority share, dep | minority share, N1 | stop (days) | observed strat. mean (days) | observed D5 (days) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    L.append(f"| K-D-C3 | {rd['n_mixed_mean']:.0f} | {rd['n_pairs_mean']:.0f} | {rd['n_strata_all_mean']:.0f} | {rd['share_dep_mean']:.3f} | {rd['share_N1_mean']:.3f} | "
             f"{rd['cal_stop_time_mean']:.1f} | {rd['strat_mean_all_obs']:+.3f} | {rd['d5_obs']:+.3f} |")
    out = pd.concat([tc.assign(studies_all=tc["studies"]), pd.DataFrame([rd]), pd.DataFrame([dict(rf, cell="K-D-C3 first 1200", model="real-study")])], ignore_index=True, sort=False)
    out.to_csv("/home/claude/c20_phase4/tables/c20_phase4_p3k_table_v1.csv", index=False)
    open("/home/claude/c20_phase4/tables/table_p3k_p4_output.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
