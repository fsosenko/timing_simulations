"""read_p3i.py -- read the phase 3i output (output/*.jsonl) into c20_phase3i_table_v1.csv (one row per cell) and render the markdown
tables of the results document (table_p3i_output.md).  Usage: python3 read_p3i.py"""
import json, os
import numpy as np
import pandas as pd

OUT = "/home/claude/c20_phase4/out/p3i"
ORDER = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S6b", "S7", "S8"]
W = [f"{k}_{v}_{mo}" for mo in ("R", "P") for v in ("true", "est") for k in ("F", "C")]
DESC = {"S0": "C, null (A1), ψ 1", "S1": "C, recruits ×2, ψ 1", "S2": "C, recruits ×2, ψ 3, σ_r 0.5", "S3": "C, recruiters ×2, ψ 3, σ_r 0.5",
        "S4": "D, recruits ×2, ψ 1", "S5": "D, recruiters ×2, ψ 3, σ_r 0.5", "S6": "C, recruits ×2, ψ 0.06", "S6b": "C, recruits ×2, ψ 0.14 (random mixing on temp99)",
        "S7": "C, recruiters ×2, ψ 1", "S8": "D, recruiters ×2, ψ 1"}
RIGHT = {"S0": "R", "S1": "R", "S2": "R", "S3": "P", "S4": "R", "S5": "P", "S6": "R", "S6b": "R", "S7": "P", "S8": "P"}


def summarise(cell, rows):
    r = dict(cell=cell, studies_all=len(rows))
    R = [o for o in rows if o.get("reached")]
    r["reached"] = len(R)
    if not R:
        return r
    dH = np.array([o["delta_H"] for o in R]); shH = np.array([o["dep"]["share"] for o in R]); shN1 = np.array([o["N1"]["share"] for o in R])
    r["H_delta_mean"] = float(dH.mean()); r["H_delta_se"] = float(dH.std(ddof=1) / np.sqrt(len(dH))); r["H_share_sd"] = float(shH.std(ddof=1))
    r["H_delta_rds2_mean"] = float(np.mean([o["delta_rds2_H"] for o in R]))
    r["N1_share_mean"] = float(shN1.mean()); r["N1_share_sd"] = float(shN1.std(ddof=1))
    r["gen_mean"] = float(np.mean([o["dep"]["gen_mean"] for o in R])); r["gen_max_mean"] = float(np.mean([o["dep"]["gen_max"] for o in R]))
    r["gen_mean_min"] = float(np.nanmean([o["dep"]["gen_mean_min"] for o in R])); r["gen_mean_maj"] = float(np.nanmean([o["dep"]["gen_mean_maj"] for o in R]))
    r["t_hard_dep"] = float(np.mean([o["dep"]["t_hard"] for o in R])); r["t_hard_N1"] = float(np.mean([o["N1"]["t_hard"] for o in R]))
    lm = np.array([o["N1"]["later_min_share"] if o["N1"]["later_min_share"] is not None else np.nan for o in R], dtype=float)
    r["N1_later_n_mean"] = float(np.mean([o["N1"]["later_n"] for o in R])); r["N1_later_drift_mean"] = float(np.nanmean(lm - shN1))
    for w in W:
        ok = [o for o in R if o.get(f"delta_{w}") is not None]
        if not ok:
            continue
        d = np.array([o[f"delta_{w}"] for o in ok]); dv = np.array([o[f"delta_{w}_vsN1"] for o in ok]); nd = np.array([o[f"null_distortion_{w}"] for o in ok])
        dh = np.array([o["delta_H"] for o in ok]); shw = np.array([o["dep"][w]["share"] for o in ok])
        r[f"{w}_n"] = len(ok)
        r[f"{w}_delta_mean"] = float(d.mean()); r[f"{w}_delta_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
        r[f"{w}_delta_vsN1_mean"] = float(dv.mean())
        r[f"{w}_null_mean"] = float(nd.mean()); r[f"{w}_null_sd"] = float(nd.std(ddof=1))
        r[f"{w}_share_sd"] = float(shw.std(ddof=1)); r[f"{w}_sd_ratio"] = float(shw.std(ddof=1) / shH.std(ddof=1)) if shH.std(ddof=1) > 0 else np.nan
        if abs(dh.mean()) > 1e-12:
            mH = dh.mean(); mR = d.mean(); vH = dh.var(ddof=1); vR = d.var(ddof=1); cov = np.cov(d, dh, ddof=1)[0, 1]; n = len(d)
            r[f"{w}_removed"] = float(1 - mR / mH)
            r[f"{w}_removed_se"] = float(np.sqrt(max((vR / mH**2 - 2 * mR * cov / mH**3 + mR**2 * vH / mH**4) / n, 0)))
        else:
            r[f"{w}_removed"] = np.nan; r[f"{w}_removed_se"] = np.nan
        r[f"{w}_maxshare_mean"] = float(np.nanmean([o["dep"][w]["max_min_weight_share"] for o in ok]))
        r[f"{w}_maxw_mean"] = float(np.mean([o["dep"][w]["max_w"] for o in ok])); r[f"{w}_maxw_max"] = float(np.max([o["dep"][w]["max_w"] for o in ok]))
        r[f"{w}_cap_rate"] = float(np.mean([o["dep"][w]["at_cap"] > 0 for o in ok]))
        r[f"{w}_sumw_mean"] = float(np.mean([o["dep"][w]["sum_w"] for o in ok]))
        r[f"{w}_delta_rds2_mean"] = float(np.mean([o[f"delta_rds2_{w}"] for o in ok]))
    return r


def main():
    rows = []
    for cell in ORDER:
        f = f"{OUT}/{cell}.jsonl"
        if os.path.exists(f):
            rows.append(summarise(cell, [json.loads(l) for l in open(f)]))
    t = pd.DataFrame(rows)
    t.to_csv("/home/claude/c20_phase4/tables/c20_phase4_p3i_table_v1.csv", index=False)
    md = []
    fmt = lambda x: f"{x * 100:+.2f}".replace("-", "−")
    rem = lambda r, w: (f"{r[f'{w}_removed'] * 100:.0f}% ({r[f'{w}_removed_se'] * 100:.0f})" if np.isfinite(r.get(f"{w}_removed", np.nan)) else "—")
    md.append("Table 1. Composition: paired Δ (points, mean; SE in brackets) under the hard stop and under each weighting with the TRUE delay distributions, and the share of the hard-stop loss removed. R: slowness in the recruits; P: in the recruiters. The right model for each cell is marked *.\n")
    md.append("| Cell | reached | Δ(H) | Δ F_true_R | removed | Δ C_true_R | removed | Δ F_true_P | removed | Δ C_true_P | removed |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        star = lambda mo: "*" if RIGHT[r["cell"]] == mo else ""
        md.append(f"| {r['cell']}: {DESC[r['cell']]} | {int(r['reached'])} | {fmt(r['H_delta_mean'])} ({r['H_delta_se']*100:.2f}) | "
                  + " | ".join(f"{fmt(r[f'{w}_delta_mean'])} ({r[f'{w}_delta_se']*100:.2f}){star(w[-1])} | {rem(r, w)}" for w in ("F_true_R", "C_true_R", "F_true_P", "C_true_P")) + " |")
    md.append("\nTable 2. The same with the delay distributions ESTIMATED from each study's own record.\n")
    md.append("| Cell | Δ F_est_R | removed | Δ C_est_R | removed | Δ F_est_P | removed | Δ C_est_P | removed |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        md.append(f"| {r['cell']} | " + " | ".join(f"{fmt(r[f'{w}_delta_mean'])} ({r[f'{w}_delta_se']*100:.2f}) | {rem(r, w)}" for w in ("F_est_R", "C_est_R", "F_est_P", "C_est_P")) + " |")
    md.append("\nTable 3. Cost and behaviour of the weights (dep run): SD across studies of the weighted minority share as a multiple of the unweighted share's SD; null distortion (mean and SD of share_w(N1) − share(N1), points); mean of the largest minority weight as a share of all minority weight; share of studies with a weight at the cap; largest weight seen; mean sum of weights (over 807).\n")
    md.append("| Cell | weighting | SD ratio | null mean (SD) | max-weight share | at cap | largest weight | Σw |")
    md.append("|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        for w in W:
            if f"{w}_delta_mean" not in r or not np.isfinite(r[f"{w}_delta_mean"]):
                continue
            md.append(f"| {r['cell']} | {w} | {r[f'{w}_sd_ratio']:.2f} | {fmt(r[f'{w}_null_mean'])} ({r[f'{w}_null_sd']*100:.2f}) | {r[f'{w}_maxshare_mean']:.3f} | {r[f'{w}_cap_rate']*100:.0f}% | {r[f'{w}_maxw_max']:.0f} | {r[f'{w}_sumw_mean']:.0f} |")
    md.append("\nTable 4. Trees and timing: mean generation of the sample (minority, majority), mean deepest generation, hard-stop day (dep, N1), and the N1 process's later arrivals (count; minority share minus the N1 sample's, points).\n")
    md.append("| Cell | gen mean (min / maj) | deepest | stop dep / N1 (days) | later arrivals | drift |")
    md.append("|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        md.append(f"| {r['cell']} | {r['gen_mean']:.1f} ({r['gen_mean_min']:.1f} / {r['gen_mean_maj']:.1f}) | {r['gen_max_mean']:.0f} | {r['t_hard_dep']:.1f} / {r['t_hard_N1']:.1f} | {r['N1_later_n_mean']:.0f} | {fmt(r['N1_later_drift_mean'])} |")
    md.append("\nTable 5. RDS-II: paired Δ of the RDS-II estimate (points) under the hard stop and under the true weightings of the right model.\n")
    md.append("| Cell | Δ RDS-II (H) | F_true (right model) | C_true (right model) | F_est (right model) | C_est (right model) |")
    md.append("|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        mo = RIGHT[r["cell"]]
        md.append(f"| {r['cell']} | {fmt(r['H_delta_rds2_mean'])} | {fmt(r[f'F_true_{mo}_delta_rds2_mean'])} | {fmt(r[f'C_true_{mo}_delta_rds2_mean'])} | {fmt(r[f'F_est_{mo}_delta_rds2_mean'])} | {fmt(r[f'C_est_{mo}_delta_rds2_mean'])} |")
    open("/home/claude/c20_phase4/tables/table_p3i_p4_output.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md)); print(f"\nwrote c20_phase3i_table_v1.csv with {len(t)} cells")


if __name__ == "__main__":
    main()
