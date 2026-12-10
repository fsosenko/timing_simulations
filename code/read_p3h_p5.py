"""read_p3h.py -- read the phase 3h output (output/*_temp99_n807.jsonl) into c20_phase3h_table_v1.csv (one row per cell) and render the
markdown tables of the results document (table_p3h_output.md), so that every figure in that document comes from the csv.
Usage: python3 read_p3h.py"""
import glob, json, math, os
import numpy as np
import pandas as pd

OUT = "/home/claude/c20_phase5/read/p3h"
RULES = ("H", "O", "Mp", "Up", "Ma", "Ua")
ORDER = ["S7", "S8"]
N_TARGET = 807


def load(cell):
    rows = []
    for line in open(f"{OUT}/{cell}_temp99_n807.jsonl"):
        rows.append(json.loads(line))
    return rows


def summarise(cell, rows):
    r = dict(cell=cell, studies_all=len(rows))
    reached = [o for o in rows if o.get("reached")]
    r["reached"] = len(reached)
    if not reached:
        return r
    r["horizon_ok"] = int(sum(1 for o in reached if o.get("horizon_ok")))
    r["same_group_share_mean"] = float(np.mean([o["same_group_share"] for o in reached]))
    r["t_hard_mean"] = float(np.mean([o["t_hard_dep"] for o in reached]))
    r["inflight_hard_mean"] = float(np.mean([o["inflight_hard_dep"] for o in reached]))
    r["inflight_hard_min_mean"] = float(np.nanmean([o["inflight_hard_min_dep"] if o["inflight_hard_min_dep"] is not None else np.nan for o in reached]))
    dH = np.array([o["H"]["delta_share"] for o in reached])
    for rule in RULES:
        d = np.array([o[rule]["delta_share"] for o in reached], dtype=float)
        d2 = np.array([o[rule]["delta_rds2"] if o[rule]["delta_rds2"] is not None else np.nan for o in reached], dtype=float)
        r[f"{rule}_delta_mean"] = float(np.mean(d)); r[f"{rule}_delta_sd"] = float(np.std(d, ddof=1)); r[f"{rule}_delta_se"] = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        r[f"{rule}_delta_rds2_mean"] = float(np.nanmean(d2))
        if rule != "H":
            diff = d - dH                                   # per-study repair (positive = loss reduced)
            r[f"{rule}_repair_mean"] = float(np.mean(diff)); r[f"{rule}_repair_se"] = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
            r[f"{rule}_removed"] = float(1.0 - np.mean(d) / np.mean(dH)) if abs(np.mean(dH)) > 1e-12 else np.nan
            # se of the removed fraction by the delta method on the ratio of means (paired)
            mH = np.mean(dH); mR = np.mean(d); vH = np.var(dH, ddof=1); vR = np.var(d, ddof=1); cov = np.cov(d, dH, ddof=1)[0, 1]; n = len(d)
            if abs(mH) > 1e-12:
                var_ratio = (vR / mH**2 - 2 * mR * cov / mH**3 + mR**2 * vH / mH**4) / n
                r[f"{rule}_removed_se"] = float(np.sqrt(max(var_ratio, 0.0)))
        nf = np.array([o[rule]["dep"]["n_final"] for o in reached], dtype=float)
        r[f"{rule}_nfinal_mean"] = float(np.mean(nf)); r[f"{rule}_nfinal_sd"] = float(np.std(nf, ddof=1)); r[f"{rule}_nfinal_min"] = int(nf.min()); r[f"{rule}_nfinal_max"] = int(nf.max())
        r[f"{rule}_overrun_rate"] = float(np.mean([o[rule]["dep"]["overrun"] for o in reached]))
        r[f"{rule}_shortfall_mean"] = float(np.mean([o[rule]["dep"]["shortfall"] for o in reached]))
        r[f"{rule}_excess_mean"] = float(np.mean([max(0, o[rule]["dep"]["n_final"] - N_TARGET) for o in reached]))
        r[f"{rule}_npost_mean"] = float(np.mean([o[rule]["dep"]["n_post"] for o in reached]))
        pm = np.array([o[rule]["dep"]["share_min_post"] if o[rule]["dep"]["share_min_post"] is not None else np.nan for o in reached], dtype=float)
        r[f"{rule}_post_min_mean"] = float(np.nanmean(pm)) if np.isfinite(pm).any() else np.nan
        r[f"{rule}_share_dep_mean"] = float(np.mean([o[rule]["dep"]["share_min"] for o in reached]))
        r[f"{rule}_share_N1_mean"] = float(np.mean([o[rule]["N1"]["share_min"] for o in reached]))
        if rule != "H":
            tc = np.array([o[rule]["dep"]["Tc"] for o in reached], dtype=float); th = np.array([o["t_hard_dep"] for o in reached], dtype=float)
            r[f"{rule}_Tc_mean"] = float(np.mean(tc)); r[f"{rule}_lead_mean"] = float(np.mean(th - tc))
            if rule != "O":
                E = np.array([o[rule]["dep"].get("diag_E", np.nan) for o in reached], dtype=float)
                post = np.array([o[rule]["dep"]["n_post"] for o in reached], dtype=float)
                ok = np.isfinite(E) & (E > 0)
                r[f"{rule}_pred_ratio_mean"] = float(np.mean(post[ok] / E[ok])) if ok.any() else np.nan     # realised / predicted redemptions after the close
                forced = np.array([bool(o[rule]["dep"].get("diag_forced", False)) for o in reached])
                r[f"{rule}_forced_rate"] = float(np.mean(forced))
                nf1 = np.array([o[rule]["N1"]["n_final"] for o in reached], dtype=float)
                r[f"{rule}_nfinal_N1_mean"] = float(np.mean(nf1))
    return r


def main():
    rows = []
    for cell in ORDER:
        if os.path.exists(f"{OUT}/{cell}_temp99_n807.jsonl"):
            rows.append(summarise(cell, load(cell)))
    t = pd.DataFrame(rows)
    t.to_csv("/home/claude/c20_phase5/tables/c20_phase5_p3h_table_v1.csv", index=False)
    DESC = {"S0": "C, null (A1), ψ 1", "S1": "C, recruits ×2, ψ 1", "S2": "C, recruits ×2, ψ 3, σ_r 0.5", "S3": "C, recruiters ×2, ψ 3, σ_r 0.5",
            "S4": "D, recruits ×2, ψ 1", "S5": "D, recruiters ×2, ψ 3, σ_r 0.5", "S6": "C, recruits ×2, ψ 0.06", "S6b": "C, recruits ×2, ψ 0.14 (random mixing on temp99)", "S7": "C, recruiters ×2, ψ 1", "S8": "D, recruiters ×2, ψ 1"}
    md = []
    md.append("Table 1. Composition: Δ (minority share, dep − N1, points) under each closing rule, mean over reached studies (SE), and the share of the hard-stop loss removed (SE).\n")
    md.append("| Cell | reached | same-group | Δ(H) | Δ(O) | removed O | Δ(Mp) | Δ(Ma) | Δ(Ua) | removed Ma |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        f = lambda k: f"{r[k]*100:+.2f} ({r[k.replace('_mean','_se')]*100:.2f})".replace("-", "−")
        rem = lambda k: (f"{r[k]*100:.0f}% ({r[k+'_se']*100:.0f})" if np.isfinite(r[k]) else "—")
        md.append(f"| {r['cell']}: {DESC[r['cell']]} | {int(r['reached'])} | {r['same_group_share_mean']:.2f} | {f('H_delta_mean')} | {f('O_delta_mean')} | {rem('O_removed')} | "
                  f"{f('Mp_delta_mean')} | {f('Ma_delta_mean')} | {f('Ua_delta_mean')} | {rem('Ma_removed')} |")
    md.append("\nTable 2. Count control (dep run): final count mean (SD), overrun rate, mean shortfall and mean excess (participants), honoured after the close, and realised/predicted redemptions after the close.\n")
    md.append("| Cell | rule | final count | min–max | overrun | shortfall | excess | after close | minority share after close | close before hard stop (days) | realised/predicted |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        for rule in RULES:
            pr = r.get(f"{rule}_pred_ratio_mean", np.nan)
            lead = r.get(f"{rule}_lead_mean", np.nan)
            md.append(f"| {r['cell']} | {rule} | {r[f'{rule}_nfinal_mean']:.0f} ({r[f'{rule}_nfinal_sd']:.0f}) | {int(r[f'{rule}_nfinal_min'])}–{int(r[f'{rule}_nfinal_max'])} | "
                      f"{r[f'{rule}_overrun_rate']*100:.0f}% | {r[f'{rule}_shortfall_mean']:.0f} | {r[f'{rule}_excess_mean']:.1f} | {r[f'{rule}_npost_mean']:.0f} | "
                      f"{('%.2f' % r[f'{rule}_post_min_mean'] if np.isfinite(r[f'{rule}_post_min_mean']) else '—')} | "
                      f"{(f'{lead:.1f}' if np.isfinite(lead) else '—')} | {(f'{pr:.2f}' if np.isfinite(pr) else '—')} |")
    md.append("\nTable 3. The hard stop's in-flight recruits (dep run): mean count of recruits of codes out at the hard stop who would have arrived within 21 days, their minority share, the sample's minority share under H, and the hard-stop day.\n")
    md.append("| Cell | in flight | minority share in flight | minority share of the H sample (dep) | hard stop (day) |")
    md.append("|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        md.append(f"| {r['cell']} | {r['inflight_hard_mean']:.0f} | {r['inflight_hard_min_mean']:.2f} | {r['H_share_dep_mean']:.3f} | {r['t_hard_mean']:.1f} |")
    md.append("\nTable 4. The same under RDS-II: Δ of the RDS-II estimate (dep − N1, points) under the hard stop, the oracle and the adjusted nowcast, and the share removed by the oracle.\n")
    md.append("| Cell | Δ RDS-II (H) | Δ RDS-II (O) | Δ RDS-II (Ma) | removed O |")
    md.append("|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r["reached"] == 0:
            continue
        g = lambda k: f"{r[k]*100:+.2f}".replace("-", "−")
        rem = (1 - r["O_delta_rds2_mean"] / r["H_delta_rds2_mean"]) * 100 if abs(r["H_delta_rds2_mean"]) > 1e-12 else np.nan
        md.append(f"| {r['cell']} | {g('H_delta_rds2_mean')} | {g('O_delta_rds2_mean')} | {g('Ma_delta_rds2_mean')} | {(f'{rem:.0f}%' if np.isfinite(rem) else '—')} |")
    open("/home/claude/c20_phase5/tables/table_p3h_p5_output.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote c20_phase3h_table_v1.csv with {len(t)} cells")


if __name__ == "__main__":
    main()
