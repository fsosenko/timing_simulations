"""p6_softclose_from_p5.py -- the soft-close figures of a weights cell, from the phase 5 records of the same studies.

Cell S9 of phase 6 (slowing model, recruits slow, threefold preference) was never run as a soft-close cell.  Its studies are the
first 600 studies of cell L7 of phase 5 (the phase 6 gates compared them study by study), and the phase 5 records hold the
naive share of each study at the hard stop (H) and under the oracle soft close with a 21-day horizon (O), for the study and for
its neutral twin.  This script computes from them the columns that the soft-close tables of phases 3h and 5 hold:
  H_delta_mean, O_delta_mean, O_removed = 1 - O_delta_mean / H_delta_mean, O_repair_mean = mean(O delta - H delta), O_repair_se,
over the pairs in which both runs reached the target, and the mean share of same-group recruitments at the hard stop.
With --check it does the same for a cell that WAS run as a soft-close cell and prints the differences from that table.

usage: python3 p6_softclose_from_p5.py <p5lu_Lx_temp99_n807.jsonl> <first N> <cell name> <out.csv> [--check <p3h table.csv> <cell in that table>]"""
import csv, json, math, sys
import numpy as np
src, first, name, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
A = [json.loads(l) for l in open(src)][:first]
R = [a for a in A if a["dep"]["reached"] and a["N1"]["reached"]]
dH = np.array([a["dep"]["H"]["naive"] - a["N1"]["H"]["naive"] for a in R]); dO = np.array([a["dep"]["O"]["naive"] - a["N1"]["O"]["naive"] for a in R])
row = dict(cell=name, source=src.split("/")[-1], studies_all=len(A), reached=len(R),
           same_group_share_dep=float(np.mean([a["dep"]["H"]["same_group"] for a in R])), same_group_share_N1=float(np.mean([a["N1"]["H"]["same_group"] for a in R])),
           H_delta_mean=float(dH.mean()), H_delta_se=float(dH.std(ddof=1) / math.sqrt(len(R))), O_delta_mean=float(dO.mean()), O_delta_se=float(dO.std(ddof=1) / math.sqrt(len(R))),
           O_repair_mean=float((dO - dH).mean()), O_repair_se=float((dO - dH).std(ddof=1) / math.sqrt(len(R))), O_removed=float(1 - dO.mean() / dH.mean()),
           O_nfinal_mean=float(np.mean([a["dep"]["O"]["n"] for a in R])))
rng = np.random.default_rng(20261117); idx = rng.integers(0, len(R), size=(2000, len(R)))
rem = 1 - dO[idx].mean(axis=1) / dH[idx].mean(axis=1)
row["O_removed_lo"] = float(np.percentile(rem, 2.5)); row["O_removed_hi"] = float(np.percentile(rem, 97.5))
if "--check" in sys.argv:
    tab, cell = sys.argv[sys.argv.index("--check") + 1], sys.argv[sys.argv.index("--check") + 2]
    ref = [r for r in csv.DictReader(open(tab)) if r["cell"] == cell][0]
    print(f"check {name} against {cell} of {tab.split('/')[-1]}: reached {row['reached']} / {ref['reached']}; " +
          "; ".join(f"{k} diff {abs(row[k] - float(ref[k])):.1e}" for k in ("H_delta_mean", "O_delta_mean", "O_removed", "O_repair_mean", "O_repair_se")) +
          f"; same-group share: table {float(ref['same_group_share_mean']):.6f}, dep {row['same_group_share_dep']:.6f}, N1 {row['same_group_share_N1']:.6f}")
else:
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    print(f"wrote {out}: reached {row['reached']}, loss at the hard stop {100*row['H_delta_mean']:.2f}, under the close {100*row['O_delta_mean']:.2f}, removed {100*row['O_removed']:.1f}% "
          f"[{100*row['O_removed_lo']:.1f}, {100*row['O_removed_hi']:.1f}], points recovered {100*row['O_repair_mean']:.2f}")
