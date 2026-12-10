"""
phase3j_weights.py -- phase 3j (c20_phase3j_registration_v1.md): the weights of phase 3i where the RECRUITERS are slow and
homophily is moderate.

Phase 3i ran recruiter-borne slowness only at same-group recruiting 0.88 (S3, S5), where the recruit model (R) removed about as
much of the loss as the recruiter model (P).  This phase runs the open case, the recruiter-borne twins of S1 and S4:

  S7   campaign model (base C),   psi = 1 (same-group recruiting 0.77), sigma_r = 0, g_rec_min = 2 (every recruit of a minority
       recruiter twice as slow on the whole delay), recruits' own clocks neutral (arm A1)
  S8   real-study model (base D), the same

Nothing else differs from phase 3i.  This file imports phase3i_weights.py UNCHANGED (md5 92737dfd32c4f118345db1e10d68cf37) and,
through it, the pinned simulators; it adds the two cell definitions to the shared CELLS dictionary at run time and points the
cache at this phase's directory.  No pinned file is edited.  Studies: 600 per cell, seeds 1_000_000 + i, n = 807, as in phases
3h and 3i; the eight weightings {F, C} x {true, est} x {R, P} as in phase 3i.

Usage: python3 phase3j_weights.py --cell S7 --reps 600 --out output/S7.jsonl
"""
import sys

sys.path.insert(0, "/home/claude/c20_phase3i")
import phase3i_weights as w3i

NEW_CELLS = {
    "S7": dict(base="C", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0,
               ref="phase 3j: recruiter-borne twin of S1 (3i S1: Delta -5.19 with the recruits slow)"),
    "S8": dict(base="D", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0,
               ref="phase 3j: recruiter-borne twin of S4 (3i S4: Delta -1.74 with the recruits slow)"),
}
for name, spec in NEW_CELLS.items():
    assert name not in w3i.CELLS, f"{name} already defined"
    w3i.CELLS[name] = spec            # CELLS is phase3h_softclose.CELLS: the same dictionary object spec() reads
assert w3i.ph.CELLS is w3i.CELLS
w3i.CACHE = "/home/claude/c20_phase3j/cache"

if __name__ == "__main__":
    w3i.main()
