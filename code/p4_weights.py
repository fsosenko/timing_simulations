"""p4_weights.py -- phase 4 (c20_phase4_registration_v1.md): the weights of phases 3i and 3j on temp99.csv.

Imports phase3i_weights.py UNCHANGED (md5 92737dfd32c4f118345db1e10d68cf37) and, through it, the pinned simulators.  Three
things are set at run time, and no pinned file is edited:

  1. the population: phase3i_weights.simulate_cell loads "/home/claude/pops/temp1.csv" by name; here that one call is
     redirected to /home/claude/c20_phase4/pop/temp99.csv (any other path raises an error);
  2. the cache: /home/claude/c20_phase4/cache (so that no cached temp1 study can be read);
  3. the cells: S7 and S8 exactly as phase3j_weights.py defines them, and S6b as p4_softclose.py defines it.

Studies: 600 per cell, seeds 1_000_000 + i, n = 807, the eight weightings {F, C} x {true, est} x {R, P}, as in phases 3i, 3j.

Usage: python3 p4_weights.py --cell S1 --reps 600 --out <file>
"""
import sys

sys.path.insert(0, "/home/claude/c20_phase3i")
import phase3i_weights as w3i

OLD_POP = "/home/claude/pops/temp1.csv"
NEW_POP = "/home/claude/c20_phase4/pop/temp99.csv"
_load = w3i.ts.load_population


def _load_p4(path):
    assert path == OLD_POP, f"unexpected population path {path}"
    return _load(NEW_POP)


w3i.ts.load_population = _load_p4

NEW_CELLS = {
    "S7": dict(base="C", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0, ref="phase 3j: recruiter-borne twin of S1"),
    "S8": dict(base="D", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0, ref="phase 3j: recruiter-borne twin of S4"),
    "S6b": dict(base="C", arm="B1c", psi=0.14, sigma_r=0.0, g_rec_min=1.0,
                ref="phase 4: random mixing on temp99 (lineage walks: same-group recruiting 0.499 at psi 0.14)"),
}
for name, spec in NEW_CELLS.items():
    assert name not in w3i.CELLS, f"{name} already defined"
    w3i.CELLS[name] = spec
assert w3i.ph.CELLS is w3i.CELLS
w3i.CACHE = "/home/claude/c20_phase4/cache"

if __name__ == "__main__":
    w3i.main()
