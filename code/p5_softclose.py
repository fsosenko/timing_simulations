"""p5_softclose.py -- phase 5 (c20_phase5_registration_v1.md): the soft-close driver of phase 3h with two cells added.

Imports phase3h_softclose.py UNCHANGED (md5 c8bcd2eb1ffac925b9626d6432920d27) and adds, at run time, the two cells of phase 3j
in which the RECRUITERS are slow (every recruit of a minority recruiter twice as slow on the whole delay), at random choice of
contacts.  Phase 3j ran the lineage weights in these cells; the soft close was not run in them.  The definitions are those of
phase3j_weights.py, unchanged:

  S7   base C (the first delay model),  arm A1, psi 1, sigma_r 0, g_rec_min 2
  S8   base D (the second delay model), arm A1, psi 1, sigma_r 0, g_rec_min 2

No pinned file is edited.
Usage: python3 p5_softclose.py --pop ../painted/temp99.csv --cell S7 --n 807 --reps 600 --seed 1 --out output/p3h_S7_temp99_n807.jsonl
"""
import phase3h_softclose as ph

for _name, _spec in {
    "S7": dict(base="C", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0,
               ref="phase 3j: recruiter-borne twin of S1 (3i S1: Delta -5.19 with the recruits slow)"),
    "S8": dict(base="D", arm="A1", psi=1.0, sigma_r=0.0, g_rec_min=2.0,
               ref="phase 3j: recruiter-borne twin of S4 (3i S4: Delta -1.74 with the recruits slow)"),
}.items():
    assert _name not in ph.CELLS, f"{_name} already defined"
    ph.CELLS[_name] = _spec

if __name__ == "__main__":
    ph.main()
