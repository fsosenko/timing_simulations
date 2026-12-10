"""p4_softclose.py -- phase 4 (c20_phase4_registration_v1.md): the soft-close driver of phase 3h with one cell added.

Imports phase3h_softclose.py UNCHANGED (md5 c8bcd2eb1ffac925b9626d6432920d27) and adds, at run time, the cell

  S6b   campaign model (base C), arm B1c (minority recruits' own response time doubled), sigma_r = 0, psi = 0.14

S6 of phase 3h is the random-mixing check: a same-group weight below one, set so that realised same-group recruiting is about
one half.  Its weight (psi = 0.06) was calibrated on temp1.csv, where every person has exactly two cross-group contacts.  On
temp99.csv the lineage walks of the registration (prereg/lineage_walks_v2.py; no delays, no stop, no study) give same-group
recruiting 0.421 at psi = 0.06 and 0.499 at psi = 0.14.  S6 is run as pinned; S6b is the cell that meets S6's stated purpose
on temp99.csv.  No pinned file is edited.

Usage: python3 p4_softclose.py --pop /home/claude/c20_phase4/pop/temp99.csv --cell S6b --n 807 --reps 600 --seed 1 --out <file>
"""
import sys

sys.path.insert(0, "/home/claude/c20_phase3h")
import phase3h_softclose as ph

assert "S6b" not in ph.CELLS
ph.CELLS["S6b"] = dict(base="C", arm="B1c", psi=0.14, sigma_r=0.0, g_rec_min=1.0,
                       ref="phase 4: random mixing on temp99 (lineage walks: same-group recruiting 0.499 at psi 0.14)")

if __name__ == "__main__":
    ph.main()
