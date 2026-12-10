# The simulations of "The race to the stop"

The simulation code, the synthetic populations and the result tables behind the paper

> [Authors]. "The race to the stop: a timing assumption that respondent-driven sampling needs, what its failure costs, and how to test and guard against it." [Under review.]

Version 1.0.3.

## What it does

1. **It makes the paper's 14 tables** from the result tables.
2. **It simulates a cell again** and compares the studies with ours. A cell is one scenario on one population at one sample size, usually 1,000 simulated studies.
3. **It reads the studies of a cell into a result table**, with the program that read them for the paper, and compares every figure with ours.

Every growing-model cell of the paper can be simulated again from this package: 85 of the 124 cells. The 39 slowing-model cells need the timing profile of a real study, which is not public (see "What the cells need").

## Files

| Folder or file | Content |
|---|---|
| `populations/` | the eight synthetic populations of the paper, with their checksums |
| `code/` | the 56 programs that ran: the simulators, the programs that run a cell, and the programs that read the studies into result tables |
| `cells.csv` | the 124 cells behind the 14 tables: the command that made each, what it needs, and the result table and the tables of the paper that it feeds |
| `run_cell.py` | simulates a cell, reads studies into a result table, and runs the quick check |
| `results/` | the 27 result tables that the 14 tables read |
| `tables/make_tables.py` | makes the 14 tables from `results/`; `tables/expected/` holds them as they are in the paper |
| `checks/reference_records/` | the first studies of nine cells, for the quick check |
| `toy/` | the two scripts that made the toy study of the `rdstiming` package |
| `real_study_file/` | a small file with the two things of the real study that are public |

## Requirements

Python 3.9 or later, with `numpy` and `pandas`.

## Use

On Windows, type `python` in place of `python3`.

| Command | What it does |
|---|---|
| `python3 tables/make_tables.py` | makes the 14 tables, writes them to `tables/tables_made/`, and compares each with the paper's |
| `python3 tables/make_tables.py --show "Table 3"` | prints one table |
| `python3 run_cell.py --quick-check` | simulates the first studies of five cells and compares them with ours; it takes under a minute |
| `python3 run_cell.py --list` | lists the 124 cells, and says which of them run from this package |
| `python3 run_cell.py p4_p3c_A1_n807` | simulates one cell in full, writes its studies to `runs/`, and compares the file with ours by its checksum; this cell takes about eight minutes |
| `python3 run_cell.py p4_p3c_A1_n807 --studies 20` | simulates the first 20 studies of the cell, into `runs/first20/` |
| `python3 run_cell.py --read p4_p3c` | reads the studies in `runs/p4_p3c/` into a result table in `runs/tables/`, and compares every figure that both tables hold with ours in `results/` |
| `python3 run_cell.py --readers` | lists the folders of `runs/`, with the program that reads each and its result table |
| `python3 run_cell.py --compare MINE.csv OURS.csv` | compares the rows of a result table of yours with ours, on the columns that both tables hold; it fails if they hold none in common |

- **Checksums.** Ours is on record for 82 cells. The same checksum means the same studies, to the last digit. Another checksum need not mean other studies: the last digit of a test statistic can differ between machines and versions of numpy. Then compare the figures with `--read`.
- **Reading.** A few columns of a result table join two kinds of cell, and agree with ours once both cells are run. For the cell above these are four columns, which need the cell `p4_p3b_A1_n807`, run with the same number of studies. Three result tables are not made by `--read`: `c20_lu_full_reading_table_v1.csv`, `c20_lu_full_reading_pops_v1.csv` and `c20_reached_reading_table_v1.csv`.
- **First studies.** Study number i of every cell has the seed 1,000,000 + i, so the first 20 studies of a run are the first 20 of ours. The 17 cells that compute weights (`p4_weights.py`, `p6_weights.py`) are the exception: their studies are the same, but the weights taken from the true delays are pooled over all the studies of the run, so the figures made with those weights are ours only when the cell is run in full. Use `--studies 12` or more for these cells: with fewer, no study may reach its target size, and the program stops.
- **Time.** A cell takes from about five minutes to more than an hour on one processor.

## What the cells need

The paper's two delay models were built from the timing profile of a real study. The profile is not public and is not in this package. Two things of the real study are in the data of this package: the start times of its six seeds and the clock hour at which it began. They are in `real_study_file/seeds_and_start_hour.json`; every other number in that file is made up. The comments of the programs also quote a few summary figures of the real study, all of which the paper prints.

| What the cell needs | Cells | Which cells |
|---|---|---|
| nothing | 43 | the growing-model cells of the first simulator (`timing_sim.py`) |
| the file in this package | 42 | the growing-model cells of the later simulators |
| the timing profile | 39 | the slowing-model cells |

The column `real_study_file` of `cells.csv` says what each cell needs. By table of the paper:

| Table | Nothing | The file in this package | The timing profile |
|---|---|---|---|
| 1 | 11 | 2 | 13 |
| 2 | 0 | 4 | 4 |
| 3 | 24 | 0 | 5 |
| 4 | 11 | 1 | 0 |
| 5 | 0 | 12 | 8 |
| F1 | 0 | 4 | 4 |
| F2 | 0 | 2 | 2 |
| F3 | 0 | 2 | 1 |
| F4 | 0 | 8 | 0 |
| G1 | 5 | 4 | 3 |
| G2 | 0 | 1 | 1 |
| H1 | 0 | 8 | 8 |
| H2 | 0 | 8 | 8 |

Table C1 holds counts of the population files and no simulated study.

To run the slowing-model cells, put the timing profile in `real_study_file/` under the name `delay_profile_v1_out.json`.

## Words used in the code

| In the code | Meaning |
|---|---|
| minority, majority | group A, group B |
| arm | scenario |
| N1 | the neutral twin of a study: the same study with the clocks made group-neutral |
| base C, base D | the growing model, the slowing model |
| case study | the real study |
| A1 | the main scenario, with no timing difference |
| B1, B1b, B1c, B1d | group A's response time multiplied by 1.3, 1.6, 2 and 3 |
| B6b | a higher late weight for group A |
| C1, C2 | a threefold preference for one's own group, with the codes handed out together (C1) or to one's own group first (C2) |
| C5 | a twenty-fold preference for one's own group |
| C3 | lower uptake by group A |
| L1 to L8 | the eight rows of the paper's table of estimators |

The programs in `code/` are the files that ran. Five differ from the files that ran, in lines that change no result: comments and one printed line in `timing_sim.py` and `timing_sim_cycle.py`, and one expression in line 103 of `read_p3h.py`, `read_p3h_p4.py` and `read_p3h_p5.py`, rewritten so that they run on Python 3.9. Where another program cites the checksum of `timing_sim.py`, it is that of the file as it ran. One program of the campaign, `phase8_drift.py`, is not in the package: it ran cells that the paper does not report.

Some programs name folders of our machines (`/home/claude/...`). Where that matters, `run_cell.py` runs a copy in which the folders are replaced by yours; the copies are in `runs/programs/`.

## Authors and licence

[Authors' names and contact: to be added.]

[Licence: to be chosen by the authors.]
