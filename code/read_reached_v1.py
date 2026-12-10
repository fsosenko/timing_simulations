#!/usr/bin/env python3
"""read_reached_v1.py -- a second reading of files that already exist on MARS.  It simulates nothing and changes no file.

The stored tables of the first simulator (timing_sim.py) average over all 1,000 studies of a cell, the studies that died
out before reaching their target included.  This reading gives the same figures over the studies that reached the target.

  PART 1.  The five cells of Table 4 of the paper that come from the first simulator (no timing difference, n = 807):
           how far the naive share (group A's share of the sample) is below the truth.
             A1  no selection
             C1  recruiters prefer their own group threefold
             C2  the same threefold preference, with the recruiter's own group asked first
             C5  recruiters prefer their own group twenty-fold
             C3  group A takes up the codes it is offered 30% less often
  PART 2.  The cells at 2,000 and 5,000 participants behind the sentence of Section 5.1 on larger samples (arms B1 and
           B1c: group A's response time 1.3 and 2 times as long): the paired loss of the naive share over the pairs in
           which both runs reached the target.

Each stored study has two paired runs: "dep" (the run of the scenario) and "N1" (its paired run with neutral clocks).
Each run has the number of participants it reached ("n") and the naive share ("naive").  A run reached the target when
its n equals the target; a run that stopped short has a smaller n.

Gate: before any new figure is used, the reading must give back the figures of the stored table over all studies
(c20_phase4_grid_table_v1.csv), and each file must have the md5 and the number of studies of the phase 4 manifest
(c20_phase4_commands_output_manifest.txt).

Registered in c20_reached_reading_registration_v1.md before any result.  Standard library only; no numpy.

usage (on MARS, in ~/seed_c20):   python3 read_reached_v1.py
"""
import argparse, csv, hashlib, io, json, math, os, sys

VERSION = "read_reached_v1.py, version 1"

# stored studies: part, arm, population, target n, a label, the md5 and the number of studies in the manifest, and the
# figures of the stored table (over all studies).  This list is written by make_reader.py from the table and the manifest.
CELLS = [
    dict(part=1, arm="A1", pop="temp99", n=807, label="no selection", md5="d92eaa3130d6076644948c763b05433b", reps=1000,
         stored=dict(short=16, zero_min=0, usable_naive=1000, share_mean=0.4859, err_naive=-0.0141, rmse_naive=0.05, dN1_naive=0.0)),
    dict(part=1, arm="C1", pop="temp99", n=807, label="recruiters prefer their own group threefold", md5="e26803dcebb3873cb0b79daa501e8bda", reps=1000,
         stored=dict(short=15, zero_min=3, usable_naive=1000, share_mean=0.4599, err_naive=-0.0401, rmse_naive=0.09, dN1_naive=0.0)),
    dict(part=1, arm="C2", pop="temp99", n=807, label="the same threefold preference, own group asked first", md5="29de18b3ed5e35edd3a662c81794a4b5", reps=1000,
         stored=dict(short=9, zero_min=2, usable_naive=1000, share_mean=0.4614, err_naive=-0.0386, rmse_naive=0.0855, dN1_naive=0.0)),
    dict(part=1, arm="C5", pop="temp99", n=807, label="recruiters prefer their own group twenty-fold", md5="7e237f61675ea1d14f3fee9ae85539f1", reps=1000,
         stored=dict(short=14, zero_min=9, usable_naive=1000, share_mean=0.2748, err_naive=-0.2252, rmse_naive=0.2754, dN1_naive=0.0)),
    dict(part=1, arm="C3", pop="temp99", n=807, label="group A takes up its codes 30% less often", md5="71ea11ea2517314272f75d2a6bebe8f3", reps=1000,
         stored=dict(short=122, zero_min=4, usable_naive=1000, share_mean=0.307, err_naive=-0.193, rmse_naive=0.2013, dN1_naive=-0.1789)),
    dict(part=2, arm="B1", pop="temp99", n=2000, label="response time x1.3, 2,000 participants", md5="69a4328e2ab4226af7751eb22b7e469c", reps=1000,
         stored=dict(short=16, zero_min=0, usable_naive=1000, share_mean=0.4707, err_naive=-0.0293, rmse_naive=0.048, dN1_naive=-0.0218)),
    dict(part=2, arm="B1", pop="temp99", n=5000, label="response time x1.3, 5,000 participants", md5="4f4a279e166187292a659d745bda0e13", reps=1000,
         stored=dict(short=16, zero_min=0, usable_naive=1000, share_mean=0.4743, err_naive=-0.0257, rmse_naive=0.0426, dN1_naive=-0.0214)),
    dict(part=2, arm="B1c", pop="temp99", n=2000, label="response time x2, 2,000 participants", md5="dd4a9e655286a66f6711718f57706657", reps=1000,
         stored=dict(short=16, zero_min=0, usable_naive=1000, share_mean=0.4361, err_naive=-0.0639, rmse_naive=0.0732, dN1_naive=-0.0564)),
    dict(part=2, arm="B1c", pop="temp99", n=5000, label="response time x2, 5,000 participants", md5="b208d57affacfa68fb8d37f4baab3ce9", reps=1000,
         stored=dict(short=16, zero_min=0, usable_naive=1000, share_mean=0.4398, err_naive=-0.0602, rmse_naive=0.0677, dN1_naive=-0.0558)),
]
TOL = 0.5e-4 + 1e-6          # the stored table has four decimals


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def mean(xs):
    return math.fsum(xs) / len(xs) if xs else float("nan")


def sd(xs, ddof=1):
    if len(xs) <= ddof:
        return float("nan")
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def md5_of(path):
    try:
        h = hashlib.md5()
    except ValueError:                                   # a system that restricts md5: say that it is used as a checksum only
        try:
            h = hashlib.new("md5", usedforsecurity=False)
        except Exception:
            return "md5 not available"
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def naive(run):
    v = run.get("naive")
    return v if fin(v) else None


def stats(vals, truth):
    """number, mean, error, standard error and RMSE of a list of estimates"""
    n = len(vals)
    if not n:
        return dict(n=0, mean=float("nan"), err=float("nan"), se=float("nan"), rmse=float("nan"))
    m = mean(vals)
    return dict(n=n, mean=m, err=m - truth, se=(sd(vals) / math.sqrt(n) if n > 1 else float("nan")),
                rmse=math.sqrt(mean([(v - truth) ** 2 for v in vals])))


def summarise(rows, n_target):
    """the figures of one cell: over all studies, over those that reached the target, and over those that stopped short"""
    truth = rows[0]["truth"]
    out = dict(truth=truth, studies=len(rows))
    out["over"] = sum(1 for r in rows if r["dep"]["n"] > n_target or r["N1"]["n"] > n_target)
    reached = [r for r in rows if r["dep"]["n"] == n_target]
    short = [r for r in rows if r["dep"]["n"] < n_target]
    out["all"] = stats([naive(r["dep"]) for r in rows if naive(r["dep"]) is not None], truth)
    out["reached"] = stats([naive(r["dep"]) for r in reached if naive(r["dep"]) is not None], truth)
    out["short"] = stats([naive(r["dep"]) for r in short if naive(r["dep"]) is not None], truth)
    out["reached_studies"] = len(reached)
    out["short_studies"] = len(short)
    sizes = sorted(r["dep"]["n"] for r in short)
    out["size_min"] = sizes[0] if sizes else None
    out["size_median"] = sizes[len(sizes) // 2] if sizes else None
    out["size_max"] = sizes[-1] if sizes else None
    out["size_mean"] = mean(sizes)
    out["short_zero"] = sum(1 for r in short if r["dep"].get("share_min") == 0)
    out["zero_all"] = sum(1 for r in rows if r["dep"].get("share_min") == 0)
    out["share_mean_all"] = mean([r["dep"]["share_min"] for r in rows])
    gap = [abs(r["dep"]["share_min"] - naive(r["dep"])) for r in rows if naive(r["dep"]) is not None and fin(r["dep"].get("share_min"))]
    out["naive_is_share"] = max(gap) if gap else float("nan")
    # the paired runs
    out["identical"] = sum(1 for r in rows if r["dep"]["n"] == r["N1"]["n"] and r["dep"].get("naive") == r["N1"].get("naive"))
    out["n1_short"] = sum(1 for r in rows if r["N1"]["n"] < n_target)
    out["either_short"] = sum(1 for r in rows if r["dep"]["n"] < n_target or r["N1"]["n"] < n_target)
    out["both_short"] = sum(1 for r in rows if r["dep"]["n"] < n_target and r["N1"]["n"] < n_target)
    pairs = [(r, naive(r["dep"]) - naive(r["N1"])) for r in rows if naive(r["dep"]) is not None and naive(r["N1"]) is not None]
    d_all = [d for _, d in pairs]
    d_both = [d for r, d in pairs if r["dep"]["n"] == n_target and r["N1"]["n"] == n_target]
    d_short = [d for r, d in pairs if r["dep"]["n"] < n_target or r["N1"]["n"] < n_target]
    out["d_all"] = dict(n=len(d_all), mean=mean(d_all))
    out["d_both"] = dict(n=len(d_both), mean=mean(d_both), se=(sd(d_both) / math.sqrt(len(d_both)) if len(d_both) > 1 else float("nan")))
    out["d_short"] = dict(n=len(d_short), mean=mean(d_short))
    stored = [r.get("delta_N1_naive") for r in rows]
    out["d_stored"] = mean([s for s in stored if fin(s)])          # what the stored table averages
    worst = [abs(r.get("delta_N1_naive") - d) for r, d in pairs if fin(r.get("delta_N1_naive"))]
    out["d_stored_is_dep_minus_n1"] = max(worst) if worst else float("nan")
    out["n1_reached"] = stats([naive(r["N1"]) for r in rows if r["N1"]["n"] == n_target and naive(r["N1"]) is not None], truth)
    return out


def gate(cell, s, md5_ok, lines):
    """the reading must give back the stored figures (over all studies)"""
    st = cell["stored"]; bad = []
    def chk(name, got, want, exact=False):
        ok = (got == want) if exact else (fin(got) and abs(got - want) <= TOL)
        if not ok:
            bad.append("%s: read %s, stored %s" % (name, got if exact else format(got, "+.5f"), want))
    if not md5_ok: bad.append("md5 differs from the manifest")
    if lines != cell["reps"]: bad.append("%d studies, manifest %d" % (lines, cell["reps"]))
    chk("short", s["short_studies"], st["short"], True)
    chk("zero_min", s["zero_all"], st["zero_min"], True)
    chk("usable_naive", s["all"]["n"], st["usable_naive"], True)
    chk("share_mean", s["share_mean_all"], st["share_mean"])
    chk("err_naive", s["all"]["err"], st["err_naive"])
    chk("rmse_naive", s["all"]["rmse"], st["rmse_naive"])
    chk("dN1_naive", s["d_stored"], st["dN1_naive"])
    return bad


def pts(x, d=2, sign=True):
    return "n/a" if not fin(x) else (("%+." + str(d) + "f") % (100 * x) if sign else ("%." + str(d) + "f") % (100 * x))


def below(err, d=2):
    """an error as 'x points below the truth' (or above)"""
    if not fin(err):
        return "n/a"
    return ("%." + str(d) + "f points %s the truth") % (abs(100 * err), "below" if err <= 0 else "above")


def main(argv=None):
    ap = argparse.ArgumentParser(description="A reading of stored files: the naive share over the studies that reached their target.")
    ap.add_argument("--dir", default="output", help="folder of the stored studies (default: output)")
    ap.add_argument("--out", default="c20_reached_reading_v1.txt")
    ap.add_argument("--csv", default="c20_reached_reading_table_v1.csv")
    ap.add_argument("--cells", default=None, help="for tests only: a JSON file that replaces the list of cells")
    a = ap.parse_args(argv)
    cells = CELLS
    if a.cells:
        cells = json.load(open(a.cells))["cells"]
    buf = io.StringIO()
    def say(s=""):
        print(s); buf.write(s + "\n")

    say("%s; md5 of this file %s; python %s" % (VERSION, md5_of(os.path.abspath(__file__)), sys.version.split()[0]))
    say("folder: %s" % os.path.abspath(a.dir))
    table = []; done = 0; gate_fail = 0; errors = 0; part = None
    for cell in cells:
        if cell["part"] != part:
            part = cell["part"]
            say()
            say("PART 1. Table 4: the naive share with no timing difference" if part == 1 else "PART 2. Larger samples: the paired loss of the naive share")
        n_target = cell["n"]
        tag = "%s_%s_n%d" % (cell["arm"], cell["pop"], n_target); p = os.path.join(a.dir, tag + ".jsonl")
        say("--- %s   (%s)" % (tag, cell["label"]))
        if not os.path.exists(p):
            say("  MISSING: %s" % p); continue
        try:
            md5 = md5_of(p); rows = load(p); md5_ok = (md5 == cell["md5"])
            if not rows:
                say("  the file is empty"); continue
            s = summarise(rows, n_target)
        except Exception as e:                           # say what happened and go on to the next file
            errors += 1
            say("  ERROR while reading this file: %s: %s" % (type(e).__name__, e)); continue
        bad = gate(cell, s, md5_ok, len(rows))
        gate_fail += bool(bad)
        say("  md5 %s (%s); %d studies; truth %.4f" % (md5, "as in the manifest" if md5_ok else "DIFFERENT from the manifest", len(rows), s["truth"]))
        say("  gate (the stored table's figures are read back): %s" % ("passed" if not bad else "FAILED"))
        for b in bad:
            say("      " + b)
        if s["over"]:
            say("  NOTE: %d studies have a run with more than %d participants" % (s["over"], n_target))
        say("  all %d studies:                     naive share %s%%; %s (RMSE %s)"
            % (s["all"]["n"], pts(s["all"]["mean"], 2, False), below(s["all"]["err"]), pts(s["all"]["rmse"], 2, False)))
        say("  the %d that reached %d:            naive share %s%%; %s (SE %s; RMSE %s)"
            % (s["reached"]["n"], n_target, pts(s["reached"]["mean"], 2, False), below(s["reached"]["err"]), pts(s["reached"]["se"], 2, False), pts(s["reached"]["rmse"], 2, False)))
        if s["short_studies"]:
            say("  the %d that stopped short:          naive share %s%%; their size: min %s, median %s, max %s, mean %.1f; with no member of group A: %d"
                % (s["short_studies"], pts(s["short"]["mean"], 2, False), s["size_min"], s["size_median"], s["size_max"], s["size_mean"], s["short_zero"]))
        else:
            say("  no study stopped short")
        say("  the two runs of a pair: identical in %d of %d studies; neutral run short in %d, either run short in %d, both short in %d"
            % (s["identical"], len(rows), s["n1_short"], s["either_short"], s["both_short"]))
        say("  paired loss of the naive share (scenario run minus neutral run): all %d pairs %s points; the %d pairs in which both runs reached %d: %s points (SE %s); pairs with a short run (%d): %s"
            % (s["d_all"]["n"], pts(s["d_all"]["mean"], 3), s["d_both"]["n"], n_target, pts(s["d_both"]["mean"], 3), pts(s["d_both"]["se"], 3, False),
               s["d_short"]["n"], (pts(s["d_short"]["mean"], 3) + " points") if s["d_short"]["n"] else "none"))
        say("  neutral run over the %d studies in which it reached %d: %s" % (s["n1_reached"]["n"], n_target, below(s["n1_reached"]["err"])))
        say("  checks: the naive share is the sample share of group A to within %.1e; the stored paired difference is scenario minus neutral to within %.1e"
            % (s["naive_is_share"], s["d_stored_is_dep_minus_n1"]))
        row = dict(part=cell["part"], arm=cell["arm"], pop=cell["pop"], n=n_target, studies=len(rows), truth=s["truth"], md5=md5, md5_ok=int(md5_ok), gate_ok=int(not bad),
                   over_target=s["over"],
                   all_n=s["all"]["n"], all_mean=s["all"]["mean"], all_err=s["all"]["err"], all_rmse=s["all"]["rmse"],
                   reached_studies=s["reached_studies"], reached_n=s["reached"]["n"], reached_mean=s["reached"]["mean"], reached_err=s["reached"]["err"],
                   reached_se=s["reached"]["se"], reached_rmse=s["reached"]["rmse"],
                   short_studies=s["short_studies"], short_n=s["short"]["n"], short_mean=s["short"]["mean"], short_zero=s["short_zero"],
                   size_min=s["size_min"], size_median=s["size_median"], size_max=s["size_max"], size_mean=s["size_mean"],
                   identical=s["identical"], n1_short=s["n1_short"], either_short=s["either_short"], both_short=s["both_short"],
                   d_all_pairs=s["d_all"]["n"], d_all=s["d_all"]["mean"], d_both_pairs=s["d_both"]["n"], d_both=s["d_both"]["mean"], d_both_se=s["d_both"]["se"],
                   d_short_pairs=s["d_short"]["n"], d_short=s["d_short"]["mean"],
                   n1_reached_n=s["n1_reached"]["n"], n1_reached_err=s["n1_reached"]["err"], n1_reached_rmse=s["n1_reached"]["rmse"])
        table.append(row)
        done += 1
    say()
    say("files read: %d of %d; gates failed: %d; errors: %d" % (done, len(cells), gate_fail, errors))

    cols = list(table[0].keys()) if table else []
    cbuf = io.StringIO()
    if table:
        w = csv.DictWriter(cbuf, fieldnames=cols, lineterminator="\n"); w.writeheader()
        for row in table:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in row.items()})
        with open(a.csv, "w") as f:
            f.write(cbuf.getvalue())
    say()
    say("--- table (csv) ---")
    for line in cbuf.getvalue().splitlines():
        say(line)
    say("--- end of table ---")
    with open(a.out, "w") as f:
        f.write(buf.getvalue())
    print("written: %s" % a.out + (" and %s" % a.csv if table else ""))


if __name__ == "__main__":
    main()
