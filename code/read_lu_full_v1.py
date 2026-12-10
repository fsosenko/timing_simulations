#!/usr/bin/env python3
"""read_lu_full_v1.py -- a reading of files that already exist on MARS.  It simulates nothing and changes no file.

It does two things, and writes what it finds to c20_lu_full_reading_v1.txt (and prints it):

  1. The number of people in each population file (the rows of painted/temp*.csv), and how many are in group A.
  2. Lu's estimator in full (Lu 2013, equation 10) from the stored studies of the first simulator (timing_sim.py), where
     the tables have the simplified form only.  Each stored study has, for the run with the timing difference ("dep") and
     for the paired run with neutral clocks ("N1"):
         lu      = s_BA / (s_BA + s_AB)          the simplified form (the degree ratio set to one)
         hm_deg  = [D_B, D_A]                    the harmonic means of the sampled degrees (group B first)
     and the full form follows exactly, because the factor (s_BA + s_AB) cancels:
         P_A = s_BA D_B / (s_AB D_A + s_BA D_B) = lu D_B / (lu D_B + (1 - lu) D_A).
     Group A is the group coded 1 in the files (the group whose share is estimated); group B is coded 0.

Every figure is given on two bases:
  (a) all pairs in which the estimator could be computed in both runs  -- the basis of the stored tables;
  (b) of those, the pairs in which both runs reached the target n      -- the basis Appendix B of the paper states.

Gate: before any new figure is used, the reading must give back the figures of the stored tables (basis a), and each file
must have the md5 and the number of studies recorded in the manifests.

Registered in c20_lu_full_reading_registration_v1.md before any result.  Standard library only; no numpy.

usage (on MARS, in ~/seed_c20):   python3 read_lu_full_v1.py
"""
import argparse, csv, hashlib, io, json, math, os, sys

VERSION = "read_lu_full_v1.py, version 1"
N_TARGET = 807
EST = ("naive", "rds2", "rds1", "lu", "lu_full")          # "lu" is the simplified form of the stored tables

# population files: name, label, the N recorded so far (None = not yet recorded)
POPS = [("temp99", "balanced", 49999), ("temp76", "25%", 49998), ("temp75", "10%", None), ("temp73", "5%, mixed ties", None),
        ("temp72", "5%, few ties", None), ("temp96", "3%, mixed ties", 49995), ("temp95", "3%, few ties", 49993)]

# stored studies: arm, population, md5 and studies in the manifests, and the figures of the stored tables (basis a)
#   manifests: c20_phase4_commands_output_manifest.txt (temp99), c20_phase1c_commands_output_manifest.txt (temp76, 75, 73, 72),
#              c20_commands_output_manifest.txt (temp96, temp95)
#   tables:    c20_phase4_grid_table_v1.csv, c20_phase1c_table_v1.csv, c20_grid_table_v2.csv
CELLS = [
    dict(arm="B1c", pop="temp99", md5="3f28ca5354febb47cf602c6f3454dbc5", reps=1000,
         stored=dict(short=16, dN1_naive=-0.0577, dN1_rds2=-0.0575, dN1_rds1=-0.0419, dN1_lu=-0.0089, err_naive=-0.0718, err_lu=-0.0119,
                     rmse_naive=0.0847, rmse_rds2=0.085, rmse_rds1=0.0657, rmse_lu=0.0199, usable_rds1=998, usable_lu=1000)),
    dict(arm="B1c", pop="temp76", md5="156ad98480bd77ce448b098161f55fc9", reps=1000,
         stored=dict(short=11, dN1_naive=-0.0371, dN1_rds2=-0.0369, dN1_rds1=-0.0307, dN1_lu=-0.0054, err_naive=-0.0422, err_lu=-0.0063,
                     rmse_naive=0.0505, rmse_rds2=0.051, rmse_rds1=0.0414, rmse_lu=0.0123, usable_rds1=996, usable_lu=998)),
    dict(arm="B1c", pop="temp75", md5="aab55717c0a3a8f2278f2108552cb1b5", reps=1000,
         stored=dict(short=11, dN1_naive=-0.0201, dN1_rds2=-0.0201, dN1_rds1=-0.0155, dN1_lu=-0.0033, err_naive=-0.0231, err_lu=-0.0036,
                     rmse_naive=0.0302, rmse_rds2=0.0303, rmse_rds1=0.0247, rmse_lu=0.0085, usable_rds1=992, usable_lu=992)),
    dict(arm="B1c", pop="temp73", md5="0846633c08c947f71cbf5856c2920592", reps=1000,
         stored=dict(short=13, dN1_naive=-0.0113, dN1_rds2=-0.0113, dN1_rds1=-0.0084, dN1_lu=-0.0019, err_naive=-0.0125, err_lu=-0.0023,
                     rmse_naive=0.0183, rmse_rds2=0.0184, rmse_rds1=0.0457, rmse_lu=0.0061, usable_rds1=988, usable_lu=990)),
    dict(arm="B1c", pop="temp72", md5="2526de4b4275003267cc3ff66e315197", reps=1000,
         stored=dict(short=16, dN1_naive=-0.0175, dN1_rds2=-0.0173, dN1_rds1=0.0399, dN1_lu=-0.0037, err_naive=-0.0238, err_lu=-0.0058,
                     rmse_naive=0.0305, rmse_rds2=0.0308, rmse_rds1=0.2998, rmse_lu=0.0122, usable_rds1=963, usable_lu=985)),
    dict(arm="B1c", pop="temp96", md5="b09d11c7f9a752d81dca7c7ac79e164f", reps=1000,
         stored=dict(short=7, dN1_naive=-0.0067, dN1_rds2=-0.0067, dN1_rds1=0.0012, dN1_lu=-0.0011, err_naive=-0.0074, err_lu=-0.0011,
                     rmse_naive=0.0129, rmse_rds2=0.0132, rmse_rds1=0.0983, rmse_lu=0.0045, usable_rds1=989, usable_lu=992)),
    dict(arm="B1c", pop="temp95", md5="1ed4c27eecf3a2a4ec5eb5618e4918d1", reps=1000,
         stored=dict(short=13, dN1_naive=-0.0105, dN1_rds2=-0.0105, dN1_rds1=0.0802, dN1_lu=-0.0019, err_naive=-0.0157, err_lu=-0.0043,
                     rmse_naive=0.0218, rmse_rds2=0.0219, rmse_rds1=0.5047, rmse_lu=0.0111, usable_rds1=855, usable_lu=957)),
    dict(arm="B1", pop="temp99", md5="cb134edb9f3fb3f21a86eb099dad3f44", reps=1000,
         stored=dict(short=16, dN1_naive=-0.022, dN1_rds2=-0.0219, dN1_rds1=-0.016, dN1_lu=-0.0033, err_naive=-0.0361, err_lu=-0.0063,
                     rmse_naive=0.0593, rmse_rds2=0.0598, rmse_rds1=0.053, rmse_lu=0.0174, usable_rds1=998, usable_lu=1000)),
    dict(arm="B1b", pop="temp99", md5="9e18557aa569c6bc8cfd91c008f16469", reps=1000,
         stored=dict(short=16, dN1_naive=-0.0395, dN1_rds2=-0.0393, dN1_rds1=-0.0283, dN1_lu=-0.0061, err_naive=-0.0535, err_lu=-0.0091,
                     rmse_naive=0.0706, rmse_rds2=0.0709, rmse_rds1=0.0578, rmse_lu=0.0184, usable_rds1=998, usable_lu=1000)),
    dict(arm="B1d", pop="temp99", md5="8c28e5650d50e2ac52d93591dda05547", reps=1000,
         stored=dict(short=16, dN1_naive=-0.0899, dN1_rds2=-0.0899, dN1_rds1=-0.0657, dN1_lu=-0.0142, err_naive=-0.104, err_lu=-0.0172,
                     rmse_naive=0.1129, rmse_rds2=0.1133, rmse_rds1=0.0841, rmse_lu=0.0234, usable_rds1=998, usable_lu=1000)),
    dict(arm="B6b", pop="temp99", md5="251493fbbf2f0314d1ce918f63e4b99b", reps=1000,
         stored=dict(short=16, dN1_naive=-0.0457, dN1_rds2=-0.0459, dN1_rds1=-0.0327, dN1_lu=-0.0073, err_naive=-0.0598, err_lu=-0.0103,
                     rmse_naive=0.0753, rmse_rds2=0.076, rmse_rds1=0.0606, rmse_lu=0.0191, usable_rds1=998, usable_lu=1000)),
]
TOL = 0.5e-4 + 1e-6          # the stored tables have four decimals


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def lu_full(s):
    """Lu's estimator in full from one stored run; None where it cannot be computed"""
    lu = s.get("lu"); hm = s.get("hm_deg") or [None, None]
    if not (fin(lu) and len(hm) == 2 and fin(hm[0]) and fin(hm[1])):
        return None
    den = lu * hm[0] + (1.0 - lu) * hm[1]
    return lu * hm[0] / den if den > 0 else None


def value(s, est):
    v = lu_full(s) if est == "lu_full" else s.get(est)
    return v if fin(v) else None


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


def summarise(rows, basis, n_target):
    """one dict of figures for a cell on one basis"""
    truth = rows[0]["truth"]
    if basis == "b":
        rows = [r for r in rows if r["dep"]["n"] == n_target and r["N1"]["n"] == n_target]
    out = dict(studies=len(rows), truth=truth)
    for est in EST:
        dep = [value(r["dep"], est) for r in rows]; n1 = [value(r["N1"], est) for r in rows]
        d = [a - b for a, b in zip(dep, n1) if a is not None and b is not None]
        dv = [a for a in dep if a is not None]; nv = [b for b in n1 if b is not None]
        out[est] = dict(pairs=len(d), delta=mean(d), delta_sd0=sd(d, 0), delta_se=(sd(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")),
                        dep_usable=len(dv), dep_err=mean(dv) - truth if dv else float("nan"),
                        dep_rmse=math.sqrt(mean([(a - truth) ** 2 for a in dv])) if dv else float("nan"),
                        n1_usable=len(nv), n1_mean=mean(nv), n1_err=mean(nv) - truth if nv else float("nan"),
                        n1_rmse=math.sqrt(mean([(b - truth) ** 2 for b in nv])) if nv else float("nan"))
    # the two forms of Lu's estimator on the same pairs, and the naive share on those pairs
    both = [(value(r["dep"], "lu") - value(r["N1"], "lu"), lu_full(r["dep"]) - lu_full(r["N1"]), value(r["dep"], "naive") - value(r["N1"], "naive"))
            for r in rows if None not in (value(r["dep"], "lu"), value(r["N1"], "lu"), lu_full(r["dep"]), lu_full(r["N1"]))]
    diff = [f - s for s, f, _ in both]
    out["forms"] = dict(pairs=len(both), simple=mean([s for s, _, _ in both]), full=mean([f for _, f, _ in both]), naive=mean([n for _, _, n in both]),
                        diff=mean(diff), diff_se=(sd(diff) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")))
    return out


def short_pairs(rows, n_target):
    sd_ = [r for r in rows if r["dep"]["n"] < n_target]; sn = [r for r in rows if r["N1"]["n"] < n_target]
    either = [r for r in rows if r["dep"]["n"] < n_target or r["N1"]["n"] < n_target]
    both = [r for r in rows if r["dep"]["n"] < n_target and r["N1"]["n"] < n_target]
    d = [r["dep"]["naive"] - r["N1"]["naive"] for r in either if fin(r["dep"].get("naive")) and fin(r["N1"].get("naive"))]
    sizes = sorted(r["dep"]["n"] for r in sd_)
    return dict(dep=len(sd_), n1=len(sn), either=len(either), both=len(both), delta_naive=mean(d),
                dep_n_min=(sizes[0] if sizes else None), dep_n_median=(sizes[len(sizes) // 2] if sizes else None), dep_n_max=(sizes[-1] if sizes else None))


def gate(cell, a, shorts, md5_ok, lines):
    """the reading must give back the stored figures (basis a)"""
    st = cell["stored"]; bad = []
    def chk(name, got, want, exact=False):
        ok = (got == want) if exact else (fin(got) and abs(got - want) <= TOL)
        if not ok:
            bad.append(f"{name}: read {got if exact else format(got, '+.5f')}, stored {want}")
    if not md5_ok: bad.append("md5 differs from the manifest")
    if lines != cell["reps"]: bad.append(f"{lines} studies, manifest {cell['reps']}")
    chk("short", shorts["dep"], st["short"], True)
    for est in ("naive", "rds2", "rds1", "lu"):
        chk("dN1_" + est, a[est]["delta"], st["dN1_" + est])
        chk("rmse_" + est, a[est]["dep_rmse"], st["rmse_" + est])
    for est in ("naive", "lu"):
        chk("err_" + est, a[est]["dep_err"], st["err_" + est])
    for est in ("rds1", "lu"):
        chk("usable_" + est, a[est]["dep_usable"], st["usable_" + est], True)
    return bad


def pct(x):
    return "   n/a" if not fin(x) else f"{100 * x:6.1f}"


def pts(x, d=2, sign=True):
    return "n/a" if not fin(x) else (f"{100 * x:+.{d}f}" if sign else f"{100 * x:.{d}f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="A reading of stored files: population sizes, and Lu's estimator in full.")
    ap.add_argument("--dir", default="output", help="folder of the stored studies (default: output)")
    ap.add_argument("--painted", default="painted", help="folder of the population files (default: painted)")
    ap.add_argument("--out", default="c20_lu_full_reading_v1.txt")
    ap.add_argument("--csv", default="c20_lu_full_reading_table_v1.csv")
    ap.add_argument("--cells", default=None, help="for tests only: a JSON file that replaces the list of cells and populations")
    a = ap.parse_args(argv)
    cells, pops, n_target = CELLS, POPS, N_TARGET
    if a.cells:
        t = json.load(open(a.cells)); cells, pops, n_target = t["cells"], [tuple(p) for p in t["pops"]], t.get("n_target", N_TARGET)
    buf = io.StringIO()
    def say(s=""):
        print(s); buf.write(s + "\n")

    say(f"{VERSION}; md5 of this file {md5_of(os.path.abspath(__file__))}; python {sys.version.split()[0]}")
    say(f"folders: {os.path.abspath(a.dir)} | {os.path.abspath(a.painted)}")
    say()
    say("PART 1. The populations")
    say(f"  {'file':<22}{'label':<18}{'N':>8}{'group A':>9}{'share A':>9}   recorded N")
    pops_done = 0
    for name, label, known in pops:
        p = os.path.join(a.painted, name + ".csv")
        if not os.path.exists(p):
            say(f"  {name + '.csv':<22}{label:<18}  MISSING"); continue
        n = na = 0
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                n += 1; na += (row["ego_male"].strip() == "1")
        note = "(new)" if known is None else (f"{known}: the same" if known == n else f"{known}: DIFFERENT")
        say(f"  {name + '.csv':<22}{label:<18}{n:>8}{na:>9}{na / n:>9.4f}   {note}")
        pops_done += 1
    say(f"  populations read: {pops_done} of {len(pops)}")
    say()

    say("PART 2. The stored studies")
    table = []; done = 0; gate_fail = 0
    for cell in cells:
        tag = f"{cell['arm']}_{cell['pop']}_n{n_target}"; p = os.path.join(a.dir, tag + ".jsonl")
        say(f"--- {tag}")
        if not os.path.exists(p):
            say(f"  MISSING: {p}"); continue
        md5 = md5_of(p); rows = load(p); md5_ok = (md5 == cell["md5"])
        if not rows:
            say("  the file is empty"); continue
        for r in rows:                                   # the stored paired difference of the naive share is dep - N1
            s = r.get("delta_N1_naive")
            if fin(s) and fin(r["dep"].get("naive")) and fin(r["N1"].get("naive")):
                assert abs(s - (r["dep"]["naive"] - r["N1"]["naive"])) < 1e-12, "stored paired difference is not dep - N1"
        shorts = short_pairs(rows, n_target)
        res = {b: summarise(rows, b, n_target) for b in ("a", "b")}
        bad = gate(cell, res["a"], shorts, md5_ok, len(rows))
        say(f"  md5 {md5} ({'as in the manifest' if md5_ok else 'DIFFERENT from the manifest'}); {len(rows)} studies; truth {rows[0]['truth']:.4f}")
        say(f"  gate (the stored table's figures are read back): {'passed' if not bad else 'FAILED'}")
        for b in bad:
            say(f"      {b}")
        gate_fail += bool(bad)
        say(f"  runs that stopped short of {n_target}: with the timing difference {shorts['dep']}, neutral {shorts['n1']}, either {shorts['either']}, both {shorts['both']}; "
            f"their size (timing-difference run) min {shorts['dep_n_min']}, median {shorts['dep_n_median']}, max {shorts['dep_n_max']}; "
            f"mean paired loss of the naive share in those pairs {pts(shorts['delta_naive'])} points")
        for b, name in (("a", "basis (a): all pairs"), ("b", f"basis (b): both runs reached {n_target}")):
            r = res[b]; nv = r["naive"]["delta"]
            say(f"  {name}; {r['studies']} studies")
            say(f"    {'estimator':<12}{'pairs':>6}{'loss':>9}{'(SE)':>8}{'passed on %':>13}{'error, neutral':>16}{'RMSE, neutral':>15}{'error, dep':>12}{'RMSE, dep':>11}{'usable':>8}")
            for est in EST:
                e = r[est]; label = {"lu": "Lu, simple", "lu_full": "Lu, in full"}.get(est, est)
                say(f"    {label:<12}{e['pairs']:>6}{pts(e['delta']):>9}{'(' + pts(e['delta_se'], 2, False) + ')':>8}{pct(e['delta'] / nv if fin(nv) and nv else float('nan')):>13}"
                    f"{pts(e['n1_err']):>16}{pts(e['n1_rmse'], 2, False):>15}{pts(e['dep_err']):>12}{pts(e['dep_rmse'], 2, False):>11}{e['dep_usable']:>8}")
            fo = r["forms"]
            say(f"    the two forms on the same {fo['pairs']} pairs: simple {pts(fo['simple'], 3)}, in full {pts(fo['full'], 3)}, in full minus simple {pts(fo['diff'], 3)} "
                f"(SE {pts(fo['diff_se'], 3, False)}); naive share on those pairs {pts(fo['naive'], 3)}; "
                f"passed on: simple {pct(fo['simple'] / fo['naive'] if fo['naive'] else float('nan')).strip()}%, in full {pct(fo['full'] / fo['naive'] if fo['naive'] else float('nan')).strip()}%")
            say(f"    naive share under neutral clocks: {pts(r['naive']['n1_mean'], 2, False)}% of the sample")
            row = dict(arm=cell["arm"], pop=cell["pop"], n=n_target, basis=b, studies=r["studies"], truth=r["truth"], md5=md5, md5_ok=int(md5_ok), gate_ok=int(not bad),
                       short_dep=shorts["dep"], short_n1=shorts["n1"], short_either=shorts["either"], short_both=shorts["both"], short_delta_naive=shorts["delta_naive"],
                       forms_pairs=fo["pairs"], forms_simple=fo["simple"], forms_full=fo["full"], forms_naive=fo["naive"], forms_diff=fo["diff"], forms_diff_se=fo["diff_se"])
            for est in EST:
                for k, v in r[est].items():
                    row[f"{est}_{k}"] = v
            table.append(row)
        if fin(res["a"]["naive"]["delta"]) and res["a"]["naive"]["delta"]:
            say(f"  loss of the naive share, basis (b) over basis (a): {res['b']['naive']['delta'] / res['a']['naive']['delta']:.4f}")
        done += 1
    say()
    say(f"files read: {done} of {len(cells)}; gates failed: {gate_fail}")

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
    print(f"written: {a.out}" + (f" and {a.csv}" if table else ""))


if __name__ == "__main__":
    main()
