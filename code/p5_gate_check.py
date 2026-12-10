"""p5_gate_check.py -- phase 5 gates G2 and G3: compare freshly computed records with stored records of phase 4, field by field.
Prints one PASS or FAIL line per check and no result value.

  python3 p5_gate_check.py same  <name> <reference.jsonl> <new.jsonl> <n>     every field except 'pop', in the first n records
  python3 p5_gate_check.py lu    <name> <phase 3l reference.jsonl> <p5lu.jsonl> <n>   hard-stop estimators against phase 3l, study by study
  python3 p5_gate_check.py close <name> <phase 3h reference.jsonl> <p5lu.jsonl> <n>   O and Ua samples against phase 3h, study by study
  python3 p5_gate_check.py pair  <name> <phase 3j reference.jsonl> <p5 soft close.jsonl> <n>   hard-stop paired loss against phase 3j

Two values agree when they are equal, or when both are numbers that differ by rounding error only (relative difference at most
1e-9): the stored records were computed on another machine, and floating-point sums may differ in the last digits between
machines.  Counts, labels and flags must be equal.  The line reports how many fields differ and how many agree without being
identical to the last digit; PASS means that none differ."""
import json, math, sys

RTOL = 1e-9; ATOL = 1e-12


def flat(d, pre=""):
    out = {}
    items = d.items() if isinstance(d, dict) else enumerate(d)
    for k, v in items:
        if isinstance(v, (dict, list)):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def agree(x, y):
    """(agree, identical) for two values read from json"""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if not (num(x) and num(y)):
        eq = (type(x) == type(y) and x == y)
        return eq, eq
    if x == y:
        return True, True
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True, True
    if isinstance(x, int) and isinstance(y, int):
        return False, False
    return abs(x - y) <= ATOL + RTOL * max(abs(x), abs(y)), False


def load(path, n):
    return [json.loads(l) for l in open(path).readlines()[:n]]


def main():
    mode, name, ref, new, n = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    try:
        A = load(ref, n); B = load(new, n)
    except Exception as e:
        print(f"FAIL {name}: cannot read ({type(e).__name__})"); return
    if len(A) < n or len(B) < n:
        print(f"FAIL {name}: {len(A)} reference and {len(B)} new records, {n} needed"); return
    pairs = []                                   # (reference value, new value)
    try:
        for a, b in zip(A, B):
            if mode == "same":
                fa, fb = flat(a), flat(b)
                miss = object()
                for k in sorted(set(fa) | set(fb)):
                    if k != "pop":
                        pairs.append((fa.get(k, miss), fb.get(k, miss)))
                continue
            pairs.append((a["seed"], b["seed"]))
            if mode == "lu":
                for run in ("dep", "N1"):
                    pairs.append((bool(a["reached_" + run]), bool(b[run]["reached"])))
                    if b[run]["reached"] and a["reached_" + run]:
                        for k in ("n", "naive", "rds2", "rds1", "lu_simple", "lu_full", "lu_full_noseed", "cA", "cB", "DA", "DB", "same_group"):
                            pairs.append((a[run][k], b[run]["H"][k]))
            elif mode == "close":
                pairs.append((bool(a["reached"]), bool(b["reached"])))
                if a["reached"] and b["reached"]:
                    for run in ("dep", "N1"):
                        for r in ("O", "Ua"):
                            x = a[r][run]; y = b[run]
                            pairs += [(x["Tc"], y["Tc_" + r]), (x["n_final"], y[r]["n"]), (x["share_min"], y[r]["naive"]), (x["rds2"], y[r]["rds2"])]
            elif mode == "pair":
                pairs.append((bool(a["reached"]), bool(b["reached"])))
                if a["reached"] and b["reached"]:
                    pairs += [(a["delta_H"], b["H"]["delta_share"]), (a["delta_rds2_H"], b["H"]["delta_rds2"])]
    except Exception as e:
        print(f"FAIL {name}: the records do not have the expected fields ({type(e).__name__}: {e})"); return
    res = [agree(x, y) for x, y in pairs]
    bad = sum(not ok for ok, _ in res); loose = sum(ok and not ident for ok, ident in res)
    print(f"{'PASS' if bad == 0 else 'FAIL'} {name}: {n} records, {len(pairs)} fields compared, {bad} differ"
          + (f", {loose} agree to rounding error only" if loose else ""))


if __name__ == "__main__":
    main()
