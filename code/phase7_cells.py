"""
phase7_cells.py -- phase 7 of campaign c20 (c20_phase7_registration_v1.md): the five cells on temp99.csv that the phase 3l
driver cannot run.  The four cells on the new population are run with phase3l_lu.py itself, unchanged.

Cells (base C = the growing model, base D = the slowing model; "group 1" = group A of the paper, the group estimated):
  M1  C  group A's recruits respond twice as slowly (arm B1c)        seeds: three from each group
  M2  C  every recruit of a group A recruiter twice as slow          seeds: three from each group
  K1  C  the slow half of group A responds twice as slowly           seeds: six from group B, as in every earlier phase
  K5  D  the slow half of group A responds twice as slowly           seeds: six from group B
  E1  C  group A's recruits respond twice as slowly (= cell L1)      seeds: six from group B; RDS-I also from early recruiters

The slow half of group A (cells K1, K5): the 12,500 members of group A with the smallest share of contacts in group B
(ties in the share broken at random, generator seed 7_000_001).  In the neutral run of a pair nobody is slow.

Simulation.  simulate7() is timing_sim_hetero.simulate (md5 aa91fbf0000258cec0b461e884b35a32) copied line for line, with one
change: the flag that says whose response time is multiplied by g_r_min is an argument (slow) instead of "the recruit is in
group 1".  With slow = (group == 1) it must reproduce timing_sim_hetero.simulate study for study (--gate checks this).
No pinned file is edited; the cell definitions are added to timing_sim_hetero.CELLS at run time, as phase3l_lu.py does.

Per study: the paired runs (as run, "dep"; neutral clocks, "N1") on the same seeds and streams as phases 3d to 3l (study i has
seed 1_000_000 + i).  For each run, the estimators of phase3l_lu.estimators (naive, RDS-II, RDS-I, Lu simplified, Lu eq. 10).
  E1 also: RDS-I with the transition counts taken only from recruits whose recruiter finished at least H days before the
           stop, H = 7, 8.95, 14, 21 (keys rds1_H7, rds1_H895, rds1_H14, rds1_H21; n_used_* = recruits counted).  The group
           degrees are the harmonic means over the whole sample, as in RDS-I.  H = 0 reproduces RDS-I (asserted).
  K1, K5 also: three timing tests on each run, 200 permutations within time slots, statistics of phase3d_cycle.stratified_tests
           (mean delay, late share, ranks).  Time slots: the recruiter's finish day (base C) or day x six-hour block (base D).
             AB   group A's recruits against group B's (the paper's stratified comparison)
             inA  within group A's recruits: those with the smaller share of contacts in the other group against the rest
             inB  the same within group B's recruits
           The split inside a group is at the sample median of the recruits' shares; recruits exactly at the median all go
           to the side that brings the split nearer to half (to the upper side if both are equally near).

Usage: python3 phase7_cells.py --pop <temp99.csv> --cell K1 --n 807 --reps 1000 --out out/K1.jsonl      (appends; resumes)
       python3 phase7_cells.py --pop <temp99.csv> --gate 20
"""
import argparse, heapq, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phase3l_lu as p3l            # estimators(), to_json(); adds L1 to L8 to timing_sim_hetero.CELLS
import timing_sim_hetero as th
import timing_sim_ablate as ta
import timing_sim_cycle as tc
import timing_sim as ts
import phase3_c20 as p3             # recruits_table()
import phase3d_cycle as pc          # stratified_tests()

CELLS7 = {
    "M1": dict(base="C", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0, seeds="mixed", slow="group"),
    "M2": dict(base="C", arm="A1",  psi=1.0, sigma_r=0.0, g_rec_min=2.0, seeds="mixed", slow="group"),
    "K1": dict(base="C", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0, seeds="B", slow="half"),
    "K5": dict(base="D", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0, seeds="B", slow="half"),
    "E1": dict(base="C", arm="B1c", psi=1.0, sigma_r=0.0, g_rec_min=1.0, seeds="B", slow="group"),
}
for _name, _spec in CELLS7.items():
    assert _name not in th.CELLS, f"{_name} already defined"
    th.CELLS[_name] = {k: _spec[k] for k in ("base", "arm", "psi", "sigma_r", "g_rec_min")}

H_LIST = [("H7", 7.0), ("H895", 8.95), ("H14", 14.0), ("H21", 21.0)]
NPERM = 200
SLOW_SEED = 7_000_001


def simulate7(alts, group, p: dict, n_target: int, seeds_idx, seed: int, slow, coupons: int = 3, horizon_mult: int = 3):
    """timing_sim_hetero.simulate with the slow flag as an argument (see the header)"""
    N = len(group)
    deg = np.array([len(a) for a in alts])
    rs = ts.stream(seed, 1)
    zf = rs.standard_normal(N)
    disp = np.exp(p["sigma_p"] * zf - 0.5 * p["sigma_p"] ** 2) if p["sigma_p"] > 0 else np.ones(N)
    sigma_r = p.get("sigma_r", 0.0)
    if sigma_r > 0:
        zr = ts.stream(seed, 8).standard_normal(N)
        mult_r = np.exp(sigma_r * zr - 0.5 * sigma_r ** 2)
    else:
        mult_r = np.ones(N)
    g_rec = p.get("g_rec_min", 1.0)
    recruited = np.zeros(N, dtype=bool)
    heap = []; counter = 0
    for k, sd in enumerate(seeds_idx):
        t0 = float(tc.SEED_TIMES[k % len(tc.SEED_TIMES)])
        heapq.heappush(heap, (t0, counter, int(sd), -1, 0.0)); counter += 1
        recruited[sd] = True
    out_node, out_parent, out_start, out_finish, out_delay, out_wave = [], [], [], [], [], []
    wave_of = {}
    max_arrivals = horizon_mult * n_target
    hourly = p["clock"] == "hourly"; wave = p["recruit"] == "wave"
    while heap and len(out_node) < max_arrivals:
        t, _, node, parent, d = heapq.heappop(heap)
        if t > tc.MAX_DAYS:
            break
        f = t + tc.SURVEY_DURATION
        out_node.append(node); out_parent.append(parent); out_start.append(t); out_finish.append(f); out_delay.append(d)
        w = 0 if parent < 0 else wave_of[parent] + 1
        wave_of[node] = w; out_wave.append(w)
        cand = alts[node]; cand = cand[~recruited[cand]]
        if len(cand) == 0:
            continue
        rc = ts.stream(seed, 2, node); rr = ts.stream(seed, 4, node); rp = ts.stream(seed, 5, node)
        same = group[cand] == group[node]
        chosen = []
        pool = list(range(len(cand)))
        for c in range(coupons):
            if not pool:
                break
            w_ = np.array([p["psi"] if same[k] else 1.0 for k in pool])
            k = pool[int(rc.choice(len(pool), p=w_ / w_.sum()))]
            chosen.append(int(cand[k])); pool.remove(k)
        if wave:
            m_w = p["p_floor"] + (1.0 - p["p_floor"]) * p["lam"] ** w
        else:
            m_w = p["redeem"]
        prob_node = min(1.0, m_w * disp[node])
        node_mult = mult_r[node] * (g_rec if group[node] == 1 else 1.0)
        for c_idx, c in enumerate(chosen):
            prob = prob_node * (p["pi_min"] if group[c] == 1 else 1.0)
            u = rr.random(3)
            if rp.random() >= prob:
                continue
            r_act = ta.response(u, p, bool(slow[c])) * node_mult            # the one change: slow[c] for group[c] == 1
            if recruited[c]:
                continue
            recruited[c] = True
            arrival = tc.clock_after(f, r_act) if hourly else f + r_act
            heapq.heappush(heap, (arrival, counter, c, node, arrival - f)); counter += 1
    node = np.array(out_node); parent = np.array(out_parent)
    return dict(node=node, parent=parent, grp=group[node].astype(int), start=np.array(out_start), finish=np.array(out_finish),
                delay=np.array(out_delay), wave=np.array(out_wave), deg=deg[node],
                stop=min(n_target, len(node)), n_potential=len(node))


def slow_half(group, xshare_all):
    """the half of group 1 with the smallest share of contacts in the other group; ties broken at random (fixed seed)"""
    A = np.where(group == 1)[0]
    key = np.random.default_rng(SLOW_SEED).random(len(A))
    order = np.lexsort((key, xshare_all[A]))
    slow = np.zeros(len(group), dtype=bool)
    slow[A[order[: len(A) // 2]]] = True
    return slow


def draw_seeds(seed, maj, mino, how):
    rs = ts.stream(seed, 0)
    if how == "B":
        return rs.choice(maj, size=6, replace=False)                       # as in every earlier phase
    sb = rs.choice(maj, size=3, replace=False); sa = rs.choice(mino, size=3, replace=False)
    return np.array([sb[0], sa[0], sb[1], sa[1], sb[2], sa[2]])


def rds1_early(run, h_days):
    """RDS-I with transition counts from recruits whose recruiter finished at least h_days before the stop"""
    k = run["stop"]
    node = run["node"][:k]; grp = run["grp"][:k]; parent = run["parent"][:k]; deg = run["deg"][:k]; fin = run["finish"][:k]
    stop_t = float(run["start"][k - 1])
    pos = {int(nd): i for i, nd in enumerate(node)}
    pr = np.array([pos.get(int(pp), -1) if pp >= 0 else -1 for pp in parent])
    ok = pr >= 0
    use = ok.copy(); use[ok] = fin[pr[ok]] <= stop_t - h_days
    cnt = np.zeros((2, 2))
    np.add.at(cnt, (grp[pr[use]], grp[use]), 1.0)
    rows = cnt.sum(axis=1)
    hm = np.array([p3l.hmean(deg[grp == 0].astype(float)), p3l.hmean(deg[grp == 1].astype(float))])
    est = np.nan
    if rows[0] > 0 and rows[1] > 0 and np.all(np.isfinite(hm)):
        s01 = cnt[0, 1] / rows[0]; s10 = cnt[1, 0] / rows[1]
        if s01 + s10 > 0:
            est = float((s01 * hm[0]) / (s01 * hm[0] + s10 * hm[1]))
    return est, int(use.sum()), cnt.tolist()


def split_low(x):
    """1 = the recruits with the smaller share; recruits at the median go together to the side nearer to an even split"""
    m = np.median(x); lo = x < m; eq = x == m; n = len(x)
    if abs(lo.sum() + eq.sum() - n / 2) < abs(lo.sum() - n / 2):
        lo = lo | eq
    return lo.astype(int)


def timing_tests(run, base, xshare_all, rng):
    tab = p3.recruits_table(run)
    d, g, rfin = tab["d"], tab["g"], tab["rfin"]
    k = run["stop"]; node = run["node"][:k]; parent = run["parent"][:k]
    pos = {int(nd): i for i, nd in enumerate(node)}
    ok = np.array([pp >= 0 and int(pp) in pos for pp in parent])
    assert ok.sum() == len(d)
    x = xshare_all[node[ok]]
    day = np.floor(rfin).astype(int)
    strat = day if base == "C" else day * 4 + np.floor(tc.hour_of(rfin) / 6).astype(int)
    out = {"AB": pc.stratified_tests(d, np.asarray(g), strat, NPERM, rng)}
    for gg, name in ((1, "inA"), (0, "inB")):
        m = np.asarray(g) == gg
        if m.sum() < 10:
            out[name] = dict(n_min=int(m.sum()), n_maj=0, n_strata=0); continue
        lab = split_low(x[m])
        res = pc.stratified_tests(d[m], lab, strat[m], NPERM, rng)
        res["share_low_mean"] = float(np.mean(x[m][lab == 1])) if lab.sum() else None
        res["share_high_mean"] = float(np.mean(x[m][lab == 0])) if (lab == 0).sum() else None
        out[name] = res
    return out


def one_study(alts, group, xshare_all, cell, n_target, seed, slow, maj, mino):
    c = CELLS7[cell]
    p = th.spec(cell); q = th.neutralise(p)
    seeds_idx = draw_seeds(seed, maj, mino, c["seeds"])
    dep = simulate7(alts, group, p, n_target, seeds_idx, seed, slow)
    n1 = simulate7(alts, group, q, n_target, seeds_idx, seed, slow)
    rec = dict(seed=seed, cell=cell, settings=c, pop=None, truth=float(np.mean(group == 1)),
               reached_dep=bool(dep["stop"] >= n_target), reached_N1=bool(n1["stop"] >= n_target))
    rec["reached"] = rec["reached_dep"] and rec["reached_N1"]
    rng = np.random.default_rng(seed + 70_000_007)
    for tag, run in (("dep", dep), ("N1", n1)):
        e = p3l.estimators(run, group, alts, xshare_all, n_target)
        e["seeds_group1"] = int(np.sum(group[seeds_idx] == 1))
        if cell == "E1":
            r0, n0, _ = rds1_early(run, 0.0)
            assert (np.isnan(r0) and (e["rds1"] is None or np.isnan(e["rds1"]))) or abs(r0 - e["rds1"]) < 1e-12, (r0, e["rds1"])
            e["n_used_H0"] = n0
            for name, h in H_LIST:
                est, n_used, cnt = rds1_early(run, h)
                e[f"rds1_{name}"] = est; e[f"n_used_{name}"] = n_used; e[f"counts_{name}"] = cnt
        if c["slow"] == "half":
            k = run["stop"]; nd = run["node"][:k]; gA = run["grp"][:k] == 1
            e["slow_share_of_A"] = float(np.mean(slow[nd[gA]])) if gA.any() else None
            e["tests"] = timing_tests(run, c["base"], xshare_all, rng)
        rec[tag] = e
    return rec


def gate(alts, group, n_target, n_studies):
    """simulate7 with slow = (group == 1) against timing_sim_hetero.simulate: every array of the run, both runs of the pair"""
    maj = np.where(group == 0)[0]
    slow = group == 1
    n_ok = 0
    for cell in ("L1", "L2", "L5", "L6"):
        p = th.spec(cell); q = th.neutralise(p)
        for i in range(n_studies):
            seed = 1_000_000 + i
            seeds_idx = ts.stream(seed, 0).choice(maj, size=6, replace=False)
            for spec in (p, q):
                a = th.simulate(alts, group, spec, n_target, seeds_idx, seed)
                b = simulate7(alts, group, spec, n_target, seeds_idx, seed, slow)
                for key in ("node", "parent", "grp", "start", "finish", "delay", "wave", "deg"):
                    assert np.array_equal(a[key], b[key]), f"gate failed: {cell} seed {seed} {key}"
                assert a["stop"] == b["stop"] and a["n_potential"] == b["n_potential"], f"gate failed: {cell} seed {seed} stop"
                n_ok += 1
    print(f"gate: ok -- simulate7 with slow = (group == 1) equals timing_sim_hetero.simulate in {n_ok} runs "
          f"(cells L1, L2, L5, L6; {n_studies} studies each; both runs of each pair; all arrays identical)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--cell"); ap.add_argument("--n", type=int, default=807)
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out"); ap.add_argument("--gate", type=int, default=0)
    a = ap.parse_args()
    alts, group, pids = ts.load_population(a.pop)
    if a.gate:
        gate(alts, group, a.n, a.gate); return
    xshare_all = np.array([np.mean(group[al] != group[i]) if len(al) else np.nan for i, al in enumerate(alts)])
    maj = np.where(group == 0)[0]; mino = np.where(group == 1)[0]
    c = CELLS7[a.cell]
    slow = slow_half(group, xshare_all) if c["slow"] == "half" else (group == 1)
    done = 0
    if os.path.exists(a.out):
        done = sum(1 for line in open(a.out) if line.strip())
    t0 = time.time()
    with open(a.out, "a") as fh:
        for i in range(done, a.reps):
            rec = one_study(alts, group, xshare_all, a.cell, a.n, a.seed * 1_000_000 + i, slow, maj, mino)
            rec["pop"] = a.pop.split("/")[-1]
            fh.write(json.dumps(rec, default=p3l.to_json) + "\n"); fh.flush()
    print(f"done: studies {done} to {a.reps - 1} of {a.cell} on {a.pop} at n={a.n} in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
