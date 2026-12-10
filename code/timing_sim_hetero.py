"""
timing_sim_hetero.py -- the phase 3f ablation simulator (timing_sim_ablate.py, md5 43a29c014802ccb681d826da96d89af5) with two
additions for phase 3g (c20_phase3g_registration_v1.md): recruiter-level heterogeneity on the WHOLE delay, and a group-
correlated version of it.

  sigma_r   : lognormal dispersion (mean one) of a per-recruiter multiplier m_i on the delay of every recruit of recruiter i
              (handover and response together); drawn once per study from stream (seed, 8), identical in paired runs, and
              independent of the recruiter's group -- so with g_rec_min = 1 it is a group-neutral null feature
  g_rec_min : multiplier on the whole delay of every recruit of a MINORITY recruiter (1 = none); the group-correlated
              recruiter behaviour of the registration's V cells; reset to 1 in the N1 counterfactual
  psi       : same-group preference weight (from the arm or overridden per cell), as in the campaign

Recruit's active-time delay = base(u, recruit group) * m_recruiter * (g_rec_min if recruiter is minority else 1).
With sigma_r = 0 and g_rec_min = 1 simulate() reproduces timing_sim_ablate.simulate replicate for replicate (--selftest).
"""
import heapq, sys
import numpy as np

sys.path.insert(0, "/home/claude/c20_phase3f"); sys.path.insert(0, "/home/claude/c20_phase3d"); sys.path.insert(0, "/home/claude")
import timing_sim_ablate as ta
import timing_sim_cycle as tc
import timing_sim as ts

# base model: "C" = the campaign model in this code (mixture delays, flat clock, constant recruitment, no dispersion);
#             "D" = the phase 3d real-study model (real delays, hourly clock, wave recruitment, dispersion 0.6)
CELLS = {
    # null cells: group-neutral clocks (arm A1), recruiter heterogeneity on the whole delay, three degrees of homophily
    "H1": dict(base="C", arm="A1", psi=1.0,  sigma_r=0.5, g_rec_min=1.0),
    "H2": dict(base="C", arm="A1", psi=3.0,  sigma_r=0.5, g_rec_min=1.0),
    "H3": dict(base="C", arm="A1", psi=20.0, sigma_r=0.5, g_rec_min=1.0),
    "H4": dict(base="D", arm="A1", psi=3.0,  sigma_r=0.5, g_rec_min=1.0),
    "H5": dict(base="D", arm="A1", psi=20.0, sigma_r=0.5, g_rec_min=1.0),
    "H6": dict(base="C", arm="A1", psi=20.0, sigma_r=1.0, g_rec_min=1.0),
    # departure cells: minority RECRUITERS twice as slow on the whole delay; recruits' own clocks neutral
    "V1": dict(base="C", arm="A1", psi=3.0,  sigma_r=0.5, g_rec_min=2.0),
    "V2": dict(base="D", arm="A1", psi=3.0,  sigma_r=0.5, g_rec_min=2.0),
    # offsetting cell: minority recruits respond twice as slowly (B1c), minority recruiters hand over twice as fast
    "X1": dict(base="C", arm="B1c", psi=3.0, sigma_r=0.5, g_rec_min=0.5),
    # like-for-like reference for V1, added by amendment after the first nine cells were read (registration, amendment 1):
    # the recruits' own doubled response time (B1c) at the same homophily and recruiter heterogeneity as V1
    "Y1": dict(base="C", arm="B1c", psi=3.0, sigma_r=0.5, g_rec_min=1.0),
}


def spec(cell: str) -> dict:
    c = CELLS[cell]
    p = ta.spec(c["arm"], c["base"])
    p.update(psi=c["psi"], sigma_r=c["sigma_r"], g_rec_min=c["g_rec_min"], cell=cell, base=c["base"])
    return p


def neutralise(p: dict) -> dict:
    """the N1 counterfactual: group-neutral clocks and participation, recruiter heterogeneity kept, g_rec_min reset"""
    q = ts.neutralise(p, "N1")
    q["g_rec_min"] = 1.0
    return q


def simulate(alts, group, p: dict, n_target: int, seeds_idx, seed: int, coupons: int = 3, horizon_mult: int = 3):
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
            r_act = ta.response(u, p, bool(group[c] == 1)) * node_mult
            if recruited[c]:
                continue
            recruited[c] = True
            arrival = tc.clock_after(f, r_act) if hourly else f + r_act
            heapq.heappush(heap, (arrival, counter, c, node, arrival - f)); counter += 1
    node = np.array(out_node); parent = np.array(out_parent)
    return dict(node=node, parent=parent, grp=group[node].astype(int), start=np.array(out_start), finish=np.array(out_finish),
                delay=np.array(out_delay), wave=np.array(out_wave), deg=deg[node],
                stop=min(n_target, len(node)), n_potential=len(node))


def selftest(pop_path: str, n_target: int = 807, seeds=(1_000_000, 1_000_001, 1_000_002)) -> None:
    alts, group, pids = ts.load_population(pop_path)
    maj = np.where(group == 0)[0]
    for base in ("C", "D"):
        for arm in ("A1", "B1c"):
            for sd in seeds:
                rs = ts.stream(sd, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
                p0 = ta.spec(arm, base)
                p1 = dict(p0); p1.update(sigma_r=0.0, g_rec_min=1.0)
                a = ta.simulate(alts, group, p0, n_target, seeds_idx, sd, 3)
                b = simulate(alts, group, p1, n_target, seeds_idx, sd, 3)
                same = (np.array_equal(a["node"], b["node"]) and np.allclose(a["start"], b["start"]) and a["stop"] == b["stop"]
                        and a["n_potential"] == b["n_potential"])
                assert same, f"identity failed: {base} {arm} seed {sd}"
    print("identity: ok (C and D, A1 and B1c, 3 seeds: sigma_r = 0, g_rec_min = 1 == timing_sim_ablate.simulate)")
    for cell in CELLS:
        p = spec(cell); rs = ts.stream(seeds[0], 0); seeds_idx = rs.choice(maj, size=6, replace=False)
        r = simulate(alts, group, p, n_target, seeds_idx, seeds[0], 3)
        q = simulate(alts, group, neutralise(p), n_target, seeds_idx, seeds[0], 3)
        k = r["stop"]; k1 = q["stop"]
        tab_same = np.mean(group[r["parent"][1:k][r["parent"][1:k] >= 0]] == r["grp"][1:k][r["parent"][1:k] >= 0])
        print(f"{cell}: reached {k >= n_target}, stop day {r['start'][k-1]:.1f}, minority share {np.mean(r['grp'][:k] == 1):.3f} "
              f"(N1 {np.mean(q['grp'][:k1] == 1):.3f}), same-group recruiting {tab_same:.3f}, potential {r['n_potential']}")


if __name__ == "__main__":
    selftest(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/pops/temp1.csv")
