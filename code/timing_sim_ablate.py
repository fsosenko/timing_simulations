"""
timing_sim_ablate.py -- the phase 3d simulator (timing_sim_cycle.py, md5 07785b28957be88fea4ea35e162cfd13, imported for the
profile, the active-time quantile function and the clock) with four switches, for the ablations of phase 3f
(c20_phase3f_registration_v1.md):

  delay   : "real"    -- the active-time quantile function from the real study's profile (timing_sim_cycle.response_delay_active)
            "mixture" -- the campaign's three-component mixture (timing_sim.response_delay), drawn as an active-time delay
  clock   : "hourly"  -- the study's hourly profile (timing_sim_cycle.clock_after); "flat" -- active time is clock time
  recruit : "wave"    -- p(w) = p_floor + (1 - p_floor) lam^w per code (phase 3d); "constant" -- redeem (0.42) per code
  sigma_p : lognormal dispersion of recruiters' propensity (0.6 in phase 3d; 0 = none)

With (real, hourly, wave, 0.6) simulate() reproduces timing_sim_cycle.simulate replicate for replicate (--selftest).
With (mixture, flat, constant, 0) it is the campaign model inside this code, without the 45-minute handover component and
the recruiter heterogeneity that acted on it, and with seeds at the study's real start hours.
"""
import heapq, math, sys
import numpy as np

sys.path.insert(0, "/home/claude/c20_phase3d"); sys.path.insert(0, "/home/claude")
import timing_sim_cycle as tc
import timing_sim as ts

SETTINGS = {
    "D":  dict(delay="real",    clock="hourly", recruit="wave",     sigma_p=0.6),
    "R1": dict(delay="real",    clock="flat",   recruit="wave",     sigma_p=0.6),
    "R2": dict(delay="mixture", clock="hourly", recruit="wave",     sigma_p=0.6),
    "R3": dict(delay="real",    clock="hourly", recruit="constant", sigma_p=0.6),
    "R4": dict(delay="real",    clock="hourly", recruit="wave",     sigma_p=0.0),
    "C":  dict(delay="mixture", clock="flat",   recruit="constant", sigma_p=0.0),
    "A1": dict(delay="mixture", clock="hourly", recruit="constant", sigma_p=0.0),
    "A2": dict(delay="real",    clock="flat",   recruit="constant", sigma_p=0.0),
    "A3": dict(delay="mixture", clock="flat",   recruit="wave",     sigma_p=0.0),
    "A4": dict(delay="mixture", clock="flat",   recruit="constant", sigma_p=0.6),
}
P_FLOOR, LAM = 0.31, 0.6


def spec(arm: str, cell: str) -> dict:
    p = tc.arm_spec(arm)
    p = tc.set_recruitment(p, P_FLOOR, LAM, SETTINGS[cell]["sigma_p"], 0.0)
    p.update(delay_model=SETTINGS[cell]["delay"], clock=SETTINGS[cell]["clock"], recruit=SETTINGS[cell]["recruit"], cell=cell)
    return p


def response(u, p, minority):
    if p["delay_model"] == "real":
        return tc.response_delay_active(u, p, minority)
    return ts.response_delay(u, p, minority)


def simulate(alts, group, p: dict, n_target: int, seeds_idx, seed: int, coupons: int = 3, horizon_mult: int = 3):
    N = len(group)
    deg = np.array([len(a) for a in alts])
    rs = ts.stream(seed, 1)
    zf = rs.standard_normal(N)
    disp = np.exp(p["sigma_p"] * zf - 0.5 * p["sigma_p"] ** 2) if p["sigma_p"] > 0 else np.ones(N)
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
        for c_idx, c in enumerate(chosen):
            prob = prob_node * (p["pi_min"] if group[c] == 1 else 1.0)
            u = rr.random(3)
            if rp.random() >= prob:
                continue
            r_act = response(u, p, bool(group[c] == 1))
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
    for arm in ("A1", "B1c"):
        for sd in seeds:
            rs = ts.stream(sd, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
            p_d = spec(arm, "D")
            p_c = tc.set_recruitment(tc.arm_spec(arm), P_FLOOR, LAM, 0.6, 0.0)
            a = tc.simulate(alts, group, p_c, n_target, seeds_idx, sd, 3)
            b = simulate(alts, group, p_d, n_target, seeds_idx, sd, 3)
            same = (np.array_equal(a["node"], b["node"]) and np.allclose(a["start"], b["start"]) and a["stop"] == b["stop"]
                    and a["n_potential"] == b["n_potential"])
            assert same, f"identity failed: {arm} seed {sd}"
    print("identity: ok (A1, B1c x 3 seeds: cell D == timing_sim_cycle.simulate)")
    for cell in ("C", "R1", "R2", "R3", "R4", "A1", "A2", "A3", "A4"):
        p = spec("B1c", cell); rs = ts.stream(seeds[0], 0); seeds_idx = rs.choice(maj, size=6, replace=False)
        r = simulate(alts, group, p, n_target, seeds_idx, seeds[0], 3)
        k = r["stop"]
        print(f"{cell}: reached {k >= n_target}, stop day {r['start'][k-1]:.1f}, minority share {np.mean(r['grp'][:k] == 1):.3f}, potential {r['n_potential']}")


if __name__ == "__main__":
    selftest(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/pops/temp1.csv")
