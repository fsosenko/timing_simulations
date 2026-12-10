"""
timing_sim_fert.py -- the grid simulator (timing_sim.py, md5 03946c08ae1bceb4af05ec15fc0ef174, imported unchanged) with
group-dependent FERTILITY added for phase 3e (c20_phase3e_registration_v1.md):

  * coupons_min / coupons_maj: the number of codes a minority / majority recruiter receives (None = the run's default, 3);
  * redeem_rec_min / redeem_rec_maj: multipliers on the redemption probability of a minority / majority RECRUITER's codes
    (1.0 = none).

Arms (amended before the run, see the registration: the first strengths, 1 code against 3, made the process die out):
F1 (majority recruiters 4 codes, minority recruiters 2), F2 (majority recruiters' codes redeemed at 0.56, minority
recruiters' at 0.28; mean 0.42 as in A1), F1r (majority recruiters 2 codes, minority recruiters 4).  Everything else -- streams, contact choice, handover, response delays, the hard stop -- is the grid simulator's
code, copied line for line in simulate() below with the two changes marked FERT.  With the parameters at their defaults
simulate() reproduces timing_sim.simulate replicate for replicate (checked by --selftest).  Fertility is a selection-side
parameter and is kept by neutralise(), so dep == N1 under neutral clocks.
"""
import heapq, math, sys
import numpy as np

sys.path.insert(0, "/home/claude/c20_phase3")
import timing_sim as ts

SURVEY_DURATION = ts.SURVEY_DURATION


def arm_spec(name: str) -> dict:
    base_name = {"F1": "A1", "F2": "A1", "F1r": "A1"}.get(name, name)
    p = ts.arm_spec(base_name)
    p["name"] = name
    p.setdefault("coupons_min", None); p.setdefault("coupons_maj", None)
    p.setdefault("redeem_rec_min", 1.0); p.setdefault("redeem_rec_maj", 1.0)
    if name == "F1":
        p["coupons_maj"] = 4; p["coupons_min"] = 2
    elif name == "F2":
        p["redeem_rec_maj"] = 4.0 / 3.0; p["redeem_rec_min"] = 2.0 / 3.0
    elif name == "F1r":
        p["coupons_maj"] = 2; p["coupons_min"] = 4
    return p


def neutralise(p: dict, level: str) -> dict:
    q = ts.neutralise(p, level)          # keeps coupons_*, redeem_rec_* (selection side)
    return q


def simulate(alts, group, p: dict, n_target: int, seeds_idx, seed: int, coupons: int = 3, horizon_mult: int = 3):
    N = len(group)
    minority = group == 1
    deg = np.array([len(a) for a in alts])
    rs = ts.stream(seed, 1)
    z = rs.standard_normal(N)
    if p["link"] == "H-degree":
        zdeg = -(deg - deg.mean()) / (deg.std() + 1e-9)
        z = 0.6 * z + 0.8 * zdeg
    s = np.exp(p["sigma_s"] * z) if p["sigma_s"] > 0 else np.ones(N)
    if p["s_min_mult"] != 1.0:
        s = np.where(minority, s * p["s_min_mult"], s)
    recruited = np.zeros(N, dtype=bool)
    heap = []
    counter = 0
    for sd in seeds_idx:
        heapq.heappush(heap, (0.0, counter, int(sd), -1, 0.0)); counter += 1
        recruited[sd] = True
    out_node, out_parent, out_start, out_finish, out_delay, out_wave = [], [], [], [], [], []
    wave_of = {}
    max_arrivals = horizon_mult * n_target
    c_min = p.get("coupons_min"); c_maj = p.get("coupons_maj")
    rr_min = p.get("redeem_rec_min", 1.0); rr_maj = p.get("redeem_rec_maj", 1.0)
    while heap and len(out_node) < max_arrivals:
        t, _, node, parent, d = heapq.heappop(heap)
        f = t + SURVEY_DURATION
        out_node.append(node); out_parent.append(parent); out_start.append(t); out_finish.append(f); out_delay.append(d)
        w = 0 if parent < 0 else wave_of[parent] + 1
        wave_of[node] = w; out_wave.append(w)
        s_i = s[node]
        if p["link"] == "H-drift":
            s_i = s_i * math.exp(0.6 * min(t, 40.0) / 40.0)
        cand = alts[node]
        cand = cand[~recruited[cand]]
        if len(cand) == 0:
            continue
        rc = ts.stream(seed, 2, node)
        rh = ts.stream(seed, 3, node)
        rr = ts.stream(seed, 4, node)
        rp = ts.stream(seed, 5, node)
        rt = ts.stream(seed, 6, node)
        same = group[cand] == group[node]
        # FERT: codes by recruiter group
        n_codes = coupons
        if group[node] == 1 and c_min is not None:
            n_codes = int(c_min)
        elif group[node] == 0 and c_maj is not None:
            n_codes = int(c_maj)
        chosen = []
        if p["race"]:
            rates = np.where(group[cand] == 1, p["race_rate_min"], 1.0)
            times = -np.log(1 - rc.random(len(cand))) / rates
            order = np.argsort(times)
            chosen = [int(cand[k]) for k in order[:n_codes]]
            race_h = [float(times[k]) for k in order[:n_codes]]
        else:
            pool = list(range(len(cand)))
            for c in range(n_codes):
                if not pool:
                    break
                w_ = np.array([p["psi"] if same[k] else 1.0 for k in pool])
                k = pool[int(rc.choice(len(pool), p=w_ / w_.sum()))]
                chosen.append(int(cand[k])); pool.remove(k)
            if p["same_first"]:
                chosen.sort(key=lambda c: 0 if group[c] == group[node] else 1)
        h_base = rh.random(len(chosen))
        gm = p["gap_mean"]
        h_common = -math.log(1 - rh.random()) * gm
        t_h = 0.0
        # FERT: redemption multiplier for a minority recruiter's codes
        rec_mult = rr_min if group[node] == 1 else rr_maj
        for c_idx, c in enumerate(chosen):
            cross = group[c] != group[node]
            t_ij = 1.0
            if p["sigma_t"] > 0:
                t_ij = math.exp(p["sigma_t"] * rt.standard_normal())
            if cross and p["tau"] != 1.0:
                t_ij *= p["tau"]
            g_h = 1.0
            if cross and p["g_h_cross"] != 1.0:
                if not p["g_h_cross_minority_only"] or group[node] == 1:
                    g_h = p["g_h_cross"]
            if p["race"]:
                h = race_h[c_idx] * gm * s_i * t_ij * g_h
            elif p["simultaneous"]:
                h = h_common * s_i * t_ij * g_h
            else:
                t_h += -math.log(1 - h_base[c_idx]) * gm * s_i * t_ij * g_h
                h = t_h
            prob = p["redeem"] * (p["pi_min"] if group[c] == 1 else 1.0) * rec_mult
            u = rr.random(3)
            if rp.random() >= prob:
                continue
            r = ts.response_delay(u, p, bool(group[c] == 1))
            if recruited[c]:
                continue
            recruited[c] = True
            arrival = f + h + r
            heapq.heappush(heap, (arrival, counter, c, node, arrival - f)); counter += 1
    node = np.array(out_node); parent = np.array(out_parent)
    return dict(node=node, parent=parent, grp=group[node].astype(int), start=np.array(out_start), finish=np.array(out_finish),
                delay=np.array(out_delay), wave=np.array(out_wave), deg=deg[node],
                stop=min(n_target, len(node)), n_potential=len(node))


def selftest(pop_path: str, n_target: int = 807, seeds=(1_000_000, 1_000_001, 1_000_002)) -> None:
    alts, group, pids = ts.load_population(pop_path)
    maj = np.where(group == 0)[0]
    for arm in ("A1", "B1c", "C5"):
        for sd in seeds:
            rs = ts.stream(sd, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
            p = arm_spec(arm)
            a = ts.simulate(alts, group, p, n_target, seeds_idx, sd, 3)
            b = simulate(alts, group, p, n_target, seeds_idx, sd, 3)
            same = (np.array_equal(a["node"], b["node"]) and np.allclose(a["start"], b["start"]) and np.allclose(a["delay"], b["delay"])
                    and a["stop"] == b["stop"] and a["n_potential"] == b["n_potential"])
            assert same, f"identity failed: {arm} seed {sd}"
    print("identity: ok (A1, B1c, C5 x 3 seeds: timing_sim_fert.simulate == timing_sim.simulate at default fertility)")
    for arm in ("F1", "F2", "F1r"):
        p = arm_spec(arm); rs = ts.stream(seeds[0], 0); seeds_idx = rs.choice(maj, size=6, replace=False)
        r = simulate(alts, group, p, n_target, seeds_idx, seeds[0], 3)
        r1 = simulate(alts, group, neutralise(p, "N1"), n_target, seeds_idx, seeds[0], 3)
        assert np.array_equal(r["node"], r1["node"]), f"{arm}: dep != N1 under neutral clocks"
        k = r["stop"]
        print(f"{arm}: minority share {np.mean(r['grp'][:k] == 1):.3f}, stop day {r['start'][k-1]:.1f}, potential {r['n_potential']}; dep == N1 ok")


if __name__ == "__main__":
    selftest(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/pops/temp1.csv")
