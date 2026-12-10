"""
timing_sim_cycle.py -- the grid simulator (timing_sim.py, imported unchanged for populations, arms, streams, within-family
tests and study summaries) with a delay model built from the real study's aggregate profile (delay_profile_v1_out.json):

  * a daily activity cycle: response delays are drawn in ACTIVE time from the study's own active-time delay distribution
    (quantile knots from the profile; beyond its 0.95-quantile an exponential tail with the profile's mean excess), and
    placed on the clock through the study's hourly profile of survey starts, so a code handed out in the evening comes
    back after the night as it does in the data;
  * the lag (g_r_min) multiplies the ACTIVE delay: a slower group does not sleep longer;
  * the shape arm B6c raises the minority's share of delays beyond one active day from the study's own (about 38%) by
    +0.20, as B6b raised the mixture's late weight by 0.20;
  * handover is folded into the empirical delay (the study's delay is recruit start minus recruiter finish); the
    recruiter heterogeneity of A2-A4, which acted on handover, has no counterpart here;
  * recruitment: a recruiter's per-code redemption probability declines with its wave, p(w) = p_floor + (1 - p_floor) lam^w
    (seeds recruit at 1), with optional lognormal dispersion across recruiters and an optional calendar decline; this is
    an empirical device to reproduce the study's arrival curve (807 arrivals at day 34),
    not a theory of recruitment;
  * six seeds at the study's real start hours on day 0 (10:38 to 13:17).

Paired counterfactual N1 as in the campaign (group multipliers removed, same uniforms).  Everything the tests need is in
the same run dict as timing_sim.simulate produces.
"""
import heapq, json, math, os, sys
import numpy as np

sys.path.insert(0, "/home/claude")
import timing_sim as ts

PROFILE_PATH = os.environ.get("DELAY_PROFILE", "/home/claude/real_study/delay_profile_v1_out.json")
P = json.load(open(PROFILE_PATH))
W = np.array(P["activity_weights"], dtype=float)                 # 24 hourly weights, mean 1
ORIGIN_HOUR = float(P["inputs"]["origin_hour"])                   # clock hour of study time 0
SEED_TIMES = np.array(P["seeds"]["start_days"], dtype=float)
SURVEY_DURATION = ts.SURVEY_DURATION

# ---------------------------------------------------------------- the active-time delay distribution (quantile function)
def _build_quantile_knots(profile):
    q = {float(k): v for k, v in profile["delays_followed_active"]["quantiles"].items()}
    c = {float(k): v for k, v in profile["delays_followed_active"]["cdf"].items()}
    knots = [(0.0, 0.0005)] + [(pq, val) for pq, val in q.items()] + [(pc, t) for t, pc in c.items()]
    knots = sorted(set(knots))
    # keep only knots that are monotone in both coordinates
    out = []
    for pq, val in knots:
        if not out or (pq > out[-1][0] + 1e-9 and val > out[-1][1] + 1e-9):
            out.append((pq, val))
    return np.array(out)

KNOTS = _build_quantile_knots(P)
P_TAIL = float(KNOTS[-1, 0]) if KNOTS[-1, 0] < 0.96 else 0.95
P_TAIL = min(P_TAIL, 0.95)
Q_TAIL = float(np.interp(P_TAIL, KNOTS[:, 0], KNOTS[:, 1]))     # delay at the start of the tail
TAIL_MEAN = float(P["tail_long"]["mean_excess_beyond_H"])          # mean excess beyond the tail start
F_ONE_DAY = float(np.interp(1.0, KNOTS[:, 1], KNOTS[:, 0]))        # share of active delays within one active day


def q_active(u: float) -> float:
    """quantile function of the active-time delay, in active days"""
    if u >= P_TAIL:
        return Q_TAIL - TAIL_MEAN * math.log((1.0 - u) / (1.0 - P_TAIL))
    lo = KNOTS[:, 0]; va = KNOTS[:, 1]
    # interpolate in log(value) for smoothness over the four orders of magnitude
    return float(math.exp(np.interp(u, lo, np.log(va))))


def response_delay_active(u: np.ndarray, p: dict, minority: bool) -> float:
    """u: three uniforms (as in the campaign).  u[0] decides early/late, u[1] the position within the part, so that the
    shape arm and the null share draws.  late_min (B6c) is the minority's late share; None = the study's own."""
    w_late = 1.0 - F_ONE_DAY
    if minority and p.get("late_min") is not None:
        w_late = p["late_min"]
    if u[0] < w_late:
        base = q_active(F_ONE_DAY + (1.0 - F_ONE_DAY) * u[1])
    else:
        base = q_active(F_ONE_DAY * u[1])
    return base * (p["g_r_min"] if minority else 1.0)


# ---------------------------------------------------------------- the clock
# active time elapsed from the origin's midnight to clock time t (days since the study origin), via the hourly weights
MAX_DAYS = 120.0                                                   # the process is stopped at this study time
_CUM_HOUR = np.concatenate([[0.0], np.cumsum(np.tile(W, 200) / 24.0)])  # 200 days of hours; runs stop at MAX_DAYS


def _hours_since_midnight(t_days: float) -> float:
    return t_days * 24.0 + ORIGIN_HOUR


def active_at(t_days: float) -> float:
    h = _hours_since_midnight(t_days)
    k = int(math.floor(h)); frac = h - k
    return _CUM_HOUR[k] + frac * W[k % 24] / 24.0


def clock_after(t_days: float, active_delay: float) -> float:
    """the clock time (days since origin) at which active_delay active days have elapsed after t_days"""
    target = min(active_at(t_days) + active_delay, _CUM_HOUR[-2])
    k = int(np.searchsorted(_CUM_HOUR, target, side="right")) - 1       # hour index whose start has cum <= target
    k = max(k, 0)
    while k < len(_CUM_HOUR) - 2 and _CUM_HOUR[k + 1] <= target:
        k += 1
    w = W[k % 24] / 24.0
    frac = (target - _CUM_HOUR[k]) / w if w > 0 else 1.0
    h = k + min(frac, 1.0)
    return (h - ORIGIN_HOUR) / 24.0


# ---------------------------------------------------------------- arms
def arm_spec(name: str) -> dict:
    base = ts.arm_spec("A1") if name in ("B6c",) else ts.arm_spec(name)
    base["name"] = name
    if name == "B6c":
        base["late_min"] = (1.0 - F_ONE_DAY) + 0.20
    # recruitment model parameters (calibrated; see calibrate())
    base.setdefault("p_floor", 0.35); base.setdefault("lam", 0.4); base.setdefault("sigma_p", 0.0); base.setdefault("tau2", 0.0)
    return base


def set_recruitment(p: dict, p_floor: float, lam: float, sigma_p: float = 0.0, tau2: float = 0.0) -> dict:
    """p_floor: long-run per-code redemption; lam: per-wave decay of the excess above the floor (seeds at 1.0);
    sigma_p: lognormal dispersion of recruiters' propensity; tau2: calendar decline (days; 0 = none)"""
    q = dict(p); q.update(p_floor=p_floor, lam=lam, sigma_p=sigma_p, tau2=tau2); return q


# ---------------------------------------------------------------- simulation
def simulate(alts, group, p: dict, n_target: int, seeds_idx, seed: int, coupons: int = 3, horizon_mult: int = 3):
    N = len(group)
    deg = np.array([len(a) for a in alts])
    # recruiter propensity: declines with the recruiter's wave, p(w) = p_floor + (1 - p_floor) * lam**w, times a
    # per-recruiter lognormal factor (sigma_p; mean one) for dispersion; clipped to [0, 1]
    rs = ts.stream(seed, 1)
    zf = rs.standard_normal(N)
    disp = np.exp(p["sigma_p"] * zf - 0.5 * p["sigma_p"] ** 2) if p["sigma_p"] > 0 else np.ones(N)
    recruited = np.zeros(N, dtype=bool)
    heap = []; counter = 0
    for k, sd in enumerate(seeds_idx):
        t0 = float(SEED_TIMES[k % len(SEED_TIMES)])
        heapq.heappush(heap, (t0, counter, int(sd), -1, 0.0)); counter += 1
        recruited[sd] = True
    out_node, out_parent, out_start, out_finish, out_delay, out_wave = [], [], [], [], [], []
    wave_of = {}
    max_arrivals = horizon_mult * n_target
    while heap and len(out_node) < max_arrivals:
        t, _, node, parent, d = heapq.heappop(heap)
        if t > MAX_DAYS:
            break
        f = t + SURVEY_DURATION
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
        m_w = p["p_floor"] + (1.0 - p["p_floor"]) * p["lam"] ** w
        cal = math.exp(-f / p["tau2"]) if p["tau2"] > 0 else 1.0
        prob_node = min(1.0, m_w * cal * disp[node])
        for c_idx, c in enumerate(chosen):
            prob = prob_node * (p["pi_min"] if group[c] == 1 else 1.0)
            u = rr.random(3)
            if rp.random() >= prob:
                continue
            r_act = response_delay_active(u, p, bool(group[c] == 1))
            if recruited[c]:
                continue
            recruited[c] = True
            arrival = clock_after(f, r_act)
            heapq.heappush(heap, (arrival, counter, c, node, arrival - f)); counter += 1
    node = np.array(out_node); parent = np.array(out_parent)
    return dict(node=node, parent=parent, grp=group[node].astype(int), start=np.array(out_start), finish=np.array(out_finish),
                delay=np.array(out_delay), wave=np.array(out_wave), deg=deg[node],
                stop=min(n_target, len(node)), n_potential=len(node))


# ---------------------------------------------------------------- calibration summaries
def hour_of(t_days):
    return (np.asarray(t_days) * 24.0 + ORIGIN_HOUR) % 24.0


def calibration_summary(run, n_target, H=8.95):
    k = run["stop"]
    start = run["start"][:k]; fin = run["finish"][:k]; par = run["parent"][:k]; node = run["node"][:k]; dl = run["delay"][:k]
    pos = {int(n): i for i, n in enumerate(node)}
    stop_t = float(start[k - 1])
    rec = np.array([i for i in range(k) if par[i] >= 0 and int(par[i]) in pos])
    rfin = np.array([fin[pos[int(par[i])]] for i in rec]); d = dl[rec]
    followed = rfin <= stop_t - H
    # recruits per followed recruiter
    fol_nodes = [int(n) for i, n in enumerate(node) if fin[i] <= stop_t - H]
    kids = {n: 0 for n in fol_nodes}
    for i in rec:
        pn = int(par[i])
        if pn in kids:
            kids[pn] += 1
    kc = np.bincount(np.array(list(kids.values()), dtype=int), minlength=4)[:4]
    cum = np.cumsum(np.bincount(np.floor(start).astype(int), minlength=40)) / k
    sh = hour_of(start)
    rh = hour_of(rfin); rblock = np.floor(rh / 6).astype(int)
    rel_day = np.floor(start[rec] + ORIGIN_HOUR / 24).astype(int) - np.floor(rfin + ORIGIN_HOUR / 24).astype(int)
    night = np.zeros((4, 3))
    for b, r_ in zip(rblock, np.clip(rel_day, 0, 2)):
        night[b, r_] += 1
    qs = np.quantile(d[followed], [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]) if followed.sum() > 20 else np.full(7, np.nan)
    return dict(stop_time=stop_t, n=k, cum7=float(cum[7]), cum12=float(cum[12]), cum24=float(cum[24]) if len(cum) > 24 else 1.0,
                kids_share=(kc / max(kc.sum(), 1)).tolist(), n_followed=len(fol_nodes), n_followed_recruits=int(followed.sum()),
                night_share_before6=float(np.mean(sh < 6)), start_hour_hist=np.bincount(np.floor(sh).astype(int) % 24, minlength=24).tolist(),
                night_rows=(night / np.maximum(night.sum(1, keepdims=True), 1)).round(3).tolist(),
                q_followed=qs.tolist(), mean_followed=float(d[followed].mean()) if followed.any() else np.nan,
                late_share_followed=float(np.mean(d[followed] > 1)) if followed.any() else np.nan)
