"""
timing_sim_softclose.py -- phase 3h (c20_phase3h_registration_v1.md): the soft close.

The phase 3g simulator (timing_sim_hetero.simulate) run as a FROZEN potential process: the first n arrivals are exactly as
before (the hard-stop study); from the n-th arrival on, participants receive no codes, and the process runs on until every
code already issued has been redeemed or abandoned.  The frozen process therefore holds every recruit that any closing rule
with a close time at or before the hard stop could honour, and the closing rules are evaluated on it afterwards, from the
information a study would have had at each moment.

Closing rules (all evaluated at arrival events, from the moment a quarter of the target has arrived):
  H     hard stop: the first n arrivals (the campaign's rule).
  O     oracle soft close: stop issuing codes at the first arrival at which (arrived so far) + (codes already out that WILL be
        redeemed within the horizon) >= n; honour every code out, up to the horizon.  Perfect knowledge of the future.
  Mp/Up pooled nowcast: the study's own cumulative redemption curve by code age, R(a) = share of codes redeemed within a days
        of issue, estimated from the codes old enough to have been observed for a days; each outstanding code of age a has
        chance (R(a + H) - R(a)) / (1 - R(a)) of still coming within the horizon.  Mp closes when arrived + expected >= n;
        Up closes when arrived + 1.2 * expected + z * sd >= n (aiming low, so that the budget is rarely overrun).
  Ma/Ua adjusted nowcast: the delay distribution of redeemed codes estimated with a correction for the cut-off (reverse-time
        product-limit for right-truncated delays) and the redemption level estimated from the codes issued in the last W days
        (chain-ladder: redemptions so far over expected redemptions so far); same two closing criteria.
Codes are counted as the study counts them: three per participant, whether or not three contacts were available.
Honoured sample under a soft close at Tc: seeds and every recruit whose code was issued (recruiter finished) at or before Tc and
who arrived by Tc + H.
"""
import heapq, sys
import numpy as np

sys.path.insert(0, "/home/claude/c20_phase3g"); sys.path.insert(0, "/home/claude/c20_phase3f"); sys.path.insert(0, "/home/claude/c20_phase3d")
sys.path.insert(0, "/home/claude")
import timing_sim_hetero as th
import timing_sim_ablate as ta
import timing_sim_cycle as tc
import timing_sim as ts

MAX_DAYS_FROZEN = 150.0      # the frozen process is stopped here (tc.clock_after is defined to 200 days)
COUPONS = 3
BIN = 0.1                    # days: age grid for the redemption curve
AGE_MAX = 90.0               # days: top of the age grid
MIN_ISSUERS = 10             # the redemption curve is read only at ages for which at least this many participants have issued codes that long ago
MIN_RISK = 10                # the truncation-corrected delay distribution uses only delay values whose reverse-time risk set has at least this many codes
RULES = ("H", "O", "Mp", "Up", "Ma", "Ua")
MARGIN = 0.20                # the U rules assume a fifth more redemptions than predicted (aiming low), plus z sd


def simulate_frozen(alts, group, p: dict, n_target: int, seeds_idx, seed: int, coupons: int = COUPONS):
    """timing_sim_hetero.simulate with issuance frozen from the n-th arrival and no cap on arrivals: participants with
    arrival index >= n_target issue no codes; the loop runs until the heap is empty or MAX_DAYS_FROZEN."""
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
    hourly = p["clock"] == "hourly"; wave = p["recruit"] == "wave"
    while heap:
        t, _, node, parent, d = heapq.heappop(heap)
        if t > MAX_DAYS_FROZEN:
            break
        f = t + tc.SURVEY_DURATION
        out_node.append(node); out_parent.append(parent); out_start.append(t); out_finish.append(f); out_delay.append(d)
        w = 0 if parent < 0 else wave_of[parent] + 1
        wave_of[node] = w; out_wave.append(w)
        if len(out_node) > n_target:          # the n-th arrival (index n_target - 1) still issues; from the next on, none
            continue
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


# ----------------------------------------------------------------------------- the nowcasts

def _pooled_curve(f_iss, t, child_d, child_pf, nb):
    """pooled cumulative redemption curve on the age grid: R[b] = (redeemed within age b, among codes issued >= age b ago)
    / (3 * issuers that long ago).  Returns R (monotone, flat beyond the last readable age), the last readable bin, count."""
    ages = np.arange(nb) * BIN
    f_sorted = np.sort(f_iss)
    count = np.searchsorted(f_sorted, t - ages, side="right")           # issuers with f <= t - a
    diff = np.zeros(nb + 1)
    if len(child_d):
        lo = np.ceil(child_d / BIN - 1e-9).astype(int)                    # first bin with a >= d
        hi = np.floor((t - child_pf) / BIN + 1e-9).astype(int)           # last bin with a <= parent's age
        lo = np.clip(lo, 0, nb - 1); hi = np.clip(hi, -1, nb - 1)
        ok = hi >= lo
        np.add.at(diff, lo[ok], 1.0); np.add.at(diff, hi[ok] + 1, -1.0)
    num = np.cumsum(diff)[:nb]
    readable = count >= MIN_ISSUERS
    if not readable[0]:
        return None, -1, count
    b_max = int(np.max(np.where(readable)[0]))
    R = np.zeros(nb)
    R[: b_max + 1] = num[: b_max + 1] / (COUPONS * count[: b_max + 1])
    R[: b_max + 1] = np.maximum.accumulate(R[: b_max + 1])
    R[b_max + 1:] = R[b_max]
    return R, b_max, count


def _truncated_cdf(child_d, child_tau, nb):
    """reverse-time product-limit estimate of the delay distribution of redeemed codes under right truncation (each delay d_j
    observed only because d_j <= tau_j, the age of its code).  Returns F on the age grid, normalised to 1 at the largest
    observable delay (and flat beyond it)."""
    if len(child_d) < 5:
        return None
    d_sorted = np.sort(child_d); tau_sorted = np.sort(child_tau)
    vs, m = np.unique(child_d, return_counts=True)                          # distinct delays, increasing, with multiplicities
    n_le = np.searchsorted(d_sorted, vs, side="right")                      # d_j <= v
    n_tau_lt = np.searchsorted(tau_sorted, vs, side="left")                 # tau_j < v
    risk = n_le - n_tau_lt                                                  # risk set in reverse time: d_j <= v <= tau_j
    # factors applied from the largest v downwards; the sparse tail (risk set below MIN_RISK) is treated as the top of the
    # observable range, which avoids the estimator's degeneracy when the largest delay's risk set is itself
    use = risk >= MIN_RISK
    fac = np.where(use, 1.0 - m / np.maximum(risk, 1), 1.0)
    # F(v) inclusive = product of factors over u > v  ->  reverse cumulative product, shifted
    rev = np.cumprod(fac[::-1])[::-1]                                       # rev[l] = prod_{u >= v_l} fac
    Fv = np.concatenate([rev[1:], [1.0]])                                   # prod_{u > v_l} fac
    ages = np.arange(nb) * BIN
    idx = np.searchsorted(vs, ages, side="right") - 1                       # largest observed v <= a
    F = np.where(idx >= 0, Fv[np.clip(idx, 0, len(vs) - 1)], 0.0)
    return np.minimum(1.0, np.maximum.accumulate(F))


def nowcast(f_iss, k_iss, t, child_d, child_pf, H, W, z):
    """f_iss: finish times of participants who have issued codes (finish <= t); k_iss: their redemptions arrived so far;
    child_d / child_pf: delay and code-issue time of every recruit arrived so far.  Returns dict with the pooled and the
    adjusted expected further redemptions within H and their sds, or None where not computable."""
    nb = int(AGE_MAX / BIN) + 1
    out = dict(E_p=np.nan, V_p=np.nan, E_a=np.nan, V_a=np.nan, b_max=-1, r_recent=np.nan)
    R, b_max, count = _pooled_curve(f_iss, t, child_d, child_pf, nb)
    out["b_max"] = b_max
    if R is None:
        return out
    a_i = t - f_iss
    b_i = np.clip(np.floor(a_i / BIN).astype(int), 0, nb - 1)
    b_h = np.clip(np.floor((a_i + H) / BIN).astype(int), 0, nb - 1)
    out_codes = np.maximum(0, COUPONS - k_iss).astype(float)
    # pooled
    denom = 1.0 - R[b_i]
    q = np.where(denom > 1e-9, (R[b_h] - R[b_i]) / np.maximum(denom, 1e-9), 0.0)
    q = np.clip(q, 0.0, 1.0)
    out["E_p"] = float(np.sum(out_codes * q)); out["V_p"] = float(np.sum(out_codes * q * (1 - q)))
    # adjusted: truncation-corrected delay distribution, level from recent codes
    F = _truncated_cdf(child_d, t - child_pf, nb)
    if F is None or R[b_max] <= 0:
        out["E_a"] = out["E_p"]; out["V_a"] = out["V_p"]; out["r_recent"] = float(R[b_max]) if R is not None else np.nan
        return out
    recent = (f_iss >= t - W) & (a_i >= 0.25)
    expected_so_far = COUPONS * F[b_i[recent]]
    if recent.sum() >= MIN_ISSUERS and expected_so_far.sum() > 0:
        r_hat = float(np.sum(k_iss[recent]) / expected_so_far.sum())
    else:
        r_hat = float(R[b_max])
    r_hat = min(1.0, max(0.02, r_hat))
    denom = 1.0 - r_hat * F[b_i]
    qa = np.where(denom > 1e-9, r_hat * (F[b_h] - F[b_i]) / np.maximum(denom, 1e-9), 0.0)
    qa = np.clip(qa, 0.0, 1.0)
    out["E_a"] = float(np.sum(out_codes * qa)); out["V_a"] = float(np.sum(out_codes * qa * (1 - qa))); out["r_recent"] = r_hat
    return out


# ----------------------------------------------------------------------------- the closing rules on a frozen process

def evaluate_rules(run: dict, n_target: int, H: float = 21.0, W: float = 10.0, z: float = 1.645, start_frac: float = 0.25) -> dict:
    """Apply the closing rules to a frozen process.  Returns, per rule: close time Tc (nan for H), final count, the honoured
    sample's minority share and RDS-II, the number honoured after the close and their minority share, overrun and shortfall.
    Also returns the in-flight count at the hard stop (recruits of codes out at the hard stop who would have arrived within H)."""
    node = run["node"]; parent = run["parent"]; grp = run["grp"]; start = run["start"]; finish = run["finish"]; deg = run["deg"].astype(float)
    m = len(node)
    pos = {int(nd): i for i, nd in enumerate(node)}
    prow = np.array([pos.get(int(pp), -1) if pp >= 0 else -1 for pp in parent])
    pfin = np.where(prow >= 0, finish[np.clip(prow, 0, m - 1)], 0.0)          # code-issue time; seeds: 0
    is_seed = prow < 0
    res = dict(n_potential=int(m), reached=bool(m >= n_target))
    if m < n_target:
        return res
    t_hard = float(start[n_target - 1])
    res["t_hard"] = t_hard
    inflight = (np.arange(m) >= n_target) & (pfin <= t_hard) & (start <= t_hard + H)
    res["inflight_hard"] = int(inflight.sum()); res["inflight_hard_min"] = float(np.mean(grp[inflight] == 1)) if inflight.any() else np.nan

    def sample_stats(mask):
        g = grp[mask]; dg = deg[mask]
        rds2 = float(np.sum(1.0 / dg[g == 1]) / np.sum(1.0 / dg)) if mask.any() else np.nan
        return int(mask.sum()), float(np.mean(g == 1)) if mask.any() else np.nan, rds2

    # H
    mask_h = np.arange(m) < n_target
    nH, shH, r2H = sample_stats(mask_h)
    res["H"] = dict(Tc=np.nan, n_final=nH, share_min=shH, rds2=r2H, n_post=0, share_min_post=np.nan, overrun=False, shortfall=0)
    # scan arrival events
    k0 = max(1, int(np.ceil(start_frac * n_target)))
    Tc = {r: None for r in ("O", "Mp", "Up", "Ma", "Ua")}
    diag = {r: None for r in Tc}
    for k in range(k0, n_target):
        t = float(start[k])
        N_now = k + 1
        issued = finish[:k] <= t                                 # participants whose codes are out by t
        f_iss = finish[:k][issued]
        if len(f_iss) == 0:
            continue
        # redemptions so far per issuer: children with arrival <= t
        child = (prow >= 0) & (start <= t)
        child_rows = np.where(child)[0]
        k_iss = np.zeros(k, dtype=int)
        if len(child_rows):
            pr = prow[child_rows]
            np.add.at(k_iss, pr[pr < k], 1)
        k_iss = k_iss[issued]
        child_d = start[child_rows] - pfin[child_rows]
        child_pf = pfin[child_rows]
        if Tc["O"] is None:
            future = (np.arange(m) > k) & (pfin <= t) & (start <= t + H)
            if N_now + int(future.sum()) >= n_target:
                Tc["O"] = t; diag["O"] = dict(E=float(future.sum()))
        if any(Tc[r] is None for r in ("Mp", "Up", "Ma", "Ua")):
            nc = nowcast(f_iss, k_iss, t, child_d, child_pf, H, W, z)
            for r, E, V in (("Mp", nc["E_p"], nc["V_p"]), ("Ma", nc["E_a"], nc["V_a"])):
                if Tc[r] is None and np.isfinite(E) and N_now + E >= n_target:
                    Tc[r] = t; diag[r] = dict(E=E, sd=float(np.sqrt(max(V, 0.0))), b_max=nc["b_max"], r_recent=nc["r_recent"])
            for r, E, V in (("Up", nc["E_p"], nc["V_p"]), ("Ua", nc["E_a"], nc["V_a"])):
                if Tc[r] is None and np.isfinite(E) and N_now + (1.0 + MARGIN) * E + z * np.sqrt(max(V, 0.0)) >= n_target:
                    Tc[r] = t; diag[r] = dict(E=E, sd=float(np.sqrt(max(V, 0.0))), b_max=nc["b_max"], r_recent=nc["r_recent"])
        if all(Tc[r] is not None for r in Tc):
            break
    for r in Tc:
        if Tc[r] is None:                       # the n-th arrival closes every rule (N = n)
            Tc[r] = t_hard; diag[r] = dict(E=0.0, forced=True)
        tcl = Tc[r]
        mask = (is_seed & (start <= tcl + H)) | ((~is_seed) & (pfin <= tcl) & (start <= tcl + H))
        n_f, sh, r2 = sample_stats(mask)
        post = mask & (start > tcl)
        res[r] = dict(Tc=float(tcl), n_final=n_f, share_min=sh, rds2=r2, n_post=int(post.sum()),
                      share_min_post=float(np.mean(grp[post] == 1)) if post.any() else np.nan,
                      overrun=bool(n_f > n_target), shortfall=int(max(0, n_target - n_f)), N_at_close=int(np.sum(start <= tcl)),
                      **{f"diag_{a}": b for a, b in (diag[r] or {}).items()})
    res["horizon_ok"] = bool(t_hard + H <= MAX_DAYS_FROZEN)
    return res


# ----------------------------------------------------------------------------- self-test

def selftest(pop_path: str = "/home/claude/pops/temp1.csv", n_target: int = 807, seeds=(1_000_000, 1_000_001)) -> None:
    import time
    alts, group, pids = ts.load_population(pop_path)
    maj = np.where(group == 0)[0]
    # identity of the first n arrivals with timing_sim_hetero.simulate, for a campaign-model and a real-study-model cell
    for cell in ("Y1", "V2", "H1"):
        p = th.spec(cell)
        for sd in seeds:
            rs = ts.stream(sd, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
            a = th.simulate(alts, group, p, n_target, seeds_idx, sd, 3)
            b = simulate_frozen(alts, group, p, n_target, seeds_idx, sd, 3)
            k = min(a["stop"], b["stop"])
            assert a["stop"] == b["stop"], f"stop differs: {cell} {sd}"
            assert np.array_equal(a["node"][:k], b["node"][:k]) and np.allclose(a["start"][:k], b["start"][:k]), f"identity failed: {cell} {sd}"
    print("identity: ok (Y1, V2, H1 x 2 seeds: first-n arrivals of the frozen process == timing_sim_hetero.simulate)")
    # the frozen process holds no child of a participant with index >= n
    p = th.spec("Y1"); sd = seeds[0]; rs = ts.stream(sd, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
    b = simulate_frozen(alts, group, p, n_target, seeds_idx, sd, 3)
    pos = {int(nd): i for i, nd in enumerate(b["node"])}
    prow = np.array([pos.get(int(pp), -1) if pp >= 0 else -1 for pp in b["parent"]])
    assert np.all(prow[prow >= 0] < n_target), "a participant beyond the n-th issued a code"
    print(f"freeze: ok (Y1 seed {sd}: {b['n_potential']} arrivals in the frozen process, {b['n_potential'] - n_target} after the hard stop; "
          f"last arrival day {b['start'][-1]:.1f}, hard stop day {b['start'][n_target-1]:.1f})")
    # the truncated-cdf estimator on complete data equals the empirical cdf
    rng = np.random.default_rng(3)
    d = rng.exponential(2.0, 400); tau = np.full(400, 1e6)
    F = _truncated_cdf(d, tau, int(AGE_MAX / BIN) + 1)
    emp = np.array([np.mean(d <= a) for a in np.arange(len(F)) * BIN])
    assert np.max(np.abs(F - emp)) < 1e-9, "truncated cdf != empirical cdf on complete data"
    # ... and recovers the shape under truncation (delays observed only if d <= tau, tau uniform 0-10)
    tau = rng.uniform(0, 10, 4000); d = rng.exponential(2.0, 4000); obs = d <= tau
    F = _truncated_cdf(d[obs], tau[obs], int(AGE_MAX / BIN) + 1)
    truth = 1 - np.exp(-np.arange(len(F)) * BIN / 2.0)
    b8 = int(8 / BIN)
    err = np.max(np.abs(F[:b8] / F[b8] - truth[:b8] / truth[b8]))
    print(f"truncated cdf: ok on complete data; under truncation max error of the normalised shape to 8 d = {err:.3f} (n obs {obs.sum()})")
    assert err < 0.05
    # rules on the two cells, with timing
    for cell in ("Y1", "V2"):
        p = th.spec(cell); rs = ts.stream(sd, 0); seeds_idx = rs.choice(maj, size=6, replace=False)
        t0 = time.time(); b = simulate_frozen(alts, group, p, n_target, seeds_idx, sd, 3); t1 = time.time()
        res = evaluate_rules(b, n_target); t2 = time.time()
        q = simulate_frozen(alts, group, th.neutralise(p), n_target, seeds_idx, sd, 3); resq = evaluate_rules(q, n_target)
        print(f"{cell} seed {sd}: simulate {t1-t0:.2f} s, rules {t2-t1:.2f} s; reached {res['reached']}; in flight at the hard stop {res.get('inflight_hard')} "
              f"(minority share {res.get('inflight_hard_min', float('nan')):.2f})")
        for r in RULES:
            if r in res:
                x = res[r]; y = resq[r]
                print(f"   {r:2s}: Tc {x['Tc']:6.1f}  n_final {x['n_final']:4d} (N1 {y['n_final']:4d})  share dep {x['share_min']:.3f} N1 {y['share_min']:.3f} "
                      f"delta {x['share_min']-y['share_min']:+.3f}  post-close {x['n_post']:3d}  overrun {x['overrun']}  shortfall {x['shortfall']}  "
                      + (f"E {x.get('diag_E', float('nan')):.0f} sd {x.get('diag_sd', float('nan')):.0f} b_max {x.get('diag_b_max', -1)} r {x.get('diag_r_recent', float('nan')):.2f}" if r not in ("H",) else ""))
    print("selftest passed")


if __name__ == "__main__":
    selftest(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/pops/temp1.csv")
