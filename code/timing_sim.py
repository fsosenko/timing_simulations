"""
timing_sim.py  —  continuous-time RDS on a painted population, with a potential process and paired
group-neutral counterfactuals.  Campaign c20 (c20_specification_v3.md).

Revision history.  Pilot run 1 (md5 0a24cc694dce3d567ed514377eb4912e): within-family D1 and D3; pooled,
stratified and single-recruit comparisons; minority-signed composition test.  Pilot run 2 (this file):
adds the within-family D5 (mean-delay difference) and D2f (fixed-discount growth-scale difference), the
homophily-signed composition statistic (the minority-signed one cancels under symmetric preference),
and arms B1b, B1c (lag strength gradient) and C5h (C5 with homogeneous recruiters).  Grid version
(c20_specification_v4.md): adds D4 (same-group-first by recruiter group) inside the within-family permutation
loop, the calendar-position diagnostic for the pooled comparison, a mean-corrected reporting-error variant of
the composition test, arms B1d, B2b, B2c, B6b, and re-bases B6 on the calibrated mixture.  Simulation, pairing
and all earlier statistics are unchanged across these revisions, so per-replicate results for them reproduce.

PROCESS.  Each participant i, on finishing at f_i, holds C codes.  For each code in turn: choose a
contact among i's not-yet-recruited contacts (uniform, odds-multiplier preference psi, or a race of
per-contact clocks); handover delay h = s_i * t_ij * g_h(pairing) * base; the contact redeems the code
with probability redeem * pi(group); response delay r = g_r(recruit group) * base from the calibrated
three-component mixture (or a shape variant); start = f_i + h + r; finish = start + survey duration.
Contacts recruited by anyone else first are ineligible (without replacement).  The potential process
runs until no codes are outstanding or until 3n arrivals; the study is its first n arrivals (hard stop).

PAIRING.  All random draws for a replicate come from pre-generated per-node and per-tie streams keyed
by (node, code index) and (node, contact), so the group-dependent run and its two neutral
counterfactuals (N1: group multipliers = 1 and pi = 1, recruiter/tie factors kept; N2: also s = t = 1)
share every base draw.  Paths diverge once order changes eligibility; that is intended.

RECRUITER HETEROGENEITY.  s_i lognormal(sigma_s) under linkages H0 (independent), H-degree (s rises
as degree falls), H-drift (s rises with finish time); t_ij lognormal(sigma_t) per tie, times tau for
cross-group ties (H-tie).

OUTPUT per run: participant table (id, parent, group, degree, start, finish, delay, wave, true
contact composition) for the first-n study and the potential process; summary dict.

Usage (one cell, few replicates, for checking):
    python -I timing_sim.py --pop pops/temp95.csv --arm A1 --n 807 --reps 5 --seed 1 --out run.jsonl
    python -I timing_sim.py --selftest --pop pops/temp95.csv
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- arms

def arm_spec(name: str) -> dict:
    """returns the parameter dict for an arm.  Defaults = A1 (random choice, neutral clocks, H0 recruiters)."""
    p = dict(name=name, psi=1.0, simultaneous=False, same_first=False, race=False, race_rate_min=1.0,
             g_h_cross=1.0, g_h_cross_minority_only=False, g_r_min=1.0, pi_min=1.0, s_min_mult=1.0,
             sigma_s=0.6, link="H0", sigma_t=0.0, tau=1.0, shape_variant=None, late_min=None,
             redeem=0.42, gap_mean=0.03)
    A = {
        "A0": dict(sigma_s=0.0),
        "A1": dict(),
        "A2": dict(link="H-degree"),
        "A3": dict(link="H-tie", sigma_t=0.5, tau=1.5),
        "A4": dict(link="H-drift"),
        "B1": dict(g_r_min=1.3),
        "B1b": dict(g_r_min=1.6),       # strength gradient for B1 (added after pilot run 1: B1 at 1.3 had power 6%)
        "B1c": dict(g_r_min=2.0),
        "B1d": dict(g_r_min=3.0),       # grid (v4): the far end of the lag gradient
        "B2": dict(s_min_mult=1.3),
        "B2b": dict(s_min_mult=1.6),    # grid (v4): handover-speed gradient
        "B2c": dict(s_min_mult=2.0),
        "B3": dict(g_h_cross=1.5),
        "B4": dict(g_h_cross=1.5, g_h_cross_minority_only=True),
        "B5": dict(shape_variant="two_point"),
        "B6": dict(late_min=0.52),      # minority late weight 0.52 against 0.42 (v4: the v2 value 0.15 belonged to the
        "B6b": dict(late_min=0.62),     #   withdrawn 90/10 mixture and would have made the minority LESS late)
        "C1": dict(psi=3.0, simultaneous=True),
        "C2": dict(psi=3.0, same_first=True),
        "C3": dict(pi_min=0.7),
        "C4": dict(race=True, race_rate_min=0.5),
        "C5": dict(psi=20.0),
        "C5h": dict(psi=20.0, sigma_s=0.0),   # C5 with homogeneous recruiters (added after pilot run 1: pooled rejected 11.6% in C5)
        "D1": dict(g_r_min=1.3, psi=20.0),
        "D2": dict(g_r_min=1.3, link="H-degree"),
        "D3": dict(g_r_min=1.3, s_min_mult=1 / 1.3),
        "D4": dict(psi=3.0, simultaneous=True, link="H-tie", sigma_t=0.5, tau=1.5),
        # phase 2 (temp97 structure / temp98 preference pair): C6 = preference calibrated so that realised same-group
        # recruitment on temp98 matches uniform choice on temp97 (PSI2 provisional from the closed form; set after
        # calibration and registered in the specification before the phase 2 run); C6h = C6 with homogeneous
        # recruiters; D5 = C6 with the minority response lag 1.3.
        "C6": dict(psi=PSI2),
        "C6h": dict(psi=PSI2, sigma_s=0.0),
        "D5": dict(psi=PSI2, g_r_min=1.3),
    }
    if name not in A:
        raise ValueError(f"unknown arm {name}")
    p.update(A[name])
    return p


def neutralise(p: dict, level: str) -> dict:
    """N1: remove group-level timing/participation departures; N2: also remove recruiter and tie factors.
    Selection parameters (psi, race, simultaneous, same_first) are kept: the counterfactual is about clocks."""
    q = dict(p)
    q.update(g_h_cross=1.0, g_r_min=1.0, pi_min=1.0, s_min_mult=1.0, shape_variant=None, late_min=None)
    if level == "N2":
        q.update(sigma_s=0.0, sigma_t=0.0, tau=1.0, link="H0")
    q["name"] = p["name"] + "/" + level
    return q


# ----------------------------------------------------------------------------- population

def load_population(path: str):
    """returns (alts: list of int arrays, group: int array (1 = minority), pid_index: dict)"""
    pids, groups, alt_lists = [], [], []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            pids.append(int(row["ego_pid"])); groups.append(int(row["ego_male"]))
            alt_lists.append([int(x) for x in row["alts"].split()])
    idx = {p: k for k, p in enumerate(pids)}
    alts = [np.array([idx[a] for a in al if a in idx], dtype=np.int64) for al in alt_lists]
    return alts, np.array(groups, dtype=np.int8), np.array(pids)


# ----------------------------------------------------------------------------- draws

# Response-delay mixture, calibrated to the case study's recruiter-finish -> recruit-start delays
# (median 0.45 d, q75 2.0 d, q90 6.1 d, share beyond one day 0.38):
#   immediate: exponential, mean 0.03 d          weight W_IMM
#   same-day:  gamma(2), mean 0.5 d              weight W_DAY
#   late:      1 d + exponential, mean 4 d       weight W_LATE
W_IMM, W_DAY, W_LATE = 0.36, 0.22, 0.42
IMM_MEAN, DAY_MEAN, LATE_MEAN = 0.02, 0.5, 6.0
SURVEY_DURATION = 2 / 1440     # 2 minutes
D2_ALPHA = 0.10                # per day: fixed discount for the within-family growth-scale statistic D2f
PSI2 = 3.8                     # phase 2 preference odds (provisional: psi*0.6/(psi*0.6+0.4) = 0.85 at cross-mixing 0.40)


def stream(seed: int, *keys) -> np.random.Generator:
    """a generator keyed by the replicate seed and integer keys; identical across paired runs"""
    return np.random.default_rng(np.random.SeedSequence([seed, *[int(k) & 0x7FFFFFFF for k in keys]]))


def response_delay(u: np.ndarray, p: dict, minority: bool) -> float:
    """
    u: three uniforms for this recruit.  The base mixture is inverted from the uniforms so that paired runs
    share the same quantiles.  Group multipliers and shape variants are applied on top.  late_min (B6)
    moves weight from the same-day component to the late one for minority recruits.
    """
    w_late = W_LATE
    if minority and p["late_min"] is not None:
        w_late = p["late_min"]
    if u[0] < W_IMM:
        base = -IMM_MEAN * math.log(1 - u[1])
    elif u[0] < 1.0 - w_late:
        theta = DAY_MEAN / 2
        base = -theta * (math.log(1 - u[1]) + math.log(1 - u[2]))
        if minority and p["shape_variant"] == "two_point":
            base = DAY_MEAN * (0.5 if u[1] < 0.5 else 1.5)   # same mean, two-point
    else:
        base = 1.0 + (-LATE_MEAN * math.log(1 - u[1]))
    mult = p["g_r_min"] if minority else 1.0
    return base * mult


# ----------------------------------------------------------------------------- simulation

def simulate(alts, group, p: dict, n_target: int, seeds_idx, seed: int, coupons: int = 3, horizon_mult: int = 3):
    """
    One run.  Returns a dict with arrays over the potential process ordered by arrival:
    node, parent, grp, start, finish, delay (start - parent finish), wave, and the index of the stop.
    """
    N = len(group)
    minority = group == 1
    deg = np.array([len(a) for a in alts])
    # recruiter factors (per node, replicate-keyed; identical across paired runs, scaled by linkage)
    rs = stream(seed, 1)
    z = rs.standard_normal(N)
    if p["link"] == "H-degree":
        # slower when degree is low: shift log-speed by standardised (-degree)
        zdeg = -(deg - deg.mean()) / (deg.std() + 1e-9)
        z = 0.6 * z + 0.8 * zdeg
    s = np.exp(p["sigma_s"] * z) if p["sigma_s"] > 0 else np.ones(N)
    if p["s_min_mult"] != 1.0:
        s = np.where(minority, s * p["s_min_mult"], s)
    recruited = np.zeros(N, dtype=bool)
    heap = []            # (arrival time, counter, node, parent, delay)
    counter = 0
    for sd in seeds_idx:
        heapq.heappush(heap, (0.0, counter, int(sd), -1, 0.0)); counter += 1
        recruited[sd] = True
    out_node, out_parent, out_start, out_finish, out_delay, out_wave = [], [], [], [], [], []
    wave_of = {}
    max_arrivals = horizon_mult * n_target
    while heap and len(out_node) < max_arrivals:
        t, _, node, parent, d = heapq.heappop(heap)
        f = t + SURVEY_DURATION
        out_node.append(node); out_parent.append(parent); out_start.append(t); out_finish.append(f); out_delay.append(d)
        w = 0 if parent < 0 else wave_of[parent] + 1
        wave_of[node] = w; out_wave.append(w)
        # drift linkage: later recruiters slower
        s_i = s[node]
        if p["link"] == "H-drift":
            s_i = s_i * math.exp(0.6 * min(t, 40.0) / 40.0)
        # eligible contacts at the moment of finishing
        cand = alts[node]
        cand = cand[~recruited[cand]]
        if len(cand) == 0:
            continue
        rc = stream(seed, 2, node)           # choice draws for this recruiter
        rh = stream(seed, 3, node)           # handover draws
        rr = stream(seed, 4, node)           # response draws
        rp = stream(seed, 5, node)           # participation draws
        rt = stream(seed, 6, node)           # tie factors (per contact position)
        same = group[cand] == group[node]
        chosen = []
        if p["race"]:
            # per-contact clocks: rate 1 for majority contacts, race_rate_min for minority; first C to fire
            rates = np.where(group[cand] == 1, p["race_rate_min"], 1.0)
            times = -np.log(1 - rc.random(len(cand))) / rates
            order = np.argsort(times)
            chosen = [int(cand[k]) for k in order[:coupons]]
            race_h = [float(times[k]) for k in order[:coupons]]
        else:
            pool = list(range(len(cand)))
            for c in range(coupons):
                if not pool:
                    break
                w_ = np.array([p["psi"] if same[k] else 1.0 for k in pool])
                k = pool[int(rc.choice(len(pool), p=w_ / w_.sum()))]
                chosen.append(int(cand[k])); pool.remove(k)
            if p["same_first"]:
                chosen.sort(key=lambda c: 0 if group[c] == group[node] else 1)
        # handover times
        h_base = rh.random(len(chosen))
        gm = p["gap_mean"]
        h_common = -math.log(1 - rh.random()) * gm     # simultaneous handout: one shared delay
        t_h = 0.0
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
                # sequential: codes go out one after another; each gap exponential with mean gap_mean
                t_h += -math.log(1 - h_base[c_idx]) * gm * s_i * t_ij * g_h
                h = t_h
            # redemption: base probability for everyone, times pi_min for minority contacts (C3).
            # A contact who does not redeem stays eligible for other recruiters.
            prob = p["redeem"] * (p["pi_min"] if group[c] == 1 else 1.0)
            u = rr.random(3)
            if rp.random() >= prob:
                continue
            r = response_delay(u, p, bool(group[c] == 1))
            if recruited[c]:
                continue                  # recruited by someone else between choice and now
            recruited[c] = True
            arrival = f + h + r
            heapq.heappush(heap, (arrival, counter, c, node, arrival - f)); counter += 1
    node = np.array(out_node); parent = np.array(out_parent)
    return dict(node=node, parent=parent, grp=group[node].astype(int), start=np.array(out_start), finish=np.array(out_finish),
                delay=np.array(out_delay), wave=np.array(out_wave), deg=deg[node],
                stop=min(n_target, len(node)), n_potential=len(node))


# ----------------------------------------------------------------------------- study-level measures

def study_summary(run: dict, group_all, alts, n_target: int) -> dict:
    """composition and estimators on the first-n study; lineage index; true contact composition"""
    k = run["stop"]
    node = run["node"][:k]; grp = run["grp"][:k]; parent = run["parent"][:k]; deg = run["deg"][:k]
    pos = {int(nd): i for i, nd in enumerate(node)}
    share_min = float(np.mean(grp == 1))
    # transition counts
    cnt = np.zeros((2, 2))
    for i in range(k):
        if parent[i] >= 0 and int(parent[i]) in pos:
            cnt[grp[pos[int(parent[i])]], grp[i]] += 1
    rows = cnt.sum(axis=1)
    def hmean(x):
        x = x[x > 0]; return len(x) / np.sum(1.0 / x) if len(x) else np.nan
    hm = np.array([hmean(deg[grp == 0].astype(float)), hmean(deg[grp == 1].astype(float))])
    rds2 = float(np.sum((1.0 / deg[grp == 1])) / np.sum(1.0 / deg)) if k else np.nan
    rds1 = np.nan
    if rows[0] > 0 and rows[1] > 0 and np.all(np.isfinite(hm)):
        s01 = cnt[0, 1] / rows[0]; s10 = cnt[1, 0] / rows[1]
        if s01 + s10 > 0:
            rds1 = float((s01 * hm[0]) / (s01 * hm[0] + s10 * hm[1]))
    # Lu-type: mean reported cross-share by group (true composition)
    cross_share = np.array([np.mean(group_all[alts[int(nd)]] != grp[i]) if len(alts[int(nd)]) else np.nan for i, nd in enumerate(node)])
    lu = np.nan
    cA = np.nanmean(cross_share[grp == 0]) if np.any(grp == 0) else np.nan
    cB = np.nanmean(cross_share[grp == 1]) if np.any(grp == 1) else np.nan
    if np.isfinite(cA) and np.isfinite(cB) and (cA + cB) > 0:
        lu = float(cA / (cA + cB))   # balance of true cross-ties, equal degree approximation
    # lineage index: distinct majority->minority crossings on the full chain, share under the largest
    first_cross = {}
    for i in range(k):
        if grp[i] != 1:
            continue
        cur = i; top = i
        while True:
            pr = int(parent[cur])
            if pr < 0 or pr not in pos:
                break
            pi_ = pos[pr]
            if grp[pi_] != 1:
                break
            top = pi_; cur = pi_
        # walk further up through white intermediaries for the full-chain ancestor
        cur = i; anc = None
        while True:
            pr = int(parent[cur])
            if pr < 0 or pr not in pos:
                break
            pi_ = pos[pr]
            if grp[pi_] == 1:
                anc = pi_
            cur = pi_
        first_cross[i] = anc if anc is not None else top
    n_min = int(np.sum(grp == 1))
    from collections import Counter
    cc = Counter(first_cross.values())
    lineage = dict(n_crossings=len(cc), largest_share=(max(cc.values()) / n_min if n_min else np.nan))
    # mixed families
    fam = {}
    for i in range(k):
        if parent[i] >= 0 and int(parent[i]) in pos:
            fam.setdefault(int(parent[i]), []).append((grp[i], run["delay"][i]))
    mixed = sum(1 for kids in fam.values() if len({g for g, _ in kids}) > 1)
    return dict(n=k, share_min=share_min, naive=share_min, rds2=rds2, rds1=rds1, lu=lu, hm_deg=hm.tolist(),
                counts=cnt.tolist(), lineage=lineage, mixed_families=mixed, n_potential=run["n_potential"],
                stop_time=float(run["start"][k - 1]) if k else np.nan)


# ----------------------------------------------------------------------------- diagnostics on the study data

def within_family_tests(run: dict, nperm: int, rng) -> dict:
    k = run["stop"]
    node = run["node"][:k]; grp = run["grp"][:k]; parent = run["parent"][:k]; delay = run["delay"][:k]
    pos = {int(nd): i for i, nd in enumerate(node)}
    fam = {}
    for i in range(k):
        if parent[i] >= 0 and int(parent[i]) in pos:
            fam.setdefault(int(parent[i]), []).append((int(grp[i]), float(delay[i])))
    mixed_keys = [pn for pn, kids in fam.items() if any(g == 0 for g, _ in kids) and any(g == 1 for g, _ in kids)]
    mixed = [fam[pn] for pn in mixed_keys]
    mixed_rg = [int(grp[pos[pn]]) for pn in mixed_keys]        # recruiter group of each mixed family (D4)

    def same_first(kl, rgs, rg_target):
        """D4: pair-weighted share of (same-group kid, cross-group kid) pairs with the same-group kid first,
        over mixed families whose recruiter is in group rg_target"""
        num = den = 0
        for kids, rg in zip(kl, rgs):
            if rg != rg_target:
                continue
            a = [d for g, d in kids if g == rg]; b = [d for g, d in kids if g != rg]
            for x in a:
                for y in b:
                    num += x < y; den += 1
        return (num / den if den else np.nan), den

    def concord(kl):
        num = den = 0
        for kids in kl:
            a = [d for g, d in kids if g == 0]; b = [d for g, d in kids if g == 1]
            for x in a:
                for y in b:
                    num += x < y; den += 1
        return (num / den if den else np.nan), den

    def late(kl):
        diffs = []
        for kids in kl:
            a = [d for g, d in kids if g == 0]; b = [d for g, d in kids if g == 1]
            if a and b:
                diffs.append(np.mean(np.array(a) > 1.0) - np.mean(np.array(b) > 1.0))
        return (float(np.mean(diffs)) if diffs else np.nan), len(diffs)

    def famdiff(kl, f):
        """mean over mixed families of f(minority kids) - f(majority kids)"""
        diffs = []
        for kids in kl:
            a = np.array([d for g, d in kids if g == 1]); b = np.array([d for g, d in kids if g == 0])
            if len(a) and len(b):
                diffs.append(f(a) - f(b))
        return float(np.mean(diffs)) if diffs else np.nan

    mean_delay = lambda x: float(np.mean(x))                        # D5: within-family mean-delay difference
    disc = lambda x: float(np.mean(np.exp(-D2_ALPHA * x)))          # D2f: fixed-discount growth-scale difference

    obs_c, npairs = concord(mixed); obs_l, _ = late(mixed)
    empty = dict(n_mixed=len(mixed), n_pairs=npairs, d1=np.nan, p1=np.nan, d3=np.nan, p3=np.nan, d5=np.nan, p5=np.nan, d2=np.nan, p2=np.nan,
                 d4_maj=np.nan, p4_maj=np.nan, n4_maj=0, d4_min=np.nan, p4_min=np.nan, n4_min=0)
    if not mixed or np.isnan(obs_c):
        return empty
    obs_5 = famdiff(mixed, mean_delay); obs_2 = famdiff(mixed, disc)
    obs_4maj, n4maj = same_first(mixed, mixed_rg, 0); obs_4min, n4min = same_first(mixed, mixed_rg, 1)
    cnt1 = cnt3 = cnt5 = cnt2 = cnt4maj = cnt4min = 0
    for _ in range(nperm):
        perm = []
        for kids in mixed:
            lab = np.array([g for g, _ in kids]); rng.shuffle(lab)
            perm.append([(int(l), d) for l, (_, d) in zip(lab, kids)])
        c, _ = concord(perm); l, _ = late(perm)
        cnt1 += abs(c - 0.5) >= abs(obs_c - 0.5) - 1e-12
        cnt3 += abs(l) >= abs(obs_l) - 1e-12
        cnt5 += abs(famdiff(perm, mean_delay)) >= abs(obs_5) - 1e-12
        cnt2 += abs(famdiff(perm, disc)) >= abs(obs_2) - 1e-12
        if n4maj:
            c4, _ = same_first(perm, mixed_rg, 0); cnt4maj += abs(c4 - 0.5) >= abs(obs_4maj - 0.5) - 1e-12
        if n4min:
            c4, _ = same_first(perm, mixed_rg, 1); cnt4min += abs(c4 - 0.5) >= abs(obs_4min - 0.5) - 1e-12
    return dict(n_mixed=len(mixed), n_pairs=npairs, d1=obs_c, p1=(cnt1 + 1) / (nperm + 1), d3=obs_l, p3=(cnt3 + 1) / (nperm + 1),
                d5=obs_5, p5=(cnt5 + 1) / (nperm + 1), d2=obs_2, p2=(cnt2 + 1) / (nperm + 1),
                d4_maj=obs_4maj, p4_maj=((cnt4maj + 1) / (nperm + 1)) if n4maj else np.nan, n4_maj=n4maj,
                d4_min=obs_4min, p4_min=((cnt4min + 1) / (nperm + 1)) if n4min else np.nan, n4_min=n4min)


def pooled_tests(run: dict, nboot: int, rng) -> dict:
    """pooled, recruiter-group-stratified and single-recruit comparisons of delay by recruit group;
    p-values from a recruiter-cluster bootstrap of the difference in medians"""
    k = run["stop"]
    node = run["node"][:k]; grp = run["grp"][:k]; parent = run["parent"][:k]; delay = run["delay"][:k]
    pos = {int(nd): i for i, nd in enumerate(node)}
    rec = np.array([pos[int(p_)] if (p_ >= 0 and int(p_) in pos) else -1 for p_ in parent])
    ok = rec >= 0
    d = delay[ok]; g = grp[ok]; r = rec[ok]; rg = grp[r]
    fam_size = np.bincount(r, minlength=k)[r]

    def diff_med(mask):
        a = d[mask & (g == 1)]; b = d[mask & (g == 0)]
        return (np.median(a) - np.median(b)) if (len(a) >= 5 and len(b) >= 5) else np.nan

    def boot_p(mask):
        obs = diff_med(mask)
        if np.isnan(obs):
            return obs, np.nan
        recruiters = np.unique(r[mask])
        stats = []
        for _ in range(nboot):
            draw = rng.choice(recruiters, size=len(recruiters), replace=True)
            sel = np.concatenate([np.where(mask & (r == x))[0] for x in draw]) if len(draw) else np.array([], int)
            if len(sel) == 0:
                continue
            a = d[sel][g[sel] == 1]; b = d[sel][g[sel] == 0]
            if len(a) >= 5 and len(b) >= 5:
                stats.append(np.median(a) - np.median(b))
        stats = np.array(stats)
        if len(stats) < 50:
            return obs, np.nan
        # two-sided: fraction of bootstrap stats on the other side of zero, doubled, as a cluster-robust check
        p = 2 * min(np.mean(stats <= 0), np.mean(stats >= 0))
        return obs, float(min(1.0, p))

    pooled_obs, pooled_p = boot_p(np.ones(len(d), bool))
    strat = {}
    for rgv in (0, 1):
        strat[rgv] = boot_p(rg == rgv)
    single_obs, single_p = boot_p(fam_size == 1)
    # calendar-position diagnostic (added for the grid): mean finish time of the recruiters of each group's recruits,
    # in days from the study start, and their difference (minority - majority).  Under a hard stop, a group whose
    # recruits enter later has more truncated delays and looks faster in pooled tables (pilot run 2, C5/C5h).
    fin = run["finish"][:k][r]
    stop_t = float(run["start"][k - 1]) if k else np.nan
    cal_min = float(np.mean(fin[g == 1])) if np.any(g == 1) else np.nan
    cal_maj = float(np.mean(fin[g == 0])) if np.any(g == 0) else np.nan
    return dict(pooled=(pooled_obs, pooled_p), strat_rec0=strat[0], strat_rec1=strat[1], single=(single_obs, single_p),
                median_min=float(np.median(d[g == 1])) if np.any(g == 1) else np.nan,
                median_maj=float(np.median(d[g == 0])) if np.any(g == 0) else np.nan,
                cal_min=cal_min, cal_maj=cal_maj, cal_diff=(cal_min - cal_maj) if np.isfinite(cal_min) and np.isfinite(cal_maj) else np.nan,
                stop_time=stop_t)


def composition_test(run: dict, group_all, alts, rng, report_sd: float = 0.0, mean_correct: bool = False) -> dict:
    """Realised composition of each recruiter's recruits against the recruiter's (true or noisily reported) contact
    composition.  Two statistics, each the mean over recruiters with >= 1 recruit of (realised - expected):
      stat   minority-signed: minority share of recruits minus minority share of contacts.  Under symmetric same-group
             preference the two recruiter groups push this in opposite directions and it cancels (pilot run 1, C1).
      stat_h homophily-signed: same-group share of recruits minus same-group share of contacts.  Positive under
             same-group preference for both recruiter groups; this is the Gile-Johnston-Salganik-type check.
    Reference: recruits are distinct contacts drawn without replacement from the recruiter's list, so the recruit
    counts are hypergeometric given the (reported) composition; 400 draws; two-sided p for each statistic.
    Reporting error (report_sd > 0): the reported minority COUNT is the true count times a lognormal factor with that
    log-SD, rounded and clipped to [0, degree]; a true count of zero is reported as zero.  With mean_correct the
    factor is exp(N(-sd^2/2, sd^2)), so it has mean one and the reported count is unbiased before rounding (the plain
    lognormal factor has mean exp(sd^2/2), about 1.046 at sd 0.3, which lifted the minority-signed null rejection to
    9.5% in pilot run 2)."""
    k = run["stop"]
    node = run["node"][:k]; grp = run["grp"][:k]; parent = run["parent"][:k]
    pos = {int(nd): i for i, nd in enumerate(node)}
    fam = {}
    for i in range(k):
        if parent[i] >= 0 and int(parent[i]) in pos:
            fam.setdefault(int(parent[i]), []).append(int(grp[i]))
    diffs, diffs_h, good_list, bad_list, kids_list, rg_list = [], [], [], [], [], []
    for pnode, kids in fam.items():
        al = alts[pnode]
        if len(al) == 0:
            continue
        true_count = int(np.sum(group_all[al] == 1))
        rep_count = true_count
        if report_sd > 0 and true_count > 0:
            mu = -0.5 * report_sd * report_sd if mean_correct else 0.0
            rep_count = min(len(al), max(0, int(round(true_count * math.exp(rng.normal(mu, report_sd))))))
        e = rep_count / len(al)
        rgrp = int(group_all[pnode])
        kids_arr = np.array(kids)
        realised_min = float(np.mean(kids_arr == 1))
        diffs.append(realised_min - e)
        e_same = e if rgrp == 1 else 1.0 - e
        diffs_h.append(float(np.mean(kids_arr == rgrp)) - e_same)
        good_list.append(rep_count); bad_list.append(len(al) - rep_count); kids_list.append(min(len(kids), len(al))); rg_list.append(rgrp)
    if not diffs:
        return dict(stat=np.nan, p=np.nan, stat_h=np.nan, p_h=np.nan, n_recruiters=0)
    obs = float(np.mean(diffs)); obs_h = float(np.mean(diffs_h))
    good = np.array(good_list); bad = np.array(bad_list); kn = np.array(kids_list); rg = np.array(rg_list)
    exp_arr = good / (good + bad)
    sims, sims_h = [], []
    for _ in range(400):
        m = rng.hypergeometric(good, bad, kn) / kn           # minority share of simulated recruits
        sims.append(np.mean(m - exp_arr))
        same = np.where(rg == 1, m, 1.0 - m); e_same = np.where(rg == 1, exp_arr, 1.0 - exp_arr)
        sims_h.append(np.mean(same - e_same))
    sims = np.array(sims); sims_h = np.array(sims_h)
    p = float((np.sum(np.abs(sims) >= abs(obs) - 1e-12) + 1) / (len(sims) + 1))
    p_h = float((np.sum(np.abs(sims_h) >= abs(obs_h) - 1e-12) + 1) / (len(sims_h) + 1))
    return dict(stat=obs, p=p, stat_h=obs_h, p_h=p_h, n_recruiters=len(diffs))


# ----------------------------------------------------------------------------- one replicate, paired

def replicate(alts, group, p: dict, n_target: int, seed: int, nperm: int = 300, nboot: int = 200, coupons: int = 3) -> dict:
    N = len(group)
    rs = stream(seed, 0)
    maj = np.where(group == 0)[0]
    seeds_idx = rs.choice(maj, size=6, replace=False)        # six majority seeds, as in the case
    out = dict(seed=seed, arm=p["name"])
    runs = {}
    for label, q in (("dep", p), ("N1", neutralise(p, "N1")), ("N2", neutralise(p, "N2"))):
        runs[label] = simulate(alts, group, q, n_target, seeds_idx, seed, coupons)
        out[label] = study_summary(runs[label], group, alts, n_target)
    dep = runs["dep"]
    rng = np.random.default_rng(seed + 10_000_019)
    out["within"] = within_family_tests(dep, nperm, rng)
    out["pooled"] = pooled_tests(dep, nboot, rng)
    out["composition_true"] = composition_test(dep, group, alts, rng, 0.0)
    out["composition_noisy"] = composition_test(dep, group, alts, rng, 0.30)
    out["composition_noisy_mz"] = composition_test(dep, group, alts, rng, 0.30, mean_correct=True)
    for est in ("naive", "rds2", "rds1", "lu"):
        out[f"delta_N1_{est}"] = out["dep"][est] - out["N1"][est] if (out["dep"][est] == out["dep"][est] and out["N1"][est] == out["N1"][est]) else np.nan
        out[f"delta_N2_{est}"] = out["dep"][est] - out["N2"][est] if (out["dep"][est] == out["dep"][est] and out["N2"][est] == out["N2"][est]) else np.nan
    out["truth"] = float(np.mean(group == 1))
    return out


# ----------------------------------------------------------------------------- gates and self-test

def selftest(pop_path: str) -> None:
    alts, group, pids = load_population(pop_path)
    print(f"population {pop_path}: N = {len(group)}, minority share {np.mean(group == 1):.4f}")
    p = arm_spec("A1")
    rs = stream(7, 0); seeds_idx = rs.choice(np.where(group == 0)[0], size=6, replace=False)
    # G1 identity: dep with multipliers 1 == N1 ; N1 with sigma 0 == N2 of A0
    r_dep = simulate(alts, group, p, 807, seeds_idx, 7)
    r_n1 = simulate(alts, group, neutralise(p, "N1"), 807, seeds_idx, 7)
    assert np.array_equal(r_dep["node"], r_n1["node"]) and np.allclose(r_dep["start"], r_n1["start"]), "G1 failed: A1 dep != N1"
    p0 = arm_spec("A0")
    r0 = simulate(alts, group, p0, 807, seeds_idx, 7); r0n2 = simulate(alts, group, neutralise(p0, "N2"), 807, seeds_idx, 7)
    assert np.array_equal(r0["node"], r0n2["node"]) and np.allclose(r0["start"], r0n2["start"]), "G1 failed: A0 dep != N2"
    print("G1 identity: ok (A1 dep == N1; A0 dep == N2)")
    # G2 reproducibility
    r_again = simulate(alts, group, p, 807, seeds_idx, 7)
    assert np.array_equal(r_dep["node"], r_again["node"]) and np.array_equal(r_dep["start"], r_again["start"]), "G2 failed"
    print("G2 reproducibility: ok")
    # paired divergence check: B1 must differ from its N1 in membership, and N1 must equal A1 dep
    pb = arm_spec("B1")
    rb = simulate(alts, group, pb, 807, seeds_idx, 7); rbn1 = simulate(alts, group, neutralise(pb, "N1"), 807, seeds_idx, 7)
    assert np.array_equal(rbn1["node"], r_dep["node"]), "B1/N1 should equal A1/dep (same draws, same neutral clocks)"
    k = min(rb["stop"], rbn1["stop"])
    print(f"B1 vs its N1: first-{k} membership overlap {len(set(rb['node'][:k]) & set(rbn1['node'][:k]))/k:.3f}; "
          f"minority share dep {np.mean(rb['grp'][:rb['stop']]==1):.4f}, N1 {np.mean(rbn1['grp'][:rbn1['stop']]==1):.4f}")
    # potential process extends past the stop
    print(f"potential process: {r_dep['n_potential']} arrivals generated for n = 807 (stop at {r_dep['stop']}); "
          f"study duration {r_dep['start'][r_dep['stop']-1]:.1f} days")
    s = study_summary(r_dep, group, alts, 807)
    print(f"A1 study: minority share {s['share_min']:.4f} (truth {np.mean(group==1):.4f}), RDS-II {s['rds2']:.4f}, RDS-I {s['rds1']}, "
          f"Lu {s['lu']}, mixed families {s['mixed_families']}, lineage {s['lineage']}")
    t0 = time.time(); rep = replicate(alts, group, arm_spec("A1"), 807, 11, nperm=100, nboot=50)
    print(f"one paired replicate with diagnostics: {time.time()-t0:.1f} s; within {rep['within']}; pooled p {rep['pooled']['pooled'][1]}; "
          f"composition p {rep['composition_true']['p']:.3f}; delta_N1 naive {rep['delta_N1_naive']:+.4f}, delta_N2 naive {rep['delta_N2_naive']:+.4f}")
    print("selftest passed")


def calibrate(pop_path: str, reps: int = 20, arm: str = "A1") -> None:
    """compare simulated A1 studies with the case-study targets"""
    alts, group, pids = load_population(pop_path)
    p = arm_spec(arm)
    durs, med, lt, q25, q75, q90, mixed, kids, short, zero_min, share = [], [], [], [], [], [], [], [], 0, 0, []
    for r in range(reps):
        seed = 500_000 + r
        rs = stream(seed, 0); seeds_idx = rs.choice(np.where(group == 0)[0], size=6, replace=False)
        run = simulate(alts, group, p, 807, seeds_idx, seed)
        k = run["stop"]
        if k < 807:
            short += 1
        d = run["delay"][:k][run["parent"][:k] >= 0]
        durs.append(run["start"][k - 1]); med.append(np.median(d)); lt.append(np.mean(d > 1)); q25.append(np.quantile(d, .25)); q75.append(np.quantile(d, .75)); q90.append(np.quantile(d, .9))
        s_ = study_summary(run, group, alts, 807); mixed.append(s_["mixed_families"]); share.append(s_["share_min"])
        if s_["share_min"] == 0: zero_min += 1
        # recruits per recruiter among those finished >= 9 d before the stop
        stop_t = run["start"][k - 1]; fin = run["finish"][:k]; node = run["node"][:k]; par = run["parent"][:k]
        from collections import Counter
        kc = Counter(int(x) for x in par if x >= 0)
        foll = [int(n) for n, f in zip(node, fin) if f <= stop_t - 9]
        if foll:
            kids.append(np.mean([kc.get(n, 0) for n in foll]))
    print(f"{pop_path} {arm}, {reps} runs: duration {np.mean(durs):.1f} d (case 34); delay median {np.mean(med):.2f} (0.45), "
          f"q25 {np.mean(q25):.2f}, q75 {np.mean(q75):.2f} (2.0), q90 {np.mean(q90):.2f} (6.1), late share {np.mean(lt):.2f} (0.38); "
          f"recruits per followed recruiter {np.mean(kids) if kids else float('nan'):.2f} (1.05); mixed families {np.mean(mixed):.0f}; "
          f"short runs {short}/{reps}; zero-minority runs {zero_min}/{reps}; minority share {np.mean(share):.4f} (truth {np.mean(group==1):.4f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pop", required=True); ap.add_argument("--arm", default="A1")
    ap.add_argument("--n", type=int, default=807); ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--nperm", type=int, default=300)
    ap.add_argument("--nboot", type=int, default=200); ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest(a.pop); return
    if a.calibrate:
        calibrate(a.pop, a.reps, a.arm); return
    alts, group, pids = load_population(a.pop)
    p = arm_spec(a.arm)
    fh = open(a.out, "a") if a.out else None
    t0 = time.time()
    for r in range(a.reps):
        rep = replicate(alts, group, p, a.n, a.seed * 1_000_000 + r, a.nperm, a.nboot)
        rep["pop"] = a.pop
        line = json.dumps(rep, default=lambda x: (None if (isinstance(x, float) and math.isnan(x)) else (x.item() if hasattr(x, "item") else str(x))))
        if fh:
            fh.write(line + "\n")
        else:
            print(line)
    if fh:
        fh.close()
    print(f"done: {a.reps} replicates of {a.arm} on {a.pop} in {time.time()-t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
