"""p4_kc3_reached.py -- outside the registration (as Table 4 of c20_phase3k_results_v1.md): the campaign-model selection
cells of phase 3k among the studies that reached 807 only, and the count of studies that died short.
usage: python3 p4_kc3_reached.py <jsonl> [<jsonl> ...]"""
import json, sys, numpy as np
def pv(v):
    if v is None: return None
    if isinstance(v, (list, tuple)): v = v[1]
    if v is None or (isinstance(v, float) and np.isnan(v)): return None
    return float(v)
for p in sys.argv[1:]:
    R = [json.loads(l) for l in open(p)]
    n = np.array([r['n'] for r in R]); reached = n >= 807
    print(p.split('/')[-1], 'studies', len(R), '| reached 807:', int(reached.sum()), '| short of 807:', int((~reached).sum()),
          '| median n of the short studies:', (float(np.median(n[~reached])) if (~reached).any() else None),
          '| mean stop day of reached: %.1f' % np.mean([r['stop_time'] for r, s in zip(R, reached) if s]))
    for key in ['strat_mean_all', 'condperm_mean_all', 'strat_late_all', 'strat_mean_win', 'strat_late_win']:
        ps = np.array([pv(r.get(key)) for r, s in zip(R, reached) if s and pv(r.get(key)) is not None])
        pa = np.array([pv(r.get(key)) for r in R if pv(r.get(key)) is not None])
        rr = np.mean(ps < 0.05); ra = np.mean(pa < 0.05)
        print('   %-18s reached only: %.1f%% (SE %.1f; n = %d) | every study with a test: %.1f%% (n = %d)' %
              (key, 100 * rr, 100 * np.sqrt(rr * (1 - rr) / len(ps)), len(ps), 100 * ra, len(pa)))
