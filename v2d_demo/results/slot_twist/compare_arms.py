"""Compare slot runs on the same seeds: success, failures, crossing error, time, corrections made, and the seeds
whose outcome differs from the first (reference) run. Reads only the scorer's results and the program's logs.

    python results/slot_twist/compare_arms.py <reference run> <run> [...]
"""
import json
import sys

import numpy as np


def load(d):
    return {x['seed']: x for x in map(json.loads, open(f'{d}/trials.jsonl'))}


def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z)
    h = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


runs = [(d.rstrip('/').split('/')[-1], load(d)) for d in sys.argv[1:]]
seeds = sorted(set.intersection(*[set(r) for _, r in runs]))
print(f'{len(seeds)} seeds in common\n')
for name, R in runs:
    k = sum(R[s]['success'] for s in seeds)
    lo, hi = wilson(k, len(seeds))
    cross = np.array([R[s]['cross_err_deg'] for s in seeds if R[s]['success']])
    t = np.array([R[s].get('sim_time_s', np.nan) for s in seeds])
    corr = [s for s in seeds if any(e['ev'] == 'corrected' for e in R[s]['log'].get('events', []))]
    fails = {}
    for s in seeds:
        if not R[s]['success']:
            fails.setdefault(R[s]['failure'], []).append(s)
    print(f'{name:28s} {k}/{len(seeds)} (Wilson 95 % {lo:.3f}-{hi:.3f})  |cross| ok: med {np.median(abs(cross)):.2f} '
          f'p95 {np.percentile(abs(cross), 95):.2f} max {abs(cross).max():.2f}  sim time med {np.nanmedian(t):.1f} '
          f'p95 {np.nanpercentile(t, 95):.1f} s  corrections {len(corr)}')
    for f, ss in sorted(fails.items()):
        print(f'    {f}: {ss}')
ref_name, ref = runs[0]
for name, R in runs[1:]:
    diff = [s for s in seeds if R[s]['success'] != ref[s]['success'] or R[s]['failure'] != ref[s]['failure']]
    print(f'\n{name} vs {ref_name}: {len(diff)} seeds with a different outcome')
    for s in diff:
        print(f'    {s}: {ref[s]["failure"] or "OK"} -> {R[s]["failure"] or "OK"} '
              f'(cross {ref[s].get("cross_err_deg")} -> {R[s].get("cross_err_deg")})')
