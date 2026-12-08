"""Compare second-look windows seed by seed (diagnostic, reads the logged ground truth after the runs).

For each run directory: success, failures, final accuracy, and the along-B measurement error at the second look
(measured shift_n minus the true along-B offset, both from the 'aligned' event; mm). Seeds where the runs' windows
selected different points (n_edge_pts differs) are listed.

    python results/slot_window/compare_windows.py <run dir> <run dir> [...]     (first = reference)
"""
import json
import sys

import numpy as np


def load(d):
    return {x['seed']: x for x in map(json.loads, open(f'{d}/trials.jsonl'))}


def aligned(x):
    ev = [e for e in x['log'].get('events', []) if e['ev'] == 'aligned']
    return ev[-1] if ev else None


runs = [(d.rstrip('/').split('/')[-1], load(d)) for d in sys.argv[1:]]
seeds = sorted(set.intersection(*[set(r) for _, r in runs]))
print(f'{len(seeds)} seeds in common')
for name, R in runs:
    ok = [R[s] for s in seeds if R[s]['success']]
    err = np.array([aligned(R[s])['shift_n_mm'] - aligned(R[s])['true_off_n_before_mm'] for s in seeds if aligned(R[s])])
    fails = sorted((s, R[s]['failure']) for s in seeds if not R[s]['success'])
    print(f'{name:28s} success {len(ok)}/{len(seeds)}  slot_err med/max {np.median([x["slot_err_mm"] for x in ok]):.2f}/'
          f'{max(x["slot_err_mm"] for x in ok):.2f} mm  cross med/max {np.median([x["cross_err_deg"] for x in ok]):.2f}/'
          f'{max(x["cross_err_deg"] for x in ok):.2f} deg  along-B err |med| {np.median(abs(err)):.2f} p95 '
          f'{np.percentile(abs(err), 95):.2f} max {abs(err).max():.2f} mm (n={len(err)})')
    print('   failures:', fails)
names = [n for n, _ in runs]
diff = [s for s in seeds if len({(aligned(R[s]) or {}).get('n_edge_pts') for _, R in runs}) > 1]
print(f'\nseeds where the windows selected different points: {len(diff)}')
print('seed   ' + '  '.join(f'{n[-12:]:>26s}' for n in names) + '   (n_pts, along-B err mm, result)')
for s in diff:
    cells = []
    for _, R in runs:
        a = aligned(R[s])
        e = a['shift_n_mm'] - a['true_off_n_before_mm'] if a else float('nan')
        res = 'OK' if R[s]['success'] else R[s]['failure']
        cells.append(f'{(a or {}).get("n_edge_pts", "-"):>4} {e:+6.2f} {res[:12]:>12s}')
    print(f'{s}  ' + '  '.join(f'{c:>26s}' for c in cells))
same_res = sum(all({k: v for k, v in R[s].items() if k not in ('log', 'wall_s', 'seed')} ==
                   {k: v for k, v in runs[0][1][s].items() if k not in ('log', 'wall_s', 'seed')} for _, R in runs)
               for s in seeds)
print(f'\nseeds with identical results in all runs: {same_res}/{len(seeds)}')
