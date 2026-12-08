"""Where does board B turn? Per-phase diagnostics of the slot program (diagnostic only: reads the ground truth the
harness logged after the run, see programs/harness.py SLOT_PHASES).

For each seed: B's crossing error against A (signed, deg; 0 = square) and its tilt at each logged phase, the final
crossing error from the scorer, and how much the crossing error changes between phases. Prints the distribution of
those changes over all seeds, the twisted seeds next to it, and which phase-level quantities separate them.

    python results/slot_twist/analyse_twist.py results/slot_twist/dev_7500_500 [--seeds 7560,7685]
"""
import argparse
import json

import numpy as np

PHASES = ('grasp', 'aligned', 'descended', 'relaxed', 'opened', 'stepped_off', 'lifted')
KEYS = ('b_cross_deg', 'b_in_hand_deg', 'b_tilt_deg', 'b_pitch_deg', 'b_lean_deg')


def phases(x):
    out = {}
    for e in x['log'].get('events', []):
        if e['ev'] in PHASES and 'b_cross_deg' in e:
            out[e['ev']] = e                        # the last one (after retries)
    return out


def table(runs):
    rows = []
    for x in runs:
        p = phases(x)
        if not all(k in p for k in ('descended', 'relaxed', 'opened', 'lifted')):
            continue
        row = dict(seed=x['seed'], ok=x['success'], failure=x['failure'], final_cross=x.get('cross_err_deg'))
        for ph in PHASES:
            for k in KEYS:
                row[f'{ph}.{k}'] = p.get(ph, {}).get(k, np.nan)
        al = p.get('aligned', {})
        row['jam'] = any(e['ev'] in ('jammed', 'search', 'insert') for e in x['log']['events'])
        row['search_n'] = sum(len(e.get('search', []) or []) for e in x['log']['events'] if e['ev'] == 'inserted')
        row['dpsi_deg'] = al.get('dpsi_deg', np.nan)
        row['shift_mm'] = al.get('shift_mm', np.nan)
        row['shift_n_mm'] = al.get('shift_n_mm', np.nan)
        rows.append(row)
    return rows


def col(rows, k):
    return np.array([r[k] for r in rows], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--seeds', default='')
    a = ap.parse_args()
    runs = [json.loads(l) for l in open(f'{a.run}/trials.jsonl')]
    rows = table(runs)
    tw = [r for r in rows if r['failure'] == 'twisted']
    ok = [r for r in rows if r['ok']]
    print(f'{len(rows)} seeds with all phases logged: {len(ok)} succeeded, {len(tw)} twisted')

    steps = [('grasp', 'aligned'), ('aligned', 'descended'), ('descended', 'relaxed'), ('relaxed', 'opened'),
             ('opened', 'stepped_off'), ('stepped_off', 'lifted')]
    print('\nchange of the crossing error between phases (deg): all successes: |median| / p95 / max   | twisted seeds')
    for a_, b_ in steps:
        d_ok = col(ok, f'{b_}.b_cross_deg') - col(ok, f'{a_}.b_cross_deg')
        d_tw = col(tw, f'{b_}.b_cross_deg') - col(tw, f'{a_}.b_cross_deg')
        d_ok = d_ok[np.isfinite(d_ok)]
        print(f'  {a_:>11s} -> {b_:<11s} {np.median(abs(d_ok)):5.2f} / {np.percentile(abs(d_ok), 95):5.2f} / '
              f'{abs(d_ok).max():5.2f}   | ' + '  '.join(f'{v:+6.2f}' for v in d_tw))

    print('\nper phase, successes: median / p95 / max of |value|   | twisted seeds')
    for ph in ('aligned', 'descended', 'relaxed', 'opened', 'lifted'):
        for k in KEYS:
            v = abs(col(ok, f'{ph}.{k}'))
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            print(f'  {ph:>9s} {k:14s} {np.median(v):6.2f} / {np.percentile(v, 95):6.2f} / {v.max():6.2f}   | '
                  + '  '.join(f'{r[f"{ph}.{k}"]:+6.2f}' for r in tw))

    print('\ntwisted seeds:')
    for r in tw:
        print(f"  {r['seed']}: final cross {r['final_cross']} deg, dpsi {r['dpsi_deg']}, shift {r['shift_mm']} / "
              f"{r['shift_n_mm']} mm, jam/search events {r['jam']}")

    # how well does each phase-level quantity separate the twisted seeds? (rank of the twisted seeds among all)
    print('\nrank of each twisted seed among all seeds, by |value| (1 = largest):')
    cand = [f'descended.{k}' for k in ('b_tilt_deg', 'b_pitch_deg', 'b_lean_deg', 'b_cross_deg')] + \
           ['relaxed.b_tilt_deg', 'relaxed.b_cross_deg', 'aligned.b_cross_deg', 'dpsi_deg']
    for k in cand:
        v = abs(col(rows, k))
        order = np.argsort(-np.nan_to_num(v, nan=-1))
        rank = {rows[i]['seed']: j + 1 for j, i in enumerate(order)}
        print(f'  {k:22s} ' + '  '.join(f"{r['seed']}:{rank[r['seed']]:>3d}" for r in tw))

    d = col(rows, 'opened.b_cross_deg') - col(rows, 'relaxed.b_cross_deg')
    for k in ('descended.b_tilt_deg', 'relaxed.b_tilt_deg', 'descended.b_pitch_deg', 'descended.b_lean_deg'):
        v = col(rows, k)
        m = np.isfinite(v) & np.isfinite(d)
        print(f'correlation |turn at opening| vs |{k}|: {np.corrcoef(abs(v[m]), abs(d[m]))[0, 1]:+.2f} (n={m.sum()})')

    if a.seeds:
        for s in map(int, a.seeds.split(',')):
            r = next(x for x in rows if x['seed'] == s)
            print(f'\nseed {s}:')
            for ph in PHASES:
                print(f'  {ph:>11s} ' + '  '.join(f'{k[2:-4]} {r[f"{ph}.{k}"]:+7.2f}' for k in KEYS))


if __name__ == '__main__':
    main()
