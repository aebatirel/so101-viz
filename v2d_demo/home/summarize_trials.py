"""Summarise test_in_sim.py runs: success rate (with a 95% Wilson interval), failures, and the error at each stage.

    python -m home.summarize_trials out_dir/trials_estimated.jsonl out_dir/trials_true.jsonl --json summary.json
"""
import argparse
import collections
import json
import os

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def stats(v):
    v = np.array([x for x in v if x is not None], float)
    if len(v) == 0:
        return None
    return dict(n=int(len(v)), median=round(float(np.median(v)), 1), p90=round(float(np.percentile(v, 90)), 1),
                max=round(float(v.max()), 1))


def summarize(path):
    R = [json.loads(l) for l in open(path)]
    ok = [r for r in R if r['success']]
    fails = [dict(seed=r['seed'], shape=r['shape'], result=r['result'], reason=r.get('reason'),
                  place_err_mm=r.get('place_err_mm'), tilt_deg=r.get('tilt_deg')) for r in R if not r['success']]
    cam = [r['camera'] for r in R if r.get('camera')]
    return dict(
        file=os.path.basename(path), trials=len(R), success=len(ok), success_pct=round(100 * len(ok) / len(R), 1),
        success_ci95_pct=wilson(len(ok), len(R)),
        by_shape={s: f"{sum(r['success'] for r in R if r['shape'] == s)}/{sum(r['shape'] == s for r in R)}"
                  for s in ('cylinder', 'box')},
        outcomes=dict(collections.Counter(r['result'] for r in R)),
        failures=fails,
        camera_leave_one_out_median_mm=stats([c['leave_one_out_mm_median'] for c in cam]),
        camera_leave_one_out_worst_mm=stats([c['leave_one_out_mm_max'] for c in cam]),
        focal_err_abs_pct=stats([abs(r['focal_err_pct']) for r in R if r.get('focal_err_pct') is not None]),
        zero_err_abs_deg_step1=stats([abs(x) for r in R for x in r['zero_err_deg_step1']]),
        zero_err_abs_deg_step3=stats([abs(x) for r in R for x in r['zero_err_deg_step3']]),
        detection_err_mm=stats([r.get('det_err_mm') for r in R]),
        detection_err_true_camera_mm=stats([r.get('det_err_oracle_mm') for r in R]),
        place_err_mm_successes=stats([r['place_err_mm'] for r in ok]),
        place_err_mm_all_done=stats([r['place_err_mm'] for r in R if r['result'] == 'done']),
        verify_err_mm=stats([r.get('verify_err_mm') for r in R]),
        plan_s=stats([r.get('plan_s') for r in R]),
        motion_s=stats([r['plan_checks']['duration_s'] / 0.5 for r in R if r.get('plan_checks')]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    out = {os.path.basename(f).replace('trials_', '').replace('.jsonl', ''): summarize(f) for f in a.files}
    for k, s in out.items():
        print(f"\n== lens {k}: {s['success']}/{s['trials']} = {s['success_pct']}% (95% CI {s['success_ci95_pct']}), "
              f"by shape {s['by_shape']}, outcomes {s['outcomes']}")
        for f in s['failures']:
            print('   fail', f)
        for key in ('camera_leave_one_out_median_mm', 'camera_leave_one_out_worst_mm', 'focal_err_abs_pct',
                    'zero_err_abs_deg_step1', 'zero_err_abs_deg_step3', 'detection_err_mm',
                    'detection_err_true_camera_mm', 'place_err_mm_successes', 'verify_err_mm', 'plan_s', 'motion_s'):
            print(f'   {key:34s} {s[key]}')
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
