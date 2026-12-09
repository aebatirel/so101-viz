"""Fit the simulated servo model to real runs (home/replay_real.py), then score it on held-out runs.

The split is fixed before fitting and recorded in the output. Fitted: per-joint stiffness scale (kp), one damping and
one friction loss for the arm joints, the payload between grasp and release (the bowl), and scale factors on the
servo's speed and acceleration caps. Score: RMS of simulated minus measured joint angle over the five arm joints.

    python -m home.fit_servo --runs-dir RUNS --fit A B C --test D E --out results/servo_fit/fit.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.replay_real import DEFAULT, JOINTS, replay, score  # noqa: E402

NAMES = ['kp_pan', 'kp_lift', 'kp_elbow', 'kp_wflex', 'kp_wroll', 'damping', 'frictionloss', 'payload_kg',
         'v_scale', 'a_scale']
X0 = np.array([1, 1, 1, 1, 1, 0.6, 0.052, 0.05, 1, 1], float)
LO = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.05, 0.0, 0.0, 0.6, 0.4])
HI = np.array([4, 4, 4, 4, 4, 3.0, 0.4, 0.3, 1.5, 2.5])


def params(x):
    x = np.clip(x, LO, HI)
    return dict(DEFAULT, profile=True, kp_scale=list(x[:5]) + [1.0], damping=[float(x[5])] * 5 + [None],
                frictionloss=[float(x[6])] * 5 + [None], payload_kg=float(x[7]), v_scale=float(x[8]),
                a_scale=float(x[9]))


def loss(x, runs):
    p = params(x)
    return float(np.mean([np.mean(score(replay(r, p))['rms']) for r in runs]))


def table(runs, p):
    rows = {}
    for r in runs:
        s = score(replay(r, p))
        rows[os.path.basename(r.rstrip('/'))] = dict(rms_deg=dict(zip(JOINTS, np.round(s['rms'], 3).tolist())),
                                                     max_deg=dict(zip(JOINTS, np.round(s['max'], 2).tolist())),
                                                     mean_rms_deg=round(float(np.mean(s['rms'])), 3))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', required=True)
    ap.add_argument('--fit', nargs='+', required=True)
    ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--maxfev', type=int, default=400)
    a = ap.parse_args()
    fit = [os.path.join(a.runs_dir, r) for r in a.fit]
    test = [os.path.join(a.runs_dir, r) for r in a.test]
    t0 = time.time()
    hist = []

    def f(x):
        v = loss(x, fit)
        hist.append(v)
        if len(hist) % 20 == 0:
            print(f'eval {len(hist)}: {v:.4f} best {min(hist):.4f} ({time.time() - t0:.0f} s)', flush=True)
        return v

    res = minimize(f, X0, method='Powell', bounds=list(zip(LO, HI)), options=dict(maxfev=a.maxfev, xtol=1e-3,
                                                                                    ftol=1e-4))
    x = np.clip(res.x, LO, HI)
    p = params(x)
    out = dict(
        fit_runs=a.fit, test_runs=a.test, fitted=dict(zip(NAMES, np.round(x, 4).tolist())),
        params={k: v for k, v in p.items()}, loss_fit=round(float(res.fun), 4), evals=len(hist),
        seconds=round(time.time() - t0),
        code_version=subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                                    cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip(),
        models=dict(
            official=dict(fit=table(fit, DEFAULT), test=table(test, DEFAULT)),
            caps=dict(fit=table(fit, dict(DEFAULT, profile=True)), test=table(test, dict(DEFAULT, profile=True))),
            fitted=dict(fit=table(fit, p), test=table(test, p))))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    for mname, mm in out['models'].items():
        for split in ('fit', 'test'):
            v = [r['mean_rms_deg'] for r in mm[split].values()]
            print(f'{mname:9s} {split:4s} mean RMS over arm joints: {np.mean(v):.3f} deg  per run {v}')
    print('fitted', out['fitted'])


if __name__ == '__main__':
    main()
