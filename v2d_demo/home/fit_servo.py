"""Fit the simulated servo model to real runs (home/replay_real.py), then score it on held-out runs.

Stage 'tracking' (fit_v1): kp, damping, friction, payload, cap scales; score = tracking RMS only.
Stage 'stickslip' (fit_v2): on top of a tracking fit (--base), one static friction per arm joint and the stick
speed threshold; score = tracking RMS / 0.2 deg + shake mismatch / 0.07 deg (each over its typical size), so the
simulated arm both follows like the real one and wiggles like it.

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
from multiprocessing import Pool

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


FS_NAMES = ['fs_pan', 'fs_lift', 'fs_elbow', 'fs_wflex', 'fs_wroll', 'v_stick']
FS_X0 = np.array([0.12, 0.15, 0.12, 0.12, 0.12, 0.01])
FS_LO = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.002])
FS_HI = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.05])
BASE = None


def params_fs(x):
    x = np.clip(x, FS_LO, FS_HI)
    return dict(BASE, fs=[float(v) for v in x[:5]] + [None], v_stick=float(x[5]))


def _one(args):
    r, p, stage = args
    s = score(replay(r, p))
    if stage == 'tracking':
        return float(np.mean(s['rms']))
    return float(np.mean(s['rms']) / 0.2 + np.mean(np.abs(s['shake_sim'] - s['shake_real'])) / 0.07)


POOL = None


def loss(x, runs, stage='tracking'):
    p = params(x) if stage == 'tracking' else params_fs(x)
    return float(np.mean(POOL.map(_one, [(r, p, stage) for r in runs])))


def table(runs, p):
    rows = {}
    for r in runs:
        s = score(replay(r, p))
        rows[os.path.basename(r.rstrip('/'))] = dict(rms_deg=dict(zip(JOINTS, np.round(s['rms'], 3).tolist())),
                                                     max_deg=dict(zip(JOINTS, np.round(s['max'], 2).tolist())),
                                                     mean_rms_deg=round(float(np.mean(s['rms'])), 3),
                                                     shake_sim_deg=dict(zip(JOINTS, np.round(s['shake_sim'], 4).tolist())),
                                                     shake_real_deg=dict(zip(JOINTS, np.round(s['shake_real'], 4).tolist())),
                                                     shake_err_deg=round(float(np.mean(np.abs(s['shake_sim'] - s['shake_real']))), 4))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', required=True)
    ap.add_argument('--fit', nargs='+', required=True)
    ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--maxfev', type=int, default=400)
    ap.add_argument('--stage', default='tracking', choices=['tracking', 'stickslip'])
    ap.add_argument('--base', help='a tracking fit (json) to build the stick-slip fit on')
    a = ap.parse_args()
    global BASE, POOL
    POOL = Pool(4)
    if a.stage == 'stickslip':
        BASE = json.load(open(a.base))['params']
    fit = [os.path.join(a.runs_dir, r) for r in a.fit]
    test = [os.path.join(a.runs_dir, r) for r in a.test]
    t0 = time.time()
    hist = []

    def f(x):
        v = loss(x, fit, a.stage)
        hist.append(v)
        if len(hist) % 20 == 0:
            print(f'eval {len(hist)}: {v:.4f} best {min(hist):.4f} ({time.time() - t0:.0f} s)', flush=True)
        return v

    x0, lo, hi, names = (X0, LO, HI, NAMES) if a.stage == 'tracking' else (FS_X0, FS_LO, FS_HI, FS_NAMES)
    res = minimize(f, x0, method='Powell', bounds=list(zip(lo, hi)), options=dict(maxfev=a.maxfev, xtol=1e-3,
                                                                                   ftol=1e-4))
    x = np.clip(res.x, lo, hi)
    p = params(x) if a.stage == 'tracking' else params_fs(x)
    models = dict(official=DEFAULT, caps=dict(DEFAULT, profile=True))
    if a.stage == 'stickslip':
        models['tracking_fit'] = BASE
    models['fitted'] = p
    out = dict(
        stage=a.stage, base=a.base, fit_runs=a.fit, test_runs=a.test, fitted=dict(zip(names, np.round(x, 4).tolist())),
        params={k: v for k, v in p.items()}, loss_fit=round(float(res.fun), 4), evals=len(hist),
        seconds=round(time.time() - t0),
        code_version=subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                                    cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip(),
        models={k: dict(fit=table(fit, mp), test=table(test, mp)) for k, mp in models.items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    for mname, mm in out['models'].items():
        for split in ('fit', 'test'):
            v = [r['mean_rms_deg'] for r in mm[split].values()]
            sh = [r['shake_err_deg'] for r in mm[split].values()]
            print(f'{mname:12s} {split:4s} tracking RMS {np.mean(v):.3f} deg, shake mismatch {np.mean(sh):.4f} deg '
                  f'per run {v} {sh}')
    print('fitted', out['fitted'])


if __name__ == '__main__':
    main()
