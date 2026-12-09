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
from home.replay_real import BANDS, DEFAULT, JOINTS, replay, score  # noqa: E402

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


# Stage 'pan' (fit_v3): on top of fit v2 (--base), shoulder pan gets its own stiffness, damping, rotor inertia,
# kinetic and static friction and stick speed; score = pan tracking RMS / 0.12 deg + mismatch of pan's slow-band and
# fast-band shake (home.replay_real.bands) / 0.02 deg each. Hypothesis H1 (results/servo_fit/README.md).
PAN_NAMES = ['kp_pan', 'damping_pan', 'armature_pan', 'fs_pan', 'fk_pan', 'v_stick_pan']
PAN_LO = np.array([0.3, 0.02, 0.003, 0.0, 0.0, 0.002])
PAN_HI = np.array([4.0, 3.0, 0.1, 0.5, 0.3, 0.1])


def pan_x0(base):
    return np.array([base['kp_scale'][0], base['damping'][0], 0.028, base['fs'][0], base['frictionloss'][0],
                     float(np.atleast_1d(base['v_stick'])[0])])


def params_pan(x):
    x = np.clip(x, PAN_LO, PAN_HI)
    p = json.loads(json.dumps(BASE))
    p['kp_scale'][0], p['damping'][0], p['fs'][0], p['frictionloss'][0] = float(x[0]), float(x[1]), float(x[3]), float(x[4])
    p['armature'] = [float(x[2])] + [None] * 5
    vs = float(np.atleast_1d(BASE['v_stick'])[0])
    p['v_stick'] = [float(x[5])] + [vs] * 5
    return p


def _one(args):
    r, p, stage = args
    s = score(replay(r, p))
    if stage == 'tracking':
        return float(np.mean(s['rms']))
    if stage == 'pan':
        e = np.abs(s['bands_sim'][:, 0] - s['bands_real'][:, 0])
        return float(s['rms'][0] / 0.12 + e[0] / 0.02 + e[1] / 0.02)
    return float(np.mean(s['rms']) / 0.2 + np.mean(np.abs(s['shake_sim'] - s['shake_real'])) / 0.07)


POOL = None


def loss(x, runs, stage='tracking'):
    p = params(x) if stage == 'tracking' else params_fs(x) if stage == 'stickslip' else params_pan(x)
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
                                                     shake_err_deg=round(float(np.mean(np.abs(s['shake_sim'] - s['shake_real']))), 4),
                                                     bands_hz=[list(b) for b in BANDS],
                                                     bands_sim_deg=np.round(s['bands_sim'], 4).tolist(),
                                                     bands_real_deg=np.round(s['bands_real'], 4).tolist())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', required=True)
    ap.add_argument('--fit', nargs='+', required=True)
    ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--maxfev', type=int, default=400)
    ap.add_argument('--stage', default='tracking', choices=['tracking', 'stickslip', 'pan'])
    ap.add_argument('--base', help='a tracking fit (json) to build the stick-slip fit on')
    ap.add_argument('--grid', action='store_true', help='stage pan: start from the best point of a coarse grid over '
                    'kp, damping and armature (the plain start sits in a heavily damped basin)')
    a = ap.parse_args()
    global BASE, POOL
    POOL = Pool(4)
    if a.stage in ('stickslip', 'pan'):
        BASE = json.load(open(a.base))['params']
    fit = [os.path.join(a.runs_dir, r) for r in a.fit]
    test = [os.path.join(a.runs_dir, r) for r in a.test]
    t0 = time.time()
    hist = []

    best = [np.inf, None]

    def f(x):
        v = loss(x, fit, a.stage)
        hist.append(v)
        if v < best[0]:
            best[:] = [v, np.array(x, float)]
        if len(hist) % 20 == 0:
            print(f'eval {len(hist)}: {v:.4f} best {min(hist):.4f} ({time.time() - t0:.0f} s)', flush=True)
        return v

    x0, lo, hi, names = dict(tracking=(X0, LO, HI, NAMES), stickslip=(FS_X0, FS_LO, FS_HI, FS_NAMES),
                             pan=(pan_x0(BASE) if BASE else None, PAN_LO, PAN_HI, PAN_NAMES))[a.stage]
    grid = None
    if a.grid and a.stage == 'pan':
        pts = [np.r_[kp, dmp, arm, x0[3:]] for kp in (1, 2, 3, 4, 6) for dmp in (0.05, 0.1, 0.2, 0.4)
               for arm in (0.005, 0.015, 0.028, 0.05)]
        vals = [f(x) for x in pts]
        x0 = pts[int(np.argmin(vals))]
        grid = dict(points=len(pts), best_loss=round(float(min(vals)), 4), start=np.round(x0, 4).tolist())
        print('grid start', grid, flush=True)
    res = minimize(f, x0, method='Powell', bounds=list(zip(lo, hi)), options=dict(maxfev=a.maxfev, xtol=1e-3,
                                                                                   ftol=1e-4))
    # keep the best point evaluated: Powell with bounds can return a worse point than one it tried (seen in v3)
    x = np.clip(best[1] if best[0] < res.fun else res.x, lo, hi)
    p = params(x) if a.stage == 'tracking' else params_fs(x) if a.stage == 'stickslip' else params_pan(x)
    models = dict(official=DEFAULT, caps=dict(DEFAULT, profile=True))
    if a.stage == 'stickslip':
        models['tracking_fit'] = BASE
    if a.stage == 'pan':
        models['stickslip_fit'] = BASE
    models['fitted'] = p
    out = dict(
        stage=a.stage, base=a.base, fit_runs=a.fit, test_runs=a.test, fitted=dict(zip(names, np.round(x, 4).tolist())),
        params={k: v for k, v in p.items()}, loss_fit=round(float(min(best[0], res.fun)), 4),
        loss_powell_returned=round(float(res.fun), 4), grid=grid, evals=len(hist),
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
