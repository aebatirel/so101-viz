"""Sim vs real: pan 3.5-7.5 Hz RMS by planned pan speed bin, for several servo-model variants."""
import json, os, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
import home.replay_real as rr
B = 'results/owner_arm_2026-12-08/runs'
RUNS = sys.argv[1].split(',')
sos = butter(4, [3.5, 7.5], btype='band', fs=30, output='sos')
bins = [0, 1, 5, 10, 20, 400]
v2 = json.load(open('results/servo_fit/fit_v2_stickslip.json'))['params']
v3 = json.load(open('results/servo_fit/fit_v3_pan.json'))['params']
variants = {'v2': v2, 'v3_pan': v3}
for db in (1, 2, 3):
    variants[f'v2+deadband{db}'] = {**v2, 'deadband_ticks': db}

def table(t, Q, cmd):
    tg = np.arange(t[0], t[-1], 1 / 30)
    Qg = np.stack([np.interp(tg, t, Q[:, j]) for j in range(5)], 1)
    P = np.stack([np.interp(tg, cmd[:, 0] - cmd[0, 0], cmd[:, j + 1]) for j in range(5)], 1)
    bp = np.degrees(sosfiltfilt(sos, Qg, axis=0)); s = np.abs(np.degrees(np.gradient(P[:, 0], tg)))
    ok = np.ones(len(tg), bool); ok[:30] = ok[-30:] = False
    return [((bp[ok & (s >= a) & (s < b), 0] ** 2).sum(), (ok & (s >= a) & (s < b)).sum()) for a, b in zip(bins[:-1], bins[1:])]

acc = {}
for name, p in [('real', None)] + list(variants.items()):
    tot = np.zeros((len(bins) - 1, 2))
    for run in RUNS:
        r = rr.replay(os.path.join(B, run), v2 if p is None else p)
        tot += np.array(table(r['t'], r['real'] if p is None else r['sim'], r['cmd']))
    print(f'{name:14s}', '  '.join(f'{a:>2}+ {np.sqrt(s / n):.3f}' for a, (s, n) in zip(bins, tot)), flush=True)
