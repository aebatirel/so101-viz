"""Real arm only. Which cause fits the 3.5-7.5 Hz pan buzz?
  H3 timing/readout artefact -> band RMS grows ~linearly with joint speed; tied to sample-interval jitter.
  H2 backlash               -> band energy concentrated near velocity reversals / low speed.
  H1 resonance               -> a spectral peak at a fixed frequency regardless of speed.
Prints: meas sample-interval stats, band RMS by planned-speed bin, near-reversal vs elsewhere, and the
correlation of band power with |dt - median dt|."""
import os, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from home.replay_real import load_rec
B = sys.argv[1]; runs = sys.argv[2].split(',')
sos = butter(4, [3.5, 7.5], btype='band', fs=30, output='sos')
bins = [0, 1, 5, 10, 20, 40, 400]
acc = {}; dts = []; rev = {'near': [], 'far': []}; jit = []
for run in runs:
    d, cmd, meas, ph = load_rec(os.path.join(B, run))
    dt = np.diff(meas[:, 0]); dts.append(dt)
    tg = np.arange(meas[0, 0], meas[-1, 0], 1 / 30)
    Q = np.stack([np.interp(tg, meas[:, 0], meas[:, j + 1]) for j in range(5)], 1)
    P = np.stack([np.interp(tg, cmd[:, 0], cmd[:, j + 1]) for j in range(5)], 1)
    bp = np.degrees(sosfiltfilt(sos, Q, axis=0))
    vp = np.degrees(np.gradient(P, tg, axis=0))
    vq = np.degrees(np.gradient(Q, tg, axis=0))
    ok = np.ones(len(tg), bool); ok[:30] = ok[-30:] = False
    for j in range(4):
        s = np.abs(vp[:, j])
        for a, b in zip(bins[:-1], bins[1:]):
            k = ok & (s >= a) & (s < b)
            acc.setdefault((j, a), [0.0, 0]); acc[(j, a)][0] += (bp[k, j] ** 2).sum(); acc[(j, a)][1] += k.sum()
    # reversals of the planned pan velocity (sign change while the plan moves somewhere)
    sgn = np.sign(np.where(np.abs(vp[:, 0]) > 0.5, vp[:, 0], 0))
    nz = np.flatnonzero(sgn); flips = nz[1:][sgn[nz[1:]] != sgn[nz[:-1]]]
    near = np.zeros(len(tg), bool)
    for f in flips: near[max(0, f - 9):f + 9] = True
    moving = ok & (np.abs(vp[:, 0]) > 0.5)
    rev['near'].append(bp[ok & near, 0]); rev['far'].append(bp[moving & ~near, 0])
    # sample-interval jitter mapped to the grid: local |dt - median| times |measured speed|
    tm = meas[1:, 0]; e = np.abs(dt - np.median(dt))
    ej = np.interp(tg, tm, e)
    jit.append(np.c_[bp[ok, 0] ** 2, (ej * np.abs(vq[:, 0]))[ok], np.abs(vq[ok, 0])])
dt = np.concatenate(dts) * 1000
print(f'meas interval ms: median {np.median(dt):.2f}  p5 {np.percentile(dt,5):.2f}  p95 {np.percentile(dt,95):.2f}  '
      f'p99 {np.percentile(dt,99):.2f}  max {dt.max():.1f}  n {len(dt)}')
names = ['pan', 'lift', 'elbow', 'wflex']
print('3.5-7.5 Hz RMS (deg) by planned joint speed bin (deg/s); n samples in brackets')
for j in range(4):
    row = []
    for a in bins[:-1]:
        s, n = acc[(j, a)]; row.append(f'{a:>3}+: {np.sqrt(s / n) if n > 20 else float("nan"):.3f} [{n}]')
    print(f'  {names[j]:6s}', '  '.join(row))
for k in rev: x = np.concatenate(rev[k]); print(f'pan band RMS {k:4s} planned pan reversals: {np.sqrt((x**2).mean()):.3f} deg  n={len(x)}')
J = np.concatenate(jit)
print('corr(pan band power, |dt jitter| x |speed|) =', np.round(np.corrcoef(J[:, 0], J[:, 1])[0, 1], 3),
      '  corr(pan band power, |speed|) =', np.round(np.corrcoef(J[:, 0], J[:, 2])[0, 1], 3))
