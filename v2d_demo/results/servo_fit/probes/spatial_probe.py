"""H5: is the fast pan buzz locked to the joint ANGLE (a ripple once per motor revolution or per gear tooth: the
STS3215 gearbox is 1:345, so one motor turn = 1.043 deg of output, 0.959 cycles/deg) rather than to TIME (a
resonance or hunting at a fixed frequency)? For constant-direction pan stretches, compare the residual's spectrum
in the angle domain (cycles/deg) with its spectrum in time (Hz). A sharp, common peak in cycles/deg across
stretches of different speed means angle-locked; a common peak in Hz means time-locked."""
import os, sys
import numpy as np
from scipy.signal import savgol_filter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from home.replay_real import load_rec
B = sys.argv[1]; runs = sys.argv[2].split(','); J = int(sys.argv[3]) if len(sys.argv) > 3 else 0
fs_ang = np.arange(0.1, 6.0, 0.02)          # cycles / deg
fs_t = np.arange(0.5, 15.0, 0.1)            # Hz
SA, ST, info = [], [], []

def lomb(x, y, freqs):                        # power of a sinusoid fit at each frequency (handles uneven sampling)
    y = y - y.mean(); P = []
    for f in freqs:
        A = np.c_[np.cos(2 * np.pi * f * x), np.sin(2 * np.pi * f * x)]
        c, *_ = np.linalg.lstsq(A, y, rcond=None); P.append((c ** 2).sum() / 2)
    return np.array(P)

for run in runs:
    d, cmd, meas, ph = load_rec(os.path.join(B, run))
    tg = np.arange(meas[0, 0], meas[-1, 0], 1 / 30)
    q = np.degrees(np.interp(tg, meas[:, 0], meas[:, J + 1]))
    p = np.degrees(np.interp(tg, cmd[:, 0], cmd[:, J + 1]))
    hp = q - savgol_filter(q, 15, 2)                     # keeps roughly > 2 Hz
    v = np.gradient(savgol_filter(q, 31, 2), tg)
    s = np.sign(v) * (np.abs(v) > 1.0) * (np.abs(v) < 15)
    # constant-direction stretches at least 1.5 s long
    edges = np.flatnonzero(np.diff(np.r_[0, s, 0]) != 0)
    for a, b in zip(edges[:-1], edges[1:]):
        if s[a] == 0 or b - a < 45: continue
        a2, b2 = a + 5, b - 5
        ang = q[a2:b2] - hp[a2:b2]                     # smooth angle as the position coordinate
        if np.ptp(ang) < 3: continue                   # need several motor turns
        SA.append(lomb(ang, hp[a2:b2], fs_ang)); ST.append(lomb(tg[a2:b2], hp[a2:b2], fs_t))
        info.append((run[-6:], round(float(np.abs(v[a2:b2]).mean()), 1), round(float(np.ptp(ang)), 1),
                     round(float(np.sqrt((hp[a2:b2] ** 2).mean())), 3)))
print('stretches (run, mean |speed| deg/s, angle span deg, hp rms deg):', len(info))
for i in info: print('  ', i)
SA = np.array([x / x.sum() for x in SA]); ST = np.array([x / x.sum() for x in ST])
ma, mt = SA.mean(0), ST.mean(0)
ia, it = np.argsort(ma)[::-1][:5], np.argsort(mt)[::-1][:5]
print('angle domain: mean normalised power, top peaks (cycles/deg: rel power):',
      [(round(fs_ang[i], 2), round(ma[i] / ma.mean(), 2)) for i in ia])
print('time domain : mean normalised power, top peaks (Hz: rel power):',
      [(round(fs_t[i], 1), round(mt[i] / mt.mean(), 2)) for i in it])
print('per stretch peak cycles/deg:', [round(fs_ang[np.argmax(x)], 2) for x in SA])
print('per stretch peak Hz        :', [round(fs_t[np.argmax(x)], 1) for x in ST])

