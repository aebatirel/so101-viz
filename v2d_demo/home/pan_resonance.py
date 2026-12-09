"""Pick the pan servo's stiffness, damping and rotor inertia so that the simulated pan buzz matches the real one in
amplitude AND frequency, on the fit runs only. Writes the same json layout as fit_servo.py (models x fit/test
tables), so wiggle_eval.py and SimArm can use it.

Why a grid and not fit_servo.py --stage pan: the band-power loss there has no frequency term and a rugged surface
(stick-slip), and Powell settled on a heavily damped pan (v3) or a 3.8 Hz resonance (v3b) while the real buzz is
time-locked at about 5.2 Hz. See results/servo_fit/README.md.

Criterion per candidate (fit runs): |peak Hz - real peak Hz| / 0.5
                                    + mean over planned-pan-speed bins of |fast-band RMS - real| / 0.02
                                    + pan tracking RMS / 0.12
"""
import argparse, itertools, json, os, subprocess, sys, time
import numpy as np
from scipy.signal import butter, sosfiltfilt, savgol_filter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.replay_real import replay, score, DEFAULT
from home import fit_servo

SPEED_BINS = (1, 5, 10, 400)                # deg/s of the planned pan; below 1 the pan is held, not buzzing
FREQS = np.arange(0.5, 15.0, 0.1)
SOS = butter(4, [3.5, 7.5], btype='band', fs=30, output='sos')


def _power(x, y):
    """Power of a least-squares sinusoid at each frequency (uneven windows, no tapering)."""
    y = y - y.mean()
    out = []
    for f in FREQS:
        A = np.c_[np.cos(2 * np.pi * f * x), np.sin(2 * np.pi * f * x)]
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        out.append((c ** 2).sum() / 2)
    return np.array(out)


def buzz(r, which):
    """Pan fast-band RMS per planned speed bin (sum of squares, count) and normalised spectra of the pan residual
    over constant-direction stretches. Stretches are chosen from the REAL angle so sim and real share them."""
    t = r['t']
    tg = np.arange(t[0], t[-1], 1 / 30)
    q = np.degrees(np.interp(tg, t, r[which][:, 0]))
    qr = np.degrees(np.interp(tg, t, r['real'][:, 0]))
    plan = np.degrees(np.interp(tg, r['cmd'][:, 0] - r['cmd'][0, 0], r['cmd'][:, 1]))
    bp, s = sosfiltfilt(SOS, q), np.abs(np.gradient(plan, tg))
    ok = np.ones(len(tg), bool)
    ok[:30] = ok[-30:] = False
    bins = np.array([[(bp[ok & (s >= a) & (s < b)] ** 2).sum(), (ok & (s >= a) & (s < b)).sum()]
                     for a, b in zip(SPEED_BINS[:-1], SPEED_BINS[1:])])
    v = np.gradient(savgol_filter(qr, 31, 2), tg)
    sg = np.sign(v) * (np.abs(v) > 1.0) * (np.abs(v) < 15)
    hp = q - savgol_filter(q, 15, 2)
    e = np.flatnonzero(np.diff(np.r_[0, sg, 0]) != 0)
    specs = []
    for a, b in zip(e[:-1], e[1:]):
        if sg[a] == 0 or b - a < 45 or np.ptp(qr[a:b]) < 3:
            continue
        P = _power(tg[a + 5:b - 5], hp[a + 5:b - 5])
        specs.append(P / P.sum())
    return bins, specs


def summary(runs, p):
    """Fast-band RMS per speed bin, peak Hz of the mean spectrum, mean pan tracking RMS; sim and real."""
    acc = {'sim': [np.zeros((len(SPEED_BINS) - 1, 2)), []], 'real': [np.zeros((len(SPEED_BINS) - 1, 2)), []]}
    rms = []
    for run in runs:
        r = replay(run, p)
        rms.append(score(r)['rms'][0])
        for w in acc:
            b, sp = buzz(r, w)
            acc[w][0] += b
            acc[w][1] += sp
    out = {}
    for w, (b, sp) in acc.items():
        out[w] = dict(fast_band_by_speed_deg=np.round(np.sqrt(b[:, 0] / np.maximum(b[:, 1], 1)), 4).tolist(),
                      peak_hz=round(float(FREQS[np.argmax(np.mean(sp, 0))]), 2), stretches=len(sp))
    out['pan_tracking_rms_deg'] = round(float(np.mean(rms)), 4)
    return out


def criterion(s):
    a, b = np.array(s['sim']['fast_band_by_speed_deg']), np.array(s['real']['fast_band_by_speed_deg'])
    return float(abs(s['sim']['peak_hz'] - s['real']['peak_hz']) / 0.5 + np.mean(np.abs(a - b)) / 0.02
                 + s['pan_tracking_rms_deg'] / 0.12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', required=True)
    ap.add_argument('--fit', nargs='+', required=True)
    ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--base', required=True, help='params json to start from (its pan friction is kept)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    base = json.load(open(a.base))['params']
    fit = [os.path.join(a.runs_dir, r) for r in a.fit]
    test = [os.path.join(a.runs_dir, r) for r in a.test]
    cands = []
    for kp, dmp, arm in itertools.product((2, 3, 4, 5, 6), (0.2, 0.4), (0.028, 0.05)):
        p = json.loads(json.dumps(base))
        p['kp_scale'][0], p['damping'][0] = float(kp), float(dmp)
        p['armature'] = [float(arm)] + list(p.get('armature', [None] * 6))[1:]
        s = summary(fit, p)
        c = criterion(s)
        cands.append(dict(kp_pan=kp, damping_pan=dmp, armature_pan=arm, criterion=round(c, 4), fit_summary=s))
        print(f'kp x{kp} damping {dmp} armature {arm}: criterion {c:.3f}  sim {s["sim"]}  pan rms '
              f'{s["pan_tracking_rms_deg"]}  ({time.time() - t0:.0f} s)', flush=True)
    best = min(cands, key=lambda c: c['criterion'])
    p = json.loads(json.dumps(base))
    p['kp_scale'][0], p['damping'][0] = float(best['kp_pan']), float(best['damping_pan'])
    p['armature'] = [float(best['armature_pan'])] + list(p.get('armature', [None] * 6))[1:]
    models = dict(official=DEFAULT, caps=dict(DEFAULT, profile=True), base=base, fitted=p)
    out = dict(stage='pan_resonance', base=a.base, fit_runs=a.fit, test_runs=a.test,
               fitted={k: best[k] for k in ('kp_pan', 'damping_pan', 'armature_pan')}, params=p,
               criterion_fit=best['criterion'], candidates=cands,
               buzz=dict(fit=best['fit_summary'], test=summary(test, p), test_base=summary(test, base)),
               seconds=round(time.time() - t0),
               code_version=subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                                           cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip(),
               models={k: dict(fit=fit_servo.table(fit, mp), test=fit_servo.table(test, mp)) for k, mp in models.items()})
    json.dump(out, open(a.out, 'w'), indent=1)
    for mname, mm in out['models'].items():
        for split in ('fit', 'test'):
            v = [r['mean_rms_deg'] for r in mm[split].values()]
            sh = [r['shake_err_deg'] for r in mm[split].values()]
            print(f'{mname:8s} {split:4s} tracking RMS {np.mean(v):.3f} deg, shake mismatch {np.mean(sh):.4f} deg')
    print('chosen', out['fitted'], 'buzz', json.dumps(out['buzz']))


if __name__ == '__main__':
    main()
