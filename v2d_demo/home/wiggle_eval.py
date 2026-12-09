"""Does the simulated arm wiggle like the real one? Scores the servo models on runs (normally the held-out ones):
gripper (TCP) wiggle in mm (home/wiggle_metric.py) for the real arm and each model, and the wiggle's spectrum.
The sim does not reproduce the real wiggle sample by sample (stick-slip timing depends on tiny differences), so
the comparison is statistical: size and frequency.

    python -m home.wiggle_eval --runs-dir RUNS --runs A B C --v1 results/servo_fit/fit_v1.json \
        --v2 results/servo_fit/fit_v2_stickslip.json --out results/servo_fit/wiggle_v2.json --plot ...png
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.replay_real import DEFAULT, replay  # noqa: E402
from home.wiggle_metric import wiggle  # noqa: E402

COL = dict(real='#257de0', fitted='#f47230', tracking_fit='#00b894', pan_buzz='#f2a600')   # reference slots 1-4
LABEL = dict(real='real arm (encoders)', fitted='sim: caps + stick-slip (fit v2)',
             tracking_fit='sim: caps, no stick-slip (fit v1)', caps='sim: caps, official gains',
             official='sim: official model', pan_buzz='sim: fit v2 + stiff, lightly damped pan (fit v3c)')


def models(v1, v2, v3=None):
    M = dict(official=dict(DEFAULT), caps=dict(DEFAULT, profile=True),
             tracking_fit=dict(DEFAULT, **json.load(open(v1))['params']),
             fitted=dict(DEFAULT, **json.load(open(v2))['params']))
    if v3:
        M['pan_buzz'] = dict(DEFAULT, **json.load(open(v3))['params'])
    return M


def spectrum(hp, k, seg=48):
    """Welch PSD of the 3-D high-pass TCP signal over the moving stretches at least seg samples long."""
    edges = np.flatnonzero(np.diff(np.r_[0, k.astype(int), 0]))
    P, n = 0, 0
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < seg:
            continue
        f, p = welch(hp[a:b], fs=30.0, nperseg=seg, axis=0)
        P = P + p.sum(1) * (b - a)
        n += b - a
    return (f, P / n) if n else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-dir', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--v1', required=True)
    ap.add_argument('--v2', required=True)
    ap.add_argument('--v3', help='optional: the pan-resonance model (fit_v3c_pan_resonance.json), shown as pan_buzz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--plot')
    ap.add_argument('--trace-run', help='run shown as a time trace in the plot')
    a = ap.parse_args()
    M = models(a.v1, a.v2, a.v3)
    res, resz, spec, traces = {}, {}, {}, {}
    for run in a.runs:
        res[run] = {}
        for name, p in M.items():
            r = replay(os.path.join(a.runs_dir, run), p)
            tp = r['cmd'][:, 0] - r['cmd'][0, 0]
            Qp = r['cmd'][:, 1:7]
            if 'real' not in res[run]:
                w, hp, k = wiggle(r['t'], r['real'], tp, Qp)
                if k.sum() < 48:
                    break
                res[run]['real'] = round(w, 3)
                resz.setdefault(run, {})['real'] = round(float(np.sqrt((hp[k, 2] ** 2).mean())), 3)
                f_, P = spectrum(hp, k)
                if P is not None:
                    f = f_
                    spec.setdefault('real', []).append((P, k.sum()))
                traces[(run, 'real')] = (hp, k)
            w, hp, k = wiggle(r['t'], r['sim'], tp, Qp)
            res[run][name] = round(w, 3)
            resz[run][name] = round(float(np.sqrt((hp[k, 2] ** 2).mean())), 3)
            _, P = spectrum(hp, k)
            if P is not None:
                spec.setdefault(name, []).append((P, k.sum()))
            traces[(run, name)] = (hp, k)
        print(run, res[run], flush=True)
    res = {r: v for r, v in res.items() if v}
    mean = {n: round(float(np.mean([v[n] for v in res.values()])), 3) for n in ['real'] + list(M)}
    mean_z = {n: round(float(np.mean([v[n] for v in resz.values()])), 3) for n in ['real'] + list(M)}
    peak, psd = {}, {}
    for n, L in spec.items():
        P = sum(p * w for p, w in L) / sum(w for _, w in L)
        band = (f >= 1) & (f <= 14)
        peak[n] = round(float(f[band][np.argmax(P[band])]), 2)
        psd[n] = [round(float(x), 5) for x in P]
    out = dict(runs=list(res), wiggle_mm=res, mean_wiggle_mm=mean, height_wiggle_mm=resz, mean_height_wiggle_mm=mean_z, psd_freq_hz=[round(float(x), 3) for x in f],
               psd_mm2_per_hz=psd, peak_hz=peak,
               note='wiggle = RMS of the 3-D TCP position minus its 1 s Savitzky-Golay fit, 30 Hz, while the '
                    'planned TCP moves faster than 5 mm/s; runs without such motion are left out',
               code_version=subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                           text=True).stdout.strip())
    json.dump(out, open(a.out, 'w'), indent=1)
    print('mean wiggle mm', mean, '\nheight only', mean_z, '\npeak Hz', peak)
    if a.plot:
        plot(out, traces, a.trace_run or list(res)[0], a.plot)


def plot(out, traces, run, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': '#333', 'xtick.color': '#555',
                         'ytick.color': '#555'})
    fig, ax = plt.subplots(3, 1, figsize=(8, 8.4), gridspec_kw=dict(height_ratios=[1.1, 1, 1]))
    # A: time trace, TCP height high-pass, the longest moving stretch of one held-out run
    hp, k = traces[(run, 'real')]
    edges = np.flatnonzero(np.diff(np.r_[0, k.astype(int), 0]))
    i = np.argmax(edges[1::2] - edges[::2])
    a0, b0 = edges[2 * i], min(edges[2 * i + 1], edges[2 * i] + 240)
    t = np.arange(b0 - a0) / 30
    for n in ['real', 'fitted']:            # height only: the pan model does not change it, so it is not drawn
        ax[0].plot(t, traces[(run, n)][0][a0:b0, 2], color=COL[n], lw=1.6, label=LABEL[n])
    ax[0].set_title(f'A. Gripper height wiggle while moving, held-out run {run} (one stretch)', loc='left')
    ax[0].set_xlabel('time in the stretch (s)')
    ax[0].set_ylabel('height minus smooth path (mm)')
    ax[0].legend(frameon=False, loc='upper right', ncol=2)
    ax[0].grid(axis='y', color='#e5e5e5', lw=0.6)
    # B: spectrum
    f = np.array(out['psd_freq_hz'])
    shown = ['real', 'fitted', 'tracking_fit'] + (['pan_buzz'] if 'pan_buzz' in out['mean_wiggle_mm'] else [])
    for n in shown:
        ax[1].plot(f, out['psd_mm2_per_hz'][n], color=COL[n], lw=2, label=LABEL[n],
                   marker='o', ms=4)
    ax[1].set_xlim(0, 15)
    ax[1].set_title(f'B. Wiggle spectrum, {len(out["runs"])} held-out runs (gripper position, 3-D).\n' + (
        'The stiff pan (v3c) adds a 5-6 Hz peak; the real arm still has more above 3 Hz'
        if 'pan_buzz' in shown else 'Above 3 Hz the real arm has more power (every arm joint buzzes; pan most)'), loc='left')
    ax[1].set_xlabel('frequency (Hz)')
    ax[1].set_ylabel('power (mm²/Hz)')
    ax[1].legend(frameon=False)
    ax[1].grid(axis='y', color='#e5e5e5', lw=0.6)
    # C: wiggle size per held-out run
    runs = out['runs']
    x = np.arange(len(runs))
    wbar = 0.8 / len(shown)
    for i, n in enumerate(shown):
        o = (i - (len(shown) - 1) / 2) * wbar
        v = [out['wiggle_mm'][r][n] for r in runs]
        ax[2].bar(x + o, v, width=wbar * 0.92, color=COL[n],
                  label=f'{LABEL[n]}: mean {out["mean_wiggle_mm"][n]} mm (height only {out["mean_height_wiggle_mm"][n]})',
                  edgecolor='white', lw=1)
    ax[2].set_xticks(x, [r.split('_')[1] for r in runs])
    ax[2].set_xlabel('held-out run (time of day)')
    ax[2].set_ylabel('gripper wiggle, RMS (mm)')
    ax[2].set_title('C. Wiggle size per held-out run', loc='left')
    ax[2].set_ylim(0, 1.15 if len(shown) < 4 else 1.4)
    ax[2].legend(frameon=False, fontsize=8, loc='upper left')
    ax[2].grid(axis='y', color='#e5e5e5', lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print('wrote', path)


if __name__ == '__main__':
    main()
