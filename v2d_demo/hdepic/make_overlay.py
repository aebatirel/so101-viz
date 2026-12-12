"""Overlay video for one HD-EPIC plate placement: SAM 2 mask outline, MPS left palm, and a side panel with the plate
centre's height above its rest spot (from plate3d.py) and the palm's, against time.

Usage: python make_overlay.py HDEPIC_DIR MASKS.npz PLATE3D.json FIRST LAST TITLE OUT.mp4 [SLOWDOWN] [VALID e.g. 67-67,80-94]
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import SCALES, Fisheye624, Traj, load_hands, load_rgb_calib, load_time_map, raw_to_mp4

H, npz, p3, a, b, title, out = sys.argv[1:8]
a, b = int(a), int(b)
slow = float(sys.argv[8]) if len(sys.argv) > 8 else 2.0
F0 = 5970
z = np.load(npz)
fr = list(z['frames'])
M = np.unpackbits(z['masks'], axis=-1)[..., :int(z['W'])].astype(bool)
d = json.load(open(p3))
C_rest = np.array(d['C_rest'])
tr = {r['k']: r for r in d['track']}
traj = Traj(H + '/data/slam1/traj_win.csv')
mp4, dev = load_time_map(H + '/data/P02-20240209-194141_mp4_to_vrs_time_ns.csv')
hands = load_hands(H + '/data/hand/mps_P02-20240209-194141_vrs/hand_tracking/wrist_and_palm_poses.csv')
params, T_dc, _ = load_rgb_calib(H + '/data/slam1/calib_win.jsonl', dev[F0 + (a + b) // 2] / 1e3)
cam = Fisheye624(params, *SCALES['ratio'])


def palm_at(t_us):
    j = int(np.argmin(abs(hands['t'] - t_us)))
    if hands['left_conf'][j] <= 0 or abs(hands['t'][j] - t_us) > 55e3:
        return None
    T, _ = traj.T_world_device(hands['t'][j])
    return (T @ np.r_[hands['left_palm'][j], 1])[:3]


ks = list(range(a, b + 1))
t = np.array([199 + k / 30 for k in ks])
palms = [palm_at(dev[F0 + k] / 1e3) for k in ks]
# The plate centre is shown only where its outline is whole: not cut by the lens edge, big enough, and inside the
# frame ranges given as VALID (chosen by looking at the masks: outside them the hand covers part of the plate, the
# outline shrinks, the size-based distance grows and the centre comes out too low).
valid = set()
if len(sys.argv) > 9:
    for part in sys.argv[9].split(','):
        lo_, hi_ = map(int, part.split('-'))
        valid |= set(range(lo_, hi_ + 1))
def shown(k, p):
    return k in tr and not tr[k]['cut'] and tr[k]['area'] >= 10000 and (not valid or k in valid)
plate_h = np.array([tr[k]['C'][2] - C_rest[2] if shown(k, p) else np.nan for k, p in zip(ks, palms)])
print('frames with the plate centre shown:', int(np.isfinite(plate_h).sum()), 'of', len(ks))
palm_h = np.array([p[2] - C_rest[2] if p is not None else np.nan for p in palms])
PW, PH = 560, 704
lo, hi = -0.15, 0.45


def panel(i):
    im = np.full((PH, PW, 3), 250, np.uint8)
    x0, x1, y0, y1 = 60, PW - 20, 120, 520
    X = lambda tt: int(x0 + (tt - t[0]) / (t[-1] - t[0]) * (x1 - x0))
    Y = lambda h: int(y1 - (h - lo) / (hi - lo) * (y1 - y0))
    for h in np.arange(-0.1, 0.45, 0.1):
        cv2.line(im, (x0, Y(h)), (x1, Y(h)), (220, 220, 220), 1)
        cv2.putText(im, f'{h*100:+.0f}', (10, Y(h) + 5), 0, 0.45, (90, 90, 90), 1)
    cv2.line(im, (x0, Y(0)), (x1, Y(0)), (60, 160, 60), 2)
    cv2.putText(im, 'rest height (plate standing in the rack)', (x0 + 4, Y(0) - 6), 0, 0.42, (60, 140, 60), 1)
    for series, col in ((palm_h, (200, 140, 0)), (plate_h, (40, 40, 220))):
        for j in range(1, i + 1):
            if np.isfinite(series[j]) and not (lo <= series[j] <= hi):
                continue
            if np.isfinite(series[j]) and np.isfinite(series[j - 1]):
                cv2.line(im, (X(t[j - 1]), Y(series[j - 1])), (X(t[j]), Y(series[j])), col, 2)
            elif np.isfinite(series[j]):
                cv2.circle(im, (X(t[j]), Y(series[j])), 2, col, -1)
    cv2.line(im, (X(t[i]), y0), (X(t[i]), y1), (0, 0, 0), 1)
    cv2.putText(im, 'height above rest spot (cm)', (10, 100), 0, 0.55, (0, 0, 0), 1)
    cv2.putText(im, 'plate centre (mask + camera pose)', (x0, 555), 0, 0.5, (40, 40, 220), 2)
    cv2.putText(im, 'left palm (Aria hand tracking)', (x0, 580), 0, 0.5, (200, 140, 0), 2)
    cv2.putText(im, 'plate centre shown only where its outline is whole;', (x0, 605), 0, 0.42, (90, 90, 90), 1)
    cv2.putText(im, 'gaps: the hand covers it or the lens edge cuts it', (x0, 625), 0, 0.42, (90, 90, 90), 1)
    cv2.putText(im, f't = {t[i]:.2f} s', (x0, 665), 0, 0.6, (0, 0, 0), 2)
    cv2.putText(im, title, (10, 30), 0, 0.6, (0, 0, 0), 2)
    cv2.putText(im, f'plate diameter {d["plate_diameter_m"]["median"]*100:.1f} cm (measured)', (10, 60), 0, 0.5, (0, 0, 0), 1)
    return im


tmp = out + '.frames'
os.makedirs(tmp, exist_ok=True)
for i, k in enumerate(ks):
    im = cv2.imread(f'{H}/frames/p02/f{k:04d}.jpg')
    if k in fr:
        m = M[fr.index(k)]
        if m.any():
            ov = im.copy()
            ov[m] = (0.55 * ov[m] + np.array([0, 0, 115])).astype(np.uint8)
            im = ov
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cs, -1, (40, 40, 255), 5)
    p = palms[i]
    if p is not None:
        T, _ = traj.T_world_device(dev[F0 + k] / 1e3)
        Pc = np.linalg.inv(T @ T_dc) @ np.r_[p, 1]
        uv = raw_to_mp4(cam.project(Pc[None, :3]), 'cw')[0]
        if np.all(np.isfinite(uv)):
            cv2.circle(im, (int(uv[0]), int(uv[1])), 22, (255, 190, 0), 6)
    im = cv2.resize(im, (704, 704), interpolation=cv2.INTER_AREA)
    cv2.putText(im, 'HD-EPIC P02 (Univ. of Bristol, CC BY-NC 4.0)', (10, 690), 0, 0.5, (255, 255, 255), 1)
    cv2.imwrite(f'{tmp}/o{i:04d}.png', np.hstack([im, panel(i)]))
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(30 / slow), '-i', f'{tmp}/o%04d.png', '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p', '-crf', '22', out], check=True)
print('wrote', out)
