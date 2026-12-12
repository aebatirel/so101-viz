"""Reference numbers for 'plate into rack' from one HD-EPIC placement (plate3d.py output + MPS palm).

Plate centre C(t):
  - frames where the mask shows the whole plate (not cut by the image edge, mask area >= AREA_MIN px, and the
    size-based distance agrees with the frame before within 10 cm): C from the mask (plate3d.py);
  - frames where the hand covers the plate during the insertion: C = palm(t) + offset, the offset being the median
    of C - palm over the last OFFSET_N good frames before it (the plate is already upright and held the same way);
  - from set-down on: the triangulated rest centre.
Palm: MPS left palm (10 Hz), linearly interpolated between valid samples no more than 0.25 s apart.

Events (same definitions as extract_rack.py for the V2D episodes, where they can be applied):
  lift       first frame the centre is 2 cm from where it started
  set_down   first frame from which the centre stays within 1.5 cm of the rest centre (5 mm in V2D; looser here
             because the hand-anchored part is noisier)
  over_spot  last frame before set_down at which the centre is >= 3 cm (horizontally) from the rest spot, plus one
  release    first frame after set_down at which the palm is 3 cm further from the rest centre than at set_down
Numbers: hover_above_rest_m (centre height above rest at over_spot), final_descent_s, final_descent_speed_mps,
carry_s, peak_speed_mps (3-frame smoothed), release_wait_s.

Usage: python plate_ref.py HDEPIC_DIR PLATE3D.json OUT.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import Traj, load_hands

H, inp, out = sys.argv[1], sys.argv[2], sys.argv[3]
AREA_MIN, OFFSET_N, FPS = 10000, 6, 30.0
d = json.load(open(inp))
tr = d['track']
C_rest = np.array(d['C_rest'])
traj = Traj(H + '/data/slam1/traj_win.csv')
hands = load_hands(H + '/data/hand/mps_P02-20240209-194141_vrs/hand_tracking/wrist_and_palm_poses.csv')
ok = hands['left_conf'] > 0
pt = hands['t'][ok].astype(float)
pw = np.array([(traj.T_world_device(t)[0] @ np.r_[p, 1])[:3] if traj.T_world_device(t)[1] < 2000 else [np.nan] * 3
               for t, p in zip(hands['t'][ok], hands['left_palm'][ok])])


def palm(t_us):
    i = np.searchsorted(pt, t_us)
    if i == 0 or i >= len(pt) or pt[i] - pt[i - 1] > 0.25e6:
        j = int(np.argmin(abs(pt - t_us)))
        return pw[j] if abs(pt[j] - t_us) < 0.05e6 else None
    a = (t_us - pt[i - 1]) / (pt[i] - pt[i - 1])
    return (1 - a) * pw[i - 1] + a * pw[i]


k = np.array([r['k'] for r in tr])
t = np.array([r['t'] for r in tr])
Cm = np.array([r['C'] for r in tr])
good = np.array([(not r['cut']) and r['area'] >= AREA_MIN for r in tr])
for i in range(1, len(tr)):                       # sudden jumps in size-based distance = the outline lost a part
    if good[i] and abs(tr[i]['dist_cam'] - tr[i - 1]['dist_cam']) > 0.10:
        good[i] = False
P = [palm(r['t_us']) for r in tr]
# rest: from the first good frame within 1.5 cm of the rest centre after the last bad stretch
near = np.linalg.norm(Cm - C_rest, axis=1) < 0.015
C = Cm.copy()
src = np.array(['mask' if g else 'none' for g in good], dtype=object)
# hand-anchored stretch: bad frames between the carry and the rest
last_good = None
for i in range(len(tr)):
    if good[i] and not near[i]:
        last_good = i
        continue
    if good[i] and near[i]:
        continue
    if last_good is None or P[i] is None:
        continue
    ref = [j for j in range(max(0, last_good - OFFSET_N + 1), last_good + 1) if good[j] and P[j] is not None]
    if not ref:
        continue
    off = np.median([Cm[j] - P[j] for j in ref], axis=0)
    C[i] = P[i] + off
    src[i] = 'palm+offset'
use = src != 'none'
C, t, k, src_u = C[use], t[use], k[use], src[use]
P = [p for p, u in zip(P, use) if u]
rise = C[:, 2] - C_rest[2]
hor = np.linalg.norm(C[:, :2] - C_rest[:2], axis=1)
dist = np.linalg.norm(C - C_rest, axis=1)
first = lambda m, s=0: next((i for i in range(s, len(m)) if m[i]), None)
lift = first(np.linalg.norm(C - C[0], axis=1) > 0.02)
settle = next(i for i in range(len(C)) if (dist[i:] < 0.015).all())
far = np.nonzero(hor[:settle] >= 0.03)[0]
over = int(far[-1] + 1)
pd = [np.linalg.norm(p - C_rest) if p is not None else np.nan for p in P]
d0 = np.nanmedian(pd[max(0, settle - 2):settle + 1])
release = first([np.isfinite(x) and x > d0 + 0.03 for x in pd], settle)
v = np.r_[0, np.linalg.norm(np.diff(C, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]
vs = np.convolve(v, np.ones(3) / 3, mode='same')
seg = slice(lift, settle)
r3 = lambda x: None if x is None else round(float(x), 3)
res = dict(
    source=d['source'], plate_diameter_m=d['plate_diameter_m'], C_rest=d['C_rest'], rest_ray_miss_m=d['rest_ray_miss_m'],
    frames=dict(lift=int(k[lift]), over_spot=int(k[over]), set_down=int(k[settle]),
                release=None if release is None else int(k[release])),
    times_s=dict(lift=r3(t[lift]), over_spot=r3(t[over]), set_down=r3(t[settle]),
                 release=None if release is None else r3(t[release])),
    carry_s=r3(t[settle] - t[lift]),
    peak_speed_mps=r3(vs[seg].max()),
    peak_above_rest_m=r3(rise[seg].max()),
    hover_above_rest_m=r3(rise[over]),
    final_descent_s=r3(t[settle] - t[over]),
    final_descent_speed_mps=r3(rise[over] / max(t[settle] - t[over], 1e-3)),
    release_wait_s=None if release is None else r3(t[release] - t[settle]),
    sources_used={s: int((src_u == s).sum()) for s in set(src_u)},
    path=[dict(k=int(a), t=r3(b), C=[round(float(x), 4) for x in c], rise=r3(e), hor=r3(f), src=g)
          for a, b, c, e, f, g in zip(k, t, C, rise, hor, src_u)],
)
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({x: y for x, y in res.items() if x != 'path'}, indent=1))
for p in res['path']:
    if res['frames']['lift'] - 2 <= p['k'] <= res['frames']['set_down'] + 6:
        print(p['k'], p['t'], p['C'], 'rise', p['rise'], 'hor', p['hor'], p['src'])
