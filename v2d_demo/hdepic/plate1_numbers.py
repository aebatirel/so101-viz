"""Reference numbers from HD-EPIC P02-20240209-194141 plate 1 (3:20-3:23), with brackets where the data cannot pin
them down. Inputs: plate3d.py output (mask + SLAM poses) and the MPS left palm (10 Hz). No depth sensor, no mocap.

Frame windows (chosen by looking at the SAM 2 masks, see README):
  VALID   67, 80-94   the plate's outline is whole (not covered by the hand, not cut by the lens edge)
  REST    128-137     the plate stands in the rack, the hand has left (rest centre triangulated from these)
From frame ~95 to 127 the hand covers the top of the plate while pushing it into the slot; the size-based distance
is then biased (the centre comes out too low) and the hand changes its grip, so the plate's height there is only
bracketed:
  low  = mask-based value at the last VALID frame (biased low if anything);
  high = palm(t) + (rest centre - palm at set-down), i.e. assuming the final grip already held at that frame.
Usage: python plate1_numbers.py HDEPIC_DIR PLATE3D.json SKILL_RACK.json OUT.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import Traj, load_hands

H, p3, sk, out = sys.argv[1:5]
VALID = [67] + list(range(80, 95))
d = json.load(open(p3))
tr = {r['k']: r for r in d['track']}
C_rest = np.array(d['C_rest'])
D = d['plate_diameter_m']['median']
traj = Traj(H + '/data/slam1/traj_win.csv')
hd = load_hands(H + '/data/hand/mps_P02-20240209-194141_vrs/hand_tracking/wrist_and_palm_poses.csv')
t0_us = tr[min(tr)]['t_us'] - (tr[min(tr)]['t'] - 199) * 1e6        # device time of mp4 199.000 s
pal = []
for i, t in enumerate(hd['t']):
    if hd['left_conf'][i] <= 0 or not (t0_us + 0.5e6 < t < t0_us + 6e6):
        continue
    T, dt = traj.T_world_device(t)
    if dt < 2000:
        pal.append((199 + (t - t0_us) / 1e6, (T @ np.r_[hd['left_palm'][i], 1])[:3]))
pt = np.array([p[0] for p in pal]); pw = np.array([p[1] for p in pal])
# plate centre on VALID frames
kv = [k for k in VALID if k in tr and not tr[k]['cut']]
tv = np.array([tr[k]['t'] for k in kv]); Cv = np.array([tr[k]['C'] for k in kv])
rise_v = Cv[:, 2] - C_rest[2]
hor_v = np.linalg.norm(Cv[:, :2] - C_rest[:2], axis=1)
# speed: frames 80-94 are consecutive
c = Cv[1:]; tc = tv[1:]
v = np.linalg.norm(np.diff(c, axis=0), axis=1) / np.diff(tc)
v3 = np.convolve(v, np.ones(3) / 3, mode='valid')
# palm events
base = np.median(pw[(pt > 200.5) & (pt < 201.0), 2])
lift_t = float(pt[np.argmax((pt > 201.0) & (pw[:, 2] > base + 0.02))])
# set-down: the palm stops descending (moves < 5 mm in height between samples) once it is within 15 cm of the rest
near = np.linalg.norm(pw - C_rest, axis=1) < 0.15
idx = [i for i in range(1, len(pt)) if near[i] and pt[i] > 202.5 and abs(pw[i, 2] - pw[i - 1, 2]) < 0.005]
sd = idx[0] - 1                                               # last sample before the still stretch
setdown_t = float(pt[sd])
# release: the palm is 3 cm from where it was at set-down
rel = next(i for i in range(sd, len(pt)) if np.linalg.norm(pw[i] - pw[sd]) > 0.03)
release_t = float(pt[rel]); release_lo = float(pt[rel - 1])
end_off = C_rest - pw[sd]
# over the spot: the last VALID frame (plate centre within 5 cm horizontally)
iover = int(np.argmax(hor_v < 0.05))
over_t = float(tv[iover])
jp = int(np.argmin(abs(pt - over_t)))
hover_lo = float(rise_v[iover])
hover_hi = float(pw[jp, 2] + end_off[2] - C_rest[2])
desc_s = setdown_t - over_t
v2d = json.load(open(sk))
S = v2d['summary']
r3 = lambda x: round(float(x), 3)
res = dict(
    source='HD-EPIC (Perrett et al., CVPR 2025), video P02-20240209-194141, 3:20-3:24; licence CC BY-NC 4.0 '
           '(non-commercial). Aria RGB mp4 + Aria MPS SLAM poses, online calibration and hand tracking from the '
           'dataset; plate masks from SAM 2.1 hiera-tiny with one box prompt typed after viewing frame 80.',
    method='plate3d.py: rest centre = least-squares intersection of mask-centroid rays over 6 rest frames; diameter '
           'from the outline angular span at the rest distance; moving frames: distance from the measured diameter.',
    plate_diameter_m=d['plate_diameter_m'], rest_centre_world_m=d['C_rest'], rest_ray_miss_m=d['rest_ray_miss_m'],
    times_s=dict(lift_palm=r3(lift_t), over_spot=r3(over_t), set_down=r3(setdown_t),
                 release_between=[r3(release_lo), r3(release_t)]),
    carry_s=r3(setdown_t - lift_t),
    peak_centre_above_rest_m=r3(rise_v.max()), peak_centre_above_rest_over_D=r3(rise_v.max() / D),
    peak_palm_above_rest_m=r3((pw[:, 2] - C_rest[2]).max()),
    peak_speed_mps=r3(v3.max()),
    hover_above_rest_m=dict(low=r3(hover_lo), high=r3(hover_hi)),
    final_descent_s=r3(desc_s),
    final_descent_speed_mps=dict(low=r3(hover_lo / desc_s), high=r3(hover_hi / desc_s)),
    palm_descent_speed_mps=r3((pw[jp, 2] - pw[sd, 2]) / max(pt[sd] - pt[jp], 1e-3)),
    release_wait_s=dict(low=r3(release_lo - setdown_t), high=r3(release_t - setdown_t)),
    grip_offset_carry_m=np.median([np.array(tr[k]['C']) - pw[int(np.argmin(abs(pt - tr[k]['t'])))] for k in kv
                                   if np.min(abs(pt - tr[k]['t'])) < 0.02], axis=0).round(3).tolist(),
    grip_offset_set_down_m=end_off.round(3).tolist(),
    not_measured=['rack top height (the SLAM points show the rack, other plates and utensils merged; not separated)',
                  'clearance over the rack top at entry / at the hover (needs the rack top)',
                  'turn timing (needs the plate orientation; not estimated)'],
    v2d_for_comparison=dict(
        note='skill_rack.json (V2D track 3 episodes 27, 12, 13: pot and cup, our pipeline)',
        release_wait_s=S['release_wait_s'], carry_s=S['carry_s'], peak_speed_mps=S['peak_speed_mps'],
        hover_above_rest_m=S.get('hover_above_rest_m'), final_descent_speed_mps_used=v2d['main']['final_descent_speed_mps'],
        release_wait_s_used=v2d['main']['release_wait_s']),
    plate2='P02 3:41-3:43: tracked in 2-D (SAM 2) through the lift and the insertion, but the arm covers the plate '
           'during the insertion, MPS has no hand at 3:42.3-3:43.0, and the clip has no clear view of it at rest: '
           'no 3-D numbers.',
)
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
