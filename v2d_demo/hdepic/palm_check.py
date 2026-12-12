"""Is the grip rigid from the carry to set-down? Compare the mask-based centre with palm + (rest - palm at release)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import Traj, load_hands
H, inp = sys.argv[1], sys.argv[2]
d = json.load(open(inp)); C_rest = np.array(d['C_rest'])
traj = Traj(H + '/data/slam1/traj_win.csv')
hd = load_hands(H + '/data/hand/mps_P02-20240209-194141_vrs/hand_tracking/wrist_and_palm_poses.csv')
tr = {r['k']: r for r in d['track']}
t0 = 199e6  # not used
rows = []
for i, t in enumerate(hd['t']):
    if hd['left_conf'][i] <= 0: continue
    T, dt = traj.T_world_device(t)
    if dt > 2000: continue
    p = (T @ np.r_[hd['left_palm'][i], 1])[:3]
    rows.append((t, p))
ts = np.array([r[0] for r in rows]); ps = np.array([r[1] for r in rows])
# mp4 frame k of frames/p02 <-> device time: use the plate3d t_us
for k in sorted(tr):
    if not (60 <= k <= 140): continue
    j = int(np.argmin(abs(ts - tr[k]['t_us'])))
    if abs(ts[j] - tr[k]['t_us']) > 17e3: continue   # only frames that coincide with a palm sample
    print(k, round(tr[k]['t'], 3), 'palm', ps[j].round(3), 'C_mask', np.round(tr[k]['C'], 3), 'C-palm', (np.array(tr[k]['C']) - ps[j]).round(3),
          'area', int(tr[k]['area']), 'cut', tr[k]['cut'], 'rest-palm', (C_rest - ps[j]).round(3))
