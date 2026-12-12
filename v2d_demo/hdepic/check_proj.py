import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import *
H = sys.argv[1]
params, T_dc, tc = load_rgb_calib(H + '/data/slam1/calib_head.jsonl')
traj = Traj(H + '/data/slam1/traj_win.csv')
mp4, dev = load_time_map(H + '/data/P02-20240209-194141_mp4_to_vrs_time_ns.csv')
hands = load_hands(H + '/data/hand/mps_P02-20240209-194141_vrs/hand_tracking/wrist_and_palm_poses.csv')
T_cd = np.linalg.inv(T_dc)
tiles = []
for k in (60, 90, 100, 110, 120, 680, 700, 720):
    fi = 5970 + k
    t_us = dev[fi] / 1e3
    j = int(np.argmin(abs(hands['t'] - t_us)))
    im = cv2.imread(f'{H}/frames/p02/f{k:04d}.jpg')
    cols = {'cw': (0, 255, 0), 'ccw': (0, 0, 255), 'none': (255, 0, 0)}
    for side in ('left', 'right'):
        if hands[side + '_conf'][j] <= 0: continue
        for part in ('wrist', 'palm'):
            Pd = hands[f'{side}_{part}'][j]
            Pc = (T_cd @ np.r_[Pd, 1])[:3]
            for sname, (sc, off) in SCALES.items():
                cam = Fisheye624(params, sc, off)
                raw = cam.project(Pc[None])
                for rot, col in cols.items():
                    m = raw_to_mp4(raw, rot)[0]
                    if np.all(np.isfinite(m)):
                        cv2.circle(im, tuple(int(x) for x in m), 18 if part == 'palm' else 10, col, 4 if sname == 'half_crop16' else 2)
                        if part == 'palm': cv2.putText(im, side[0].upper(), tuple(int(x) + 20 for x in m), 0, 1.5, col, 3)
    cv2.putText(im, f'{k} dt_hand={abs(hands["t"][j]-t_us)/1e3:.0f}ms', (20, 60), 0, 1.6, (0, 255, 255), 3)
    tiles.append(cv2.resize(im, (470, 470)))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 8, 4)]
cv2.imwrite(H + '/out/check_proj.jpg', np.vstack(rows))
print('calib t', tc)
