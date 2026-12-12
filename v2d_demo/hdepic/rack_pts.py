import sys, os, numpy as np, cv2, gzip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import *
H = sys.argv[1]
traj = Traj(H + '/data/slam1/traj_win.csv')
mp4, dev = load_time_map(H + '/data/P02-20240209-194141_mp4_to_vrs_time_ns.csv')
params, T_dc, _ = load_rgb_calib(H + '/data/slam1/calib_win.jsonl', dev[5970 + 120] / 1e3)
cam = Fisheye624(params, *SCALES['ratio'])
hands = load_hands(H + '/data/hand/mps_P02-20240209-194141_vrs/hand_tracking/wrist_and_palm_poses.csv')
def palm_world(k, side='left'):
    t_us = dev[5970 + k] / 1e3; j = int(np.argmin(abs(hands['t'] - t_us)))
    if hands[side + '_conf'][j] <= 0 or abs(hands['t'][j] - t_us) > 60e3: return None
    T, _ = traj.T_world_device(hands['t'][j]); return (T @ np.r_[hands[side + '_palm'][j], 1])[:3]
for k in range(90, 135, 5):
    p = palm_world(k); print(k, None if p is None else p.round(3))
ref = [palm_world(k) for k in range(100, 126)]; ref = np.nanmedian(np.array([r for r in ref if r is not None]), 0)
print('palm ref', ref.round(3))
P = []
with gzip.open(H + '/data/slam1/1__slam__semidense_points.csv.gz', 'rt') as f:
    f.readline()
    for line in f:
        s = line.split(',')
        x, y, z, ds = float(s[2]), float(s[3]), float(s[4]), float(s[6])
        if abs(x - ref[0]) < 0.6 and abs(y - ref[1]) < 0.6 and abs(z - ref[2]) < 0.6 and ds < 0.02:
            P.append((x, y, z, ds))
P = np.array(P); print('points near rack', len(P))
np.save(H + '/data/slam1/pts_near_rack.npy', P)
print('z percentiles', np.percentile(P[:, 2], [1, 10, 50, 90, 99]).round(3))
# project into a frame for a look
for k in (120, 240):
    T, _ = traj.T_world_device(dev[5970 + k] / 1e3); Tcw = np.linalg.inv(T @ T_dc)
    Pc = (Tcw[:3, :3] @ P[:, :3].T).T + Tcw[:3, 3]
    ok = Pc[:, 2] > 0.05
    uv = raw_to_mp4(cam.project(Pc[ok]), 'cw')
    im = cv2.imread(f'{H}/frames/p02/f{k:04d}.jpg')
    z = P[ok, 2]; zn = (z - np.percentile(z, 2)) / (np.ptp(np.percentile(z, [2, 98])) + 1e-9)
    for (u, v), c in zip(uv, np.clip(zn, 0, 1)):
        if np.isfinite(u): cv2.circle(im, (int(u), int(v)), 2, (int(255 * (1 - c)), 0, int(255 * c)), -1)
    cv2.imwrite(f'{H}/out/pts_{k}.jpg', cv2.resize(im, (900, 900)))
