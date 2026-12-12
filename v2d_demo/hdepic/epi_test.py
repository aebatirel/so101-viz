"""Pick the 1408 rescaling, image rotation and time offset by the epipolar residual of ORB matches on static scene
between frame pairs with known SLAM poses (median over matches is robust to the moving hands/plate)."""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import *
H = sys.argv[1]
traj = Traj(H + '/data/slam1/traj_win.csv')
mp4, dev = load_time_map(H + '/data/P02-20240209-194141_mp4_to_vrs_time_ns.csv')
params, T_dc, _ = load_rgb_calib(H + '/data/slam1/calib_win.jsonl', dev[5970 + 300] / 1e3)
orb = cv2.ORB_create(3000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
def feats(k):
    im = cv2.imread(f'{H}/frames/p02/f{k:04d}.jpg', 0)
    mask = np.zeros_like(im); cv2.circle(mask, (704, 704), 640, 255, -1)
    return orb.detectAndCompute(im, mask)
pairs = [(k, k + 5) for k in range(0, 770, 37)]
res = {}
for a, b in pairs:
    ka, da = feats(a); kb, db = feats(b)
    m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
    ua = np.array([ka[x.queryIdx].pt for x in m]); ub = np.array([kb[x.trainIdx].pt for x in m])
    for dt_frames in (-1, 0, 1):
        Ta, _ = traj.T_world_device(dev[5970 + a + dt_frames] / 1e3); Tb, _ = traj.T_world_device(dev[5970 + b + dt_frames] / 1e3)
        Twa, Twb = Ta @ T_dc, Tb @ T_dc
        Tba = np.linalg.inv(Twb) @ Twa; R, t = Tba[:3, :3], Tba[:3, 3]
        if np.linalg.norm(t) < 0.01: continue
        for sname, (sc, off) in SCALES.items():
            cam = Fisheye624(params, sc, off)
            for rot in ('cw', 'ccw'):
                ra = cam.unproject(mp4_to_raw(ua, rot)); rb = cam.unproject(mp4_to_raw(ub, rot))
                n = np.cross(t[None], ra @ R.T); n /= np.linalg.norm(n, axis=1, keepdims=True)
                e = np.degrees(np.arcsin(np.abs((n * rb).sum(1))))
                res.setdefault((sname, rot, dt_frames), []).append(np.median(e))
for k, v in sorted(res.items(), key=lambda kv: np.median(kv[1])):
    print(k, 'median over pairs of median epipolar error (deg) %.3f' % np.median(v), 'pairs', len(v))
