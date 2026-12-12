"""Plate 3-D track from SAM 2 masks + Aria SLAM camera poses (+ MPS palm for a check). No depth sensor.

1. Rest position: after the hand lets go the plate stands still in the rack. Its mask-centroid rays from many frames
   (the head moves, so the views differ) are intersected in least squares -> rest centre C_rest.
2. Plate diameter D: in those rest frames, D = 2 d tan(theta/2) with d = |C_rest - camera| and theta the largest
   angle between two rays through the mask outline (a disc's outline always spans its full diameter, whatever its
   tilt). Median over frames.
3. Moving frames: distance d(t) = D / (2 tan(theta(t)/2)) and centre C(t) = camera(t) + d(t) * ray(mask centroid).
   Outline points are put at the same distance to get a rough lowest point (bottom edge) of the plate.
Check: the left palm (MPS, metric, independent of all this) should stay a roughly constant distance from C(t)
while the hand carries the plate.

Usage: python plate3d.py HDEPIC_DIR MASKS.npz REST_FIRST REST_LAST OUT.json
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ariageo import (SCALES, Fisheye624, Traj, load_hands, load_rgb_calib, load_time_map, mp4_to_raw)

H, npz, r0, r1, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
F0 = 5970                      # frame 0 of frames/p02 is mp4 frame 5970 (199.000 s)
traj = Traj(H + '/data/slam1/traj_win.csv')
mp4, dev = load_time_map(H + '/data/P02-20240209-194141_mp4_to_vrs_time_ns.csv')
hands = load_hands(H + '/data/hand/mps_P02-20240209-194141_vrs/hand_tracking/wrist_and_palm_poses.csv')
z = np.load(npz)
fr = z['frames']
M = np.unpackbits(z['masks'], axis=-1)[..., :int(z['W'])].astype(bool)
calib = {}


def cam_at(k):
    t_us = dev[F0 + k] / 1e3
    key = int(t_us // 1e6)
    if key not in calib:
        p, T_dc, _ = load_rgb_calib(H + '/data/slam1/calib_win.jsonl', t_us)
        calib[key] = (Fisheye624(p, *SCALES['ratio']), T_dc)
    cam, T_dc = calib[key]
    T, _ = traj.T_world_device(t_us)
    return cam, T @ T_dc, t_us


def outline(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    return c[:, 0, :].astype(float), cv2.contourArea(c)


def frame_rays(k, i):
    cam, Twc, t_us = cam_at(k)
    o = outline(M[i])
    if o is None or o[1] < 300:
        return None
    pts, area = o
    ys, xs = np.nonzero(M[i])
    cen = np.array([[xs.mean(), ys.mean()]])
    hull = cv2.convexHull(pts.astype(np.float32))[:, 0, :].astype(float)
    R = Twc[:3, :3]
    rc = cam.unproject(mp4_to_raw(cen, 'cw'))[0] @ R.T
    rh = cam.unproject(mp4_to_raw(hull, 'cw')) @ R.T
    ro = cam.unproject(mp4_to_raw(pts[::4], 'cw')) @ R.T
    cosm = np.clip(rh @ rh.T, -1, 1)
    theta = float(np.arccos(cosm.min()))
    # the outline touches the image border or the vignette: the plate is cut off, its size is not usable
    edge = bool((np.hypot(pts[:, 0] - 704, pts[:, 1] - 704) > 650).any())
    return dict(k=int(k), t_us=float(t_us), o=Twc[:3, 3], rc=rc, ro=ro, theta=theta, area=float(area), cut=edge)


def palm(t_us, side='left'):
    j = int(np.argmin(abs(hands['t'] - t_us)))
    if hands[side + '_conf'][j] <= 0 or abs(hands['t'][j] - t_us) > 55e3:
        return None
    T, _ = traj.T_world_device(hands['t'][j])
    return (T @ np.r_[hands[side + '_palm'][j], 1])[:3]


rows = [frame_rays(k, i) for i, k in enumerate(fr)]
rows = [r for r in rows if r is not None]
rest = [r for r in rows if r0 <= r['k'] <= r1 and not r['cut']]
# least-squares intersection of the rest rays
A = np.zeros((3, 3)); b = np.zeros(3)
for r in rest:
    P = np.eye(3) - np.outer(r['rc'], r['rc'])
    A += P; b += P @ r['o']
C_rest = np.linalg.solve(A, b)
miss = [float(np.linalg.norm((np.eye(3) - np.outer(r['rc'], r['rc'])) @ (C_rest - r['o']))) for r in rest]
D_each = [2 * np.linalg.norm(C_rest - r['o']) * np.tan(r['theta'] / 2) for r in rest]
D = float(np.median(D_each))
track = []
for r in rows:
    d = D / (2 * np.tan(r['theta'] / 2))
    C = r['o'] + d * r['rc']
    lo = float((r['o'] + d * r['ro'])[:, 2].min())
    p = palm(r['t_us'])
    track.append(dict(k=r['k'], t=round(199 + r['k'] / 30, 4), t_us=r['t_us'], C=C.round(4).tolist(), dist_cam=round(d, 4),
                      bottom_z=round(lo, 4), cut=r['cut'], area=r['area'],
                      palm=None if p is None else p.round(4).tolist(),
                      palm_to_C=None if p is None else round(float(np.linalg.norm(p - C)), 4)))
res = dict(source='HD-EPIC P02-20240209-194141 (CC BY-NC 4.0); masks ' + os.path.basename(npz),
           world='Aria multi-SLAM world, z up (gravity -z), metres',
           rest_frames=[r0, r1], n_rest_views=len(rest), C_rest=C_rest.round(4).tolist(),
           rest_ray_miss_m=dict(median=round(float(np.median(miss)), 4), max=round(float(np.max(miss)), 4)),
           plate_diameter_m=dict(median=round(D, 4), p10=round(float(np.percentile(D_each, 10)), 4),
                                 p90=round(float(np.percentile(D_each, 90)), 4)),
           track=track)
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'track'}, indent=1))
