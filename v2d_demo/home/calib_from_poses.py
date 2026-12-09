"""Camera calibration from arm poses instead of table markers (an alternative to step 3).

Input: a JSON file of arm poses (LeRobot degrees, as `RawArm.read` / LeRobot report them) and, for each, the pixel
where the fixed jaw's fingertip appears in the webcam image. The fingertips are in mid-air, at different heights,
which pins the camera down better than points on the table, so no lens calibration is needed: the focal length is
fitted along with the camera pose (principal point at the image centre, no distortion).

It also writes the joint map for an arm calibrated with LeRobot whose degrees match the model directly (LeRobot's
zero = the model's zero, same directions), which is what an SO-101 calibrated with `lerobot-calibrate` against
`so101_new_calib` gives: sign +1 and zero 0 for the five arm joints. The gripper's 0-100 % is mapped onto the
model's jaw angle through the tick where the real jaws touch.

    python -m home.calib_from_poses --clicks home_calib/pose_clicks.json --robot-id my_follower
"""
import argparse
import json
import os

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

from .rig import JAW_RANGE, MOTORS, JointMap, Kin
from .vision import CamModel

LEROBOT_CAL = os.path.expanduser('~/.cache/huggingface/lerobot/calibration/robots/so_follower/{}.json')


def identity_map(kin, robot_id, contact_tick=None):
    """Joint map with sign +1 / zero 0, and the gripper mapped through the tick where the jaws touch.
    contact_tick: raw servo position where the real jaws meet (default: 25 ticks above the calibrated minimum)."""
    cal = json.load(open(LEROBOT_CAL.format(robot_id)))['gripper']
    lo, hi = cal['range_min'], cal['range_max']
    contact_tick = lo + 25 if contact_tick is None else contact_tick
    # model jaw angle where the pads would meet: extrapolate the gap table from its closed end
    q, g = kin.rb.jaw_q, kin.rb.jaw_gap
    slope = (g[5] - g[0]) / (q[5] - q[0])
    q_contact = q[0] - g[0] / slope
    rad_per_tick = 2 * np.pi / 4096
    pct = lambda qq: ((contact_tick + (qq - q_contact) / rad_per_tick) - lo) / (hi - lo) * 100
    jm = JointMap(grip_closed=round(float(pct(JAW_RANGE[0])), 2), grip_open=round(float(pct(JAW_RANGE[1])), 2),
                  notes=dict(source='identity map (LeRobot degrees = model angles); gripper through the jaw-contact tick',
                             gripper_contact_pct=round((contact_tick - lo) / (hi - lo) * 100, 2)))
    return jm


def fit(P, uv, size, f0=None):
    """Camera pose + focal length from 3D points P (m) and pixels uv."""
    W, H = size
    f0 = f0 or 0.9 * W
    K0 = np.array([[f0, 0, W / 2 - 0.5], [0, f0, H / 2 - 0.5], [0, 0, 1]])
    ok, rv, tv = cv2.solvePnP(P, uv, K0, np.zeros(5), flags=cv2.SOLVEPNP_SQPNP)

    def res(x):
        K = np.array([[np.exp(x[6]), 0, W / 2 - 0.5], [0, np.exp(x[6]), H / 2 - 0.5], [0, 0, 1]])
        return (cv2.projectPoints(P, x[:3], x[3:6], K, np.zeros(5))[0].reshape(-1, 2) - uv).ravel()
    best = None
    for f in (0.6 * W, 0.9 * W, 1.2 * W, 1.6 * W):               # a few focal-length starts: the fit is not convex
        K0[0, 0] = K0[1, 1] = f
        ok, rv, tv = cv2.solvePnP(P, uv, K0, np.zeros(5), flags=cv2.SOLVEPNP_SQPNP)
        s = least_squares(res, np.r_[rv.ravel(), tv.ravel(), np.log(f)], x_scale='jac')
        if best is None or s.cost < best.cost:
            best = s
    x = best.x
    K = np.array([[np.exp(x[6]), 0, W / 2 - 0.5], [0, np.exp(x[6]), H / 2 - 0.5], [0, 0, 1]])
    return CamModel(K=K, dist=np.zeros(5), R=cv2.Rodrigues(x[:3])[0], t=x[3:6].copy(), size=tuple(size))


# The point clicked in the image: the end of the fixed jaw seen from above. The URDF's gripper_frame point fitted
# the 2026-12-08 clicks a little better (5.5 px rms) than the kit's lowest jaw vertex (5.8 px).
CLICK_POINTS = dict(urdf=(-0.0079, -0.0002, -0.0981), kit=(-0.011, 0.0, -0.104))


def clicked_points(kin, Q, point='urdf'):
    gid = kin.m.body('gripper').id
    out = []
    for q in Q:
        kin.d.qpos[:6] = q
        mujoco.mj_kinematics(kin.m, kin.d)
        out.append(kin.d.xpos[gid] + kin.d.xmat[gid].reshape(3, 3) @ np.array(CLICK_POINTS[point]))
    return np.array(out)


def camera_from_poses(kin, jm, points, size, point='urdf'):
    Q = np.array([jm.to_q({**{f'{m}.pos': p['q_deg'][m] for m in MOTORS}, 'gripper.pos': p['q_deg']['gripper']})
                  for p in points])
    P = clicked_points(kin, Q, point)
    uv = np.array([p['uv'] for p in points], float)
    cam = fit(P, uv, size)
    rep = np.linalg.norm(cam.project(P) - uv, axis=1)
    loo = []
    for i in range(len(P)):                                   # leave each point out: predict it at its own height
        keep = np.arange(len(P)) != i
        c = fit(P[keep], uv[keep], size, cam.K[0, 0])
        loo.append(np.linalg.norm(c.on_plane(uv[i:i + 1], P[i, 2])[0, :2] - P[i, :2]))
    loo = np.array(loo)
    cam.info = dict(points=len(P), lens='focal length fitted from arm poses', focal_px=round(float(cam.K[0, 0]), 1),
                    reprojection_px_rms=round(float(np.sqrt((rep ** 2).mean())), 2),
                    reprojection_px_each=rep.round(1).tolist(),
                    leave_one_out_mm_median=round(float(np.median(loo)) * 1000, 1),
                    leave_one_out_mm_max=round(float(loo.max()) * 1000, 1),
                    camera_position_m=np.round(cam.center, 3).tolist())
    return cam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clicks', required=True, help='JSON: {"size": [W, H], "points": [{"q_deg": {...}, "uv": [u, v]}]}')
    ap.add_argument('--robot-id', default='my_follower')
    ap.add_argument('--contact-tick', type=int, default=None, help='raw gripper position where the jaws touch')
    ap.add_argument('--calib-dir', default='home_calib')
    ap.add_argument('--point', default='urdf', choices=sorted(CLICK_POINTS), help='which jaw point was clicked')
    a = ap.parse_args()
    kin = Kin()
    jm = identity_map(kin, a.robot_id, a.contact_tick)
    j = json.load(open(a.clicks))
    cam = camera_from_poses(kin, jm, j['points'], tuple(j['size']), a.point)
    os.makedirs(a.calib_dir, exist_ok=True)
    jm.save(os.path.join(a.calib_dir, 'joint_map.json'))
    cam.save(os.path.join(a.calib_dir, 'camera.json'))
    print(json.dumps(cam.info, indent=1))
    print(f'gripper: closed {jm.grip_closed} %, open {jm.grip_open} % (model jaw limits)')


if __name__ == '__main__':
    main()
