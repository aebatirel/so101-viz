"""End-to-end test of the home kit on the simulated rig (no hardware): the same procedures and code as the step
scripts, with a scripted person doing the hand steps.

Each trial draws a new rig: hidden joint offsets (about 4 deg) and direction flips, a webcam at a random place with
an unknown focal length, a cylinder or box of random size and colour at a random spot, a random place target.
It then runs step 1 (joint map), step 3 (camera from 8 marker touches, zeros refined), step 4 (teach and detect)
and step 5 (plan, execute through the LeRobot-style interface at 30 Hz, half speed), and scores the result.

Scoring reads the object's true pose; nothing in the pipeline does. Diagnostics:
  det_err_mm        effective error of the detected position: where the arm's fingertip really goes when it is
                    sent to the detected position (believed kinematics + believed camera), versus the true object
  det_err_oracle_mm the same detector with the true camera and joint map: the detector's own error
  success           object upright and its centre within 2 cm of the place target

Usage:  MUJOCO_GL=egl python -m home.test_in_sim --trials 50 [--lens true|estimated] [--out results/home_sim]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.executor import Abort, Executor, execute  # noqa: E402
from home.planner import plan_pick_place  # noqa: E402
from home.procedures import (calibrate_camera_and_zeros, collect_touches, measure_joint_map,  # noqa: E402
                             teach_object)
from home.simrig import SimRig  # noqa: E402
from home.vision import CamModel, detect, draw_axes, draw_detection  # noqa: E402
from sim.control import topdown_R  # noqa: E402


def effective_error(rig, jm, xy, z):
    """Send the fingertip to (xy, z) with the believed kinematics; where does it really go? (diagnostic)"""
    tk = rig.user.tip_kin
    q, _, _ = tk.rb.ik(np.r_[xy, z], topdown_R(0.0), np.r_[-np.arctan2(xy[1], xy[0]), -0.2, 0.8, 1.0, 0, 0],
                       iters=200)
    q_true = rig.truth.to_q(jm.to_action(q))
    return rig.kin.tip(q_true)


CAMERAS = dict(
    webcam={},                                                     # random 1280x720 webcam, 35-60 cm away
    kinect1=dict(width=640, height=480, cam_fovy=48.6),            # Kinect v1 colour camera, same placement
    kinect1_far=dict(width=640, height=480, cam_fovy=48.6,         # ... far enough for its depth (>= ~0.75 m)
                     cam_dist=(0.55, 0.75), cam_up=(0.5, 0.65)),
    narrow=dict(cam_fovy=30.0, cam_dist=(0.55, 0.8), cam_up=(0.45, 0.7)),  # fixed-focus ~55 deg diagonal webcam
)
# friction: coefficient for all the object's contacts (jaws and table); None is the original model (jaws at 1.0).
# Printed PLA on PLA jaws: static coefficient 0.12-0.38 depending on the filament direction (published tests).
OBJECTS = dict(
    random={},                                                          # as in the final run
    random_mu=dict(friction=(0.6, 1.0)),
    random_pla=dict(friction=(0.15, 0.4)),
    printed_pla=dict(objects='printed', friction=(0.15, 0.4)),          # home.printables, smooth PLA on PLA jaws
    printed_grip=dict(objects='printed', friction=(0.6, 1.0)),          # ... with grip tape on the jaws
)


def trial(seed, lens_mode='estimated', n_markers=8, speed=0.5, save_dir=None, arm_factory=None, camera='webcam',
          objects='random', servo=None):
    """One full run on a new simulated rig. `arm_factory(rig)` may wrap the simulated arm (test_lerobot.py puts
    LeRobot's own SO101Follower in front of it)."""
    rig = SimRig(seed, **CAMERAS[camera], **OBJECTS[objects], servo=servo)
    try:
        arm = arm_factory(rig) if arm_factory else rig.arm
        return _trial(rig, arm, seed, lens_mode, n_markers, speed, save_dir)
    finally:
        rig.close()


def _trial(rig, arm, seed, lens_mode, n_markers, speed, save_dir):
    t0 = time.time()
    quiet = lambda *a: None
    r = dict(seed=seed, shape=rig.shape, design=rig.design, mu_grip=round(rig.mu_grip, 3), colour=rig.colour_name,
             dims={k: round(v, 4) for k, v in rig.dims.items()},
             object_xy=rig.obj_xy.round(4).tolist(), place_xy=rig.place_xy.round(4).tolist(),
             cam_pos=rig.cam_pos.round(3).tolist(), fovy=round(rig.fovy, 1))
    # step 1
    jm = measure_joint_map(arm, rig.user, say=quiet)
    r['signs_ok'] = bool(np.all(np.array(jm.sign) == np.array(rig.truth.sign)))
    r['zero_err_deg_step1'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
    # step 3
    Q, uv, _ = collect_touches(arm, rig.cam, rig.user, jm, n_markers)
    lens = (rig.Ktrue, np.zeros(5), (rig.W, rig.H)) if lens_mode == 'true' else None
    jm, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (rig.W, rig.H), lens)
    r['zero_err_deg_step3'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
    r['camera'] = cam.info
    r['focal_err_pct'] = round(100 * (cam.K[0, 0] / rig.Ktrue[0, 0] - 1), 1)
    arm.torque(True)
    # step 4
    img = rig.cam.read()
    # the person measures the object with a ruler (1 mm error): the height always, all three sides of a box
    meas = {k: v + rig.rng.normal(0, 0.001) for k, v in rig.dims.items()}
    if rig.shape == 'box':
        obj, det = teach_object(img, cam, rig.user, 'box', meas['height'], meas['width'], meas['length'])
    else:
        obj, det = teach_object(img, cam, rig.user, 'cylinder', meas['height'])
    tp, _ = rig.object_pose()
    oracle = CamModel(rig.Ktrue, np.zeros(5), rig.Rcv, rig.tcv, (rig.W, rig.H))
    det_o = detect(img, oracle, obj)
    r['det_err_oracle_mm'] = None if det_o is None else round(float(np.linalg.norm(det_o['center'] - tp[:2])) * 1000, 1)
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, f'detect_{seed}.jpg'), draw_axes(draw_detection(img, det, cam), cam))
    if det is None:
        r.update(result='not_detected', success=False)
        return r
    eff = effective_error(rig, jm, det['center'], 0.0)
    r['det_err_mm'] = round(float(np.linalg.norm(eff[:2] - tp[:2])) * 1000, 1)
    r['det_width_err_mm'] = round((det['width'] - rig.dims['width']) * 1000, 1)
    r['det_iou'] = round(det['iou'], 3)
    r['det'] = {k: (np.round(np.asarray(det[k], float), 4).tolist() if k == 'center' else det[k])
                for k in ('center', 'width', 'length', 'yaw', 'shape', 'height', 'table_z')}
    r['q0'] = jm.to_q(arm.read()).round(4).tolist()
    # step 5
    q0 = jm.to_q(arm.read())
    # the place target is given as a person would: by clicking on a mark on the table in the webcam image
    uv_place = rig.project_true(np.r_[rig.place_xy, 0.0]) + rig.rng.normal(0, 1.0, 2)
    place_xy = cam.on_plane(uv_place, 0.0)[0, :2]
    tpl = time.time()
    plan = plan_pick_place(rig.kin, q0, det, place_xy)
    r['plan_s'] = round(time.time() - tpl, 2)
    r['plan_checks'] = plan.get('checks')
    if not plan['ok']:
        r.update(result='plan_failed', reason=plan['reason'], success=False)
        return r
    ex = Executor(arm, jm, rig.clock, rig.kin, speed=speed)
    try:
        res = execute(ex, plan, say=quiet)
        r['result'] = res['result']
        r['grasp'] = res
    except Abort as e:
        r.update(result='aborted', reason=str(e))
    lg, lq = np.array([l['q_des'] for l in ex.log]), np.array([l['q'] for l in ex.log])
    r['max_tracking_err_deg'] = np.degrees(np.abs(lg - lq)[:, :5]).max(0).round(1).tolist() if len(lg) else None
    rig.clock.sleep_until(rig.d.time + 1.0)
    tp2, R2 = rig.object_pose()
    r['final_xy'] = tp2[:2].round(4).tolist()
    r['place_err_mm'] = round(float(np.linalg.norm(tp2[:2] - rig.place_xy)) * 1000, 1)
    r['tilt_deg'] = round(float(np.degrees(np.arccos(np.clip(R2[2, 2], -1, 1)))), 1)
    r['success'] = bool(r.get('result') == 'done' and r['place_err_mm'] < 20 and r['tilt_deg'] < 15)
    # the kit's own check after the run: look again
    det2 = detect(rig.cam.read(), cam, obj)
    r['verify_err_mm'] = None if det2 is None else round(float(np.linalg.norm(det2['center'] - rig.place_xy)) * 1000, 1)
    r['wall_s'] = round(time.time() - t0, 1)
    r['sim_s'] = round(rig.d.time, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--seed0', type=int, default=1000)
    ap.add_argument('--lens', default='estimated', choices=['estimated', 'true'])
    ap.add_argument('--markers', type=int, default=8)
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--out', default=None)
    ap.add_argument('--seeds', default=None, help='comma-separated seeds instead of --seed0/--trials')
    ap.add_argument('--camera', default='webcam', choices=list(CAMERAS), help='simulated camera model and placement')
    ap.add_argument('--objects', default='random', choices=list(OBJECTS), help='simulated objects and friction')
    ap.add_argument('--servo', default=None, help="servo model: none (ideal), 'fitted', 'pan_buzz' or a fit JSON "
                    "(results/servo_fit/): the owner's real arm's lag and wiggle")
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    rows = []
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else range(a.seed0, a.seed0 + a.trials)
    for s in seeds:
        r = trial(s, a.lens, a.markers, a.speed, a.out, camera=a.camera, objects=a.objects, servo=a.servo)
        rows.append(r)
        print(json.dumps({k: r.get(k) for k in ('seed', 'shape', 'result', 'success', 'det_err_mm', 'det_err_oracle_mm',
                                                'place_err_mm', 'tilt_deg', 'reason')}), flush=True)
        if a.out:
            with open(os.path.join(a.out, f'trials_{a.lens}.jsonl'), 'a') as f:
                f.write(json.dumps(r) + '\n')
    ok = [r['success'] for r in rows]
    med = lambda k: float(np.median([r[k] for r in rows if r.get(k) is not None]))
    print(f'\nsuccess {sum(ok)}/{len(ok)}; median detection error {med("det_err_mm"):.1f} mm '
          f'(detector alone {med("det_err_oracle_mm"):.1f} mm); median place error {med("place_err_mm"):.1f} mm')


if __name__ == '__main__':
    main()
