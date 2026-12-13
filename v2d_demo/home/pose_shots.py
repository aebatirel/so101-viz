"""Camera calibration shots: the arm goes slowly through a list of poses, and at each one the program keeps the arm's
reading and a webcam frame. Click the fixed jaw's fingertip in each frame (the uv of each point in the JSON), then
fit the camera with calib_from_poses.py. This redoes step 3 when the webcam moved and the table can't be matched
(camtrack.follow), e.g. after a cloth went down over it.

    python -m home.pose_shots --keepout 0.08,0.45,-0.05,0.30,0.10      # check only: tip of every pose, clearances
    python -m home.pose_shots --keepout ... --execute                  # move, shoot, back to rest, motors off
    # then fill in uv for each point of home_calib/pose_shots/shots.json and:
    python -m home.calib_from_poses --clicks home_calib/pose_shots/shots.json

--keepout x0,x1,y0,y1,top (metres, robot frame; repeatable): a box on the table (a rack, a plate) that every part of
the wrist and gripper must pass at least --clear above, on every path between poses. Poses that fail are skipped.
Ctrl-C stops the arm where it is (it holds); then ./plate --rest.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from home.executor import Abort, Executor
from home.kitrun import add_kit_args
from home.rig import MOTORS, N_ARM, Clock, JointMap, Kin

# LeRobot degrees: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll. Pan + turns to the robot's right.
POSES = {
    'R1': (19.9, -62.7, 67.4, 3.2, 0.0),       # the 2026-12-08 set (all on the right), fingertip 15-24 cm up
    'R2': (19.7, -25.0, 38.1, -4.3, 0.0),
    'R3': (36.6, -24.0, 20.7, 11.8, 0.0),
    'R4': (33.7, -60.4, 31.2, 36.9, 0.0),
    'R5': (53.7, -36.8, 54.5, -10.0, 0.0),
    'R6': (57.5, -93.1, 64.7, 35.6, 0.0),
    'R7': (80.1, -57.0, 57.8, 8.0, 0.0),
    'R8': (74.0, -28.8, 24.3, 12.9, 0.0),
    'C1': (0.0, -60.4, 31.2, 36.9, 0.0),       # high, straight ahead and to the left
    'L1': (-25.0, -60.4, 31.2, 36.9, 0.0),
    'L2': (-20.0, -24.0, 20.7, 11.8, 0.0),
    'LO1': (45.0, 2.4, 62.9, -57.6, 0.0),      # low (fingertip ~8 cm up), for the height spread
    'LO2': (70.0, 2.4, 62.9, -57.6, 0.0),
    'LO3': (-45.0, 2.4, 62.9, -57.6, 0.0),
    'LO4': (-70.0, 2.4, 62.9, -57.6, 0.0),
    'LO5': (65.0, -10.0, 70.0, -40.0, 0.0),    # low on the right, past a plate lying 15-25 cm out (5-7 cm up)
    'LO6': (75.0, -15.0, 75.0, -45.0, 0.0),
    'M1': (60.0, -35.0, 85.0, -50.0, 0.0),     # 12 cm up on the right
}
UP = (0.0, -80.0, -10.0, 70.0)    # pan, lift, elbow, wrist flex: the gripper 29 cm up, over the base (the way out of rest)


def q_of(jm, deg, grip):
    return jm.to_q({**{f'{m}.pos': v for m, v in zip(MOTORS, deg)}, 'gripper.pos': grip})


def path(kin, q0, q1):
    from home.planner import KinRobot
    T = max(3.0, float(np.abs(q1[:N_ARM] - q0[:N_ARM]).max()) / 0.5)
    rb = KinRobot(kin.m, q0)
    rb.move_joints(q1, T, jaw=q0[5])
    rb.cut('move')
    return rb.segments()[0][1]


def clearance(kin, Q, boxes):
    """How far the wrist and gripper dip below the lower of the path's two ends (0 if never), and the least height
    above any keep-out box top."""
    ends = min(kin.cloud_world(Q[0])[:, 2].min(), kin.cloud_world(Q[-1])[:, 2].min())
    low, above = np.inf, np.inf
    for q in Q[::5]:
        P = kin.cloud_world(q)
        low = min(low, P[:, 2].min())
        for x0, x1, y0, y1, top in boxes:
            m = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
            if m.any():
                above = min(above, P[m, 2].min() - top)
    return max(0.0, ends - low), above


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap)
    ap.add_argument('--keepout', action='append', default=[], help='x0,x1,y0,y1,top in metres (repeatable)')
    ap.add_argument('--clear', type=float, default=0.04, help='height to keep above a keep-out box (m)')
    ap.add_argument('--poses', default=','.join(POSES), help='which poses, in order')
    ap.add_argument('--out', default=None, help='folder for the shots (default home_calib/pose_shots)')
    ap.add_argument('--pose-file', default=None, help='JSON {name: [pan, lift, elbow, wrist flex, wrist roll]} (LeRobot '
                                                        'degrees): more poses, e.g. ones like a task\'s grasp')
    a = ap.parse_args()
    if a.pose_file:
        extra = {k: tuple(v) for k, v in json.load(open(a.pose_file)).items()}
        POSES.update(extra)
        if a.poses == ','.join(k for k in POSES if k not in extra):
            a.poses = ','.join(extra)
    d = a.calib_dir
    out = a.out or os.path.join(d, 'pose_shots')
    boxes = [tuple(float(v) for v in k.split(',')) for k in a.keepout]
    kin, jm = Kin(), JointMap.load(os.path.join(d, 'joint_map.json'))
    from home.auto import at_rest_pose, lock_arm, open_arm, open_camera
    _lock = lock_arm(d)                                  # noqa: F841
    arm = open_arm(a)                                    # hold only with --execute
    camera = None
    try:
        obs = arm.read()
        q_rest = jm.to_q(obs)
        if not at_rest_pose(kin, q_rest):
            raise SystemExit('the arm is not at rest: ./plate --rest first')
        grip = obs['gripper.pos']
        names = [n for n in a.poses.split(',') if n]
        up = q_of(jm, UP[:4] + (obs['wrist_roll.pos'],), grip)      # tall above the base, the wrist roll as at rest

        def move(qa, qb):
            """Joint path qa -> qb, straight or (if that fails the checks) by way of UP; None if neither is clear."""
            for via in ([], [up]):
                Q = np.vstack([path(kin, x, y) for x, y in zip([qa] + via, via + [qb])])
                dip, above = clearance(kin, Q, boxes)
                if dip < 0.005 and above >= a.clear:
                    return Q, dip, above, bool(via)
            return None, dip, above, True

        plan, q = [], q_rest
        for n in names:                                  # each move must be clear from the last good pose
            q1 = q_of(jm, POSES[n], grip)
            Q, dip, above, via = move(q, q1)
            back = move(q1, q_rest)[0]
            tip = kin.tip(q1)
            ok = Q is not None and back is not None
            print(f'{n:4s} tip x {tip[0] * 100:5.1f} y {tip[1] * 100:6.1f} z {tip[2] * 100:5.1f} cm; dips '
                  f'{dip * 100:4.1f} cm, above keep-out {above * 100:6.1f} cm{" (via up)" if via else ""}  '
                  f'{"ok" if ok else "SKIPPED"}')
            if ok:
                plan.append((n, q1, Q))
                q = q1
        plan.append(('rest', q_rest, move(q, q_rest)[0]))
        total = sum(len(Q) for _, _, Q in plan) * 0.01 / 0.5 + 2.0 * (len(plan) - 1)
        print(f'{len(plan) - 1} poses, about {total:.0f} s')
        if not a.execute:
            return
        camera = open_camera(a)
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, 'rest.jpg'), camera.read())
        ex = Executor(arm, jm, Clock(), kin, speed=0.5)
        shots = []
        try:
            for n, q1, Q in plan:
                print(f'-> {n}', flush=True)
                ex.run(Q, n)
                if n == 'rest':
                    break
                ex.hold(1.5, 'settle')
                o = arm.read()
                img = camera.read()
                f = f'{len(shots):02d}_{n}.jpg'
                cv2.imwrite(os.path.join(out, f), img)
                q_now = jm.to_q(o)
                shots.append(dict(name=n, q_deg={k.removesuffix('.pos'): v for k, v in o.items()}, uv=None, image=f,
                                  tip_model=np.round(kin.tip(q_now), 4).tolist()))
                json.dump(dict(note='fixed-jaw fingertip (urdf click point) to be clicked in each image; '
                               'LeRobot degrees', size=list(img.shape[1::-1]), points=shots),
                          open(os.path.join(out, 'shots.json'), 'w'), indent=1)
        except Abort as e:
            print(f'STOPPED: {e}\nthen: ./plate --rest')
            return 1
        arm.release()
        print(f'at rest: motors off; {len(shots)} shots in {out}')
        cv2.imwrite(os.path.join(out, 'rest_after.jpg'), camera.read())
    finally:
        arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    raise SystemExit(main())
