"""How much the arm shakes, measured from its own encoders, under different settings, on the same slow moves.

The arm goes up out of rest, out to a pose over free table on its right, and for each setting: holds 3 s, sweeps the
base slowly (+-10 deg at 2-4 deg/s, where the buzz was strongest on 2026-12-08) and nods the shoulder (6 deg). The
shake is what is left of each joint's angle after a 1 s smooth fit (2-15 Hz), and the same for the gripper's
position (mm, as home.wiggle_metric). Then back to rest, the gains as they were, motors off.

Settings compared:
  P32      the servos as they are (P 32, D 32, I 0) with the executor's sag correction (ki 2)
  P16      LeRobot's follower gains (P 16; LeRobot writes them at connect "to avoid shakiness")
  P32 noI  P 32 without the executor's integral sag correction (is that loop part of the shake?)

    python -m home.shake_test                 # check the paths only
    python -m home.shake_test --execute       # do it (films it too: home_calib/runs/<time>_shake/webcam.mp4)
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.signal import savgol_filter

from home.executor import Abort, Executor
from home.kitrun import add_kit_args
from home.pose_shots import POSES, UP, clearance, path, q_of
from home.rig import Clock, JointMap, Kin

SETTINGS = (('P32', 32, 2.0), ('P16', 16, 2.0), ('P32 noI', 32, 0.0))
WORK = POSES['R5']                       # fingertip at x 16, y -22, z 16 cm: arm out and loaded, over free table
BOXES = [(0.17, 0.55, -0.25, 0.16, 0.09), (0.06, 0.22, -0.22, -0.06, 0.02)]   # the rack, the plate (2026-12-12)


def ease(q0, q1, T):
    s = (1 - np.cos(np.linspace(0, np.pi, max(2, int(T * 100))))) / 2
    return q0[None] + s[:, None] * (q1 - q0)[None]


def moves(q):
    """The test moves from q (model radians), at 100 steps a second; returns [(name, Q)]."""
    d = np.radians
    pan, lift = np.zeros(6), np.zeros(6)
    pan[0], lift[1] = d(10), d(-6)
    out = [('hold', np.repeat(q[None], 300, 0))]
    out += [('pan', np.vstack([ease(q, q + pan, 4), ease(q + pan, q - pan, 8), ease(q - pan, q, 4)]))]
    out += [('nod', np.vstack([ease(q, q + lift, 4), ease(q + lift, q, 4)]))]
    return out


def shake(log, kin):
    """Per segment: each arm joint's 2-15 Hz RMS (deg) and the gripper's (mm), the first and last 0.7 s left out."""
    out = {}
    for seg in sorted({r['seg'] for r in log}, key=[r['seg'] for r in log].index):
        rows = [r for r in log if r['seg'] == seg]
        Q = np.array([r['q'] for r in rows])
        if len(Q) < 60:
            continue
        hp = Q - savgol_filter(Q, 31, 2, axis=0)
        P = np.array([kin.tcp(q)[0] for q in Q]) * 1000
        hpP = P - savgol_filter(P, 31, 2, axis=0)
        k = slice(21, -21)
        out[seg] = dict(joint_deg=np.degrees(np.sqrt((hp[k, :5] ** 2).mean(0))).round(3).tolist(),
                        tcp_mm=round(float(np.sqrt((hpP[k] ** 2).sum(1).mean())), 3))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap, speed=1.0)
    a = ap.parse_args()
    d = a.calib_dir
    kin, jm = Kin(), JointMap.load(os.path.join(d, 'joint_map.json'))
    from home.auto import at_rest_pose, lock_arm, open_arm, open_camera
    _lock = lock_arm(d)                                  # noqa: F841
    arm = open_arm(a)
    camera = film = None
    stamp = time.strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(d, 'runs', f'{stamp}_shake')
    try:
        obs = arm.read()
        q_rest = jm.to_q(obs)
        if not at_rest_pose(kin, q_rest):
            raise SystemExit('the arm is not at rest: ./plate --rest first')
        grip = obs['gripper.pos']
        up = q_of(jm, UP + (obs['wrist_roll.pos'],), grip)
        work = q_of(jm, WORK, grip)
        legs = [('up', path(kin, q_rest, up)), ('out', path(kin, up, work))]
        back = [('in', path(kin, work, up)), ('down', path(kin, up, q_rest))]
        for n, Q in legs + [(f'test {m}', Q) for m, Q in moves(work)] + back:
            dip, above = clearance(kin, Q, BOXES)
            print(f'{n:9s} dips {dip * 100:4.1f} cm, above keep-out {above * 100:6.1f} cm')
            if dip > 0.005 or above < 0.04:
                raise SystemExit(f'{n}: not clear of the table, rack or plate; nothing moved')
        total = sum(len(Q) for _, Q in legs + back) * 0.01 / 0.5 + len(SETTINGS) * sum(len(Q) for _, Q in moves(work)) * 0.01
        print(f'about {total:.0f} s')
        if not a.execute:
            return
        saved = arm.arm_gains()
        print('gains now (P, D, I):', saved)
        camera = open_camera(a)
        from home.filmrun import Film
        film = Film(camera)
        film.start()
        say = film.say(print)
        slow = Executor(arm, jm, Clock(), kin, speed=0.5)
        results = {}
        try:
            for n, Q in legs:
                say(f'moving: {n}')
                slow.run(Q, n)
            for name, p, ki in SETTINGS:
                arm.arm_gains(p=p)
                ex = Executor(arm, jm, Clock(), kin, speed=1.0, ki=ki)
                say(f'test {name}')
                for m, Q in moves(work):
                    ex.run(Q, m)
                results[name] = shake(ex.log, kin)
                print(json.dumps(results[name]))
            arm.arm_gains(*[saved['shoulder_pan'][k] for k in (0, 1, 2)])
            for n, Q in back:
                say(f'moving: {n}')
                slow.run(Q, n)
        except Abort as e:
            arm.arm_gains(*[saved['shoulder_pan'][k] for k in (0, 1, 2)])
            print(f'STOPPED: {e}\nthen: ./plate --rest')
            return 1
        arm.release()
        print('at rest: motors off; gains back to', arm.arm_gains()['shoulder_pan'])
        print('\nshake (2-15 Hz RMS): joints pan, lift, elbow, wrist flex, roll in deg; gripper in mm')
        for name, r in results.items():
            for m, v in r.items():
                print(f'  {name:8s} {m:5s} joints {v["joint_deg"]}  gripper {v["tcp_mm"]:.2f} mm')
        os.makedirs(run_dir, exist_ok=True)
        json.dump(results, open(os.path.join(run_dir, 'shake.json'), 'w'), indent=1)
    finally:
        if film is not None:
            try:
                v = film.save(run_dir)
                print(f'video: {v}')
            except Exception as e:
                print(f'could not save the video: {e}')
        arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    raise SystemExit(main())
