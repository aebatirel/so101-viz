"""Measure what the gripper reads when it closes on nothing, the way the side pinch closes it (target 0 %, overload
protection raised, P 32), and save it in joint_map.json's notes as gripper_empty_pct. The plate program's side-pinch
check compares the reading after the pinch with this: the plate's 2 mm rim held at the jaw tips read only 0.4 % above
the calibration's guessed contact point (run 20261213_001523), so the guess is not good enough to tell rim from air.

Only the gripper moves (the arm stays limp at rest): it closes from where it is to 0 %, is read for a second, and
goes back to where it was, then its torque goes off and its registers go back to LeRobot's.

    python -m home.grip_zero                 # measure and save
    python -m home.grip_zero --no-save       # measure only
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from home.auto import lock_arm  # noqa: E402
from home.rawarm import A_GOAL, A_POS, A_TORQUE, RawArm  # noqa: E402

P_SIDE = 32           # the gripper's P during the side pinch (plate.SIDE_GRIP_P)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calib-dir', default=os.path.join(os.path.dirname(HERE), 'home_calib'))
    ap.add_argument('--port', default='/dev/tty.usbmodem5B3E0890521')
    ap.add_argument('--robot-id', default='my_follower')
    ap.add_argument('--no-save', dest='save', action='store_false')
    a = ap.parse_args()
    _lock = lock_arm(a.calib_dir)  # noqa: F841
    arm = RawArm(a.port, a.robot_id)
    arm.connect(hold=False)                               # the arm joints stay as they are (limp at rest)
    try:
        start = arm.gripper()['pct']
        arm._write('gripper', A_GOAL, arm._read('gripper', A_POS), 2)     # goal := present, then torque on: no lurch
        arm._write('gripper', A_TORQUE, 1)
        arm.firm_grip(True, p_gain=P_SIDE)
        print(f'gripper at {start:.2f} %: closing to 0 % on nothing')
        for _ in range(40):                                # send() steps at most 8 % per call
            arm.send({'gripper.pos': 0.0})
            time.sleep(0.05)
        time.sleep(1.0)
        reads = []
        for _ in range(10):
            reads.append(arm.gripper())
            time.sleep(0.1)
        pct = float(np.median([r['pct'] for r in reads]))
        load = float(np.median([r['load'] for r in reads]))
        print(f'closed on nothing: {pct:.2f} % (min {min(r["pct"] for r in reads):.2f}, max '
              f'{max(r["pct"] for r in reads):.2f}), load {load:.1f} %, overload '
              f'{any(r["overload"] for r in reads)}')
        for _ in range(40):
            arm.send({'gripper.pos': start})
            time.sleep(0.05)
        time.sleep(0.5)
    finally:
        arm.firm_grip(False)
        arm._write('gripper', A_TORQUE, 0)
        arm.disconnect()
    print('gripper back, torque off')
    if a.save:
        p = os.path.join(a.calib_dir, 'joint_map.json')
        jm = json.load(open(p))
        jm.setdefault('notes', {})
        jm['notes'].update(gripper_empty_pct=round(pct, 2), gripper_empty_load=round(load, 1),
                           gripper_empty_measured=time.strftime('%Y-%m-%d %H:%M'))
        json.dump(jm, open(p, 'w'), indent=1)
        print(f'saved in {p}: gripper_empty_pct {pct:.2f}')


if __name__ == '__main__':
    main()
