"""Step 1: match LeRobot's joint readings to the arm model (about 2 minutes, arm limp, no camera needed).

You hold the arm in LeRobot's calibration pose, then move each joint a little in a stated direction and open and
close the gripper. Writes <calib-dir>/joint_map.json. Then shows the fingertip position live, so you can check
it: touch the table and z should read about 0 cm.

    python -m home.step1_joints --port /dev/ttyACM0 --robot-id my_awesome_follower_arm
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.cli import Rig, parser  # noqa: E402
from home.procedures import measure_joint_map  # noqa: E402


def main():
    ap = parser(__doc__, camera=False)
    ap.add_argument('--check-s', type=float, default=30, help='seconds of live fingertip readout at the end')
    a = ap.parse_args()
    rig = Rig(a, camera=False)
    try:
        print('The arm goes limp now. Hold it; it will not move by itself in this step.')
        jm = measure_joint_map(rig.arm, rig.user)
        jm.save(rig.path('joint_map.json'))
        print(f'\nsaved {rig.path("joint_map.json")}')
        if rig.sim is not None:
            print('simulated truth: signs', rig.sim.truth.sign, 'zeros', [round(z, 1) for z in rig.sim.truth.zero_deg])
            return
        print(f'\nLive fingertip position (robot frame: x forward, y left, z up) for {a.check_s:.0f} s.')
        print('Touch the table with the fixed jaw\'s tip: z should be within about 1 cm of 0. Ctrl-C to stop.')
        t_end = time.time() + a.check_s
        try:
            while time.time() < t_end:
                p = rig.kin.tip(jm.to_q(rig.arm.read())) * 100
                print(f'\r  tip  x {p[0]:6.1f}  y {p[1]:6.1f}  z {p[2]:6.1f} cm   ', end='', flush=True)
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        print('\nPut the arm back in its rest position before it disconnects (it stays limp).')
        input('  press Enter ')
    finally:
        rig.close()


if __name__ == '__main__':
    main()
