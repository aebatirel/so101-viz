"""Check this kit against the LeRobot you have installed, before the real arm moves (no robot needed).

The whole flow (steps 1, 3, 4 and 5) runs on the simulated rig, but every arm read and command goes through
LeRobot's own SO101Follower, exactly as on hardware (home.rig.RealArm): its degree and 0-100 conversions, its
calibration ranges and its `max_relative_target` safety clip. Only the serial bus underneath is replaced by the
simulated arm's raw encoder ticks. A fake calibration with off-centre ranges stands in for your calibration file.

    python -m home.test_lerobot                 # 3 runs
    python -m home.test_lerobot --trials 10

It fails loudly if your LeRobot version names, scales or clips things differently from what the kit expects.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.rig import MOTORS, RealArm  # noqa: E402
from home.test_in_sim import trial  # noqa: E402

NAMES = tuple(MOTORS) + ('gripper',)          # LeRobot's motor names, ids 1-6
TICKS = 4095                                    # LeRobot: degrees = (raw - mid) * 360 / 4095 (STS3215: 4096 steps)


def fake_calibration(rng):
    """Ranges like the ones lerobot-calibrate records: off-centre, wrist roll a full turn."""
    from lerobot.motors import MotorCalibration
    cal = {}
    for i, name in enumerate(NAMES):
        if name == 'wrist_roll':
            lo, hi = 0, 4095
        elif name == 'gripper':
            lo = int(rng.integers(1900, 2100))
            hi = lo + int(rng.integers(1300, 1500))
        else:
            mid = 2048 + int(rng.integers(-150, 150))
            half = int(rng.integers(1000, 1500))
            lo, hi = mid - half, mid + half
        cal[name] = MotorCalibration(id=i + 1, drive_mode=0, homing_offset=0, range_min=lo, range_max=hi)
    return cal


class FakeSerialBus:
    """Stands in for the rustypot bus LeRobot drives: raw ticks of the simulated arm's motors."""

    def __init__(self, sim_arm, cal):
        self.arm, self.cal = sim_arm, cal
        self.name = {c.id: n for n, c in cal.items()}
        self.log = dict(reads=0, writes=0, torque=[])

    def _raw(self, n, v):
        c = self.cal[n]
        if n == 'gripper':
            return int(round(c.range_min + v / 100 * (c.range_max - c.range_min)))
        return int(round(v * TICKS / 360 + (c.range_min + c.range_max) / 2))

    def _value(self, n, raw):
        c = self.cal[n]
        if n == 'gripper':
            return (raw - c.range_min) / (c.range_max - c.range_min) * 100
        return (raw - (c.range_min + c.range_max) / 2) * 360 / TICKS

    def sync_read_register_with_error(self, ids, register, retries=0):
        assert register == 'present_position', register
        self.log['reads'] += 1
        obs = self.arm.read()
        return [(self._raw(self.name[i], obs[self.name[i] + '.pos']), 0) for i in ids]

    def sync_write_register(self, ids, register, values, retries=0):
        assert register == 'goal_position', register
        self.log['writes'] += 1
        self.arm.send({self.name[i] + '.pos': self._value(self.name[i], v) for i, v in zip(ids, values)})

    def set_torque(self, ids, enabled, retries=0):
        self.log['torque'].append(bool(enabled))
        self.arm.torque(enabled)
        return {}


def lerobot_arm(rig, seed, max_step_deg=8.0):
    """home.rig.RealArm (LeRobot's SO101Follower) on top of the simulated arm."""
    arm = RealArm('/dev/null', f'home_kit_test_{seed}', max_step_deg=max_step_deg)
    bus = arm.robot.bus
    cal = fake_calibration(np.random.default_rng(seed))
    bus.calibration = cal
    arm.robot.calibration = cal
    bus._bus = FakeSerialBus(rig.arm, cal)
    rig.arm.max_step = 1e9                      # only LeRobot's own clip acts
    return arm


def unit_checks(seed=0):
    """Names, units and the safety clip, checked directly."""
    from home.simrig import SimRig
    rig = SimRig(seed)
    try:
        arm = lerobot_arm(rig, seed)
        obs = arm.read()
        assert sorted(obs) == sorted(m + '.pos' for m in NAMES), f'unexpected keys {sorted(obs)}'
        truth = rig.arm.read()
        err = max(abs(obs[k] - truth[k]) for k in obs)
        assert err < 0.2, f'LeRobot reads differ from the arm by {err:.2f} (units?)'
        arm.torque(True)
        goal = dict(obs)
        goal['elbow_flex.pos'] += 30.0
        sent = arm.send(goal)
        step = sent['elbow_flex.pos'] - obs['elbow_flex.pos']
        assert 7.0 < step <= 8.0 + 1e-6, f'max_relative_target did not clip a 30 deg step to 8 deg (sent {step:.2f})'
        return dict(read_err=round(err, 3), clipped_step_deg=round(step, 2))
    finally:
        rig.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=500)
    ap.add_argument('--out', default=None, help='write one JSON line per trial here')
    a = ap.parse_args()
    try:
        import lerobot
    except ImportError:
        raise SystemExit('LeRobot is not installed: pip install "lerobot[feetech]"')
    print(f'LeRobot {getattr(lerobot, "__version__", "?")}')
    print('unit checks:', unit_checks())
    ok = 0
    for s in range(a.seed0, a.seed0 + a.trials):
        r = trial(s, arm_factory=lambda rig, s=s: lerobot_arm(rig, s))
        ok += bool(r['success'])
        print(json.dumps({k: r.get(k) for k in ('seed', 'shape', 'result', 'success', 'det_err_mm', 'place_err_mm',
                                                 'tilt_deg', 'reason')}), flush=True)
        if a.out:
            with open(a.out, 'a') as f:
                f.write(json.dumps(r, default=float) + '\n')
    print(f'{ok}/{a.trials} succeeded through LeRobot\'s SO101Follower')
    if ok < a.trials:
        sys.exit(1)


if __name__ == '__main__':
    main()
