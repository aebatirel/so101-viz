#!/usr/bin/env python3
"""Replay a planned SO-101 trajectory on a real arm via LeRobot's servo bus.

Two operating modes:

  1. **Position replay** (default): sends the planned joint positions to the
     servos at the plan's time steps.  Uses the servo's internal PID.

  2. **Torque replay** (--torque): sends computed-torque commands directly
     (PWM mode on STS3215, current mode on Dynamixel).  Requires low-level
     servo access through rustypot — bypasses the servo PID entirely.

Usage::

    # Position replay (safe, uses servo PID)
    python3 -m arm4r_gazebo.lerobot_replay --plan output/so101/trajectory_easy.npz

    # Torque replay (requires PWM mode setup)
    python3 -m arm4r_gazebo.lerobot_replay --plan output/so101/trajectory_easy.npz --torque

Requires: pip install lerobot[feetech]
"""

import argparse
import time
import numpy as np

from .so101_model import ARM, ARM_HAT, TAU_MAX, joint_dynamics, tcp_pos, BS_ZERO


# SO-101 joint name mapping: planner index -> LeRobot motor name
JOINT_MAP = {
    0: 'shoulder_pan',
    1: 'shoulder_lift',
    2: 'elbow_flex',
    3: 'wrist_flex',
}

# Default wrist_roll and gripper positions (held fixed during planning)
WRIST_ROLL_DEFAULT = 0.0
GRIPPER_DEFAULT = 0.0  # closed


def load_plan(path):
    """Load a trajectory .npz produced by plan_so101."""
    d = np.load(path)
    return dict(
        T_real=d['T_real'],       # time array (s)
        Q_d=d['Q_d'],             # desired joint positions (N x 4)
        Qd_d=d.get('Qd_d'),      # desired joint velocities (N x 4), if available
        tau_ff=d.get('tau_ff'),   # feedforward torques (N x 4), if available
        tcp_w=d.get('tcp_w'),     # world TCP positions (N x 3)
    )


def plan_to_lerobot_positions(plan, rate_hz=50.0):
    """Resample the plan to a fixed rate and return (times, positions) for
    the 6 LeRobot joints (4 arm + wrist_roll + gripper)."""
    T = plan['T_real']
    Q = plan['Q_d']
    t_end = T[-1]
    dt = 1.0 / rate_hz
    t_out = np.arange(0, t_end, dt)
    q_out = np.zeros((len(t_out), 6))
    for j in range(4):
        q_out[:, j] = np.interp(t_out, T, Q[:, j])
    q_out[:, 4] = WRIST_ROLL_DEFAULT
    q_out[:, 5] = GRIPPER_DEFAULT
    return t_out, q_out


class LeRobotPositionReplay:
    """Replay trajectory as position commands via LeRobot's Robot interface."""

    def __init__(self, robot_type='so101_follower', port=None):
        self.robot_type = robot_type
        self.port = port
        self.robot = None

    def connect(self):
        try:
            from lerobot.common.robots.so_follower.so_follower import (
                SOFollower, SOFollowerConfig)
        except ImportError:
            try:
                from lerobot.robots.so_follower import SOFollower, SOFollowerConfig
            except ImportError:
                raise ImportError(
                    "LeRobot not installed. Run: pip install 'lerobot[feetech]'")

        config = SOFollowerConfig()
        if self.port:
            config.port = self.port
        self.robot = SOFollower(config)
        self.robot.connect()
        print(f"Connected to {self.robot_type}")

    def replay(self, plan, rate_hz=50.0):
        """Execute the trajectory on the real arm."""
        t_arr, q_arr = plan_to_lerobot_positions(plan, rate_hz)
        dt = 1.0 / rate_hz
        n_steps = len(t_arr)

        joint_names = ['shoulder_pan', 'shoulder_lift', 'elbow_flex',
                       'wrist_flex', 'wrist_roll', 'gripper']

        print(f"Replaying {n_steps} steps over {t_arr[-1]:.2f}s at {rate_hz} Hz")
        t0 = time.monotonic()

        for i, q in enumerate(q_arr):
            action = {}
            for j, name in enumerate(joint_names):
                action[f'{name}.pos'] = float(np.degrees(q[j]))

            self.robot.send_action(action)

            # Timing: sleep until the next step
            t_target = t0 + (i + 1) * dt
            t_now = time.monotonic()
            if t_target > t_now:
                time.sleep(t_target - t_now)

            if i % int(rate_hz) == 0:
                tcp = tcp_pos(q[:4], ARM)
                print(f"  t={t_arr[i]:.1f}s  tcp=[{tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f}]")

        elapsed = time.monotonic() - t0
        print(f"Done. Elapsed: {elapsed:.2f}s (planned: {t_arr[-1]:.2f}s)")

    def disconnect(self):
        if self.robot:
            self.robot.disconnect()


class DirectTorqueReplay:
    """Replay trajectory with computed-torque control via raw servo bus access.

    This bypasses LeRobot's position-only interface and writes directly to
    the servo's PWM or current registers via rustypot.

    STS3215 (Feetech):
      - Register 33: Operating Mode (0=position, 3=PWM)
      - Register 100: Goal PWM (-1023 to 1023, proportional to voltage)
      - Must set mode BEFORE enabling torque

    Dynamixel:
      - Register 11: Operating Mode (0=current, 3=position, ...)
      - Register 102: Goal Current
    """

    def __init__(self, port='/dev/ttyUSB0', baudrate=1000000):
        self.port = port
        self.baudrate = baudrate
        self.bus = None

    def connect(self):
        try:
            from lerobot.common.serial_motors.serial_motors_bus import (
                SerialMotorsBus, Motor, MotorNormMode)
        except ImportError:
            try:
                from lerobot.robots.utils import SerialMotorsBus, Motor, MotorNormMode
            except ImportError:
                raise ImportError(
                    "LeRobot servo bus not available. "
                    "Install: pip install 'lerobot[serial-motors]'")

        motors = {
            'shoulder_pan':  Motor(1, 'sts3215', MotorNormMode.RANGE_M100_100),
            'shoulder_lift': Motor(2, 'sts3215', MotorNormMode.RANGE_M100_100),
            'elbow_flex':    Motor(3, 'sts3215', MotorNormMode.RANGE_M100_100),
            'wrist_flex':    Motor(4, 'sts3215', MotorNormMode.RANGE_M100_100),
            'wrist_roll':    Motor(5, 'sts3215', MotorNormMode.RANGE_M100_100),
            'gripper':       Motor(6, 'sts3215', MotorNormMode.RANGE_M100_100),
        }
        self.bus = SerialMotorsBus(self.port, motors, self.baudrate)
        self.bus.connect()

        # Switch the 4 arm motors to PWM mode
        # (must be done with torque disabled)
        for name in ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex']:
            self.bus.write('Torque_Enable', {name: 0})
            self.bus.write('Operating_Mode', {name: 3})  # PWM mode
        print("Switched arm motors to PWM mode")

    def replay(self, plan, rate_hz=500.0, P=ARM, P_hat=ARM_HAT):
        """Execute computed-torque control at the given rate."""
        T = plan['T_real']
        Q_d = plan['Q_d']
        dt = 1.0 / rate_hz
        n_steps = int(T[-1] / dt) + 1

        KP = np.array([400., 400., 400., 400.]) * 0.001  # scale for small arm
        KD = np.array([40., 40., 40., 40.]) * 0.001
        KI = np.array([1500., 1500., 1500., 1500.]) * 0.001

        # Enable torque
        for name in ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex']:
            self.bus.write('Torque_Enable', {name: 1})

        int_err = np.zeros(4)
        q_prev = None

        print(f"Running computed-torque at {rate_hz} Hz for {T[-1]:.2f}s")
        t0 = time.monotonic()

        for step in range(n_steps):
            t = step * dt
            # Interpolate desired state
            q_d = np.array([np.interp(t, T, Q_d[:, j]) for j in range(4)])
            qd_d = np.zeros(4)
            if plan['Qd_d'] is not None:
                qd_d = np.array([np.interp(t, T, plan['Qd_d'][:, j]) for j in range(4)])

            # Read current joint positions from servos
            pos = self.bus.read('Present_Position',
                               ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex'])
            q = np.array([pos[n] for n in
                          ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex']])
            q = np.radians(q)  # convert from servo degrees

            if q_prev is None:
                q_prev = q
            qd = (q - q_prev) / dt
            q_prev = q

            # PD + feedforward
            e = q_d - q
            ed = qd_d - qd
            int_err += e * dt

            M, bias, g = joint_dynamics(q, qd, BS_ZERO, P_hat)
            tau_ff = M @ (KP * e + KD * ed + KI * int_err) + g + bias

            # Clip to torque limits
            tau = np.clip(tau_ff, -TAU_MAX, TAU_MAX)

            # Convert torque to PWM (-1023 to 1023)
            # PWM is proportional to voltage; at stall, full PWM ≈ stall torque
            STALL_TORQUE = 1.62  # Nm at 6V
            pwm = np.clip((tau / STALL_TORQUE) * 1023, -1023, 1023).astype(int)

            self.bus.write('Goal_PWM', {
                'shoulder_pan': int(pwm[0]),
                'shoulder_lift': int(pwm[1]),
                'elbow_flex': int(pwm[2]),
                'wrist_flex': int(pwm[3]),
            })

            # Timing
            t_target = t0 + (step + 1) * dt
            t_now = time.monotonic()
            if t_target > t_now:
                time.sleep(t_target - t_now)

            if step % int(rate_hz) == 0:
                tcp = tcp_pos(q, P)
                print(f"  t={t:.1f}s  err={np.degrees(np.abs(e)).max():.2f}deg  "
                      f"tcp=[{tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f}]")

        # Disable torque
        for name in ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex']:
            self.bus.write('Torque_Enable', {name: 0})

        elapsed = time.monotonic() - t0
        print(f"Done. Elapsed: {elapsed:.2f}s")

    def disconnect(self):
        if self.bus:
            for name in ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex']:
                self.bus.write('Torque_Enable', {name: 0})
            self.bus.disconnect()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', required=True, help='Path to trajectory_*.npz')
    ap.add_argument('--torque', action='store_true',
                    help='Use computed-torque control (PWM mode)')
    ap.add_argument('--rate', type=float, default=None,
                    help='Control rate Hz (default: 50 for position, 500 for torque)')
    ap.add_argument('--port', default=None,
                    help='Serial port for the servo bus')
    ap.add_argument('--dry-run', action='store_true',
                    help='Print the plan without connecting to hardware')
    args = ap.parse_args()

    plan = load_plan(args.plan)
    print(f"Loaded plan: {len(plan['T_real'])} steps, {plan['T_real'][-1]:.2f}s")
    print(f"TCP start: {plan['tcp_w'][0] if plan['tcp_w'] is not None else 'N/A'}")
    print(f"TCP end:   {plan['tcp_w'][-1] if plan['tcp_w'] is not None else 'N/A'}")

    if args.dry_run:
        t, q = plan_to_lerobot_positions(plan, args.rate or 50)
        print(f"\nDry run: {len(t)} steps at {args.rate or 50} Hz")
        print(f"Joint ranges (deg):")
        for j, name in enumerate(JOINT_MAP.values()):
            print(f"  {name}: [{np.degrees(q[:,j].min()):.1f}, {np.degrees(q[:,j].max()):.1f}]")
        return

    if args.torque:
        rate = args.rate or 500.0
        ctrl = DirectTorqueReplay(port=args.port or '/dev/ttyUSB0')
        ctrl.connect()
        try:
            ctrl.replay(plan, rate_hz=rate)
        finally:
            ctrl.disconnect()
    else:
        rate = args.rate or 50.0
        ctrl = LeRobotPositionReplay(port=args.port)
        ctrl.connect()
        try:
            ctrl.replay(plan, rate_hz=rate)
        finally:
            ctrl.disconnect()


if __name__ == '__main__':
    main()
