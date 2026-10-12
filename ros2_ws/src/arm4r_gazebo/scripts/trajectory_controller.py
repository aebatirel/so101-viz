#!/usr/bin/env python3
"""Real-time computed-torque replay of the offline plan in Gazebo.

Loads ``trajectory_<scenario>.npz``, subscribes to ``/joint_states``, and at
``rate_hz`` publishes:

* joint torques to ``/arm_effort_controller/commands`` (Float64MultiArray),
* base velocity to ``/cmd_vel`` (Twist) for the planar_move plugin: the platform
  moves forward/back and turns, driven by the plan's base spline.

Uses the Gazebo /clock (set ``use_sim_time:=true``) so replay is independent of
the real-time factor.

Startup: physics is paused (best effort), an ``arm_pos`` position controller
holds the plan's ``q_start``, then the joints are handed to
``arm_effort_controller`` (``/controller_manager/switch_controller``) and physics
is unpaused, so the run begins exactly at ``q_start``.

Physical-model note: the base is driven kinematically (planar_move), so the arm
does not react back on the base.  Everything else uses the exact same
``arm_model`` dynamics as the offline simulator.
"""

import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.qos import (QoSProfile, ReliabilityPolicy, HistoryPolicy,
                       DurabilityPolicy, qos_profile_sensor_data)
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Empty
from controller_manager_msgs.srv import SwitchController
from scipy.interpolate import CubicSpline

from arm4r_gazebo.arm_model import ARM, ARM_HAT, TAU_MAX, joint_dynamics, tcp_pos
from arm4r_gazebo import frames as FR
from arm4r_gazebo.paths import scenario_file

JOINT_NAMES = ['j0_yaw', 'j1_shoulder_pitch', 'j2_elbow', 'j3_wrist']

# No build offset: Gazebo joint angles are the model's q directly.
DELTA = np.zeros(4)

KP = np.array([400., 400., 400., 400.])
KD = np.array([40., 40., 40., 40.])
KI = np.array([1500., 1500., 1500., 1500.])

CMD_TOPIC = '/arm_effort_controller/commands'


class TrajectoryController(Node):

    def __init__(self):
        super().__init__('trajectory_controller')

        self.declare_parameter('scenario', 'easy')
        self.declare_parameter('data_dir', '')
        self.declare_parameter('rate_hz', 500.0)
        self.declare_parameter('ki_clip', 0.2)
        self.declare_parameter('ki_gate', 0.15)     # rad: integrate only when this close
        self.declare_parameter('dyn_stride', 4)     # recompute M/bias every N steps
        # Sign between Gazebo joint angle and the model angle for the pitch
        # joints (j1..j3).  +1 if Gazebo theta == q; -1 if theta == -q.
        self.declare_parameter('pitch_sign', 1.0)
        # Startup hand-off: snap the arm to q_start with a position controller,
        # then switch to the effort controller (so the run STARTS at q_start).
        self.declare_parameter('pos_command_topic', '/arm_pos/commands')
        self.declare_parameter('switch_service', '/controller_manager/switch_controller')
        self.declare_parameter('pause_service', '/pause_physics')
        self.declare_parameter('unpause_service', '/unpause_physics')
        self.declare_parameter('position_controller', 'arm_pos')
        self.declare_parameter('effort_controller', 'arm_effort_controller')
        self.declare_parameter('snap_tol', 0.02)
        self.declare_parameter('snap_timeout', 4.0)
        # Record the measured run to a CSV (for gazebo_gif one-to-one compare).
        self.declare_parameter('record', False)
        self.declare_parameter('run_csv', '')
        # End the run by itself after the plan, and render the Gazebo GIF.
        self.declare_parameter('exit_after', True)
        self.declare_parameter('exit_hold', 1.0)
        self.declare_parameter('render_gif', True)
        # Base tracking: feedforward (plan) + P correction on /odom, using
        # offsets measured from the first /odom sample (frame-agnostic).
        self.declare_parameter('base_kp', 2.0)
        self.declare_parameter('base_kp_yaw', 2.0)
        # 'position' = replay the planned joint trajectory via arm_pos (exact,
        # no effort jitter); 'effort' = computed torque (validates the controller).
        self.declare_parameter('control_mode', 'position')
        # Settle at q_start before starting the plan (position mode), so the run
        # begins at the green start point with no startup transient.
        self.declare_parameter('settle_tol', 0.02)
        self.declare_parameter('settle_steps', 25)
        self.declare_parameter('settle_timeout', 5.0)

        scenario = self.get_parameter('scenario').get_parameter_value().string_value
        data_dir = self.get_parameter('data_dir').get_parameter_value().string_value
        self.scenario = scenario
        self.data_dir = data_dir
        rate_hz = self.get_parameter('rate_hz').get_parameter_value().double_value
        _ps = self.get_parameter('pitch_sign').get_parameter_value().double_value
        self.sign = np.array([1.0, _ps, _ps, _ps])
        self.get_logger().info(f'pitch_sign={_ps:+.0f} (j0 sign +1, j1..j3 sign {_ps:+.0f})')
        self.ki_clip = self.get_parameter('ki_clip').get_parameter_value().double_value
        self.ki_gate = self.get_parameter('ki_gate').get_parameter_value().double_value
        self.dyn_stride = max(1, self.get_parameter('dyn_stride').get_parameter_value().integer_value)
        self.pos_command_topic = self.get_parameter('pos_command_topic').get_parameter_value().string_value
        self.switch_service = self.get_parameter('switch_service').get_parameter_value().string_value
        self.pause_service = self.get_parameter('pause_service').get_parameter_value().string_value
        self.unpause_service = self.get_parameter('unpause_service').get_parameter_value().string_value
        self.position_controller = self.get_parameter('position_controller').get_parameter_value().string_value
        self.effort_controller = self.get_parameter('effort_controller').get_parameter_value().string_value
        self.snap_tol = self.get_parameter('snap_tol').get_parameter_value().double_value
        self.snap_timeout = self.get_parameter('snap_timeout').get_parameter_value().double_value

        # ---------------- load the offline plan ----------------
        path = scenario_file(scenario, data_dir or None)
        if not os.path.isfile(path):
            raise RuntimeError(f'plan not found: {path}')
        data = np.load(path)
        self.T_real = data['T_real']
        self.Q_d = data['Q_d']
        self.tau_d = data['tau_d']
        self.bd_off = data['bd_off']
        self.bd_psi = data['bd_psi']
        self.tcp_w = data['tcp_w']
        self.q_start = data['q_start']
        self.T_end = float(self.T_real[-1])

        # arm spline on real time
        self.splQ = CubicSpline(self.T_real, self.Q_d)
        self.splQd = self.splQ.derivative()
        self.splQdd = self.splQd.derivative()
        # base spline on real time: at T_real[i] the base equals bd(tau_d[i])
        base_vals = np.column_stack([self.bd_off[:, 0], self.bd_off[:, 1], self.bd_psi])
        self.splB = CubicSpline(self.T_real, base_vals)
        self.splBd = self.splB.derivative()
        self.splBdd = self.splBd.derivative()

        self.get_logger().info(
            f"loaded {path}: {len(self.T_real)} knots, T_end={self.T_end:.2f} s, "
            f"rate={rate_hz:.0f} Hz")

        # ---------------- state ----------------
        self.q = None
        self.qd = None
        self.eint = np.zeros(4)
        self.t_start = None
        self.T_prev = None
        # 'effort' does the snap/hand-off; 'position' settles then replays.
        self.phase = ('snap' if self.get_parameter('control_mode').get_parameter_value().string_value == 'effort'
                      else 'settle')
        self.t_snap0 = None
        self.t_settle0 = None
        self._snap_ok = 0
        self._settle_ok = 0
        self.t_plan0 = None
        self._switch_sent = False
        self._switch_future = None
        self.pos_cmd = self.sign * self.q_start
        self.p_base = None      # raw base pose from /odom (x,y)
        self.p_base_yaw = 0.0
        self._odom0 = None      # first /odom sample (frame reference)
        self._base_err = None   # (ex, ey, eyaw) for logging
        self._dyn_cnt = 0
        self._M = None
        self._bias = None
        self._g = None
        self._last_log = -1.0
        self._rate_win = []
        self._warned_slow = False

        # ---------------- end-of-run ----------------
        self.exit_after = self.get_parameter('exit_after').get_parameter_value().bool_value
        self.exit_hold = self.get_parameter('exit_hold').get_parameter_value().double_value
        self.render_gif = self.get_parameter('render_gif').get_parameter_value().bool_value
        self.base_kp = self.get_parameter('base_kp').get_parameter_value().double_value
        self.base_kp_yaw = self.get_parameter('base_kp_yaw').get_parameter_value().double_value
        self.control_mode = self.get_parameter('control_mode').get_parameter_value().string_value
        self.settle_tol = self.get_parameter('settle_tol').get_parameter_value().double_value
        self.settle_steps = max(1, self.get_parameter('settle_steps').get_parameter_value().integer_value)
        self.settle_timeout = self.get_parameter('settle_timeout').get_parameter_value().double_value
        self._finishing = False

        # ---------------- run recording (for gazebo_gif) ----------------
        self._record = self.get_parameter('record').get_parameter_value().bool_value
        run_csv = self.get_parameter('run_csv').get_parameter_value().string_value
        self._rec_f = None
        self._rec_last = -1.0
        if self._record:
            if not run_csv:
                run_csv = os.path.join(data_dir or os.path.dirname(path),
                                       f'gazebo_run_{scenario}.csv')
            d = os.path.dirname(run_csv)
            if d:
                os.makedirs(d, exist_ok=True)
            self._rec_f = open(run_csv, 'w')
            self._rec_f.write('t,plan_t,bx,by,bpsi,q1,q2,q3,q4\n')
            self.get_logger().info(f'recording run -> {run_csv}')

        # ---------------- ROS plumbing ----------------
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(JointState, '/joint_states', self.on_js, qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.pub_tau = self.create_publisher(Float64MultiArray, CMD_TOPIC, qos)
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', qos)
        self.pub_pos = self.create_publisher(Float64MultiArray, self.pos_command_topic, qos)
        self.switch_cli = self.create_client(SwitchController, self.switch_service)
        self.pause_cli = self.create_client(Empty, self.pause_service)
        self.unpause_cli = self.create_client(Empty, self.unpause_service)

        # Loop timer runs on a STEADY (wall) clock so the control rate is not
        # throttled by the /clock publish rate (~100 Hz under Gazebo Classic).
        # The trajectory time T is still read from the sim clock.
        dt = 1.0 / max(1.0, rate_hz)
        self.wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.timer = self.create_timer(dt, self.step, clock=self.wall_clock)

    # ----------------------------------------------------------------
    def on_js(self, msg: JointState):
        try:
            idx = [msg.name.index(n) for n in JOINT_NAMES]
        except ValueError:
            return
        self.q = self.sign * np.array([msg.position[i] for i in idx]) + DELTA
        self.qd = self.sign * np.array([msg.velocity[i] for i in idx])

    def on_odom(self, msg: Odometry):
        # planar_move publishes the model's world pose (base_link).
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.p_base = np.array([p.x, p.y, 0.0])
        self.p_base_yaw = yaw

    # ----------------------------------------------------------------
    def _call_empty(self, client):
        if client is not None and client.service_is_ready():
            client.call_async(Empty.Request())

    def _send_switch(self):
        if not self.switch_cli.service_is_ready():
            return
        req = SwitchController.Request()
        req.deactivate_controllers = [self.position_controller]
        req.activate_controllers = [self.effort_controller]
        req.activate_asap = True
        self._switch_future = self.switch_cli.call_async(req)
        self._switch_sent = True
        self.get_logger().info(
            f'startup: switching {self.position_controller} -> {self.effort_controller}')

    def _do_snap(self, now):
        """Pause (best effort), hold q_start with the position controller, switch
        to the effort controller, unpause.  Non-blocking; driven from step()."""
        if self.t_snap0 is None:
            self.t_snap0 = now
            self._call_empty(self.pause_cli)
        pos = Float64MultiArray()
        pos.data = [float(x) for x in self.pos_cmd]
        self.pub_pos.publish(pos)
        self.pub_cmd_vel.publish(Twist())
        if float(np.max(np.abs(self.pos_cmd - self.q))) < self.snap_tol:
            self._snap_ok += 1
        else:
            self._snap_ok = 0
        if (not self._switch_sent) and ((self._snap_ok >= 25) or
                                        (now - self.t_snap0) > self.snap_timeout):
            self._send_switch()
        if self._switch_sent and self._switch_future is not None and self._switch_future.done():
            try:
                ok = bool(self._switch_future.result().ok)
            except Exception:
                ok = False
            self._call_empty(self.unpause_cli)
            self.phase = 'plan'
            self.t_plan0 = now
            self.eint[:] = 0.0
            self._M = None
            self.get_logger().info(
                f'startup snap done ({"ok" if ok else "FAILED"}); '
                f'|q-q_start| {np.degrees(np.max(np.abs(self.q_start - self.q))):.1f} deg; '
                f'starting plan at q_start')

    def _do_settle(self, now):
        """Hold q_start with the position controller until the arm is there,
        then start the plan (and recording) at that pose."""
        if self.t_settle0 is None:
            self.t_settle0 = now
        pos = Float64MultiArray()
        pos.data = [float(x) for x in self.pos_cmd]
        self.pub_pos.publish(pos)
        self.pub_cmd_vel.publish(Twist())
        if float(np.max(np.abs(self.pos_cmd - self.q))) < self.settle_tol:
            self._settle_ok += 1
        else:
            self._settle_ok = 0
        if self._settle_ok >= self.settle_steps or (now - self.t_settle0) > self.settle_timeout:
            self.phase = 'plan'
            self.t_plan0 = now
            self.get_logger().info(
                f'settled at q_start (|q-q_start| '
                f'{np.degrees(np.max(np.abs(self.q_start - self.q))):.1f} deg); starting plan')

    # ----------------------------------------------------------------
    def step(self):
        if self.q is None or self.qd is None:
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t_start is None:
            self.t_start = now
            self.T_prev = now
            return
        dt = float(np.clip(now - self.T_prev, 1e-4, 0.02))
        self.T_prev = now
        self._rate_win.append(dt)
        if len(self._rate_win) > 500:
            self._rate_win.pop(0)

        T = now - self.t_start

        if self.phase == 'snap':
            # ---- startup: drive a position controller to q_start, then hand the
            # joints to the effort controller, so the run STARTS at q_start.
            self._do_snap(now)
            return

        if self.phase == 'settle':
            # ---- position mode: hold q_start until the arm is there, then start
            # the plan (and the recording), so the run begins at the start point.
            self._do_settle(now)
            return

        if self.t_plan0 is None:
            self.t_plan0 = now

        Tplan = now - self.t_plan0
        moving = Tplan < self.T_end
        Tc = float(np.clip(Tplan, 0.0, self.T_end))
        qr = self.splQ(Tc)
        if moving:
            qdr = self.splQd(Tc)
            qddr = self.splQdd(Tc)
        else:
            qdr = np.zeros(4)
            qddr = np.zeros(4)
        b0 = self.splB(Tc)
        if moving:
            b1 = self.splBd(Tc)
            b2 = self.splBdd(Tc)                # feedforward coupling (base driven kinematically)
        else:
            b1 = np.zeros(3)
            b2 = np.zeros(3)
        # ---- arm command: joint-space replay OR computed torque ----
        e = qr - self.q
        if self.control_mode == 'position':
            # Replay the planned joint trajectory via the position controller:
            # exact joint coordinates, no effort jitter.
            pos = Float64MultiArray()
            pos.data = [float(x) for x in (self.sign * qr)]
            self.pub_pos.publish(pos)
            tau = np.zeros(4)     # only for logging
        else:
            bs = dict(psi=float(b0[2]), psid=float(b1[2]), psidd=float(b2[2]),
                      v=(float(b1[0]), float(b1[1])), a=(float(b2[0]), float(b2[1])))
            if self._M is None or self._dyn_cnt % self.dyn_stride == 0:
                self._M, self._bias, self._g = joint_dynamics(self.q, self.qd, bs, ARM_HAT)
            self._dyn_cnt += 1
            # Conditional integration: only wind up when on-trajectory in the
            # plan phase, otherwise bleed the integrator so it cannot saturate.
            if self.phase == 'plan' and float(np.max(np.abs(e))) < self.ki_gate:
                self.eint = np.clip(self.eint + dt * e, -self.ki_clip, self.ki_clip)
            else:
                self.eint *= 0.9
            a_cmd = qddr + KD * (qdr - self.qd) + KP * e + KI * self.eint
            tau = np.clip(self._M @ a_cmd + self._bias + self._g, -TAU_MAX, TAU_MAX)
            msg = Float64MultiArray()
            msg.data = [float(x) for x in (self.sign * tau)]
            self.pub_tau.publish(msg)

        # Planned base pose comes from the canonical frame transform.
        p_base_plan, R_base_plan = FR.base_pose(np.array([float(b0[0]), float(b0[1])]), float(b0[2]))

        # Base velocity = feedforward (plan) + P correction.  The correction uses
        # the measured base *offset* from the first /odom sample vs the planned
        # offset (b0), so it works whatever frame /odom uses, and it cannot run
        # away (bounded).
        vx, vy, wz = float(b1[0]), float(b1[1]), float(b1[2])
        self._base_err = None
        if self.p_base is not None:
            if self._odom0 is None:
                self._odom0 = (self.p_base[0], self.p_base[1], self.p_base_yaw)
            dxm = self.p_base[0] - self._odom0[0]
            dym = self.p_base[1] - self._odom0[1]
            dpsim = self.p_base_yaw - self._odom0[2]
            dpsim = float(np.arctan2(np.sin(dpsim), np.cos(dpsim)))
            ex = float(np.clip(float(b0[0]) - dxm, -0.5, 0.5))
            ey = float(np.clip(float(b0[1]) - dym, -0.5, 0.5))
            eyaw = float(b0[2]) - dpsim
            eyaw = float(np.clip(np.arctan2(np.sin(eyaw), np.cos(eyaw)), -0.5, 0.5))
            self._base_err = (ex, ey, eyaw)
            vx += self.base_kp * ex
            vy += self.base_kp * ey
            wz += self.base_kp_yaw * eyaw
        # The plan velocity is world-frame, but gazebo_ros_planar_move expects
        # cmd_vel.linear in the base frame (it rotates by the model yaw), so
        # rotate world -> base by the current yaw.
        yaw = self.p_base_yaw if self.p_base is not None else float(b0[2])
        cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
        vcmd = Twist()
        vcmd.linear.x = cy * vx + sy * vy
        vcmd.linear.y = -sy * vx + cy * vy
        vcmd.angular.z = wz
        self.pub_cmd_vel.publish(vcmd)

        # Record the measured run (~50 Hz, plan time) for gazebo_gif.
        if self._rec_f is not None and (Tplan - self._rec_last) >= 0.002:
            self._rec_last = Tplan
            if self.p_base is not None and self._odom0 is not None:
                # Record the base world pose regardless of the /odom frame.
                bx = FR.ARM_BASE[0] + (self.p_base[0] - self._odom0[0])
                by = FR.ARM_BASE[1] + (self.p_base[1] - self._odom0[1])
                dyaw = self.p_base_yaw - self._odom0[2]
                bpsi = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
            else:
                bx, by, bpsi = p_base_plan[0], p_base_plan[1], float(b0[2])
            self._rec_f.write(
                f'{Tplan:.4f},{Tplan:.4f},{bx:.5f},{by:.5f},{bpsi:.6f},'
                f'{self.q[0]:.6f},{self.q[1]:.6f},{self.q[2]:.6f},{self.q[3]:.6f}\n')
            self._rec_f.flush()

        # End the run by itself and render the Gazebo GIF.
        if self.exit_after and (not self._finishing) and Tplan > self.T_end + self.exit_hold:
            self._finish()
            return

        self._maybe_log(T, Tplan, e, tau, p_base_plan, R_base_plan, qr)

    # ----------------------------------------------------------------
    def _finish(self):
        """Close the recording, render the Gazebo GIF, and stop the node."""
        self._finishing = True
        self.get_logger().info('plan complete')
        if self._rec_f is not None:
            self._rec_f.close()
            self._rec_f = None
        if self._record and self.render_gif:
            try:
                from arm4r_gazebo.gazebo_gif import render_run
                out = render_run(self.scenario, data_dir=self.data_dir or None)
                self.get_logger().info(f'gazebo GIFs written under {out}')
            except Exception as ex:      # noqa: BLE001
                self.get_logger().warn(f'gazebo_gif failed: {ex}')
        if rclpy.ok():
            rclpy.shutdown()

    # ----------------------------------------------------------------
    def _maybe_log(self, T, Tplan, e, tau, p_base_plan, R_base_plan, qr):
        if T - self._last_log < 1.0:
            return
        self._last_log = T
        # Measure arm tracking against the planned base frame so the metric is
        # consistent with tcp_w's world definition (the base follows the plan's
        # base spline kinematically, so planned base == actual base up to error).
        tcp = FR.point_model_to_world(tcp_pos(self.q, ARM), p_base_plan, R_base_plan)
        # Pose audit: planned base pose vs /odom (frames.py is the reference).
        base_note = ''
        if self._base_err is not None:
            ex, ey, eyaw = self._base_err
            base_note = f' | base err=[{ex:+.3f} {ey:+.3f}]m yaw {np.degrees(eyaw):+.1f}deg'
        # tcp_w shares the T_real grid: at real time T_real[i] the planned point
        # corresponds to virtual tau_d[i], so interpolate straight over T_real.
        Tq = float(np.clip(Tplan, 0.0, self.T_end))
        tgt = np.array([np.interp(Tq, self.T_real, self.tcp_w[:, c]) for c in range(3)])
        err = float(np.linalg.norm(tcp - tgt) * 1e3)
        mean_dt = float(np.mean(self._rate_win)) if self._rate_win else float('nan')
        self.get_logger().info(
            f"T={T:5.2f}s phase={self.phase:5s} | tcp=[{tcp.round(2)}] err={err:5.1f}mm | "
            f"q=[{np.degrees(self.q).round(1)}] qr=[{np.degrees(qr).round(1)}] | "
            f"tau=[{tau.round(1)}]{base_note} | {1.0/mean_dt:.0f} Hz")
        if mean_dt > 1.6e-3 * 1.5 and not self._warned_slow:
            self._warned_slow = True
            self.get_logger().warn(
                f'controller step {mean_dt*1e3:.2f} ms exceeds budget; '
                f'consider rate_hz:=250 or a C++ node')


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if getattr(node, '_rec_f', None) is not None:
            node._rec_f.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
