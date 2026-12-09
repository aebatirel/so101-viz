"""Stream a plan to the arm through LeRobot's send_action.

- Joint targets go out at a fixed rate (30 Hz by default), interpolated from the 100 Hz plan; `speed` stretches
  time (0.5 = half speed, the default for a first run).
- The servos are position controlled with no integral term, so the shoulder sags under gravity. While the plan is
  slow (grasp, set-down) an outer integral term adds back the measured shortfall, at most a few degrees.
- After the grasp the jaw is checked: if it closed all the way to its target, nothing is in it, and the arm opens,
  backs up and goes home.
- Any arm joint more than `max_lag_deg` off the path it should have followed in the last `lag_window_s` (a
  collision, a stall), or Ctrl-C, stops the arm where it is (holding position, torque on). The window is the servos'
  normal following delay: on a fast swing they run about 0.25 s behind the stream (13 deg at 60 deg/s), which is not
  a stall; on the slow moves near objects the window covers only a few degrees, so the check stays as tight.
"""
import numpy as np

from .rig import N_ARM


class Abort(Exception):
    pass


def interp(Q, i):
    k = min(int(i), len(Q) - 2)
    f = i - k
    return (1 - f) * Q[k] + f * Q[k + 1]


class Executor:
    def __init__(self, arm, jmap, clock, kin, hz=30.0, speed=0.5, ki=2.0, i_max_deg=10.0, max_lag_deg=15.0,
                 lag_window_s=0.35):
        self.arm, self.jmap, self.clock, self.kin = arm, jmap, clock, kin
        self.lag_window_s = lag_window_s
        self.hz, self.speed, self.ki = hz, speed, ki
        self.i_max, self.max_lag = np.radians(i_max_deg), np.radians(max_lag_deg)
        self.I = np.zeros(N_ARM)
        self.log = []

    def read_q(self):
        return self.jmap.to_q(self.arm.read())

    def send_q(self, q):
        self.arm.send(self.jmap.to_action(q))

    def stop_here(self):
        try:
            self.send_q(self.read_q())
        except Exception:
            pass

    def run(self, Q, name):
        n = len(Q)
        Q = np.asarray(Q)
        win = max(1, int(round(self.lag_window_s * self.speed / 0.01)))     # plan steps in the lag window
        t0, k = self.clock.now(), 0
        try:
            while True:
                i = min(k / self.hz * self.speed / 0.01, n - 1)
                q_des = interp(Q, i)
                v_plan = np.abs(interp(Q, min(i + 1, n - 1)) - q_des)[:N_ARM] / 0.01 * self.speed
                q = self.read_q()
                err = q_des[:N_ARM] - q[:N_ARM]
                recent = np.vstack([Q[max(0, int(i) - win):int(i) + 1, :N_ARM], q_des[None, :N_ARM]])
                lo, hi = recent.min(0), recent.max(0)
                off = np.maximum(lo - q[:N_ARM], 0) + np.maximum(q[:N_ARM] - hi, 0)
                if off.max() > self.max_lag:
                    j = int(np.argmax(off))
                    raise Abort(f'joint {j + 1} is {np.degrees(off[j]):.0f} deg off its path ({np.degrees(err[j]):.0f} '
                                f'deg from its target) during {name}: blocked or stalled')
                slow = v_plan < 0.25
                self.I[slow] = np.clip(self.I[slow] + self.ki * err[slow] / self.hz, -self.i_max, self.i_max)
                cmd = q_des.copy()
                cmd[:N_ARM] += self.I
                self.send_q(cmd)
                self.log.append(dict(seg=name, t=round(self.clock.now() - t0, 3), q_des=q_des.round(4).tolist(),
                                     q=q.round(4).tolist()))
                if i >= n - 1:
                    return
                k += 1
                self.clock.sleep_until(t0 + k / self.hz)
        except KeyboardInterrupt:
            self.stop_here()
            raise Abort('stopped by you (Ctrl-C); the arm holds its position')
        except Abort:
            self.stop_here()
            raise

    def hold(self, T, name='hold'):
        """Keep the last target for T seconds (real time)."""
        q = np.array(self.log[-1]['q_des']) if self.log else self.read_q()
        self.run(np.repeat(q[None], max(2, int(T * 100 * self.speed) + 2), 0), name)


def execute(ex, plan, say=print):
    """Run the plan's segments with the grasp check. Returns a dict (result: done / grasp_miss)."""
    segs = dict(plan['segments'])
    q = ex.read_q()
    d = np.abs(q[:N_ARM] - plan['segments'][0][1][0][:N_ARM]).max()
    if d > np.radians(5):
        raise Abort(f'the arm moved {np.degrees(d):.0f} deg since the plan was made; plan again')
    say('approach')
    ex.run(segs['approach'], 'approach')
    p_meas, p_plan = ex.kin.tcp(ex.read_q())[0], ex.kin.tcp(segs['approach'][-1])[0]
    out = dict(approach_end_err_mm=round(float(np.linalg.norm(p_meas - p_plan)) * 1000, 1),
               approach_end_high_mm=round(float(p_meas[2] - p_plan[2]) * 1000, 1))
    if p_meas[2] - p_plan[2] > 0.012:                # stopped above the grasp height: a finger is on the object
        say(f'the gripper stopped {out["approach_end_high_mm"]:.0f} mm above the grasp height '
            f'(a finger is on the object?): backing off')
        ex.run(plan['abort'][0][1], 'abort')
        out['result'] = 'landed_on_object'
        return out
    say('grasp')
    ex.run(segs['grasp'], 'grasp')
    ex.hold(0.4, 'grasp_hold')
    q = ex.read_q()
    cmd = np.array(segs['grasp'][-1])
    gap, gap_cmd = ex.kin.gap(q[5]), ex.kin.gap(cmd[5])
    w = plan['grasp']['width']
    # the object stopped the jaw before its target. A box squeezed across its long side may turn and end up held
    # across its narrow side: that is a grasp too
    w_min = min(w, plan['object']['width'])
    holding = gap - gap_cmd > 0.4 * (w_min - gap_cmd)
    out.update(gap_measured=round(gap, 4), gap_commanded=round(gap_cmd, 4), width_expected=round(w, 4))
    if not holding:
        say(f'the jaw closed to {gap * 1000:.0f} mm (object {w * 1000:.0f} mm): nothing in the gripper, backing off')
        ex.run(plan['abort'][0][1], 'abort')
        out['result'] = 'grasp_miss'
        return out
    say(f'holding (jaw stopped at {gap * 1000:.0f} mm, target {gap_cmd * 1000:.0f} mm): carrying')
    ex.run(segs['carry'], 'carry')
    say('returning')
    ex.run(segs['return'], 'return')
    out['result'] = 'done'
    return out
