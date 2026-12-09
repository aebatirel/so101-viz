"""Replay a real run's commands on the simulated arm and compare the simulated joint angles with the real ones.

A real run (`rec.json` from the bowl program's --record) holds the plan's joint angles as streamed at 30 Hz (`cmd`,
without the executor's sag correction) and the angles the encoders measured (`meas`), both in model radians. The
replay sends the same stream through the same chain as on the real arm (home/executor.py, the bowl code's rawarm.py):

  plan angle  ->  + the executor's sag-correcting integral (recomputed here from the simulated readings)
              ->  LeRobot-style clip: at most `max_step` from the present reading
              ->  servo motion profile: the STS3215's Goal_Velocity and Acceleration caps (optional)
              ->  position loop (MuJoCo position actuator, the official SO-101 servo model, optionally rescaled)
              ->  encoder: 4096 ticks per turn

Ground truth here is the real arm's measurement; nothing in the kit reads it. Gripper angles are simulated but not
scored: there is no bowl in the replay, so the jaws close fully where the real ones stopped on the rim. A payload at
the gripper can stand in for the bowl between grasp and release.

    python -m home.replay_real RUN_DIR [RUN_DIR ...] [--model official|caps|fitted] [--params fit.json]
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.rig import arm_spec  # noqa: E402

N_ARM = 5
TICK = 2 * np.pi / 4096
HZ = 30.0
# rawarm.py CAPS: Goal_Velocity (ticks/s) and Acceleration (x100 ticks/s^2) per servo, as set on the owner's arm
CAPS = dict(shoulder_pan=(1000, 25), shoulder_lift=(1000, 28), elbow_flex=(1200, 32), wrist_flex=(1700, 52),
            wrist_roll=(1700, 52), gripper=(2200, 90))
CAP_V = np.array([v for v, _ in CAPS.values()]) * TICK                 # rad/s
CAP_A = np.array([a for _, a in CAPS.values()]) * 100 * TICK           # rad/s^2

# parameters of the servo model; 'official' is the unmodified MJCF (kp 17.8, damping 0.6, armature 0.028,
# frictionloss 0.052, force 3.35 for every joint), with no motion profile
# stick-slip (optional): fs = static friction (Nm) while a joint is stuck (|qdot| < v_stick), frictionloss (kinetic)
# once it moves; None = no stick-slip
DEFAULT = dict(profile=False, kp_scale=[1.0] * 6, damping=[None] * 6, frictionloss=[None] * 6, force_scale=1.0,
               payload_kg=0.0, deadband_ticks=0, lag_steps=0, v_scale=1.0, a_scale=1.0, fs=[None] * 6,
               v_stick=0.01, armature=[None] * 6)
# v_stick: one value for every joint, or a list of 6; armature: per joint rotor inertia (kg m^2), None = official


def load_rec(run):
    d = json.load(open(os.path.join(run, 'rec.json')))
    cmd, meas = np.array(d['cmd']), np.array(d['meas'])
    ph = [(t, n) for t, n in d['phases']]
    return d, cmd, meas, ph


def carry_window(ph):
    """(t_start, t_end) between the jaws closing on the bowl and opening again, or None."""
    t = dict((n, tt) for tt, n in ph)
    if 'lift' in t and 'release' in t:
        return t['lift'] - 1.0, t['release'] + 0.5          # grasp closes about 1 s before the lift starts
    return None


class Servos:
    """The STS3215's own motion profile: the internal target moves towards the goal at up to v_max with acceleration
    a_max, re-planned from its present state at every new goal (trapezoid)."""

    def __init__(self, s0, v_max, a_max):
        self.s, self.v = s0.copy(), np.zeros_like(s0)
        self.vm, self.am = v_max, a_max

    def step(self, goal, dt):
        e = goal - self.s
        stop = self.v ** 2 / (2 * self.am)                    # distance needed to stop
        same = np.sign(self.v) == np.sign(e)
        accel = np.where((np.abs(e) > stop) | ~same, np.sign(e), -np.sign(self.v))
        v = np.clip(self.v + accel * self.am * dt, -self.vm, self.vm)
        # do not overshoot the goal
        s = self.s + v * dt
        crossed = np.sign(goal - s) != np.sign(e)
        s = np.where(crossed, goal, s)
        v = np.where(crossed, 0.0, v)
        self.s, self.v = s, v
        return s


def build_model(p):
    spec = arm_spec()
    if p['payload_kg'] > 0:
        tcp = [x for x in spec.body('gripper').sites if x.name == 'tcp'][0]
        b = spec.body('gripper').add_body(name='payload', pos=list(tcp.pos))     # the bowl, as a point at the TCP
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], contype=0, conaffinity=0,
                   mass=1e-6, group=3)
    m = spec.compile()
    for j in range(6):
        k = m.actuator_gainprm[j, 0] * p['kp_scale'][j]
        m.actuator_gainprm[j, 0] = k
        m.actuator_biasprm[j, 1] = -k
        m.actuator_forcerange[j] *= p['force_scale']
        if p['damping'][j] is not None:
            m.dof_damping[j] = p['damping'][j]
        if p['frictionloss'][j] is not None:
            m.dof_frictionloss[j] = p['frictionloss'][j]
        if p.get('armature', [None] * 6)[j] is not None:
            m.dof_armature[j] = p['armature'][j]
    return m


def replay(run, p=None, ki=2.0, i_max_deg=10.0, max_step_deg=8.0):
    """Simulate the run. Returns dict(t, sim (k x 6, at the real reading times), real (k x 6), cmd)."""
    p = {**DEFAULT, **(p or {})}
    d, cmd, meas, ph = load_rec(run)
    m = build_model(p)
    data = mujoco.MjData(m)
    pay = m.body('payload').id if p['payload_kg'] > 0 else None
    cw = carry_window(ph) if pay is not None else None
    q0 = meas[0, 1:7]
    data.qpos[:6] = q0
    data.ctrl[:6] = q0
    mujoco.mj_forward(m, data)
    servo = Servos(q0.copy(), CAP_V * p['v_scale'], CAP_A * p['a_scale'])
    fk = m.dof_frictionloss[:6].copy()
    fs = np.array([fk[j] if p['fs'][j] is None else p['fs'][j] for j in range(6)])
    stick = any(x is not None for x in p['fs'])
    v_stick = np.broadcast_to(np.asarray(p['v_stick'], float), (6,))
    I = np.zeros(N_ARM)
    i_max, step = np.radians(i_max_deg), np.radians(max_step_deg)
    t_sim0 = cmd[0, 0]
    data.time = 0.0
    out_t, out_q = [], []
    goals = []                                                   # for a command delay of lag_steps

    def read():
        q = data.qpos[:6].copy()
        return np.round(q / TICK) * TICK

    for k in range(len(cmd)):
        t_k = cmd[k, 0] - t_sim0
        # advance physics to this command's time
        while data.time < t_k - 1e-9:
            if cw is not None:
                on = cw[0] - t_sim0 <= data.time <= cw[1] - t_sim0
                m.body_mass[pay] = p['payload_kg'] if on else 1e-6
            g = goals[-1 - p['lag_steps']] if len(goals) > p['lag_steps'] else (goals[0] if goals else q0)
            s = servo.step(g, m.opt.timestep) if p['profile'] else g
            if p['deadband_ticks']:
                e = s - data.qpos[:6]
                s = np.where(np.abs(e) < p['deadband_ticks'] * TICK, data.qpos[:6], s)
            data.ctrl[:6] = s
            if stick:
                m.dof_frictionloss[:6] = np.where(np.abs(data.qvel[:6]) < v_stick, fs, fk)
            mujoco.mj_step(m, data)
        q = read()
        out_t.append(data.time)
        out_q.append(q)
        q_des = cmd[k, 1:7]
        nxt = cmd[min(k + 1, len(cmd) - 1), 1:7]
        v_plan = np.abs(nxt - q_des)[:N_ARM] * HZ
        err = q_des[:N_ARM] - q[:N_ARM]
        slow = v_plan < 0.25
        I[slow] = np.clip(I[slow] + ki * err[slow] / HZ, -i_max, i_max)
        goal = q_des.copy()
        goal[:N_ARM] += I
        goal = np.clip(goal, q - step, q + step)
        goals.append(goal)
    out_t, out_q = np.array(out_t), np.array(out_q)
    # compare at the real reading times
    tr = meas[:, 0] - t_sim0
    keep = (tr >= 0) & (tr <= out_t[-1])
    sim = np.stack([np.interp(tr[keep], out_t, out_q[:, j]) for j in range(6)], 1)
    return dict(t=tr[keep], sim=sim, real=meas[keep, 1:7], cmd=cmd, phases=ph, speed=d['speed'], result=d['result'])


JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']


def shake(t, Q, t_plan, Q_plan, win=31, min_speed=np.radians(1.0)):
    """Per joint: std (deg) of the angle minus its own 1 s smooth fit, at 30 Hz, while the plan moves that joint
    faster than min_speed. The arm's wiggle (see home/wiggle_metric.py)."""
    from scipy.signal import savgol_filter
    tg = np.arange(t[0], t[-1], 1 / HZ)
    Q = np.stack([np.interp(tg, t, Q[:, j]) for j in range(N_ARM)], 1)
    hp = Q - savgol_filter(Q, win, 2, axis=0)
    P = np.stack([np.interp(tg, t_plan, Q_plan[:, j]) for j in range(N_ARM)], 1)
    v = np.abs(np.gradient(P, tg, axis=0))
    out = []
    for j in range(N_ARM):
        k = v[:, j] > min_speed
        k[:win] = k[-win:] = False
        out.append(np.degrees(hp[k, j].std()) if k.sum() > 10 else 0.0)
    return np.array(out)


BANDS = ((0.7, 3.2), (3.5, 7.5))           # Hz: the slow stick-slip, and the real pan's faster buzz


def bands(t, Q, t_plan, Q_plan, min_speed=np.radians(1.0)):
    """Per joint and band (BANDS): RMS (deg) of the 30 Hz angle band-passed (4th-order Butterworth, zero phase),
    while the plan moves that joint. Returns a 2 x 5 array (row 0 slow band, row 1 fast band)."""
    from scipy.signal import butter, sosfiltfilt
    tg = np.arange(t[0], t[-1], 1 / HZ)
    Q = np.stack([np.interp(tg, t, Q[:, j]) for j in range(N_ARM)], 1)
    P = np.stack([np.interp(tg, t_plan, Q_plan[:, j]) for j in range(N_ARM)], 1)
    v = np.abs(np.gradient(P, tg, axis=0))
    out = np.zeros((len(BANDS), N_ARM))
    for b, (f0, f1) in enumerate(BANDS):
        bp = np.degrees(sosfiltfilt(butter(4, [f0, f1], btype='band', fs=HZ, output='sos'), Q, axis=0))
        for j in range(N_ARM):
            k = v[:, j] > min_speed
            k[:30] = k[-30:] = False
            out[b, j] = np.sqrt((bp[k, j] ** 2).mean()) if k.sum() > 10 else 0.0
    return out


def score(r):
    """Per arm joint: RMS and max of sim - real (deg), the real tracking error (real - plan) for scale, and the
    shake (deg) of sim and real."""
    e = np.degrees(r['sim'][:, :N_ARM] - r['real'][:, :N_ARM])
    tp = r['cmd'][:, 0] - r['cmd'][0, 0]
    c = np.stack([np.interp(r['t'], tp, r['cmd'][:, j + 1]) for j in range(N_ARM)], 1)
    lag = np.degrees(r['real'][:, :N_ARM] - c)
    Qp = r['cmd'][:, 1:1 + N_ARM]
    return dict(rms=np.sqrt((e ** 2).mean(0)), max=np.abs(e).max(0), real_lag_rms=np.sqrt((lag ** 2).mean(0)),
                shake_sim=shake(r['t'], r['sim'], tp, Qp), shake_real=shake(r['t'], r['real'], tp, Qp),
                bands_sim=bands(r['t'], r['sim'], tp, Qp), bands_real=bands(r['t'], r['real'], tp, Qp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--model', default='official', choices=['official', 'caps', 'fitted'])
    ap.add_argument('--params', help='json with servo parameters (for --model fitted)')
    a = ap.parse_args()
    p = dict(DEFAULT)
    if a.model == 'caps':
        p['profile'] = True
    elif a.model == 'fitted':
        p.update(json.load(open(a.params))['params'])
    for run in a.runs:
        s = score(replay(run, p))
        print(os.path.basename(run.rstrip('/')), a.model,
              ' '.join(f'{j[:8]} {s["rms"][i]:.2f}/{s["max"][i]:.1f}' for i, j in enumerate(JOINTS)),
              '| real lag rms', ' '.join(f'{x:.2f}' for x in s['real_lag_rms']))


if __name__ == '__main__':
    main()
