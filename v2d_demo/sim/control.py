"""Arm control for the SO-101 in MuJoCo: inverse kinematics, joint-space tracking with an outer integrator
(what one would also run on the real servos, which report their positions), the jaw model, and Roman Klis's
FMM + dynamical-system planner (ros2_ws/src/arm4r_gazebo/arm4r_gazebo/plan_offline.py) for the carry move.
"""
import os
import sys

import mujoco
import numpy as np

from .scene import FIXED_FACE_X, MOVING_PAD

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N_ARM = 5          # pan, lift, elbow, wrist flex, wrist roll; joint 6 is the jaw


def rot_err(R_target, R):
    """World-frame rotation vector taking R to R_target."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R_target @ R.T).ravel())
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, q[0]) * q[1:] / s


def topdown_R(closing_az):
    """Gripper orientation: tool axis (-z) straight down, closing axis (+x, fixed -> moving jaw) horizontal."""
    x = np.array([np.cos(closing_az), np.sin(closing_az), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    return np.stack([x, np.cross(z, x), z], 1)


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


class Robot:
    def __init__(self, model, data, ki=4.0, ctrl_dt=0.01):
        self.m, self.d = model, data
        self.dk = mujoco.MjData(model)                 # scratch data for kinematics
        self.sid = model.site('tcp').id
        self.lo, self.hi = model.jnt_range[:6, 0].copy(), model.jnt_range[:6, 1].copy()
        self.ki, self.ctrl_dt = ki, ctrl_dt
        self.n_sub = int(round(ctrl_dt / model.opt.timestep))
        self.I = np.zeros(N_ARM)
        self.q_des = data.qpos[:6].copy()
        self.t = 0.0
        self.hooks = []                                 # called every control tick (video, logging)
        self._jaw_table()

    # ---------- kinematics ----------
    def fk(self, q):
        self.dk.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.dk)
        return self.dk.site_xpos[self.sid].copy(), self.dk.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=80, w_rot=0.25, lam=1e-3, tol=2e-4):
        q = np.array(q0, float).copy()
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            self.dk.qpos[:6] = q
            mujoco.mj_kinematics(self.m, self.dk)
            mujoco.mj_comPos(self.m, self.dk)
            x, Rc = self.dk.site_xpos[self.sid], self.dk.site_xmat[self.sid].reshape(3, 3)
            e = np.r_[p - x, w_rot * rot_err(R, Rc)]
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol * w_rot:
                break
            mujoco.mj_jacSite(self.m, self.dk, jp, jr, self.sid)
            J = np.r_[jp[:, :N_ARM], w_rot * jr[:, :N_ARM]]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q[:N_ARM] = np.clip(q[:N_ARM] + dq, self.lo[:N_ARM], self.hi[:N_ARM])
        x, Rc = self.fk(q)
        return q, float(np.linalg.norm(p - x)), float(np.linalg.norm(rot_err(R, Rc)))

    # ---------- jaw ----------
    def _jaw_table(self):
        face_j = np.array(MOVING_PAD['pos']) - np.array([MOVING_PAD['size'][0], 0, 0])
        jid, gid = self.m.body('moving_jaw_so101_v1').id, self.m.body('gripper').id
        qs = np.linspace(self.lo[5], self.hi[5], 300)
        gaps = []
        for q in qs:
            self.dk.qpos[:6] = 0
            self.dk.qpos[5] = q
            mujoco.mj_kinematics(self.m, self.dk)
            pw = self.dk.xpos[jid] + self.dk.xmat[jid].reshape(3, 3) @ face_j
            pg = (pw - self.dk.xpos[gid]) @ self.dk.xmat[gid].reshape(3, 3)
            gaps.append(pg[0] - FIXED_FACE_X)
        gaps = np.array(gaps)
        k = int(np.argmax(gaps))                       # monotonic part only
        self.jaw_q, self.jaw_gap = qs[:k + 1], gaps[:k + 1]

    def q_for_gap(self, gap):
        return float(np.interp(gap, self.jaw_gap, self.jaw_q))

    def gap_now(self):
        return float(np.interp(self.d.qpos[5], self.jaw_q, self.jaw_gap))

    # ---------- execution ----------
    def tick(self, q_arm_des, jaw_des):
        q = self.d.qpos[:N_ARM]
        self.I = np.clip(self.I + self.ki * (q_arm_des - q) * self.ctrl_dt, -0.2, 0.2)
        self.d.ctrl[:N_ARM] = q_arm_des + self.I
        self.d.ctrl[5] = jaw_des
        self.q_des[:N_ARM], self.q_des[5] = q_arm_des, jaw_des
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        self.t += self.ctrl_dt
        for h in self.hooks:
            h(self)

    def hold(self, T, jaw=None):
        jaw = self.q_des[5] if jaw is None else jaw
        for _ in range(int(round(T / self.ctrl_dt))):
            self.tick(self.q_des[:N_ARM].copy(), jaw)

    def move_joints(self, q_target, T, jaw=None):
        q0 = self.q_des[:N_ARM].copy()
        j0 = self.q_des[5]
        j1 = j0 if jaw is None else jaw
        n = max(1, int(round(T / self.ctrl_dt)))
        for i in range(1, n + 1):
            s = min_jerk(i / n)
            self.tick(q0 + s * (np.asarray(q_target)[:N_ARM] - q0), j0 + s * (j1 - j0))

    def follow(self, path_fn, R_fn, T, jaw_fn=None, max_pos_err=0.004, w_rot=0.25):
        """Track a TCP pose path p(s), R(s), s in [0, 1] over T seconds (IK warm-started every tick)."""
        n = max(1, int(round(T / self.ctrl_dt)))
        q = self.q_des.copy()
        worst = 0.0
        for i in range(1, n + 1):
            s = i / n
            q, ep, er = self.ik(path_fn(s), R_fn(s), q, w_rot=w_rot)
            worst = max(worst, ep)
            self.tick(q[:N_ARM].copy(), self.q_des[5] if jaw_fn is None else jaw_fn(s))
        return worst <= max_pos_err, worst

    def move_line(self, p1, R, T, jaw_fn=None, w_rot=0.25):
        p0, _ = self.fk(self.q_des)
        return self.follow(lambda s: p0 + min_jerk(s) * (np.asarray(p1) - p0), lambda s: R, T, jaw_fn, w_rot=w_rot)

    def ik_relaxed(self, p, R, q0, tol=0.003):
        """Vertical tool if reachable, otherwise let the tool tilt (the SO-101 wrist flex stops at 95 deg)."""
        q, ep, er = self.ik(p, R, q0)
        if ep > tol:
            q, ep, er = self.ik(p, R, q, w_rot=0.05, iters=150)
        return q, ep, er


def roman_ds_path(start, goal, boxes, m_safe, extent, res=0.01, v_ds=0.15):
    """Path from Roman Klis's planner (plan_offline.plan_reference): FMM travel time on the scene's signed
    distance field + a velocity field towards the goal with a control-barrier safety term. Constants are scaled
    from his room-scale defaults to a table top. Returns positions sampled every DT_REF (0.01 s)."""
    sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'arm4r_gazebo'))
    import arm4r_gazebo.plan_offline as po
    po.RES, po.SEED_R, po.M_SAFE = res, 1.5 * res, m_safe
    po.V_DS, po.R_SLOW, po.R_BLEND, po.CART_W, po.ALPHA_CBF = v_ds, 0.06, 0.12, 0.2, 5.0
    po.DT_REF = 0.01
    scene = dict(obstacles=[], walls=[], boxes=[tuple(b) for b in boxes], goal=np.asarray(goal, float),
                 start=np.asarray(start, float), res=res, box=extent)
    ref = po.plan_reference(scene)
    x = ref['x_ref']
    clear = ref['SDF'].sample(x) - m_safe
    return x, float(clear.min())
