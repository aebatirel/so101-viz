"""Plan a pick-and-place for the arm on your table, with the grasp rules and the learned carry motion of the
simulation (sim/pick_place.py, objective 4), as joint trajectories sampled every 10 ms.

  approach  joint move to above the object, straight down with the jaw open (fixed jaw just outside the wall)
  grasp     close the jaw in the human's closing time; the executor then checks the jaw stopped on the object
  carry     the motion learned from the video (demo_ep11.json): lift, carry and slow set-down, along a route that
            curves around the robot's base; wait (human's release wait), open, lift the gripper clear
  return    joint move back to where the arm started

Nothing here touches hardware. The plan is checked before it is returned: every IK solution within 3 mm, every
point of the gripper above the table, joint speeds within limits.
"""
import numpy as np
import mujoco

from .rig import Kin, N_ARM
from sim.control import Robot, min_jerk, rot_err, topdown_R
from sim.demo_motion import DemoMotion, path_features
from sim.pick_place import load_demo, rot_z, task_from_demo, turn_direction, wrap
from sim.scene import PAD_HALF_H, ROBOT_BOX

FIXED_CLEAR = 0.011       # fixed-jaw face this far outside the object's wall at the grasp
OPEN_MARGIN = 0.025       # jaw opened this much wider than the object (+ the fixed clearance)
TIP_BELOW_TCP = 0.018     # fingertips below the TCP (the TCP is at the middle of the pads)
PALM_ABOVE_TCP = 0.0425   # underside of the gripper body above the TCP (the object's top must stay below it)
TIP_ABOVE_TABLE = 0.005   # lowest fingertip height at the grasp
MAX_GAP = 0.09            # widest usable jaw opening
LIMIT_MARGIN_DEG = 3.5    # plan at least this far from each arm joint's limit (calibration error, see KinRobot)
PRE_CLEAR = 0.012         # fingertips this far above the object's top before the final descent
MAX_TILT = 0.5            # rad: how far the gripper may lean from vertical above the object (wrist flex stop)
RELAX = 0.012             # IK orientation weight where leaning is allowed (1.2 cm of position ~ 1 rad of tilt)
VERT = 0.25               # IK orientation weight at the grasp and the set-down (gripper vertical)


FLOW = 0.6               # how much of the shorter of two moves overlaps (KinRobot.flow), between moves in free air
FLOW_CORNER = 0.15       # ... at a corner near something (the table, a rim): the corner is cut by ~3 % of each move
A_LINE = 0.10            # m/s^2: the straight moves' speed changes (speed_profile)
BRAKE_DEG_S2 = 200.0  # tracking a path, a joint eases into its (planning) limit at this deceleration (KinRobot.ik;
                      # at full speed: the executor's half speed makes it a quarter of this)
IK_TOL = 1e-5   # m: the IK solves each tick to this. sim.control's 0.2 mm let the joints stand still one tick and catch
                # up the next wherever the hand moves under 20 mm/s (the creeps onto the lid and the rim): a stair-step


class KinRobot(Robot):
    """The simulation's controller (move_joints, move_line, follow ...) with the physics replaced by recording:
    each control tick appends the commanded joint angles to the plan.

    Every move is rest to rest (min-jerk). flow() blends the next move into the one before it: the next one starts
    before that one has finished and the two run at once (their joint displacements add up), so the arm does not stop
    between them and the corner between them is rounded. A blend changes the path only while both moves run; where
    no blend is asked for, the plan is exactly as recorded. segments() returns the blended plan."""

    def __init__(self, model, q0):
        d = mujoco.MjData(model)
        d.qpos[:6] = q0
        mujoco.mj_kinematics(model, d)
        super().__init__(model, d)
        # plan inside the joint limits: the joint zeros are known to a few degrees only (steps 1 and 3), and a joint
        # that reaches its real stop before the believed angle leaves the hand off target. The start pose itself may
        # sit near a limit (a folded rest), so the margin never takes away a range the arm already occupies.
        q0 = np.asarray(q0, float)
        m = np.radians(LIMIT_MARGIN_DEG)
        self.lo[:N_ARM] = np.minimum(self.lo[:N_ARM] + m, q0[:N_ARM])
        self.hi[:N_ARM] = np.maximum(self.hi[:N_ARM] - m, q0[:N_ARM])
        self.traj = [q0.copy()]
        self.marks = []
        self.pieces = [0]          # index into traj where each move starts
        self.ik_tol = IK_TOL
        self.p_target = None       # the hand's target at the last tick of a tracked move (see start_point)
        self.blend = {}            # move number -> its overlap with the move before it (a fraction of the shorter)
        self._flow = 0.0

    # ---------- moves and their blending ----------

    def ik(self, p, R, q0, iters=80, w_rot=0.25, lam=1e-3, tol=None, brake=False):
        """sim.control's IK (damped least squares), solved to tol. brake (tracking a path tick by tick, q0 the last
        tick's pose): a joint heading for its limit moves at most as fast as it could still stop in the room left,
        decelerating at BRAKE_DEG_S2, so it eases into the limit and the others take over smoothly. Clipping it at
        the limit alone halted it within a tick at full speed and made the others jump (the wrist flex at its +94 deg
        stop early in the carry and in the release: 20 deg/s steps)."""
        tol = self.ik_tol if tol is None else tol
        q = np.array(q0, float).copy()
        m, d = self.m, self.dk
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = self.lo[:N_ARM].copy(), self.hi[:N_ARM].copy()
        if brake:
            a, q1 = np.radians(BRAKE_DEG_S2), q[:N_ARM].copy()
            hi = np.minimum(hi, q1 + np.sqrt(2 * a * np.maximum(hi - q1, 0)) * self.ctrl_dt)
            lo = np.maximum(lo, q1 - np.sqrt(2 * a * np.maximum(q1 - lo, 0)) * self.ctrl_dt)
        for _ in range(iters):
            d.qpos[:6] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            x, Rc = d.site_xpos[self.sid], d.site_xmat[self.sid].reshape(3, 3)
            e = np.r_[p - x, w_rot * rot_err(R, Rc)]
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol * w_rot:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.r_[jp[:, :N_ARM], w_rot * jr[:, :N_ARM]]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q[:N_ARM] = np.clip(q[:N_ARM] + dq, lo, hi)
        x, Rc = self.fk(q)
        return q, float(np.linalg.norm(p - x)), float(np.linalg.norm(rot_err(R, Rc)))
    def piece(self):
        """Mark the start of a move (every move primitive calls it)."""
        i = len(self.traj) - 1
        if i != self.pieces[-1]:
            self.pieces.append(i)
        if self._flow and len(self.pieces) > 1:
            self.blend[len(self.pieces) - 1] = self._flow
        self._flow = 0.0

    def flow(self, frac=0.5):
        """Start the next move while this one still has `frac` of the shorter move's duration to go."""
        self._flow = float(frac)

    def hold(self, T, jaw=None):
        self.piece()
        super().hold(T, jaw)

    def move_joints(self, q_target, T, jaw=None):
        self.piece()
        if np.abs(np.asarray(q_target)[:N_ARM] - self.q_des[:N_ARM]).max() > 1e-9:
            self.p_target = None
        super().move_joints(q_target, T, jaw)

    def _timeline(self):
        N = len(self.traj) - 1
        b = np.array(self.pieces + [N])
        L = np.diff(b)
        S = [0]
        for k in range(1, len(L)):
            O = int(round(self.blend.get(k, 0.0) * min(L[k - 1], L[k])))
            S.append(S[-1] + L[k - 1] - O)
        return b[:-1], L, np.array(S)

    def new_index(self, j, at='start'):
        """Where sample j of the recorded plan is in the blended plan. If j is where a move blended into the one
        before it starts: at 'start' (of the new move), 'end' (of the one before) or 'mid' (of the overlap)."""
        b, L, S = self._timeline()
        k = int(np.searchsorted(b, j, side='right') - 1)
        out = S[k] + (j - b[k])
        if k > 0 and j == b[k]:
            end_prev = S[k - 1] + L[k - 1]
            out = {'start': S[k], 'end': end_prev, 'mid': (S[k] + end_prev) // 2}[at]
        return int(out)

    def blended(self):
        Q = np.array(self.traj)
        b, L, S = self._timeline()
        T = int((S + L).max()) if len(L) else 0
        out = np.repeat(Q[:1], T + 1, 0)
        t = np.arange(T + 1)
        for bk, Lk, Sk in zip(b, L, S):
            if Lk:
                out += Q[bk + np.clip(t - Sk, 0, Lk)] - Q[bk]
        return out

    def tick(self, q_arm_des, jaw_des):
        self.q_des[:N_ARM], self.q_des[5] = q_arm_des, jaw_des
        self.d.qpos[:6] = self.q_des
        self.t += self.ctrl_dt
        self.traj.append(self.q_des.copy())
        for h in self.hooks:
            h(self)

    def gap_now(self):
        return float(np.interp(self.q_des[5], self.jaw_q, self.jaw_gap))

    def cut(self, name, at='mid'):
        """End a segment here (lid.py etc. run segments one by one, checking things in between). Inside a blend: see
        new_index."""
        self.marks.append((name, len(self.traj) - 1, at))

    def segments(self):
        Q = self.blended()
        out, i0 = [], 0
        for name, i1, at in self.marks:
            j1 = self.new_index(i1, at)
            out.append((name, Q[i0:j1 + 1]))
            i0 = j1
        return out


def _brake(rb):
    """ik's brake for a robot that has it (KinRobot; the simulation's Robot does not)."""
    return dict(brake=True) if isinstance(rb, KinRobot) else {}


def start_point(rb):
    """Where a straight move starts: the last tracked move's target if the hand is still there (within 3 mm), else
    where the hand is. Where a joint is held at its limit the hand falls a little short of its target; a move that
    started from where it is would re-solve the IK for a slightly different target and the joints would jump (0.15
    deg in one tick from the carry into the lowering)."""
    p = rb.fk(rb.q_des)[0]
    t = getattr(rb, 'p_target', None)
    return t.copy() if t is not None and np.linalg.norm(t - p) < 0.003 else p


def track(rb, p_fn, R_fn, T, w0, w1=None, jaw_fn=None, span=(0.0, 1.0)):
    """Robot.follow with the IK's orientation weight ramped from w0 to w1 over the motion: changing the weight
    between motions makes the IK re-solve abruptly (a joint jump); ramping it keeps the joints smooth. The ramp runs
    over the part `span` of the motion."""
    w1 = w0 if w1 is None else w1
    if hasattr(rb, 'piece'):
        rb.piece()
    n = max(1, int(round(T / rb.ctrl_dt)))
    q = rb.q_des.copy()
    worst = 0.0
    for i in range(1, n + 1):
        u = i / n
        r = min_jerk(float(np.clip((u - span[0]) / (span[1] - span[0]), 0, 1)))
        p = np.asarray(p_fn(u), float)
        q, ep, _ = rb.ik(p, R_fn(u), q, w_rot=w0 + (w1 - w0) * r, **_brake(rb))
        if isinstance(rb, KinRobot):
            rb.p_target = p
        worst = max(worst, ep)
        rb.tick(q[:N_ARM].copy(), rb.q_des[5] if jaw_fn is None else jaw_fn(u))
    return worst


def line(rb, p1, R, T, w0, w1=None, span=(0.0, 1.0)):
    p0 = start_point(rb)
    return track(rb, lambda u: p0 + min_jerk(u) * (np.asarray(p1) - p0), lambda u: R, T, w0, w1, span=span)


def _step(v0, v1, n):
    """n speeds stepping smoothly from v0 to v1 (3s^2 - 2s^3: no jump in the acceleration at either end)."""
    s = (np.arange(n) + 0.5) / n
    return v0 + (v1 - v0) * (3 * s * s - 2 * s ** 3)


def speed_profile(D, v_peak, x_slow, v_slow, x_stop=None, a=0.1, dt=0.01, v_start=None):
    """Distances along a straight move of length D, one every dt: from rest (or from v_start, already moving) up to
    at most v_peak, down to v_slow by x_slow from the start, v_slow on to the end, and then (x_stop: over that last
    distance) to rest at D; x_stop None: the move ends still moving at v_slow. Each change of speed takes 1.5 |dv| / a
    (the acceleration at most a). Returns (X, n_steady): n_steady, the sample from which the speed only falls."""
    v = []
    if v_start is None:
        vp = max(v_slow, min(v_peak, np.sqrt(max(0.0, x_slow * a / 0.75 + v_slow ** 2) / 2)))
        n_up = max(1, int(round(1.5 * vp / a / dt)))
        n_dn = int(round(1.5 * (vp - v_slow) / a / dt))
        d_up, d_dn = vp * n_up * dt / 2, (vp + v_slow) / 2 * n_dn * dt
        n_cr = max(0, int(round((x_slow - d_up - d_dn) / vp / dt)))
        v += list(_step(0.0, vp, n_up)) + [vp] * n_cr + list(_step(vp, v_slow, n_dn))
        n_steady = n_up
    else:
        n_steady = 0
    x_done = float(np.sum(v)) * dt
    tail = 0.0 if x_stop is None else x_stop
    n_slow = max(0, int(round((D - tail - x_done) / v_slow / dt)))
    v += [v_slow] * n_slow
    if x_stop is not None:
        v += list(_step(v_slow, 0.0, max(1, int(round(2 * x_stop / v_slow / dt)))))
    X = np.r_[0.0, np.cumsum(v) * dt]
    return X * (D / X[-1]), n_steady


def line_profile(rb, p1, R, X, w0):
    """A straight move from where the hand is to p1, the distance along it X[i] at tick i (X[-1] = the length)."""
    p0 = start_point(rb)
    d = np.asarray(p1, float) - p0
    D = max(float(np.linalg.norm(d)), 1e-9)
    n = len(X) - 1
    U = np.linspace(0, 1, n + 1)
    return track(rb, lambda u: p0 + d * float(np.interp(u, U, X)) / D, lambda u: R, n * rb.ctrl_dt, w0)


SELF_CLEAR = 0.010       # unfolding from rest: the hand this far from the arm's own shoulder and upper arm
HAND_BODIES = ('wrist', 'gripper', 'moving_jaw_so101_v1')
ARM_BODIES = ('base', 'shoulder', 'upper_arm')


def _self_pairs(m):
    coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    body = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
    hand = [g for g in coll if body(g) in HAND_BODIES]
    arm = [g for g in coll if body(g) in ARM_BODIES]
    return [(a, b) for a in hand for b in arm]


def self_clearance(rb, q, pairs=None):
    """How far the hand (wrist, gripper, jaw) is from the arm's own base, shoulder and upper arm (m; < 0: overlapping
    in the model's collision shapes, which are a little larger than the parts)."""
    pairs = _self_pairs(rb.m) if pairs is None else pairs
    rb.dk.qpos[:6] = q
    mujoco.mj_forward(rb.m, rb.dk)
    return min(mujoco.mj_geomDistance(rb.m, rb.dk, a, b, 0.05, None) for a, b in pairs)


def unfold(rb, q0, clear=SELF_CLEAR, step_deg=0.5, max_deg=25.0, ok=None):
    """A folded rest pose leaves the hand lying on the arm's own shoulder (the owner's: the palm on it, 2026-12-13).
    A move out of it that pushes the hand along the shoulder sticks, then lets go in a lurch (the simulation: the elbow
    13 deg behind its target, then 110 deg/s at the wrist). This returns the pose reached by moving the lift, elbow and
    wrist flex the way that takes the hand off the shoulder fastest (the clearance's gradient), until the hand is
    `clear` of it; None if it already is. Each of those joints also moves the hand forward (about 2.3 mm per mm of
    clearance; the lift is at its limit at the owner's rest), so ok(q) -> bool can stop it early (things nearby): it
    returns the last pose that was ok, or None if that is less than a degree from q0."""
    pairs = _self_pairs(rb.m)
    q = np.array(q0, float)
    c = self_clearance(rb, q, pairs)
    if c >= clear:
        return None
    J, h, moved = (1, 2, 3), np.radians(0.5), 0.0
    while c < clear and moved < np.radians(max_deg):
        g = np.zeros(6)
        for j in J:
            dq = np.zeros(6)
            dq[j] = h
            g[j] = (self_clearance(rb, q + dq, pairs) - self_clearance(rb, q - dq, pairs)) / (2 * h)
        n = np.linalg.norm(g)
        if n < 1e-9:
            break
        q_next = np.clip(q + g / n * np.radians(step_deg), rb.lo, rb.hi)
        if ok is not None and not ok(q_next):
            break
        q = q_next
        moved += np.radians(step_deg)
        c = self_clearance(rb, q, pairs)
    return q if moved >= np.radians(1.0) else None


def shift_z(rb, Q, dz, w=None, w_rot=0.25, every=5):
    """The joint path Q with the hand dz higher (dz < 0: lower) all along it and turned the same way: at every
    `every`-th sample the IK, started from the sample itself, for its own hand pose moved up dz; the joint change
    interpolated in between (it changes slowly along a path). w: per-sample weights 0..1 (a shift that fades)."""
    Q = np.array(Q, float)
    if abs(dz) < 1e-6 or not len(Q):
        return Q
    idx = np.unique(np.r_[np.arange(0, len(Q), every), len(Q) - 1])
    D = np.zeros((len(idx), N_ARM))
    for k, i in enumerate(idx):
        p, R = rb.fk(Q[i])
        q, _, _ = rb.ik(p + [0, 0, dz], R, Q[i], iters=6, w_rot=w_rot)
        D[k] = q[:N_ARM] - Q[i, :N_ARM]
    t = np.arange(len(Q))
    dQ = np.stack([np.interp(t, idx, D[:, j]) for j in range(N_ARM)], 1)
    w = np.ones(len(Q)) if w is None else np.asarray(w, float)
    Q[:, :N_ARM] += w[:, None] * dQ
    return Q


def follow_carry(rb, P, i0, i1, w0, w1=None):
    """Track the planned object path from index i0 to i1 (0.01 s per index), turning the gripper from the grasp
    azimuth to the place azimuth before the set-down (as sim.pick_place.follow_plan)."""
    X, il = P['x'], P['i_lower']
    ramp = lambda i: min_jerk(min(1.0, i / il))

    def at(u):
        i = i0 + u * (i1 - i0)
        k = min(int(i), len(X) - 2)
        f = i - k
        return i, (1 - f) * X[k] + f * X[k + 1]

    def p_fn(u):
        i, x = at(u)
        return x + rot_z(P['dphi'] * ramp(i)) @ P['tcp_off']
    return track(rb, p_fn, lambda u: topdown_R(P['c_az'] + P['dphi'] * ramp(at(u)[0])), max(1, i1 - i0) * 0.01, w0, w1)


def polar_route(a, b, n=60):
    """Horizontal route from a to b with radius and azimuth (around the pan axis) changing linearly: the way the
    arm swings naturally, and it never cuts across the robot's base."""
    ra, rb_ = np.hypot(*a), np.hypot(*b)
    ta, tb = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
    tb = ta + wrap(tb - ta)
    u = np.linspace(0, 1, n)
    r, t = ra + u * (rb_ - ra), ta + u * (tb - ta)
    return np.c_[r * np.cos(t), r * np.sin(t)]


def ready_pose(rb, xy, r=0.13, z=0.12):
    """Hand raised in front of the robot towards xy, gripper pointing down: the way in and out of a folded rest."""
    a = np.arctan2(xy[1], xy[0])
    p = np.r_[r * np.cos(a), r * np.sin(a), z]
    q, e, _ = rb.ik(p, topdown_R(a + np.pi / 2), np.r_[-a, -0.3, 0.6, 1.2, 0.0, 0.0], w_rot=RELAX, iters=200)
    return q if e < 0.005 else None


def grasp_candidates(det):
    """(closing azimuth, object width across the jaw) pairs to try."""
    if det['shape'] == 'cylinder':
        if det['width'] + FIXED_CLEAR + OPEN_MARGIN > MAX_GAP:
            return []
        return [(np.radians(a), det['width']) for a in range(0, 360, 15)]
    out = []
    for base, w in ((det['yaw'] + np.pi / 2, det['width']), (det['yaw'], det['length'])):
        if w + FIXED_CLEAR + OPEN_MARGIN <= MAX_GAP:
            out += [(base + k * np.pi + np.radians(o), w) for k in (0, 1) for o in (0, 8, -8)]
    return out


def plan_pick_place(kin: Kin, q0, det, place_xy, rim=0.02, squeeze=0.015, demo=None, table_z=None):
    """q0: the arm's measured joint angles (model rad). det: the detection (vision.detect). place_xy: where to put
    the object (robot frame, metres). rim: height of anything the object must clear on the way (a bowl's rim);
    the lift follows the video above that. Returns a dict with ok, reason, segments and diagnostics."""
    demo = demo or load_demo()
    task = task_from_demo(demo)
    dm = DemoMotion(demo)
    z0 = det['table_z'] if table_z is None else table_z
    c, h = np.asarray(det['center'], float), float(det['height'])
    place_xy = np.asarray(place_xy, float)
    rb = KinRobot(kin.m, q0)
    out = dict(ok=False, reason=None, object=dict(center=c.tolist(), height=h, width=det['width']),
               place_xy=place_xy.tolist())

    # demo: grasp high (the person held the cup at its rim). A tall object held at its top swings about the
    # jaw axis when carried, so the pads go no higher than just above the middle, as long as the palm clears the
    # top (the palm is PALM_ABOVE_TCP above the pads' centre)
    z_tcp = min(h - PAD_HALF_H - 0.003, max(0.5 * h + 0.005, h - PALM_ABOVE_TCP + 0.005))
    z_tcp = z0 + max(z_tcp, TIP_BELOW_TCP + TIP_ABOVE_TABLE)
    lift_h = rim + task['rim_clearance_over_H'] * h

    best = None
    cands = grasp_candidates(det)
    if not cands:
        w_max = MAX_GAP - FIXED_CLEAR - OPEN_MARGIN
        out['reason'] = (f'too wide for the gripper: {min(det["width"], det["length"]) * 100:.1f} cm across, at most '
                         f'{w_max * 100:.1f} cm (the jaws open to {MAX_GAP * 100:.0f} cm and need room either side)')
        return out
    for c_az, w in cands:
        cv = np.array([np.cos(c_az), np.sin(c_az)])
        g = np.r_[c - cv * (w / 2 + FIXED_CLEAR), z_tcp]
        Rg = topdown_R(c_az)
        seed = np.r_[-np.arctan2(g[1], g[0]), -0.3, 0.6, 1.2, 0.0, q0[5]]
        qg, eg, rg = rb.ik(g, Rg, seed)
        # above the object the gripper may tilt (the SO-101 cannot point straight down when its hand is high);
        # the grasp and place poses themselves are vertical
        qpre, ep, rp = rb.ik(np.r_[g[:2], z0 + h + PRE_CLEAR + TIP_BELOW_TCP], Rg, qg, w_rot=RELAX, iters=200)
        _, el, rl = rb.ik(g + [0, 0, lift_h], Rg, qg, w_rot=RELAX, iters=200)
        # place: the object turns with the arm's swing, so the wrist roll stays about the same
        c_place = c_az + wrap(np.arctan2(place_xy[1], place_xy[0]) - np.arctan2(c[1], c[0]))
        cvp = np.array([np.cos(c_place), np.sin(c_place)])
        p_place = np.r_[place_xy - cvp * (w / 2), z_tcp + 0.006]     # the object sits against the fixed jaw
        qp, epl, rpl = rb.ik(p_place, topdown_R(c_place), np.r_[-np.arctan2(p_place[1], p_place[0]), qg[1:]])
        ok = max(eg, ep, el, epl) < 0.003 and max(rg, rpl) < 0.05 and max(rp, rl) < MAX_TILT
        # closing across a box's long side tends to turn it in the jaws: prefer the narrow side (1 cm ~ 1 rad of roll)
        cost = ((0 if ok else 10) + abs(qg[4]) + abs(qp[4]) + 0.3 * abs(qg[0] - q0[0]) + 2 * (rp + rl)
                + 100 * (w - det['width']))
        if best is None or cost < best[0]:
            best = (cost, ok, c_az, w, g, qg, qpre, dict(qp=qp, c_place=c_place, p_place=p_place))
    _, ok, c_az, w, g, qg, qpre, pl = best
    if not ok:
        out['reason'] = 'unreachable: no grasp with the gripper vertical reaches the object and the place point'
        return out
    Rg = topdown_R(c_az)
    gap_open = min(MAX_GAP, w + FIXED_CLEAR + OPEN_MARGIN)
    q_open = kin.q_for_gap(gap_open)
    q_close = kin.q_for_gap(max(kin.rb.jaw_gap[0], w - squeeze))
    out['grasp'] = dict(closing_az_deg=round(float(np.degrees(c_az)), 1), width=w, tcp=g.tolist(),
                        gap_open=gap_open, gap_close_target=max(kin.rb.jaw_gap[0], w - squeeze))

    # ---------- approach ----------
    # waypoint above the object, as high as the gripper can be and still point straight down (near the base the
    # wrist runs into its stop), then straight down to the pre-grasp
    p_pre = rb.fk(qpre)[0]
    q_above = None
    for dz in (0.05, 0.035, 0.02):
        qa, ea, ra = rb.ik(p_pre + [0, 0, dz], Rg, qpre, w_rot=RELAX, iters=200)
        if ea < 0.002 and ra < MAX_TILT:
            q_above = qa
            break
    q_ready = ready_pose(rb, c)
    low_start = kin.cloud_world(q0)[:, 2].min() - z0 < 0.06
    if low_start and q_ready is not None:                       # starting low (folded rest): rise first
        rb.move_joints(q_ready, max(1.2, float(np.abs(q_ready[:N_ARM] - rb.q_des[:N_ARM]).max()) / 0.8), jaw=q_open)
    q_first = q_above if q_above is not None else qpre
    T1 = max(1.2, float(np.abs(q_first[:N_ARM] - rb.q_des[:N_ARM]).max()) / 0.8)
    rb.move_joints(q_first, T1, jaw=q_open)
    if q_above is not None:
        line(rb, p_pre, Rg, 0.8, RELAX)
    w_desc = line(rb, g, Rg, max(0.8, (p_pre[2] - g[2]) / 0.04), RELAX, VERT, span=(0.5, 1.0))  # 4 cm/s, ends vertical
    rb.cut('approach')

    # ---------- grasp (demo: closing time) ----------
    j0 = rb.q_des[5]
    track(rb, lambda u: g, lambda u: Rg, task['close_s'], VERT, jaw_fn=lambda u: j0 + min_jerk(u) * (q_close - j0))
    rb.hold(0.3)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- carry along the learned motion ----------
    # closing pushes the object against the fixed jaw: from here on its centre is w/2 from the fixed-jaw face
    cv = np.array([np.cos(c_az), np.sin(c_az)])
    start, goal = np.r_[g[:2] + cv * w / 2, z0], np.r_[place_xy, z0 + 0.006]
    half = w / 2 if det['shape'] == 'cylinder' else 0.5 * np.hypot(det['width'], det['length'])
    m = half + 0.01
    base = (ROBOT_BOX[0] - m, ROBOT_BOX[1] - m, ROBOT_BOX[2], ROBOT_BOX[3] + m, ROBOT_BOX[4] + m, ROBOT_BOX[5])
    route = polar_route(c, place_xy)
    P = dm.plan(start, goal, rim, h, [base], mode='learned', route=route, lateral=False)
    P.update(start=start, goal=goal, tcp_off=g - start, c_az=c_az, dphi=turn_direction(rb, pl, c_az), exec=[])
    w1 = follow_carry(rb, P, 0, P['i_check'], VERT, RELAX)
    w2 = follow_carry(rb, P, P['i_check'], P['i_lower'], RELAX)
    w3 = follow_carry(rb, P, P['i_lower'], len(P['x']) - 1, RELAX, VERT)            # sets down vertical
    p_end = P['x'][-1] + rot_z(P['dphi']) @ P['tcp_off']
    Rp = topdown_R(c_az + P['dphi'])
    # release (demo: wait, then open), lift the fingers clear of the object
    rb.hold(task['release_wait_s'])
    rb.move_joints(rb.q_des, 0.3, jaw=q_open)
    rb.hold(0.2)
    w4 = line(rb, p_end + [0, 0, h - (z_tcp - z0) + TIP_BELOW_TCP + PRE_CLEAR], Rp, 0.8, VERT, RELAX, span=(0.0, 0.4))
    rb.cut('carry')

    # ---------- return ----------
    if low_start:
        q_ready2 = ready_pose(rb, place_xy)
        if q_ready2 is not None:
            rb.move_joints(q_ready2, max(1.2, float(np.abs(q_ready2[:N_ARM] - rb.q_des[:N_ARM]).max()) / 0.8))
    T2 = max(1.5, float(np.abs(q0[:N_ARM] - rb.q_des[:N_ARM]).max()) / 0.8)
    rb.move_joints(q0, T2, jaw=q0[5])
    rb.cut('return')
    segs = rb.segments()

    # ---------- if the grasp misses: open, back up, go home ----------
    ab = KinRobot(kin.m, q_grasped)
    ab.move_joints(q_grasped, 0.3, jaw=q_open)
    line(ab, g + [0, 0, 0.04], Rg, 0.8, VERT, RELAX, span=(0.0, 0.4))
    ab.move_joints(q0, max(1.5, float(np.abs(q0[:N_ARM] - ab.q_des[:N_ARM]).max()) / 0.8), jaw=q0[5])
    ab.cut('abort')

    # ---------- checks ----------
    Q = np.vstack([s[1] for s in segs])
    low = np.array([kin.cloud_world(q)[:, 2].min() for q in Q[::2]]) - z0
    # a folded rest pose may itself sit on the table: only frames close to it may go as low as it does
    near_rest = np.abs(Q[::2, :N_ARM] - q0[:N_ARM]).max(1) < np.radians(8)
    low_away = float(low[~near_rest].min()) if (~near_rest).any() else float(low.min())
    vel = np.abs(np.diff(Q, axis=0)).max(0) / 0.01
    pieces = dict(descent=w_desc, lift=w1, carry=w2, lower=w3, retreat=w4)
    worst_ik = max(v for k, v in pieces.items() if k != 'retreat')   # (after release, only clearance matters)
    out['checks'] = dict(ik_err_mm={k: round(v * 1000, 1) for k, v in pieces.items()},
                         min_gripper_height_mm=round(low_away * 1000, 1),
                         rest_pose_gripper_height_mm=round(float(low[0]) * 1000, 1),
                         worst_ik_err_mm=round(worst_ik * 1000, 2),
                         max_joint_speed_deg_s=np.degrees(vel).round(0).tolist(),
                         duration_s=round(len(Q) * 0.01, 2))
    out['carry'] = dict(features=path_features(P['x'], start, goal), cbf_steps=P['cbf_steps'], T=round(P['T'], 2),
                        object_path=P['x'][::5].tolist())
    out['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    out['segments'] = segs
    out['abort'] = ab.segments()
    # the gripper must stay out of the object on the way in (object shrunk by 3 mm: the open jaws straddle it)
    n_app = len(segs[0][1])
    inside = 0
    if det['shape'] == 'cylinder':
        r_in = det['width'] / 2 - 0.003
        for q in segs[0][1][::2]:
            X = kin.cloud_world(q)
            inside += int(((np.hypot(*(X[:, :2] - c).T) < r_in) & (X[:, 2] < z0 + h)).sum())
    else:
        cy, sy = np.cos(det['yaw']), np.sin(det['yaw'])
        for q in segs[0][1][::2]:
            X = kin.cloud_world(q)
            d = X[:, :2] - c
            u, v = d @ [cy, sy], d @ [-sy, cy]
            inside += int(((np.abs(u) < det['length'] / 2 - 0.003) & (np.abs(v) < det['width'] / 2 - 0.003)
                           & (X[:, 2] < z0 + h)).sum())
    out['checks']['gripper_points_inside_object'] = inside
    fast = np.degrees(vel[:N_ARM]).max()
    if fast > 240:
        out['reason'] = f'a joint would move at {fast:.0f} deg/s (an IK jump)'
    elif inside:
        out['reason'] = 'the gripper would hit the object on the way in'
    elif worst_ik > 0.004 or pieces['retreat'] > 0.012:
        worst_ik = max(worst_ik, pieces['retreat'])
        out['reason'] = f'the arm cannot follow the path closely (IK error {worst_ik * 1000:.1f} mm)'
    elif low_away < 0.002 or low[near_rest].min() < min(0.002, low[0] - 0.001):
        out['reason'] = f'part of the gripper would come within {min(low_away, low.min()) * 1000:.1f} mm of the table'
    else:
        out['ok'] = True
    return out


def _clear_of(kin, q, c, R, top, margin=0.006):
    """The arm in pose q is `margin` over `top` wherever it is within R (+3 mm) of c (x, y), as check_segments asks
    (with room to spare)."""
    P = kin.cloud_world(q)
    near = np.linalg.norm(P[:, :2] - np.asarray(c), axis=1) < R + 0.003
    return not near.any() or float(P[near, 2].min()) - top >= margin


def _path_clear(kin, qa, qb, keep_out, n=12):
    """_clear_of all along the joint move from qa to qb, for each (c, R, top) in keep_out."""
    return all(_clear_of(kin, qa + s * (np.asarray(qb) - qa), c, R, top)
               for s in np.linspace(0, 1, n) for c, R, top in keep_out)
