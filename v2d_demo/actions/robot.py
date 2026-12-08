"""The robot as a task program sees it: an SO-101 arm whose servos report their positions (joint encoders), its
gripper (one fixed and one moving jaw) and a fixed, calibrated depth camera.

A task program gets one Robot and does everything through it. Nothing here reads the simulator's object state:
sensing is the camera image, the joint encoders and the robot's own geometry. The SO-101's quirks are handled
inside the actions (see grasp, release, relax and descend_compliant), so a task program does not need to know them.

This backend drives the MuJoCo simulation (sim.control.Robot). A backend for the real arm would offer the same calls.
"""
from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

from sim.control import min_jerk
from sim.pick_place import CAM_NOMINAL, HOME, SQUEEZE
from sim.scene import FIXED_FACE_X, PAD_HALF_H, PAD_Z
from sim.tasks_common import draw_inset
from sim.tasks_common import look as _look

WORKSPACE = (0.04, 0.40, -0.30, 0.22)        # x0, x1, y0, y1 (m) of the table area the camera looks at
TCP_LOCAL = np.array([FIXED_FACE_X, 0.0, PAD_Z])   # the TCP in the gripper body frame (fixed pad face, pad centre)
TRACK_MAX = 0.006         # m: gripper further than this from its command after a grasp = caught badly
GRASP_MARGIN = 0.0015     # m: the jaw stopped this far short of its target = it closed on the object
ADMIT_GAIN, ADMIT_DEADBAND, ADMIT_MAX = 0.1, 0.0005, 0.004     # per control tick, m, m
JAM_Z, JAM_T = 0.005, 0.25         # held up: gripper this far above its command for this long (s)

__all__ = ['Robot', 'Grasp', 'HOME', 'SQUEEZE', 'PAD_HALF_H', 'TCP_LOCAL', 'WORKSPACE', 'TRACK_MAX']


@dataclass
class Grasp:
    held: bool               # closed on the object and (if checked) the arm tracks its command
    closed: bool             # the jaw stopped on something (gap clearly wider than its target)
    gap: float               # jaw gap measured by the encoder at the end (m)
    track: Optional[float]   # gripper position error from the encoders after the lift (m), if checked
    closed_at: np.ndarray    # TCP position after the centring close
    R: np.ndarray            # gripper orientation used
    width: float             # object width the grasp was planned for (m)
    gap_open: float          # jaw opening used for the approach (m)


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.round(4).tolist()
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


class HandPoints:
    """Collision-geometry points of the wrist, gripper and moving jaw for a joint vector (forward kinematics on a
    scratch copy of the state): box corners and a subsample of mesh vertices."""

    def __init__(self, m, bodies=('wrist', 'gripper', 'moving_jaw_so101_v1'), per_mesh=60):
        self.m, self.d = m, mujoco.MjData(m)
        ids = [m.body(b).id for b in bodies]
        self.geoms = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in ids or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                h = m.geom_size[g]
                loc = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                loc = V[np.linspace(0, len(V) - 1, min(per_mesh, len(V))).astype(int)]
            else:
                continue
            self.geoms.append((g, loc))

    def __call__(self, q):
        self.d.qpos[:len(q)] = q
        mujoco.mj_kinematics(self.m, self.d)
        return np.vstack([self.d.geom_xpos[g] + loc @ self.d.geom_xmat[g].reshape(3, 3).T for g, loc in self.geoms])


class Robot:
    def __init__(self, arm, cam, data, rng, recorder=None, events=None, report=None, on_event=None,
                 on_checkpoint=None):
        self._arm, self._cam, self._d, self._rec = arm, cam, data, recorder
        self.rng = rng                     # random numbers for the perception fits (RANSAC)
        self.events = [] if events is None else events
        self.reported = {} if report is None else report
        self._on_event, self._on_checkpoint = on_event, on_checkpoint
        self._hand, self._dvis = None, None
        self.time_limit = None             # s of simulated time; set by a test harness, None = no limit

    # ------------------------------------------------------------------ sensing
    def look(self, roi=WORKSPACE):
        """One depth image -> (rgb, P): P = points (k x 3) inside roi, z = height above the table (> 6 mm)."""
        return _look(self._cam, self._d, self.rng, roi)

    def show(self, rgb, polys=(), texts=()):
        """Camera image with overlays for the video (polylines: (k x 3 points, BGR colour, closed))."""
        draw_inset(self._rec, self._cam, rgb, polys, texts)

    def camera_sees(self, q, pts):
        """Fraction of the points the camera would see past the robot's own body at joint vector q."""
        if self._dvis is None:
            self._dvis = mujoco.MjData(self._arm.m)
        dvis = self._dvis
        dvis.qpos[:6] = q
        mujoco.mj_kinematics(self._arm.m, dvis)
        cam = np.asarray(CAM_NOMINAL['pos'], float)
        gid = np.array([-1], dtype=np.int32)
        seen = 0
        for p in pts:
            v = p - cam
            dist = np.linalg.norm(v)
            hit = mujoco.mj_ray(self._arm.m, dvis, cam, v / dist, np.array([0, 0, 1, 0, 0, 0], np.uint8), 0, -1, gid)
            seen += not (0 <= hit < dist - 0.002)
        return seen / len(pts)

    # ------------------------------------------------------------------ the arm's state (encoders)
    @property
    def t(self):
        return self._arm.t

    @property
    def q(self):
        """Commanded joint vector (5 arm joints + jaw)."""
        return self._arm.q_des.copy()

    def tcp(self):
        """Commanded TCP position."""
        return self._arm.fk(self._arm.q_des)[0]

    def tcp_measured(self):
        """TCP position from the joint encoders."""
        return self._arm.fk(self._d.qpos[:6].copy())[0]

    def tracking_error(self):
        """Distance between where the encoders put the TCP and where it was sent (m)."""
        return float(np.linalg.norm(self.tcp_measured() - self.tcp()))

    def gap(self):
        """Jaw gap from the jaw encoder (m). Over-reads wide openings by ~4-5 mm (the moving jaw turns as it opens)."""
        return self._arm.gap_now()

    def jaw(self, gap):
        """Jaw joint value for a gap (m)."""
        return self._arm.q_for_gap(gap)

    # ------------------------------------------------------------------ kinematics
    def fk(self, q):
        """(TCP position, gripper orientation) for joint vector q."""
        return self._arm.fk(q)

    def ik(self, p, R, q0, iters=80, w_rot=0.25):
        """Joint vector for TCP position p and gripper orientation R, from q0. Returns (q, position error m,
        orientation error rad). The SO-101 has 5 arm joints: not every pose is reachable; w_rot < 0.25 lets the
        orientation give way first."""
        return self._arm.ik(p, R, q0, iters=iters, w_rot=w_rot)

    def seed(self, p):
        """A starting joint vector for IK towards p (arm turned towards p, elbow up)."""
        q = HOME.copy()
        q[:4] = [-np.arctan2(p[1], p[0]), -0.3, 0.6, 1.2]
        return q

    def reach(self, p, R, q0, loose=False):
        """(ok, q): ok if IK gets within 3 mm and 0.05 rad; loose: the tool may tilt up to 0.35 rad."""
        q, ep, er = self.ik(p, R, q0, w_rot=0.08 if loose else 0.25)
        return (ep < 0.003 and er < (0.35 if loose else 0.05)), q

    def hand_points(self, q):
        """Points on the wrist, gripper and moving jaw at joint vector q (for clearance checks)."""
        if self._hand is None:
            self._hand = HandPoints(self._arm.m)
        return self._hand(q)

    # ------------------------------------------------------------------ motion
    def _budget(self, T):
        if self.time_limit is not None and not (0 <= T and self.t + T <= self.time_limit):
            raise TimeoutError(f'simulated time limit {self.time_limit} s reached (t={self.t:.1f} s, next move T={T})')

    def hold(self, T, jaw=None):
        self._budget(T)
        self._arm.hold(T, jaw)

    def move_joints(self, q, T, jaw=None):
        """Minimum-jerk move in joint space over T s (jaw: joint value, None = keep)."""
        self._budget(T)
        self._arm.move_joints(q, T, jaw)

    def move_line(self, p, R, T, jaw_fn=None, w_rot=0.25):
        """Straight TCP line to p (minimum-jerk timing) with orientation R. Returns (ok, worst IK error m)."""
        self._budget(T)
        return self._arm.move_line(p, R, T, jaw_fn, w_rot=w_rot)

    def follow(self, p_fn, R_fn, T, jaw_fn=None, max_pos_err=0.004, w_rot=0.25):
        """Track TCP path p_fn(u), R_fn(u), u in [0, 1], over T s. Returns (ok, worst IK error m)."""
        self._budget(T)
        return self._arm.follow(p_fn, R_fn, T, jaw_fn, max_pos_err=max_pos_err, w_rot=w_rot)

    def follow_points(self, s, X, T, R, w_rot=0.08):
        """Track a TCP path given as points X (k x 3) at phases s, orientation R."""
        return self.follow(lambda u: np.array([np.interp(u, s, X[:, k]) for k in range(3)]), lambda u: R, T,
                           w_rot=w_rot)

    def lift(self, dz, R, T, w_rot=0.25):
        """Straight up (down if dz < 0) by dz from the commanded TCP."""
        return self.move_line(self.tcp() + [0, 0, dz], R, T, w_rot=w_rot)

    def home(self, T=1.5, settle=0.4):
        """Fold the arm out of the camera's view and wait settle s."""
        self.move_joints(HOME, T, jaw=HOME[5])
        self.hold(settle)

    def open(self, gap, T=0.3):
        """Open (or close) the jaw to gap (m), arm still."""
        self.move_joints(self._arm.q_des, T, jaw=self.jaw(gap))

    # ------------------------------------------------------------------ grasp, release
    def grasp(self, q_pre, at, closed_at, R, width, gap_open, close_s=0.5, lift=0.015, lift_s=0.5,
              check_before_lift=False, track_max=TRACK_MAX):
        """Top-down grasp with a centring close. The SO-101 has one moving jaw: approach with the fixed pad a
        clearance outside the object (TCP at `at`), then close the jaw while the arm moves the fixed pad in to
        `closed_at`. Both pads converge on the object as with a two-finger gripper, so a detection error pushes the
        object by that error only. The jaw is commanded SQUEEZE inside `width` (force-limited servo).

        Steps: joints to q_pre (pre-grasp, jaw open to gap_open), straight down to `at`, centring close over
        close_s, lift by `lift`, then check with the encoders: the jaw stopped on the object (closed) and, if
        track_max, the gripper is where it was sent (held, not caught low or dragging). check_before_lift: check
        the jaw before lifting and do not lift on a miss."""
        self.move_joints(q_pre, 1.6, jaw=self.jaw(gap_open))
        self.move_line(at, R, 1.0)
        jc = self.jaw(width - SQUEEZE)
        j0 = self._arm.q_des[5]
        g0, g1 = at, closed_at
        self.follow(lambda u: g0 + min_jerk(u) * (g1 - g0), lambda u: R, close_s,
                    jaw_fn=lambda u: j0 + min_jerk(u) * (jc - j0))
        self.hold(0.3)
        thr = width - SQUEEZE + GRASP_MARGIN
        if check_before_lift:
            gap = self.gap()
            if not gap > thr:
                return Grasp(False, False, gap, None, g1, R, width, gap_open)
        self.move_line(g1 + [0, 0, lift], R, lift_s)
        self.hold(0.2)
        gap = self.gap()
        track = self.tracking_error() if track_max is not None else None
        closed = gap > thr
        held = closed and (track_max is None or track < track_max)
        return Grasp(held, closed, gap, track, g1, R, width, gap_open)

    def back_off(self, grasp, up=0.03, settle=0.4, set_down=None):
        """After a failed grasp: if the jaw holds the object badly and set_down is given, put it down first
        (TCP set_down above the close position); open, lift by up, go home."""
        if set_down is not None and grasp.closed:
            self.move_line(grasp.closed_at + [0, 0, set_down], grasp.R, 0.5)
        self.open(grasp.gap_open, 0.3)
        self.lift(up, grasp.R, 0.6, w_rot=0.08)
        self.home(1.5, settle)

    def release(self, R, gap_open, up=0.03, to=None, T_up=0.8):
        """Open to gap_open, wait, then move up by `up` (or to the point `to`) with the tool allowed to tilt."""
        self.open(gap_open, 0.3)
        self.hold(0.2)
        self.move_line(self.tcp() + [0, 0, up] if to is None else to, R, T_up, w_rot=0.08)

    def servo_effort(self):
        """The servos' integral term now (e.g. while a part hangs in free air), for relax()."""
        return self._arm.I.copy()

    def relax(self, R, effort=None, T=0.3):
        """Stop pushing on parts in contact before letting go: command the measured horizontal position at the
        commanded height (once; following the encoders every tick lets the arm sag under gravity) and, if given,
        restore the servos' integral term to `effort` (wound-up force otherwise keeps pushing as the jaw opens)."""
        p_cmd, _ = self._arm.fk(self._arm.q_des)
        p_meas, _ = self._arm.fk(self._d.qpos[:6].copy())
        q_rel, _, _ = self.ik(np.r_[p_meas[:2], p_cmd[2]], R, self._arm.q_des)
        if effort is not None:
            self._arm.I = effort.copy()
        self.move_joints(q_rel[:5], T)

    # ------------------------------------------------------------------ contact
    def descend_compliant(self, xy, z_from, z_to, T, R, h_fn, admittance=True, push_max=None):
        """Lower the TCP at xy from z_from to z_to over T s (height = z_to + (z_from - z_to) h_fn(u)). Horizontal
        admittance from the encoders: when a chamfer or lead-in pushes the part sideways, the command follows.
        Stops if the part is held up (the gripper stays JAM_Z above its command for JAM_T). Returns (reached,
        last commanded position (z = measured height if held up), admittance offset xy, worst tracking error).
        push_max (m): guarded descent; the command never goes more than push_max below the measured TCP, so a part
        that is held up is pressed with a bounded force instead of being pivoted in the jaws. Held up then means the
        command lags the planned height by more than JAM_Z."""
        self._budget(T)
        rb = self._arm
        worst, off, held_up = 0.0, np.zeros(2), 0
        n = max(1, int(round(T / rb.ctrl_dt)))
        q = rb.q_des.copy()
        p = np.r_[xy, z_from]
        for i in range(1, n + 1):
            p = np.r_[xy + off, z_to + (z_from - z_to) * h_fn(i / n)]
            lag = 0.0
            if push_max is not None:                     # guarded: stay within push_max of the measured height
                z_meas = rb.fk(self._d.qpos[:6].copy())[0][2]
                lag = max(0.0, z_meas - push_max - p[2])
                p[2] += lag
            q, ep, er = rb.ik(p, R, q)
            rb.tick(q[:5].copy(), rb.q_des[5])
            e = rb.fk(self._d.qpos[:6].copy())[0] - rb.fk(rb.q_des)[0]
            worst = max(worst, float(np.linalg.norm(e)))
            e_xy = e[:2]
            if admittance and np.linalg.norm(e_xy) > ADMIT_DEADBAND:
                off = off + ADMIT_GAIN * e_xy * (1 - ADMIT_DEADBAND / np.linalg.norm(e_xy))
                if np.linalg.norm(off) > ADMIT_MAX:
                    off = off * ADMIT_MAX / np.linalg.norm(off)
            held_up = held_up + 1 if (e[2] if push_max is None else e[2] + lag) > JAM_Z else 0
            if held_up * rb.ctrl_dt > JAM_T and p[2] > z_to + 0.003:
                return False, p + np.r_[0, 0, e[2]], off, worst
        return True, p, off, worst

    def insert(self, xy, z_from, z_to, T, R, h_fn, search_axis, admittance=True,
               steps=(0.0025, -0.0025, 0.005, -0.005), backup=0.006, push_max=None):
        """descend_compliant, and if the part is held up: back up `backup`, shift along search_axis by each of
        `steps` in turn (from the admitted position) and go down again (1.5 s, minimum jerk). Returns (seated,
        final offset from xy, worst tracking error, search log)."""
        seated, p_end, off, worst = self.descend_compliant(xy, z_from, z_to, T, R, h_fn, admittance, push_max)
        search = []
        for dx in steps:
            if seated:
                break
            z_jam = p_end[2]
            base = p_end[:2]
            self.move_line(np.r_[base, z_jam + backup], R, 0.4)
            xy_try = xy + off + search_axis * dx
            self.move_line(np.r_[xy_try, z_jam + backup], R, 0.4)
            seated, p_end, off2, w2 = self.descend_compliant(xy_try, z_jam + backup, z_to, 1.5, R,
                                                             lambda u: 1 - min_jerk(u), admittance, push_max)
            off, worst = (xy_try - xy) + off2, max(worst, w2)
            search.append(dict(dx_mm=dx * 1000, seated=bool(seated), z_jam_mm=round(z_jam * 1000, 1)))
        return seated, off, worst, search

    # ------------------------------------------------------------------ reporting
    def log(self, ev, **kw):
        """Record an event (numpy arrays are stored rounded to 0.1 mm)."""
        extra = self._on_event(ev, kw) if self._on_event else None
        self.events.append(dict(t=self.t, ev=ev, **{k: _plain(v) for k, v in kw.items()}, **(extra or {})))

    def report(self, **kw):
        """Values for the trial's result (attempts used, choices made)."""
        self.reported.update(kw)

    def checkpoint(self, name, **kw):
        """Tell the test harness a phase is done (it may record the scene now). No effect on the robot."""
        if self._on_checkpoint:
            self._on_checkpoint(name, kw)
