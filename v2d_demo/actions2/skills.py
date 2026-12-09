"""Skills for v2 task programs: the parts every pick-and-place-like task repeats, generalised from the v1 reference
programs (programs/lid.py, pour.py, slot.py), so that a task program only holds the decisions that make its task
what it is. They use only the robot API of actions/API.md (so they work through the test harness's proxy) and read
no simulator state.

The idea that runs through them: a program plans where the *part* goes (a reference point on it, e.g. the middle of
its underside), and the skills turn that into gripper poses. After a grasp, `Held` knows where the reference point
sits in the gripper (from the plan, corrected along the closing axis with the jaw encoder; see in_hand_centre).

    plan = plan_grasp(r, center, width, top, ref=..., later=[pose(p1), pose(p2, turn=a, loose=True)])
    held, why = pick(r, find)                  # find(attempt) looks and returns a plan; retries on a miss
    move_object(r, held, p)                    # the part's reference point to p, in a straight line
    carry(r, held, p, clear=[...])             # up, across, down
    follow_object(r, held, s, X, T)            # along a path of reference-point positions
    lower(r, held, p, speed=0.02)              # straight down onto p (optionally compliant, with a search)
    let_go(r, held, relax=True, step_off=0.005)
"""
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from actions import PAD_HALF_H, TCP_LOCAL, TIME_SCALE, TRACK_MAX, WORKSPACE, Grasp, min_jerk, rot, topdown_R

from .robot2 import point

CLEAR = 0.006          # fixed pad this far outside the part before the centring close (typical 6-9 mm)
OPEN_EXTRA = 0.02      # approach with the jaw open to width + clear + this
V_CARRY = 0.08         # m/s, average speed when carrying
REACH_R = (0.12, 0.25)  # distance from the base axis where top-down poses near the table are comfortably reachable

_CAL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gap_calibration.json')))['table']
_GAP = np.array([x['gap_mm'] for x in _CAL]) / 1000
_CEN = np.array([x['centre_from_tcp_mm'] for x in _CAL]) / 1000
_WID = np.array([x['width_mm'] for x in _CAL]) / 1000
MAX_GRASP_WIDTH = 0.08  # the jaw does not close on parts 9 cm wide


def in_hand_centre(gap):
    """Where the middle of a gripped part is, from the TCP along the closing axis (m), for the jaw-encoder gap.
    From a calibration on boxes and cylinders 6-80 mm wide (actions2/calibrate_gap.py): the encoder's gap is off by
    -1 to +8 mm depending on the width (the moving jaw turns as it opens; the pads give under the squeeze), so gap/2
    is not the centre (it is 4 mm off on a 5 cm cup)."""
    return float(np.interp(gap, _GAP, _CEN))


def width_from_gap(gap):
    """The width of the gripped part (m) for the jaw-encoder gap, from the same calibration (within ~1 mm)."""
    return float(np.interp(gap, _GAP, _WID))


# ---------------------------------------------------------------------- directions, profiles
def radial(xy):
    """Unit vector from the arm's base axis towards xy."""
    v = np.asarray(xy, float)[:2]
    return v / np.linalg.norm(v)


def tangent(xy):
    """Unit vector at xy, horizontal and square to the radial direction (counter-clockwise seen from above)."""
    u = radial(xy)
    return np.array([-u[1], u[0]])


def azimuths(xy, around='radial', offsets_deg=(0, 20, -20, 40, -40, 60, -60, 90), both=True, flip=False):
    """Candidate closing-axis azimuths for a top-down grasp at xy, in order of preference: around the radial
    direction (closing axis pointing away from the base: wrist roll near 0), the tangential direction, or a given
    azimuth (rad), at the offsets; both: then the same turned by 180 deg (jaws swapped); flip: those first."""
    base = (np.arctan2(*radial(xy)[::-1]) if around == 'radial' else
            np.arctan2(*tangent(xy)[::-1]) if around == 'tangential' else float(around))
    a = [base + np.radians(o) for o in offsets_deg]
    b = [x + np.pi for x in a] if both else []
    return b + a if flip else a + b


def curve(s, v, lo=None, hi=None):
    """A profile from the video (values v at normalised times s) as a function of u in [0, 1], rescaled so that
    lo -> 0 and hi -> 1 (default: its min and max) and clipped to [0, 1]."""
    s, v = np.asarray(s, float), np.asarray(v, float)
    lo = v.min() if lo is None else lo
    hi = v.max() if hi is None else hi
    w = np.clip((v - lo) / (hi - lo), 0, 1)
    return lambda u: float(np.interp(u, s, w))


def video_seconds(sk, frame0, frame1):
    """Seconds between two of the video's frames, at this arm's pace (x TIME_SCALE)."""
    return (frame1 - frame0) / sk['fps'] * TIME_SCALE


# ---------------------------------------------------------------------- grasp planning
def pose(p, turn=0.0, loose=False, tol=0.003):
    """A pose of a held part for plan_grasp(later=...): its reference point at p, turned by `turn` (rad, about the
    vertical, from how it was gripped); loose: the tool may tilt up to 0.35 rad there; tol: how close (m) the TCP
    must get (3 mm as r.reach; more for a pose that only needs to be approached, e.g. the top of a lift)."""
    return dict(p=point(p), turn=float(turn), loose=bool(loose), tol=float(tol))


def _as_pose(x):
    if isinstance(x, dict):
        return point(x['p']), float(x.get('turn', 0.0)), bool(x.get('loose', False)), float(x.get('tol', 0.003))
    return point(x), 0.0, False, 0.003


def _reach(r, p, R, q0, loose, tol):
    q, ep, er = r.ik(p, R, q0, w_rot=0.08 if loose else 0.25)
    return (ep < tol and er < (0.35 if loose else 0.05)), q


@dataclass
class GraspPlan:
    ok: bool                       # every pose reachable (and check passed)
    reason: Optional[str]          # why not: 'grasp_unreachable', 'later_unreachable', 'check_failed', 'too_wide'
    az: float                      # closing-axis azimuth (rad)
    at: np.ndarray                 # TCP at the approach: fixed pad `clear` outside the part
    closed_at: np.ndarray          # TCP after the centring close (fixed pad on the part's near face)
    above: np.ndarray              # pre-grasp TCP: pads 8 mm above the part's top
    q_pre: np.ndarray              # joints at `above`
    q_at: np.ndarray               # joints at `at`
    width: float
    gap_open: float
    ref: np.ndarray                # the part's reference point (world) when gripped
    cost: float = 0.0
    roll: float = 0.0              # wrist roll at the grasp (rad)
    later_q: list = field(default_factory=list)
    info: dict = field(default_factory=dict)    # whatever check() returned beyond (ok, cost)

    @property
    def R(self):
        return topdown_R(self.az)

    @property
    def closing(self):
        """Unit xy vector of the closing direction (from the fixed pad towards the moving jaw)."""
        return np.array([np.cos(self.az), np.sin(self.az)])

    @property
    def ref_local(self):
        """The part's reference point in the gripper frame, as planned (before the grasp)."""
        return self.R.T @ (self.ref - self.closed_at)

    def tcp_for(self, p, turn=0.0):
        """(TCP position, orientation) that put the part's reference point at p, turned by `turn`, as planned."""
        R = topdown_R(self.az + turn)
        return point(p) - R @ self.ref_local, R


def grasp_z(top, floor=0.0):
    """plan_grasp's default TCP height for a part whose top is at `top`, standing on something at height `floor`:
    the part's mid-height, but the pads at least 3 mm above floor and their top at most 3 mm above `top`."""
    return max(floor + PAD_HALF_H + 0.003, min((top + floor) / 2, top - PAD_HALF_H + 0.003))


def plan_grasp(r, center, width, top, z=None, floor=0.0, ref=None, az=None, later=(), check=None,
               clear=CLEAR, open_extra=OPEN_EXTRA, flip=False, roll_ok=1.2, roll_weight=1.0, first_ok=True):
    """Plan a top-down grasp across a part `width` wide at `center` (xy of the middle of the section the jaws
    close on) whose top is at height `top`.

    z: TCP height at the grasp (the pads' middle). Default: the part's mid-height between `floor` (the height of
    whatever is under the section gripped: 0 = the table, a lid's plate for its knob) and `top`, but the pads at
    least 3 mm above floor and their top at most 3 mm above `top`.
    ref: the part's reference point (world xyz) that later poses refer to (default: center at height floor).
    az: candidate closing-axis azimuths, a list or one number (default azimuths(center, flip=flip)).
    flip (with the default az): swap the jaws: the directions turned by 180 deg are used whenever one of them is
      reachable; the others only if none is (on a retry this undoes a systematic offset, or a part that slides).
    later: poses (pose(...) or points) the part must reach with this grasp: checked for reachability in order,
      each from the previous pose's joints, or else from the grasp's.
    check(plan) -> bool or (ok, cost) or (ok, cost, info): any other test (called only when the poses are
      reachable); its cost is added.
    Returns the best GraspPlan: reachable first, then the smallest roll_weight * |wrist roll| + check cost. With
    first_ok, stops at the first reachable candidate with a wrist roll under roll_ok rad. If nothing is reachable,
    the plan returned has ok=False and the reason."""
    c = np.asarray(center, float).ravel()[:2]
    width = float(width)
    z = grasp_z(top, floor) if z is None else float(z)
    ref = np.r_[c, floor] if ref is None else point(ref, 'ref')
    cands = azimuths(c, flip=flip) if az is None else [float(a) for a in np.atleast_1d(az)]
    n_pref = len(cands) // 2 if (az is None and flip) else len(cands)   # flip: the swapped half first, preferred
    later = [_as_pose(x) for x in later]
    best = None
    for i, a in enumerate(cands):
        R = topdown_R(a)
        cv = np.array([np.cos(a), np.sin(a)])
        at = np.r_[c - cv * (width / 2 + clear), z]
        closed_at = np.r_[c - cv * width / 2, z]
        above = at + [0, 0, top - (z - PAD_HALF_H) + 0.008]
        ok1, q_at = r.reach(at, R, r.seed(at))
        ok2, q_pre = r.reach(above, R, q_at)
        ok, why = ok1 and ok2, None if (ok1 and ok2) else 'grasp_unreachable'
        if width > MAX_GRASP_WIDTH:
            ok, why = False, 'too_wide'
        plan = GraspPlan(ok, why, float(a), at, closed_at, above, q_pre, q_at, width,
                         width + clear + open_extra, ref, roll=float(abs(q_at[4])))
        q = q_at
        for p, turn, loose, tol in later:
            pt, Rt = plan.tcp_for(p, turn)
            ok_i, q = _reach(r, pt, Rt, q, loose, tol)
            if not ok_i:                       # IK from the previous pose can get lost: try from the grasp's joints
                ok_i, q = _reach(r, pt, Rt, q_at, loose, tol)
            plan.later_q.append(q)
            if not ok_i and ok:
                ok, why = False, 'later_unreachable'
        extra = 0.0
        if ok and check is not None:
            res = check(plan)
            res = res if isinstance(res, tuple) else (bool(res), 0.0)
            extra = float(res[1])
            if len(res) > 2:
                plan.info = res[2]
            if not res[0]:
                ok, why = False, 'check_failed'
        plan.ok, plan.reason = ok, why
        plan.cost = (0 if ok else 10) + (5 if i >= n_pref else 0) + roll_weight * plan.roll + extra
        if best is None or plan.cost < best.cost:
            best = plan
        if first_ok and ok and plan.roll < roll_ok:
            break
    return best


# ---------------------------------------------------------------------- grasp and hold
@dataclass
class Held:
    ok: bool                       # the jaw closed on the part and the arm tracks its command
    plan: GraspPlan
    grasp: Grasp                   # the encoder checks (gap, track) from r.grasp
    ref_local: np.ndarray          # the part's reference point in the gripper frame, measured
    turn: float = 0.0              # how far the part has been turned (rad, about the vertical) since the grasp
    effort: Optional[np.ndarray] = None   # servo effort with the part hanging in free air (set by lower)

    def R(self, turn=None):
        return topdown_R(self.plan.az + (self.turn if turn is None else turn))

    def tcp_for(self, p, turn=None):
        """(TCP position, orientation) that put the part's reference point at p, turned by `turn` (default: as now)."""
        R = self.R(turn)
        return point(p) - R @ self.ref_local, R

    def where(self, r):
        """Where the part's reference point is now (from the commanded TCP)."""
        return r.tcp() + self.R() @ self.ref_local


def grab(r, plan, lift=0.015, close_s=0.5, lift_s=0.5, check_before_lift=False, track_max=TRACK_MAX,
         in_hand='measured', tag='grab', **log_values):
    """Execute a GraspPlan with r.grasp (centring close, lift by `lift`, encoder checks). Returns Held (check
    .ok). in_hand='measured': the part's position across the jaws comes from the jaw encoder (in_hand_centre);
    'planned': from the detected width. Logs `tag` with the outcome: held, closed (the jaw stopped on something),
    the encoder gap, the part's width from it (width_from_gap) against the planned width, the tracking error."""
    g = r.grasp(plan.q_pre, plan.at, plan.closed_at, plan.R, plan.width, plan.gap_open, close_s=close_s, lift=lift,
                lift_s=lift_s, check_before_lift=check_before_lift, track_max=track_max)
    loc = plan.ref_local.copy()
    if in_hand == 'measured' and g.closed:
        loc[0] += in_hand_centre(g.gap) - plan.width / 2
    r.log(tag, **log_values, held=bool(g.held), closed=bool(g.closed), gap=round(g.gap, 4),
          width_from_gap_mm=round(width_from_gap(g.gap) * 1000, 1) if g.closed else None,
          planned_width_mm=round(plan.width * 1000, 1),
          track_err_mm=None if g.track is None else round(g.track * 1000, 1))
    return Held(bool(g.held), plan, g, loc)


def pick(r, find, retries=2, tag='pick', set_down=None, back_up=0.03, settle=0.4, **grab_kw):
    """Look, plan and grasp, with retries. find(attempt) does the looking and planning: it returns a GraspPlan, a
    failure label (str) or None ('perception'); a good habit is plan_grasp(..., flip=attempt % 2 == 1), which swaps
    the jaws on a retry and so undoes a systematic offset. A plan that is not ok ends the pick with 'unreachable'.
    On a miss: back off (put the part down first, TCP set_down above the close position, if given and the jaw
    closed on it), go home, and call find again. Returns (Held, None) or (None, failure label). Logs `tag` events
    and reports attempts_<tag>; a back-off is logged as `tag`_back_off."""
    for attempt in range(retries + 1):
        plan = find(attempt)
        fail = ('perception' if plan is None else plan if isinstance(plan, str) else
                None if plan.ok else 'unreachable')
        if fail:
            r.log(tag, attempt=attempt, failure=fail, reason=getattr(plan, 'reason', None))
            r.report(**{f'attempts_{tag}': attempt + 1})
            return None, fail
        h = grab(r, plan, tag=tag, attempt=attempt, **grab_kw)
        if h.ok:
            r.report(**{f'attempts_{tag}': attempt + 1})
            return h, None
        r.log(f'{tag}_back_off', attempt=attempt, closed=bool(h.grasp.closed))
        r.back_off(h.grasp, up=back_up, settle=settle, set_down=set_down)
    r.report(**{f'attempts_{tag}': retries + 1})
    return None, 'grasp_miss'


# ---------------------------------------------------------------------- moving a held part
WARN_IK = 0.005        # a move whose poses the arm misses by more than this (m) is logged as a 'move_warning'


def _warn(r, what, out, target=None):
    if out is not None and out[1] > WARN_IK:
        r.log('move_warning', what=what, worst_ik_mm=round(out[1] * 1000, 1), target=target)
    return out


def move_object(r, held, p, turn=None, T=None, speed=V_CARRY, w_rot=0.25):
    """Move the held part's reference point in a straight line to p (minimum-jerk timing), turning it to `turn`
    (rad about the vertical from the grasp; default: keep). T default: distance / speed, at least 0.6 s."""
    turn0 = held.turn
    turn = turn0 if turn is None else float(turn)
    p1 = point(p)
    p0 = held.where(r)
    T = max(0.6, np.linalg.norm(p1 - p0) / speed, abs(turn - turn0) / np.radians(45)) if T is None else T
    if abs(turn - turn0) < 1e-6:
        pt, R = held.tcp_for(p1, turn)
        out = _warn(r, 'move_object', r.move_line(pt, R, T, w_rot=w_rot), p1)
    else:
        def p_fn(u):
            return held.tcp_for(p0 + min_jerk(u) * (p1 - p0), turn0 + min_jerk(u) * (turn - turn0))[0]
        out = _warn(r, 'move_object', r.follow(p_fn, lambda u: held.R(turn0 + min_jerk(u) * (turn - turn0)), T,
                                              w_rot=w_rot), p1)
    held.turn = turn
    return out


def carry(r, held, p, turn=None, height=None, clear=(), margin=0.01, speed=V_CARRY, lift_speed=0.05):
    """Carry the held part to p: straight up, across at one height (turning to `turn` on the way), straight down.
    height: of the reference point on the way across; default: the highest of where it is, p, and every obstacle
    in `clear` the path passes over (xy, radius, top height; the reference point must clear its top by
    `margin`, plus the part's own depth below the reference point if any). Returns the height used."""
    p1 = point(p)
    p0 = held.where(r)
    h = max(p0[2], p1[2])
    for c in clear:
        xy, rad, ztop = np.asarray(c[0], float)[:2], float(c[1]), float(c[2])
        u = np.linspace(0, 1, 50)[:, None]
        seg = p0[:2] + u * (p1[:2] - p0[:2])
        if (np.linalg.norm(seg - xy, axis=1) < rad).any():
            h = max(h, ztop + margin)
    h = h if height is None else max(float(height), h)
    if h > p0[2] + 0.001:
        move_object(r, held, np.r_[p0[:2], h], T=max(0.6, (h - p0[2]) / lift_speed))
    move_object(r, held, np.r_[p1[:2], h], turn=turn, speed=speed)
    if h > p1[2] + 0.001:
        move_object(r, held, p1, T=max(0.6, (h - p1[2]) / lift_speed))
    return h


def follow_object(r, held, s, X, T, turn=None, w_rot=0.08):
    """Move the held part's reference point along the points X (k x 3) at phases s (0..1) over T s."""
    X = np.asarray(X, float)
    R = held.R(turn)
    out = _warn(r, 'follow_object', r.follow_points(np.asarray(s, float), X - (R @ held.ref_local)[None, :], T, R,
                                                     w_rot=w_rot), X[-1])
    if turn is not None:
        held.turn = float(turn)
    return out


def keep_above(X, regions, margin=0.005):
    """A copy of path X (k x 3, a part's reference point) raised where it passes over things: regions are
    (xy, r_out, z_min) or (xy, r_out, z_min, r_in); wherever a point is between r_in (default 0) and r_out from xy
    (horizontally), its z is raised to at least z_min + margin."""
    X = np.array(X, float)
    for reg in regions:
        xy, r_out, z_min = np.asarray(reg[0], float)[:2], float(reg[1]), float(reg[2])
        r_in = float(reg[3]) if len(reg) > 3 else 0.0
        d = np.linalg.norm(X[:, :2] - xy, axis=1)
        m = (d > r_in) & (d < r_out)
        X[m, 2] = np.maximum(X[m, 2], z_min + margin)
    return X


# ---------------------------------------------------------------------- tilting a held part (pouring, tipping)
def tilt_R(psi, theta, side):
    """Gripper orientation for a tilt with the 5-axis arm: jaws closing along side * (the horizontal direction square
    to the arm's vertical plane at azimuth psi), the gripper (and the part) tilted by theta about that axis so that
    the part's top turns towards the base (a pure wrist pitch). theta=0 is topdown_R of that closing direction.
    side = +1 / -1: for a grasp with its closing axis at azimuth(part) + side * 90 deg."""
    t = np.array([-np.sin(psi), np.cos(psi), 0.0])
    return rot(t, -theta) @ topdown_R(np.arctan2(side * t[1], side * t[0]))


def tilt_pose(at, theta, local, side, psi0=None):
    """(TCP, R, psi): the gripper pose that puts the held point `local` (in the gripper frame, e.g. a cup's lip:
    held.ref_local + [0, side * radius, height]) at the world point `at`, tilted by theta (tilt_R). The arm-plane
    azimuth psi is solved so that the wrist lies in the vertical plane through the base axis, as a 5-axis arm needs.
    psi0: a starting guess (default: the azimuth of `at`). Check the result with r.reach / r.ik."""
    at, local = point(at, 'at'), np.asarray(local, float)

    def f(psi):
        R = tilt_R(psi, theta, side)
        tcp = at - R @ local
        return (tcp - R @ TCP_LOCAL) @ np.array([-np.sin(psi), np.cos(psi), 0.0]), tcp

    a = np.arctan2(at[1], at[0]) if psi0 is None else float(psi0)
    a, b = a - 0.05, a + 0.05
    fa, fb = f(a)[0], f(b)[0]
    for _ in range(30):
        if abs(fb - fa) < 1e-12:
            break
        c = b - fb * (b - a) / (fb - fa)
        a, fa = b, fb
        b, fb = c, f(c)[0]
        if abs(fb) < 1e-6:
            break
    return f(b)[1], tilt_R(b, theta, side), b


# ---------------------------------------------------------------------- putting it down
def lower(r, held, p, turn=None, speed=0.02, T=None, profile=None, compliant=False, search_axis=None,
          push_max=None, settle=0.2):
    """Lower the held part straight down onto p (its reference point; turned to `turn`, default as now). If it is
    not above p yet, it first moves across at its current height. Before going down it waits `settle` s and keeps
    the servos' effort with the part in free air (held.effort, for let_go(relax=True)).
    The descent: straight (minimum jerk) over T (default drop / speed, at least 0.5 s); profile(u) = height
    fraction 1 -> 0 over the descent, for a video's shape; compliant: give way sideways and stop if held up
    (r.descend_compliant); search_axis: if held up, back up and retry shifted along it (r.insert).
    Returns dict(seated (None for a plain descent), offset (xy the compliance moved), worst (tracking error), search)."""
    turn = held.turn if turn is None else float(turn)
    pt, R = held.tcp_for(p, turn)
    now = r.tcp()
    if np.linalg.norm(now[:2] - pt[:2]) > 0.001 or abs(turn - held.turn) > 1e-6:
        move_object(r, held, np.r_[point(p)[:2], held.where(r)[2]], turn=turn)
        now = r.tcp()
    r.hold(settle)
    held.effort = r.servo_effort()
    drop = now[2] - pt[2]
    T = max(0.5, drop / speed) if T is None else T
    h_fn = profile or (lambda u: 1 - min_jerk(u))
    if profile is None and not compliant and search_axis is None:
        ok, worst = r.move_line(pt, R, T)
        out = dict(seated=None, offset=np.zeros(2), worst=worst, search=[])
    elif search_axis is not None:
        seated, off, worst, search = r.insert(pt[:2], now[2], pt[2], T, R, h_fn, search_axis, push_max=push_max)
        out = dict(seated=seated, offset=off, worst=worst, search=search)
    elif not compliant:
        out = dict(seated=None, offset=np.zeros(2), worst=r.follow(
            lambda u: np.r_[pt[:2], pt[2] + (now[2] - pt[2]) * h_fn(u)], lambda u: R, T)[1], search=[])
    else:
        seated, _, off, worst = r.descend_compliant(pt[:2], now[2], pt[2], T, R, h_fn, push_max=push_max)
        out = dict(seated=seated, offset=off, worst=worst, search=[])
    r.log('lower', target=point(p), drop_mm=round(drop * 1000, 1), T=round(T, 2), seated=out['seated'],
          offset_mm=np.round(out['offset'] * 1000, 1), worst_mm=round(out['worst'] * 1000, 1),
          searches=len(out['search']), track_mm=round(r.tracking_error() * 1000, 1))
    return out


def let_go(r, held, relax=False, open_to=None, open_s=0.3, step_off=0.0, up=0.03, to=None, T_up=0.8, w_rot=0.08,
           home=True, home_s=1.5, settle=0.4):
    """Release the held part and leave: relax (stop pushing on parts in contact, restoring held.effort), open the
    jaw to open_to (default the approach opening), wait 0.2 s, move the fixed pad `step_off` straight off the part,
    go up by `up` (or to the point `to`), and go home (fold out of the camera's view, wait `settle`)."""
    R = held.R()
    if relax:
        r.relax(R, effort=held.effort)
    r.open(held.plan.gap_open if open_to is None else open_to, open_s)
    r.hold(0.2)
    r.log('let_go', gap_mm=round(r.gap() * 1000, 1), relaxed=bool(relax))
    if step_off:
        r.move_line(r.tcp() - np.r_[R[:2, 0] * step_off, 0], R, 0.3)
    r.move_line(r.tcp() + [0, 0, up] if to is None else point(to, 'to'), R, T_up, w_rot=w_rot)
    if home:
        r.home(home_s, settle)


# ---------------------------------------------------------------------- choosing a spot
def free_spot(r, center, dist, z, directions=None, P=None, clear_r=0.0, margin=0.05, reach_r=REACH_R, loose=True):
    """A spot to set a part down, `dist` from center (xy): tries the directions (unit xy vectors; default: both
    tangential directions, then the two diagonals towards the base, then towards the base) and returns the first
    spot (xy) that lies in the camera's work area (WORKSPACE shrunk by margin), between reach_r from the base axis,
    has no points of P (from r.look()) within clear_r, and where a top-down TCP at height z is reachable (loose:
    the tool may tilt). None if there is none."""
    c = np.asarray(center, float)[:2]
    rad, tan = radial(c), tangent(c)
    dirs = directions if directions is not None else [tan, -tan, (tan - rad) / np.sqrt(2), (-tan - rad) / np.sqrt(2),
                                                      -rad]
    x0, x1, y0, y1 = WORKSPACE
    for dv in dirs:
        cand = c + dist * np.asarray(dv, float)
        rc = np.linalg.norm(cand)
        if not (reach_r[0] < rc < reach_r[1] and x0 + margin < cand[0] < x1 - margin
                and y0 + margin < cand[1] < y1 - margin):
            continue
        if P is not None and clear_r > 0 and (np.linalg.norm(P[:, :2] - cand, axis=1) < clear_r).any():
            continue
        p_set = np.r_[cand, z]
        if r.reach(p_set, topdown_R(np.arctan2(cand[1], cand[0])), r.seed(p_set), loose=loose)[0]:
            return cand
    return None
