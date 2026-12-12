"""Plan putting a mug into a basket, standing, its handle turned to +x, with the real arm (webcam home kit): the same
steps as the full simulation's program programs/v2/mug.py, with the reference numbers from the V2D video
(skill_mug.json: a person putting a cup into another cup), planned ahead as joint paths for the kit's executor, like
plateplan.py and rimgrasp.py.

  approach  rise out of the rest pose to above the mug, straight down with the jaws open across it, square to its
            handle: the fixed jaw just outside the wall, the moving jaw outside the far side. High on the mug, the
            pads' top 3 mm over the rim, as the person in the video holds the cup at its rim
  grasp     close across the mug (the program checks the jaw gap, then eases the grip)
  lift      straight up until the mug's bottom clears the basket's rim by the video's clearance
  turn      only when the first look could not tell which way the handle points (in front of the mug or behind it,
            as the webcam sees it): a quarter turn in the air, so that the handle shows to one side either way; the
            program looks again there and plans the rest from what it sees
  carry     swing about the base to above the place spot, turning the mug so that its handle ends at +x
  lower     straight down at the video's speed for the last descent, the mug's bottom 2 mm above the basket's floor;
            wait (the video's wait before letting go)
  release   open just clear of the mug, rise until the fingers clear its rim and the basket's
  return    back to where the arm started

Where the mug goes: its centre half the handle's reach towards -x from a spot in the basket where the mug and its
handle together fit (the full simulation's rule), so that both clear the walls.

The SO-101 has 5 joints: with the gripper pointing down, its closing direction turns with the pan joint and the
wrist roll. The turn the mug needs is made by the wrist roll during the carry; the roll's range (+-160 deg in the
model, the calibrated range on the real arm) decides which side the jaws take the mug from and which way the turn
goes. Every choice is checked.

Positions in metres, robot frame (x forward from the pan axis, y left, z up from the table). Nothing here moves
hardware; the plan is checked (IK accuracy, the real servo ranges, joint speeds, the hand clear of the table, the
mug and the basket, the carried mug clear of the basket's walls) before it is returned.
"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from sim.control import min_jerk, topdown_R
from sim.scene import PAD_HALF_H

from .planner import KinRobot
from .rig import N_ARM
from .rimgrasp import LIMIT_MARGIN_DEG, real_limits

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.join(os.path.dirname(HERE), 'skill_mug.json')
TIME_SCALE = 2.0         # the small arm runs the video's phases at half the person's speed (actions.TIME_SCALE)
CLEAR = 0.006            # fixed jaw's face this far outside the mug's wall on the way down
OPEN_EXTRA = 0.020       # jaws open this much wider than the mug + CLEAR on the way down
PAD_OVER_RIM = 0.003     # the pads' top this far above the rim at the grasp (the video: held at the rim)
TIP_BELOW_TCP = 0.018    # fingertips below the TCP (the pads' middle)
ABOVE_RIM = 0.010        # fingertips this far above the rim before the straight descent
SET_DOWN = 0.002         # let go with the mug's bottom this far above the basket's floor (programs/v2/mug.py)
CLEAR_MIN = 0.012        # the carried mug's bottom at least this far over the basket's rim
SQUEEZE = 0.004          # the jaw is closed to this far inside the mug's width (the full simulation's SQUEEZE: the
                         # jaw stops on the mug and presses gently; closing fully pressed the moving jaw's tilted pad
                         # onto the rim hard enough to tip the mug, dev seed 10002)
RELEASE_OPEN = 0.012     # let go: open to the mug's width + this (wider swings a jaw towards a wall)
RISE_OVER = 0.012        # after letting go, rise until the fingertips are this far over the mug's rim (and the basket's)
STEP_OFF = 0.004         # ... after moving the fixed jaw this far off the mug's wall (the moving jaw, RELEASE_OPEN off
                         # the other side, comes this much closer)
LOOK_TURN = np.pi / 2    # the quarter turn in the air for a second look
GRASP_OFFSETS = np.radians([0, 15, -15, 30, -30, 40, -40])   # closing direction off square to the handle, in turn
                         # (the full simulation's program: up to 40)
V_LINE = 0.03            # m/s, straight moves near the mug (full speed; the executor scales it)
V_CARRY = 0.06
W_JOINT = 0.8            # rad/s, joint moves
VERT = 0.25              # IK orientation weight: gripper vertical
SOFT = 0.1
CARRY_W = 0.02           # ... while the mug is carried high: it may lean (rimgrasp.py's SOFT), at most MAX_LEAN
MAX_ROT_DEG = 4.0        # orientation error allowed where the gripper must point down
MAX_LEAN = 12.0          # deg: the gripper may lean this much while it carries the mug high (near the base it cannot
                         # point straight down with the mug over a 3 cm wall: the wrist flex stops; rimgrasp.py too)
MAX_YAW = 5.0            # deg: and its closing direction may be off this much meanwhile


@dataclass
class MugSpec:
    """The mug, measured with a ruler (metres). Defaults: a mid-sized toy mug; measure yours. diameter: outside, at
    the rim; foot_diameter: the bottom it stands on (the same for a straight mug); height: the rim above the table.
    The handle: how far it sticks out beyond the body (handle_out), its lowest and highest points above the table
    (handle_low, handle_high) and its thickness (handle_thick)."""
    colour: str = 'yellow'
    diameter: float = 0.045
    height: float = 0.063
    foot_diameter: float = 0.045
    handle_out: float = 0.026
    handle_low: float = 0.010
    handle_high: float = 0.054
    handle_thick: float = 0.007
    name: str = 'mug'

    @property
    def R(self):
        return self.diameter / 2

    def bowl(self):
        """As a (straight) bowl, for home.finder.find_bowl."""
        from .finder import BowlSpec
        return BowlSpec(colour=self.colour, rim_diameter=self.diameter, height=self.height,
                        foot_diameter=self.foot_diameter, wall=0.003, name=self.name)


@dataclass
class BasketSpec:
    """What the mug goes into (metres), found by its colour. Default: the owner's green tray (target.json of the bowl
    runs: its rim 12 mm, its floor 10 mm above the table). shape: 'any' takes the outline from the colour as seen
    (the flower-shaped tray; parts the arm hides are left out); 'box' fits a rectangle of the measured inside
    (inside_x by inside_y, wall thick) to it, which also works with part of it hidden. rim_height: the top of its
    walls; floor: the top of the floor the mug will stand on; wall: the walls' thickness at the top; margin: keep the
    mug and its handle this far inside the walls."""
    colour: str = 'green'
    shape: str = 'any'
    rim_height: float = 0.012
    floor: float = 0.010
    wall: float = 0.004
    inside_x: float = None
    inside_y: float = None
    margin: float = 0.010
    name: str = 'tray'


def spec_dict(o):
    return asdict(o)


def load_skill(path=SKILL):
    return json.load(open(path))['main']


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_err_deg(R, Rc):
    """Angle (deg) between two orientations."""
    c = (np.trace(R.T @ Rc) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def inside_poly(P, poly):
    """Which points P (n x 2) are inside the polygon (k x 2): even-odd rule, vectorised."""
    P = np.atleast_2d(np.asarray(P, float))[:, :2]
    V = np.asarray(poly, float)
    x, y = P[:, 0][:, None], P[:, 1][:, None]
    x0, y0 = V[:, 0][None], V[:, 1][None]
    x1, y1 = np.roll(V[:, 0], -1)[None], np.roll(V[:, 1], -1)[None]
    cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 != y0, y1 - y0, 1e-12) + x0)
    return cross.sum(1) % 2 == 1


def dist_to_poly(P, poly):
    """Distance (m) from points P to the polygon's edges (positive everywhere)."""
    P = np.atleast_2d(np.asarray(P, float))[:, :2]
    A = np.asarray(poly, float)
    B = np.roll(A, -1, axis=0)
    d = B - A
    t = np.clip(((P[:, None] - A[None]) * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-12)[None], 0, 1)
    C = A[None] + t[..., None] * d[None]
    return np.linalg.norm(P[:, None] - C, axis=2).min(1)


# ------------------------------------------------------------------------------------------------ the arm
def _robot(kin, q0, limits):
    rb = KinRobot(kin.m, q0)
    if limits is not None:
        m = np.radians(LIMIT_MARGIN_DEG)
        lo, hi = limits
        rb.lo[:N_ARM] = np.maximum(rb.lo[:N_ARM], np.minimum(lo + m, q0[:N_ARM]))
        rb.hi[:N_ARM] = np.minimum(rb.hi[:N_ARM], np.maximum(hi - m, q0[:N_ARM]))
    return rb


def _seeds(az, jaw, extra=()):
    base = [np.r_[-az, a, b, c, 0.0, jaw] for a, b, c in ((-0.3, 0.6, 1.2), (0.0, 0.3, 1.4), (-0.6, 1.0, 1.0),
                                                         (0.2, -0.1, 1.6), (-0.8, 0.8, 0.5))]
    return list(extra) + base


def _ik(rb, p, R, seeds, w=VERT, iters=300):
    """Best of several IK starts: (q, position error m, orientation error deg)."""
    best = None
    for s in seeds:
        q, ep, _ = rb.ik(np.asarray(p, float), R, np.asarray(s, float), w_rot=w, iters=iters)
        er = rot_err_deg(R, rb.fk(q)[1])
        if best is None or ep + 0.0005 * er < best[1] + 0.0005 * best[2]:
            best = (q, ep, er)
    return best


def lean_yaw(R, Rt):
    """How far the gripper R leans from pointing down (deg), and how far its closing direction is turned from that of
    the target Rt about the vertical (deg)."""
    lean = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    yaw = float(np.degrees(abs(wrap(np.arctan2(R[1, 0], R[0, 0]) - np.arctan2(Rt[1, 0], Rt[0, 0])))))
    return lean, yaw


def track(rb, p_fn, R_fn, T, w0, w1=None, jaw_fn=None, span=(0.0, 1.0)):
    """planner.track that also measures the orientation: returns (worst position error m, worst orientation error
    deg, worst lean from vertical deg, worst turn error about the vertical deg, orientation error at the end deg).
    The IK's orientation weight is ramped from w0 to w1 over the part `span` of the motion (a low weight lets the
    gripper lean where it cannot point straight down)."""
    w1 = w0 if w1 is None else w1
    n = max(1, int(round(T / rb.ctrl_dt)))
    q = rb.q_des.copy()
    worst = [0.0, 0.0, 0.0, 0.0]
    for i in range(1, n + 1):
        u = i / n
        R = R_fn(u)
        r = min_jerk(float(np.clip((u - span[0]) / (span[1] - span[0]), 0, 1)))
        q, ep, _ = rb.ik(p_fn(u), R, q, w_rot=w0 + (w1 - w0) * r)
        Rq = rb.fk(q)[1]
        e = (ep, rot_err_deg(R, Rq)) + lean_yaw(Rq, R)
        worst = [max(a, b) for a, b in zip(worst, e)]
        rb.tick(q[:N_ARM].copy(), rb.q_des[5] if jaw_fn is None else jaw_fn(u))
    return tuple(worst) + (e[1],)


def line(rb, p1, R, T, w0, w1=None, jaw_fn=None, span=(0.0, 1.0)):
    p0, _ = rb.fk(rb.q_des)
    return track(rb, lambda u: p0 + min_jerk(u) * (np.asarray(p1) - p0), lambda u: R, T, w0, w1, jaw_fn=jaw_fn,
                 span=span)


def joint_move(rb, q, jaw=None, t_min=1.0, w=W_JOINT):
    rb.move_joints(q, max(t_min, float(np.abs(np.asarray(q)[:N_ARM] - rb.q_des[:N_ARM]).max()) / w), jaw=jaw)


# ------------------------------------------------------------------------------------------------ geometry
def grasp_geometry(ms, c, a):
    """TCP on the way down (open_at: the fixed jaw CLEAR outside the wall) and closed on the mug (closed_at), for a
    closing direction at azimuth a across the mug standing at c."""
    c = np.asarray(c, float)[:2]
    cv = np.array([np.cos(a), np.sin(a)])
    z = ms.height - PAD_HALF_H + PAD_OVER_RIM
    return np.r_[c - cv * (ms.R + CLEAR), z], np.r_[c - cv * ms.R, z]


def mug_points(ms, loc, rel, n=24):
    """Points (n + 1 x 3) of the held mug's bottom, in the gripper frame: the body's ring and the handle's tip (rel:
    the handle's direction from the closing direction)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[ms.R * np.cos(a), ms.R * np.sin(a), np.zeros(n)]
    tip = np.r_[(ms.R + ms.handle_out) * np.cos(rel), (ms.R + ms.handle_out) * np.sin(rel), 0.0]
    return np.asarray(loc, float) + np.vstack([ring, tip[None]])


def carry_clearance(H, sk=None):
    """How far the carried mug's bottom passes over the basket's rim: the video's clearance (in mug heights), at
    least CLEAR_MIN."""
    sk = load_skill() if sk is None else sk
    return max(CLEAR_MIN, sk['lift_clearance_over_container_rim_over_H'] * H)


# ------------------------------------------------------------------------------------------------ the plan
def plan_mug(kin, jm, q0, ms, c, hyps, place, basket, sk=None, robot_id='my_follower', limits=None):
    """c: the mug's centre (x, y) on the table. hyps: where its handle may point (rad): one direction, or two when
    the webcam could not tell (in front of the mug or behind it). place: where the mug's centre goes in the basket
    (x, y). basket: dict(outer, inner (polygons, m), rim, floor). Returns a dict: ok, reason, segments (name, 100 Hz
    joint array; with the tail for hyps[0]), tails (hypothesis index -> the segments after the look), abort, look
    (whether the program looks again in the air), checks, and what mug.py needs."""
    sk = load_skill() if sk is None else sk
    q0 = np.asarray(q0, float)
    if limits is None and robot_id:
        limits = real_limits(jm, robot_id)
    c = np.asarray(c, float)[:2]
    place = np.asarray(place, float)[:2]
    look = len(hyps) > 1
    tried, out = [], None
    # grasp directions: square to the handle (both sides), then up to 30 deg off; easier wrist rolls first
    cands = []
    for o in GRASP_OFFSETS:
        for side in (1, -1):
            a = float(wrap(hyps[0] + side * np.pi / 2 + o))
            cands.append((abs(o), side, o, a))
    rb0 = _robot(kin, q0, limits)
    scored = []
    z_carry = basket['rim'] + carry_clearance(ms.height, sk)
    az_o = float(np.arctan2(place[1], place[0]))
    for k, (ao, side, o, a) in enumerate(cands):
        g_open, g_closed = grasp_geometry(ms, c, a)
        q_g, e_g, r_g = _ik(rb0, g_closed, topdown_R(a), _seeds(np.arctan2(c[1], c[0]), 0.0))
        if e_g > 0.003 or r_g > MAX_ROT_DEG:
            tried.append(dict(grasp_az_deg=round(np.degrees(a)), why='grasp unreachable'))
            continue
        loc = topdown_R(a).T @ (np.r_[c, 0.0] - g_closed)
        reach = []
        for phi in hyps:                       # over the place spot with the handle forward, for every direction
            a_p = wrap(-(phi - a))
            reach.append(bool(place_branches(rb0, np.r_[place, basket['floor'] + SET_DOWN] - topdown_R(a_p) @ loc,
                                             topdown_R(a_p), az_o, 0.0)))
        if not reach[0]:
            tried.append(dict(grasp_az_deg=round(np.degrees(a)), why='place pose unreachable'))
            continue
        # a grasp that serves every direction the handle may point first; else one for the first only (when the look
        # in the air finds the other, the program puts the mug back and takes it from the other side)
        scored.append((0 if all(reach) else 10, ao + 0.3 * abs(q_g[4]), a, side, o, all(reach)))
    scored.sort(key=lambda t: t[:2])
    for _, _, a, side, o, every in scored:
        for tau in ((0.0,) if not look else (LOOK_TURN, -LOOK_TURN)):
            res = _plan_one(kin, q0, ms, c, hyps if every else hyps[:1], place, basket, sk, limits, a, tau)
            res['hyps'] = [float(h) for h in hyps]
            tried.append(dict(grasp_az_deg=round(np.degrees(a)), look_turn_deg=round(np.degrees(tau)), ok=res['ok'],
                              why=res['reason']))
            if out is None or res['ok']:
                out = res
            if res['ok']:
                break
        if out is not None and out['ok']:
            break
    if out is None:
        out = dict(ok=False, reason='unreachable: the gripper cannot point straight down across the mug; move it '
                                    'closer to the robot')
    out['tried'] = tried
    return out


def _plan_one(kin, q0, ms, c, hyps, place, basket, sk, limits, a_g, tau):
    rb = _robot(kin, q0, limits)
    out = dict(ok=False, reason=None, mug=c.tolist(), place=place.tolist(), hyps=[float(h) for h in hyps])
    H, R_ = ms.height, ms.R
    gap_open = ms.diameter + CLEAR + OPEN_EXTRA
    q_open, q_close = kin.q_for_gap(gap_open), kin.q_for_gap(ms.diameter - SQUEEZE)
    g_open, g_closed = grasp_geometry(ms, c, a_g)
    Rg = topdown_R(a_g)
    ref = np.r_[c, 0.0]                                              # the mug's bottom centre
    loc = Rg.T @ (ref - g_closed)                                    # ... in the gripper frame, once held
    tcp_for = lambda b, a: np.asarray(b, float) - topdown_R(a) @ loc
    z_carry = basket['rim'] + carry_clearance(H, sk)               # the mug's bottom while carried
    out.update(expected_gap_mm=round(ms.diameter * 1000, 1), gap_open_mm=round(gap_open * 1000, 1),
               close_gap_mm=round((ms.diameter - SQUEEZE) * 1000, 1),
               loc=loc.tolist(), carry_bottom_mm=round(z_carry * 1000, 1))

    # ---------- the key poses ----------
    az_c = float(np.arctan2(c[1], c[0]))
    q_go, e_go, r_go = _ik(rb, g_open, Rg, _seeds(az_c, q_open))
    for clear in (ABOVE_RIM, 0.006, 0.003):        # further from the base the wrist can't point down so high
        above = g_open + [0, 0, (H + TIP_BELOW_TCP + clear) - g_open[2]]
        q_ab, e_ab, r_ab = _ik(rb, above, Rg, [q_go] + _seeds(az_c, q_open))
        if e_ab <= 0.003 and r_ab <= MAX_ROT_DEG:
            break
    if max(e_go, e_ab) > 0.003 or max(r_go, r_ab) > MAX_ROT_DEG:
        out['reason'] = ('unreachable: the gripper cannot point straight down over the mug '
                         f'(misses by {max(e_go, e_ab) * 1000:.0f} mm); move it closer to the robot')
        return out
    b_lift = np.r_[c, z_carry]
    a_look = a_g + tau

    # ---------- approach ----------
    low_start = kin.cloud_world(q0)[:, 2].min() < 0.06
    if low_start:                                              # out of a folded rest: rise in front first
        r = 0.13
        q_ready, er, _ = _ik(rb, np.r_[r * np.cos(az_c), r * np.sin(az_c), 0.13], Rg, _seeds(az_c, q_open), w=SOFT)
        if er < 0.01:
            joint_move(rb, q_ready, jaw=q_open, t_min=1.5)
    joint_move(rb, q_ab, jaw=q_open, t_min=1.2)
    w_desc = line(rb, g_open, Rg, max(1.0, (above[2] - g_open[2]) / V_LINE), VERT)
    rb.cut('approach')

    # ---------- grasp: close across the mug (the moving jaw pushes it onto the fixed one) ----------
    j0 = rb.q_des[5]
    w_close = track(rb, lambda s: g_open + min_jerk(s) * (g_closed - g_open), lambda s: Rg,
                    sk['phases_s']['close'] * TIME_SCALE + 0.4, VERT, jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- lift: straight up ----------
    w_lift = line(rb, tcp_for(b_lift, a_g), Rg, max(1.2, z_carry / V_LINE * 1.5), VERT, CARRY_W, span=(0.3, 1.0))
    rb.cut('lift')

    # ---------- turn (only to look again): a quarter turn about the mug's axis ----------
    w_turn = (0.0,) * 5
    if tau:
        w_turn = track(rb, lambda s: tcp_for(b_lift, a_g + tau * min_jerk(s)),
                       lambda s: topdown_R(a_g + tau * min_jerk(s)), 2.5, CARRY_W)
        rb.hold(0.3)
        rb.cut('turn')
    q_look = rb.q_des.copy()
    head = rb.segments()
    head_checks = dict(descent=w_desc, close=w_close, lift=w_lift, turn=w_turn)

    # ---------- the rest, for each way the handle may point ----------
    tails, tail_checks = {}, {}
    for h, phi in enumerate(hyps):
        t = plan_tail(kin, q_look, ms, phi, a_look, loc, place, basket, sk, limits, q0, rel=wrap(phi - a_g))
        if not t['ok']:
            out['reason'] = t['reason'] + ('' if len(hyps) == 1 else
                                           f' (if the handle points {np.degrees(phi):.0f} deg)')
            return out
        tails[h] = t['segments']
        tail_checks[h] = t['checks']
    segs = head + tails[0]

    # ---------- if the jaws miss the mug: open, back up, go home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, g_open, Rg, 0.8, VERT)
    line(ab, above, Rg, max(1.0, (above[2] - g_open[2]) / V_LINE), VERT, SOFT)
    _to_rest(kin, ab, q0, az_c, q_open)
    ab.cut('abort')

    # ---------- checks: the head here (the hand over the mug, the table, the basket), the tails in plan_tail ----
    names = [n for n, _ in segs]
    Q = np.vstack([s[1] for s in segs])
    vel = np.degrees(np.abs(np.diff(np.vstack([s[1] for s in head])[:, :N_ARM], axis=0)).max(0) / 0.01) \
        if len(head) else np.zeros(N_ARM)
    vel = np.max([vel] + [np.array(tc['max_joint_speed_deg_s']) for tc in tail_checks.values()], axis=0)
    fingers_in_mug = 0
    for q in dict(head)['approach'][::3]:
        X = kin.cloud_world(q)
        r = np.hypot(*(X[:, :2] - c).T)
        fingers_in_mug += int(((r < R_ - 0.002) & (X[:, 2] < H)).sum())
    low_hand = []
    for name, Qs in head:
        if name == 'grasp':
            continue
        for q in Qs[::3]:
            if np.abs(q[:N_ARM] - q0[:N_ARM]).max() < np.radians(10):
                continue
            low_hand.append(kin.cloud_world(q)[:, 2].min())
    low_hand = min(low_hand) if low_hand else None
    hand_basket = min([basket_gap(kin, q, basket) for name, Qs in head for q in Qs[::3]])
    e_head = {k: round(v[0] * 1000, 1) for k, v in head_checks.items()}
    r_head = {k: round(v[1], 1) for k, v in head_checks.items()}
    out['checks'] = dict(ik_err_mm=e_head, rot_err_deg=r_head,
                         lean_deg={k: round(v[2], 1) for k, v in head_checks.items()}, max_joint_speed_deg_s=vel.round(0).tolist(),
                         fingers_in_mug=fingers_in_mug,
                         min_hand_height_mm=None if low_hand is None else round(low_hand * 1000, 1),
                         hand_over_basket_mm=None if not np.isfinite(hand_basket) else round(hand_basket * 1000, 1),
                         tails=tail_checks, duration_s=round(len(Q) * 0.01, 1), segments=names)
    out['grasp'] = dict(open_at=g_open.tolist(), closed_at=g_closed.tolist(), azimuth_deg=round(np.degrees(a_g), 1),
                        handle_rel_deg=[round(np.degrees(wrap(p - a_g)), 1) for p in hyps])
    out['look'] = dict(again=bool(tau), turn_deg=round(np.degrees(tau), 1), az=float(a_look),
                       bottom=b_lift.tolist(), q=q_look.tolist())
    out['a_grasp'] = float(a_g)
    out['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    out['segments'] = segs
    out['tails'] = tails
    out['abort'] = ab.segments()
    worst = max(w_desc[0], w_close[0], w_lift[0], w_turn[0])
    worst_r = max(w_desc[1], w_close[1])
    lean = max(w_lift[2], w_turn[2])
    yaw = max(w_lift[3], w_turn[3])
    if vel.max() > 120:
        out['reason'] = f'a joint would move at {vel.max():.0f} deg/s (an IK jump)'
    elif worst > 0.003 or worst_r > MAX_ROT_DEG or lean > MAX_LEAN or yaw > MAX_YAW:
        out['reason'] = (f'the arm cannot follow the path closely (IK error {worst * 1000:.1f} mm, {worst_r:.1f} deg; '
                         f'the gripper leaning {lean:.0f} deg, turned {yaw:.0f} deg off)')
    elif fingers_in_mug:
        out['reason'] = f'a finger would come down on the mug ({fingers_in_mug} points)'
    elif low_hand is not None and low_hand < 0.004:
        out['reason'] = f'part of the gripper would come within {low_hand * 1000:.1f} mm of the table'
    elif hand_basket < 0.004:
        out['reason'] = f'the hand would come within {hand_basket * 1000:.0f} mm of the basket on the way'
    else:
        out['ok'] = True
    return out


class BasketMap:
    """The basket on a 2 mm grid, for fast clearance checks: where it is (its outline, grown by `grow`), and how far
    each point is inside its inside (m; negative outside it)."""
    STEP = 0.002

    def __init__(self, basket, pad=0.02):
        import cv2
        outer, inner = np.asarray(basket['outer'], float), np.asarray(basket['inner'], float)
        self.lo = outer.min(0) - pad
        n = np.ceil((outer.max(0) + pad - self.lo) / self.STEP).astype(int) + 1
        cell = lambda P: np.round((np.asarray(P) - self.lo) / self.STEP).astype(np.int32)
        mo, mi = np.zeros((n[1], n[0]), np.uint8), np.zeros((n[1], n[0]), np.uint8)
        cv2.fillPoly(mo, [cell(outer)], 1)
        cv2.fillPoly(mi, [cell(inner)], 1)
        self.d_out = cv2.distanceTransform(1 - mo, cv2.DIST_L2, 5) * self.STEP       # outside the outline: how far
        self.d_in = cv2.distanceTransform(mi, cv2.DIST_L2, 5) * self.STEP           # inside the inside: how far
        self.n = n
        self.rim, self.floor = basket['rim'], basket['floor']

    def _ij(self, P):
        ij = np.round((np.asarray(P)[:, :2] - self.lo) / self.STEP).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.n[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.n[1])
        return np.clip(ij, 0, self.n - 1), ok

    def over(self, P, grow=0.0):
        ij, ok = self._ij(P)
        return ok & (self.d_out[ij[:, 1], ij[:, 0]] <= grow)

    def inside_by(self, P):
        ij, ok = self._ij(P)
        return np.where(ok, self.d_in[ij[:, 1], ij[:, 0]], 0.0)


def basket_map(basket):
    if '_map' not in basket:
        basket['_map'] = BasketMap(basket)
    return basket['_map']


def basket_gap(kin, q, basket, cloud=None):
    """How far the hand (its point cloud) is above the basket where it is over it: over the walls (the outline
    less the inside) the walls' top, over the inside the floor. inf when nowhere over it."""
    X = kin.cloud_world(q) if cloud is None else cloud
    bm = basket_map(basket)
    over = bm.over(X)
    if not over.any():
        return np.inf
    Xo = X[over]
    top = np.where(bm.inside_by(Xo) > 0.003, basket['floor'], basket['rim'])
    return float((Xo[:, 2] - top).min())


def _to_rest(kin, rb, q0, az, q_open):
    """Back to the start pose; to a folded rest through a raised pose in front first."""
    if kin.cloud_world(q0)[:, 2].min() < 0.06:
        r = 0.13
        q_r2, er2, _ = _ik(rb, np.r_[r * np.cos(az), r * np.sin(az), 0.15], topdown_R(az), [rb.q_des.copy()]
                           + _seeds(az, q_open), w=SOFT)
        if er2 < 0.01:
            joint_move(rb, q_r2, t_min=1.5)
    joint_move(rb, q0, jaw=q0[5], t_min=2.0)


def plan_tail(kin, q_now, ms, phi, a_now, loc, place, basket, sk, limits, q0, rel=None, shift=(0.0, 0.0),
              turn_extra=0.0, carry=True):
    """From the look pose (joints q_now, closing azimuth a_now, the mug's handle at phi): carry, lower, release and
    return. rel: the handle's direction from the closing direction (default from phi and a_now). shift, turn_extra:
    a correction (m, rad) of where the mug goes and how far it turns (at the pause above the basket). carry=False:
    already above the place spot (the pause): only lower, release and return. Returns dict(ok, reason, segments,
    checks)."""
    sk = load_skill() if sk is None else sk
    q_now, q0 = np.asarray(q_now, float), np.asarray(q0, float)
    rb = _robot(kin, q_now, limits)
    rel = wrap(phi - a_now) if rel is None else rel
    H, R_ = ms.height, ms.R
    loc = np.asarray(loc, float)
    tcp_for = lambda b, a: np.asarray(b, float) - topdown_R(a) @ loc
    z_carry = basket['rim'] + carry_clearance(H, sk)
    target = np.asarray(place, float) + np.asarray(shift, float)
    a_p = wrap(-rel) + turn_extra                                  # the handle at +x (plus the correction)
    b_set = np.r_[target, basket['floor'] + SET_DOWN]
    b_over = np.r_[target, z_carry]
    q_open = kin.q_for_gap(ms.diameter + RELEASE_OPEN)
    out = dict(ok=False, reason=None)
    k_size = H / sk['cup_height_m']                                # robot / video size ratio
    v_down = sk['descent_speed_mps_last_5cm'] * k_size

    # which way to turn: the place pose's wrist-roll branches within range (IK from several rolls), each with the turn
    # that goes there along the joints (from the look pose), the smallest that the arm can follow first
    p_now, _ = rb.fk(q_now)
    b_now = p_now + topdown_R(a_now) @ loc
    w0 = wrap(a_p - a_now)
    turns = [w0]
    if carry:
        turns = []
        az_o = float(np.arctan2(b_over[1], b_over[0]))
        for q_o, e_o, r_o in place_branches(rb, tcp_for(b_set, a_p), topdown_R(a_p), az_o, q_now[5]):
            dq = q_o - q_now
            d = w0 + 2 * np.pi * np.round((azimuth_change(rb, q_now, dq) - w0) / (2 * np.pi))
            if all(abs(d - t) > 0.1 for t in turns):
                turns.append(float(d))
        turns.sort(key=abs)
        if not turns:
            out['reason'] = ('the arm cannot hold the mug over the place spot with its handle forward and the gripper '
                             'pointing down (the wrist roll\'s range, or out of reach)')
            return out
    best = None
    for d in turns:
        t = _robot(kin, q_now, limits)
        res = _carry_and_place(kin, t, ms, b_now, b_over, b_set, a_now, d, loc, z_carry, v_down, sk, carry)
        if best is None or res['score'] < best[0]['score']:
            best = (res, t, d)
        if res['ok']:
            break
    res, rb, d = best
    if not res['ok']:
        out['reason'] = res['reason']
        out['checks'] = res.get('errs')
        return out
    a_end = a_now + d

    # ---------- release: open just clear of the mug, rise until the fingers clear its rim and the basket ----------
    rb.hold(sk['phases_s']['release_wait'] * TIME_SCALE)
    rb.cut('lower')
    rb.move_joints(rb.q_des, 0.6, jaw=q_open)
    rb.hold(0.2)
    p_set = rb.fk(rb.q_des)[0]
    # the fixed jaw off the mug's wall first (actions2.let_go's step_off): rising along it, the finger would drag it
    cv = topdown_R(a_end)[:, 0]
    p_set = p_set - cv * STEP_OFF
    w_off = line(rb, p_set, topdown_R(a_end), 0.6, VERT)
    rise_to = max(basket['floor'] + SET_DOWN + H, basket['rim']) + TIP_BELOW_TCP + RISE_OVER
    w_rise = line(rb, np.r_[p_set[:2], max(rise_to, p_set[2] + 0.02)], topdown_R(a_end), 1.5, VERT, CARRY_W,
                  span=(0.0, 0.7))           # far out the wrist cannot point down so high: it may lean (checked below)
    rb.cut('release')

    # ---------- return ----------
    az_p = float(np.arctan2(target[1], target[0]))
    _to_rest(kin, rb, q0, az_p, q_open)
    rb.cut('return')
    segs = rb.segments()

    # ---------- checks ----------
    Q = np.vstack([s[1] for s in segs])
    vel = np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max(0) / 0.01)
    low_hand, hand_basket, mug_low, mug_wall = [], np.inf, np.inf, np.inf
    mug_pts = mug_points(ms, loc, rel)
    hand_in_mug = 0                          # the fingers leaving the mug standing in the basket: outside its wall
    for name in ('release', 'return'):
        for q in dict(rb.segments())[name][::2]:
            if kin.gap(q[5]) < ms.diameter + 0.002:       # still squeezing it, or opening: from when the jaw is clear
                continue
            X = kin.cloud_world(q)
            r = np.hypot(*(X[:, :2] - target).T)
            hand_in_mug += int(((r < R_ - 0.001) & (X[:, 2] < b_set[2] + H)).sum())
    for name, Qs in segs:
        for i, q in enumerate(Qs[::3]):
            X = kin.cloud_world(q)
            if np.abs(q[:N_ARM] - q0[:N_ARM]).max() > np.radians(10):
                low_hand.append(X[:, 2].min())
            hand_basket = min(hand_basket, basket_gap(kin, q, basket, X))
            if name in ('carry', 'lower'):
                tcp, Rq = rb.fk(q)
                pts = tcp + mug_pts @ Rq.T
                mug_low = min(mug_low, float(pts[:, 2].min()))
                bm = basket_map(basket)
                wall = bm.over(pts, 0.004) & ~(bm.inside_by(pts) > 0.002)
                if wall.any():
                    mug_wall = min(mug_wall, float(pts[wall, 2].min() - basket['rim']))
    low_hand = min(low_hand) if low_hand else None
    errs = dict(res['errs'], step_off=w_off, rise=w_rise)
    out['checks'] = dict(ik_err_mm={k: round(v[0] * 1000, 1) for k, v in errs.items()},
                         rot_err_deg={k: round(v[1], 1) for k, v in errs.items()},
                         lean_deg={k: round(v[2], 1) for k, v in errs.items()},
                         max_joint_speed_deg_s=vel.round(0).tolist(),
                         turn_deg=round(float(np.degrees(d)), 1),
                         min_hand_height_mm=None if low_hand is None else round(low_hand * 1000, 1),
                         hand_over_basket_mm=None if not np.isfinite(hand_basket) else round(hand_basket * 1000, 1),
                         mug_over_walls_mm=None if not np.isfinite(mug_wall) else round(mug_wall * 1000, 1),
                         mug_lowest_mm=round(mug_low * 1000, 1), hand_in_mug_leaving=hand_in_mug,
                         duration_s=round(len(Q) * 0.01, 1))
    out['segments'] = segs
    out['a_place'] = float(a_end)
    out['over_tcp'] = tcp_for(b_over, a_end).tolist()
    out['q_over'] = res['q_over'].tolist()
    if vel.max() > 120:
        out['reason'] = f'a joint would move at {vel.max():.0f} deg/s (an IK jump)'
    elif w_off[0] > 0.003:
        out['reason'] = f'the arm cannot move the fixed jaw off the mug after letting go ({w_off[0] * 1000:.0f} mm off)'
    elif w_rise[0] > 0.01:
        out['reason'] = f'the arm cannot rise after letting go ({w_rise[0] * 1000:.0f} mm off)'
    elif hand_in_mug:
        out['reason'] = f'a finger would catch the mug\'s rim on the way out ({hand_in_mug} points)'
    elif low_hand is not None and low_hand < 0.004:
        out['reason'] = f'part of the gripper would come within {low_hand * 1000:.1f} mm of the table'
    elif hand_basket < 0.004:
        out['reason'] = f'the hand would come within {hand_basket * 1000:.0f} mm of the basket'
    elif mug_wall < 0.004:
        out['reason'] = f'the mug would pass {mug_wall * 1000:.0f} mm over the basket\'s wall'
    else:
        out['ok'] = True
    return out


def place_branches(rb, p, R, az, jaw, tol=0.002, tol_deg=3.0):
    """IK solutions for the TCP pose (p, R) on the different wrist-roll branches within the joint ranges."""
    out = []
    for r4 in (0.0, 1.5, -1.5, 2.8, -2.8):
        seeds = [np.r_[-az, a_, b_, c_, r4, jaw] for a_, b_, c_ in ((-0.3, 0.6, 1.2), (0.0, 0.3, 1.4), (-0.6, 1.0, 1.0))]
        q, e, er = _ik(rb, p, R, seeds)
        if e <= tol and er <= tol_deg and all(abs(q[4] - o[0][4]) > 0.3 for o in out):
            out.append((q, e, er))
    return out


def azimuth_change(rb, q, dq, n=20):
    """How far the gripper's closing direction turns (rad, signed) when the joints go from q to q + dq in a straight
    line (summed in small steps, so that more than half a turn is counted right)."""
    tot, a0 = 0.0, None
    for k in range(n + 1):
        R = rb.fk(q + dq * k / n)[1]
        a = float(np.arctan2(R[1, 0], R[0, 0]))
        if a0 is not None:
            tot += wrap(a - a0)
        a0 = a
    return tot


def _carry_and_place(kin, rb, ms, b_now, b_over, b_set, a_now, d, loc, z_carry, v_down, sk, carry):
    """The carry (a swing about the base with the mug turning by d) and the descent, on rb. Returns dict(ok, reason,
    score, errs, q_over)."""
    tcp_for = lambda b, a: np.asarray(b, float) - topdown_R(a) @ loc
    errs = {}
    if carry:
        ra, rb_r = np.hypot(*b_now[:2]), np.hypot(*b_over[:2])
        ta = np.arctan2(b_now[1], b_now[0])
        tb = ta + wrap(np.arctan2(b_over[1], b_over[0]) - ta)
        arc = abs(tb - ta) * (ra + rb_r) / 2 + abs(rb_r - ra)
        za, zb = b_now[2], b_over[2]

        def b_swing(s):
            k = min_jerk(s)
            r, t = ra + k * (rb_r - ra), ta + k * (tb - ta)
            return np.r_[r * np.cos(t), r * np.sin(t), za + k * (zb - za)]
        T = max(2.5, arc / V_CARRY, abs(d) / 0.8)
        errs['carry'] = track(rb, lambda s: tcp_for(b_swing(s), a_now + d * min_jerk(s)),
                              lambda s: topdown_R(a_now + d * min_jerk(s)), T, CARRY_W)
        rb.hold(0.4)
        rb.cut('carry')
    else:                                       # a correction at the pause: across to the new spot, turning
        b0 = b_now.copy()
        errs['shift'] = track(rb, lambda s: tcp_for(b0 + min_jerk(s) * (b_over - b0), a_now + d * min_jerk(s)),
                              lambda s: topdown_R(a_now + d * min_jerk(s)),
                              max(1.0, float(np.hypot(*(b_over - b0)[:2])) / V_LINE, abs(d) / 0.5), CARRY_W)
        rb.hold(0.3)
        rb.cut('shift')
    q_over = rb.q_des.copy()
    a_end = a_now + d
    p_over = rb.fk(rb.q_des)[0]
    p_set = tcp_for(b_set, a_end)
    errs['lower'] = line(rb, p_set, topdown_R(a_end), max(1.0, (p_over[2] - p_set[2]) / v_down), CARRY_W, VERT,
                         span=(0.0, 0.6))
    worst = max(e[0] for e in errs.values())
    lean = max(e[2] for e in errs.values())
    yaw = max(e[3] for e in errs.values())
    end = errs['lower'][4]
    out = dict(ok=False, reason=None, errs=errs, q_over=q_over, score=worst * 1000 + lean + yaw + end)
    if worst > 0.004 or lean > MAX_LEAN or yaw > MAX_YAW or end > 2.0:
        out['reason'] = (f'the arm cannot turn and carry the mug there (IK error {worst * 1000:.1f} mm, the gripper '
                         f'leaning {lean:.0f} deg, turned {yaw:.0f} deg off, {end:.1f} deg off pointing down at the '
                         f'set-down): the wrist roll runs out of range, or the spot is out of reach')
    else:
        out['ok'] = True
    return out
