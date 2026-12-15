"""Plan putting a plate into a dish rack with the real arm (webcam home kit): the same steps as the simulation
program programs/v2/rack.py, with the reference numbers from the V2D videos (skill_rack.json), planned ahead as
joint paths for the kit's executor, like rimgrasp.py does for the bowl.

  approach  rise out of the rest pose, to above the plate's far edge (seen from the robot), straight down with the
            jaws open: the fixed jaw inside the plate's well, just inside where the brim starts, the moving jaw
            outside the rim
  grasp     close the jaws while sliding the fixed jaw out against the well's edge (the moving jaw pushes the plate
            onto it): the brim is pinched across its width
  turn up   lift and turn the gripper so the fingers point away from the robot; the plate then hangs below the
            hand, standing on its edge, its well facing the robot (the turn is held back while the plate is low)
  carry     swing about the base to above the slot, the plate's bottom well above the rack's walls
  hover     lower to just above the fins, wait (the program asks you before going on, unless told not to)
  insert    down into the slot at the video's final-descent speed, the plate's edge 3 mm above the rack floor; wait
  release   open, step down onto the floor, pull the fixed jaw back out of the well (towards the robot), rise
  return    back to where the arm started

Why the rack's row of slots must point at the robot: the SO-101 has 5 joints, so the gripper's closing axis
always lies in the vertical plane through the base. A plate held across its brim and turned up stands in that
plane, so it can only go into a slot whose row runs along it.

Positions in metres, robot frame (x forward from the pan axis, y left, z up from the table). Nothing here moves
hardware; the plan is checked (IK accuracy, the real servo ranges, joint speeds, the hand and the plate clear of
the table and the rack) before it is returned.
"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from sim.control import min_jerk, topdown_R
from sim.scene import PAD_HALF_H

from .planner import KinRobot, line, track
from .rig import N_ARM
from .rimgrasp import LIMIT_MARGIN_DEG, real_limits

HERE = os.path.dirname(os.path.abspath(__file__))
APPROACH_CLEAR = 0.010   # fixed jaw goes down this far inside the well's edge, then slides out to it while closing
OPEN_EXTRA = 0.015       # jaws open this much wider than brim + APPROACH_CLEAR
ABOVE = 0.035            # TCP this far above the grasp before the straight descent
TABLE_CLEAR = 0.015      # plate's lowest point at least this far above the table while it is turned up
WALL_CLEAR_MIN = 0.012   # plate's bottom at least this far above the rack's top while carried (if the video's
                         # clearance is out of reach)
SEAT_ABOVE = -0.004      # the plate's edge is lowered to this far below the rack floor: it stops on the floor with a
                         # few mm of calibration and sag error either way (home sim: up to 15 mm high with +0.003)
STEP_DOWN = 0.008        # after opening: lower the hand this much (the plate rests on the fixed jaw until then)
BACK_OUT = 0.015         # then pull back towards the robot this far: the fixed jaw leaves the well (it is `hook`
                         # inside it); further back at that height is out of reach with the gripper level
RISE = 0.04              # then up, with the gripper allowed to tilt
INSERT_TILTS = np.radians([5, 7.5, 10])   # the hand leans this much away from the robot for the insert: the first
                         # that plans. The plate turns 1-6 deg in the jaws under its weight once stood up (top
                         # towards the robot), so a 5 deg lean puts most plates in about upright, which leaves the
                         # most room between the dividers (home sim dev seeds 3000-3019: fixed 5 deg 16/20 with no
                         # plate caught on a divider or left leaning past 30 deg; 0 and 3 deg, or 0-10 tried in
                         # turn, caught plates on the far divider). More lean lifts the wrist, ~8 cm behind the
                         # fingers, over the rack's near wall (~1.5 mm per degree): small plates in near slots
V_LINE = 0.03            # m/s, straight moves near the plate (full speed; the executor scales it)
V_CARRY = 0.06
W_JOINT = 0.8            # rad/s, joint moves
T_TURN = 3.0             # s, lift and turn up
VERT = 0.25              # IK orientation weights
SOFT = 0.1
SKILL = os.path.join(os.path.dirname(HERE), 'skill_rack.json')


@dataclass
class PlateSpec:
    """The plate, measured with a ruler (metres). Defaults: the owner's magenta toy plates, from the photo; measure
    yours. brim: the flat ring at the edge, from the rim's outer edge to where the well starts. hook: how far below
    the brim's top the fixed jaw's lower end goes (inside the well); 2-3 mm."""
    colour: str = 'magenta'
    diameter: float = 0.105
    height: float = 0.020          # lying on the table: the rim's top above the table
    foot_diameter: float = 0.060   # the ring or base it stands on
    brim: float = 0.020
    hook: float = 0.003
    name: str = 'plate'
    sheet: float = 0.002           # the rim's thickness, where it overhangs the body (side pinch, sideplan.py)
    overhang: float = 0.017        # how far the rim sticks out past the dish's body, hollow underneath

    @property
    def R(self):
        return self.diameter / 2

    def bowl(self):
        """As a (very flat) bowl, for home.finder.find_bowl."""
        from .finder import BowlSpec
        return BowlSpec(colour=self.colour, rim_diameter=self.diameter, height=self.height,
                        foot_diameter=self.foot_diameter, wall=0.003, name=self.name)


@dataclass
class RackSpec:
    """The dish rack (metres, robot frame). Set it up so that its row of slots points at the robot's base.
    slot_x, slot_y: the middle of the empty slot to use, at the rack's floor, from the pan axis (measure with a
    ruler, or see plate.py --slot-cm). floor: the top of the rack's floor where the plate's edge will stand; fin_top:
    the top of the dividers between slots; wall_top: the highest part of the rack itself (its end walls, the fins);
    top: the highest thing in the rack, a plate already standing in a farther slot included (the carried plate
    passes over all of it); slot_gap: the clear space between the slot's two dividers (along the row).
    near, far: distances from the pan axis to the rack's near and far ends, along the row; width: across the row.
    The slots nearer to the robot than the one used must be empty."""
    slot_x: float = None
    slot_y: float = None
    colour: str = 'teal'
    floor: float = 0.010
    fin_top: float = 0.050
    wall_top: float = 0.060
    top: float = 0.120
    slot_gap: float = 0.030
    near: float = None
    far: float = None
    width: float = 0.15
    slots: str = 'across'          # 'across': the row of slots points at the base, a plate faces the robot (the brim
                                   # grasp, plateplan.py); 'along': the dividers point at the base, a plate stands
                                   # edge-on (the side pinch, sideplan.py). For 'along', slot_x, slot_y is where the
                                   # plate's centre goes along the gap between two dividers, slot_az_deg the
                                   # dividers' direction, near/far measured along it, left/right the rack's sides
                                   # from the slot's line
    slot_az_deg: float = None
    left: float = None
    right: float = None
    side_roll_deg: float = None    # 'along': which way the plate stands, the wrist roll (+90 or -90 deg) that turns it
                                   # edge-on, i.e. which side its well faces; None: whichever lines up best

    @property
    def slot(self):
        return np.array([self.slot_x, self.slot_y], float)

    def axis_az(self):
        """Direction (rad) along which near and far are measured: the row ('across') or the dividers ('along')."""
        if self.slot_az_deg is not None:
            return float(np.radians(self.slot_az_deg))
        return float(np.arctan2(self.slot_y, self.slot_x))

    def _frame(self):
        az = self.axis_az()
        u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
        a_slot, b_slot = float(self.slot @ u), float(self.slot @ v)
        near = a_slot - 0.05 if self.near is None else self.near
        far = a_slot + 0.05 if self.far is None else self.far
        b0 = b_slot - (self.width / 2 if self.right is None else self.right)
        b1 = b_slot + (self.width / 2 if self.left is None else self.left)
        return u, v, near, far, b0, b1

    def footprint(self):
        """The rack's outline on the table (4 corners)."""
        u, v, near, far, b0, b1 = self._frame()
        return np.array([u * a + v * b for a, b in ((near, b0), (far, b0), (far, b1), (near, b1))])

    def height_limit(self, xy, margin=0.0, wall=0.008, plate_t=0.0):
        """How high the rack (with the plates standing in it) reaches over each point xy: `top` from where the
        plate standing in the next slot may start (a pitch, less half a plate's thickness plate_t and 3 mm, beyond
        the slot used; the pitch taken as slot_gap + 3 mm of fin), `wall_top` over the walls (a band `wall` wide
        along the outline), `fin_top` over the rest of the inside, -inf off the rack. With the dividers pointing at
        the base ('along'): `top` all over the rack."""
        if self.slots == 'along':
            xy = np.atleast_2d(xy)
            return np.where(self.inside(xy, margin), self.top, -np.inf)
        az = np.arctan2(self.slot_y, self.slot_x)
        u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
        r_slot = float(np.hypot(*self.slot))
        near = r_slot - 0.05 if self.near is None else self.near
        far = r_slot + 0.05 if self.far is None else self.far
        xy = np.atleast_2d(xy)
        a, b = xy @ u, xy @ v
        in_walls = (a > near + wall) & (a < far - wall) & (np.abs(b) < self.width / 2 - wall)
        h = np.where(in_walls, self.fin_top, self.wall_top)
        nxt = r_slot + max(self.slot_gap / 2, self.slot_gap + 0.003 - plate_t / 2 - 0.003)
        h = np.where(in_walls & (a > nxt), self.top, h)
        return np.where(self.inside(xy, margin), h, -np.inf)

    def inside(self, xy, margin=0.0):
        u, v, near, far, b0, b1 = self._frame()
        xy = np.atleast_2d(xy)
        a, b = xy @ u, xy @ v
        return (a > near - margin) & (a < far + margin) & (b > b0 - margin) & (b < b1 + margin)


def spec_dict(o):
    return asdict(o)


def load_skill(path=SKILL):
    return json.load(open(path))['main']


def rot(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def upright_R(az, theta=np.pi / 2):
    """The top-down gripper at azimuth az, turned by theta about the horizontal axis square to the radial
    direction: at pi/2 the fingers point away from the base and a plate held across its brim stands in the
    vertical plane through the base, its well facing the robot."""
    t = np.array([-np.sin(az), np.cos(az), 0.0])
    return rot(t, -theta) @ topdown_R(az)


def lowest_point(tcp_z, R, loc, radius):
    """Height of the plate's lowest rim point for the TCP at height tcp_z with orientation R (loc: the plate's
    centre in the gripper frame; the plate lies in the gripper's x-y plane)."""
    a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    rim = loc[None] + radius * np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    return tcp_z + float((rim @ R.T)[:, 2].min())


def plate_rim_world(tcp, R, loc, radius, n=48):
    """The carried plate's rim (n points, world) for the TCP at tcp with orientation R."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = loc[None] + radius * np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    return np.asarray(tcp) + rim @ R.T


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
                                                         (0.2, -0.1, 1.6), (-0.3, 0.6, 0.0), (0.0, 0.3, -0.3),
                                                         (-0.8, 0.8, 0.5))]
    return list(extra) + base


def _ik(rb, p, R, seeds, w=VERT, iters=300):
    best = None
    for s in seeds:
        q, ep, er = rb.ik(np.asarray(p, float), R, np.asarray(s, float), w_rot=w, iters=iters)
        if best is None or ep + 0.02 * er < best[1] + 0.02 * best[2]:
            best = (q, ep, er)
    return best


def rise(rb):
    """Straight up by RISE from where the hand is, the orientation let go (the plate is out of the hand), as one
    joint move from an IK solve that starts at the current joints: a Cartesian line here would start next to the
    elbow's limit and jump. Returns the IK position error."""
    p, R = rb.fk(rb.q_des)
    q_up, ep, _ = _ik(rb, p + [0, 0, RISE], R, [rb.q_des.copy()], w=SOFT)
    rb.move_joints(q_up, max(1.0, float(np.abs(q_up[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))
    return ep


BACK_UP = 0.5           # the pull-back rises this much per unit back: the fixed jaw's tip is out of the well after
                        # its first 3 mm, and the wrist (~8 cm behind) clears the rack's near wall better (seed 3014)


def let_go(rb, kin, p_seat, R_in, ps):
    """Open just wide enough to clear the rim (wider swings the moving jaw's tip over the next slot's plate: seeds
    3003, 3019), lower the hand so the plate stands on the floor and the fixed jaw leaves the brim's edge, then pull
    back towards the robot, rising, as far as the arm can (at least the hook + 5 mm: checked by the caller).
    Returns (worst IK error, how far the fixed jaw came back horizontally)."""
    rb.move_joints(rb.q_des, 0.6, jaw=kin.q_for_gap(ps.brim + 0.008))
    rb.hold(0.2)
    p_low = p_seat - [0, 0, STEP_DOWN]
    w = line(rb, p_low, R_in, 0.6, 0.5)
    h = np.r_[R_in[:2, 2], 0.0]
    h /= np.linalg.norm(h)
    d = h + [0, 0, BACK_UP]
    q_rel = rb.q_des.copy()
    for b_out in (BACK_OUT, 0.012, 0.009):
        _, e_b, r_b = _ik(rb, p_low + d * b_out, R_in, [q_rel], w=0.5)
        if e_b <= 0.002 and r_b <= np.radians(4):
            break
    w = max(w, line(rb, p_low + d * b_out, R_in, max(1.0, b_out / V_LINE), 0.5))
    return w, float((rb.fk(rb.q_des)[0] - p_low) @ h)


def insert_centres(ps, rs, dz_hover, d):
    """Where the plate's centre goes, leaning d (rad) away from the robot: seated (its lowest point SEAT_ABOVE
    over the rack floor) and at the hover (dz_hover higher, straight above). Going straight down, the plate's
    crossing of the fins' top slides away from the robot by `sweep`; it is centred on the slot."""
    az = np.arctan2(rs.slot_y, rs.slot_x)
    u = np.array([np.cos(az), np.sin(az)])
    z_c = rs.floor + SEAT_ABOVE + ps.R * np.cos(d) + ps.height / 2 * np.sin(d)
    sweep = ps.R * np.sin(d) - max(z_c - rs.fin_top, 0.0) * np.tan(d)
    a_fin = sweep / 2                                             # mid-plane at the fins' top, from the slot centre
    a_c = a_fin + (z_c - rs.fin_top) * np.tan(d)
    seat = np.r_[rs.slot + u * a_c, z_c]
    return seat + [0, 0, dz_hover], seat


def retreat(rb, rs, margin=0.03):
    """From above the slot, straight back towards the base at the same height until the hand is off the rack's
    near end: a joint move back to rest from over the rack can sweep the hand down onto its near wall (home sim
    seed 3006)."""
    p, R = rb.fk(rb.q_des)
    az = np.arctan2(rs.slot_y, rs.slot_x)
    near = float(np.hypot(*rs.slot)) - 0.05 if rs.near is None else rs.near
    r_now = float(np.hypot(*p[:2]))
    r_to = near - margin - 0.06              # the wrist is ~6 cm behind the TCP, towards the base
    if r_to < r_now:
        q_to, ep, _ = _ik(rb, np.r_[r_to * np.cos(az), r_to * np.sin(az), p[2]], R, [rb.q_des.copy()], w=SOFT)
        rb.move_joints(q_to, max(1.0, float(np.abs(q_to[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))


def grasp_geometry(ps: PlateSpec, c):
    """Where the TCP (the fixed jaw's face) goes: down at `open_at` (APPROACH_CLEAR inside the well's edge), then
    out to `closed_at` (on the well's edge) while the jaws close. Also the azimuth and the radial unit vector."""
    c = np.asarray(c, float)[:2]
    az = float(np.arctan2(c[1], c[0]))
    u = np.array([np.cos(az), np.sin(az)])
    rho = ps.R - ps.brim
    z = ps.height - ps.hook + PAD_HALF_H
    return np.r_[c + u * (rho - APPROACH_CLEAR), z], np.r_[c + u * rho, z], az, u


def plan_plate(kin, jm, q0, ps: PlateSpec, c, rs: RackSpec, sk=None, robot_id='my_follower', limits=None,
               flow=False, pause=True):
    # flow, pause: accepted for plate.py; the brim grasp keeps its stops (it has not been blended, 2026-12-13)
    """c: the plate's centre (x, y) on the table. Returns a dict with ok, reason, segments (name, 100 Hz joint
    array), abort (segments for a missed grasp), checks, and what plate.py needs (the expected jaw gap, the plate in
    the hand). limits: (lo, hi) joint ranges in model radians; default: from the LeRobot calibration of robot_id
    (None: the model's ranges). Tries the insert leans INSERT_TILTS in turn and keeps the first plan that passes;
    if none does, returns the last one's reasons."""
    tried = []
    for d in INSERT_TILTS:
        out = _plan_plate(kin, jm, q0, ps, c, rs, sk, robot_id, limits, d)
        tried.append(dict(tilt_deg=round(float(np.degrees(d)), 1), ok=out['ok'], reason=out['reason']))
        if out['ok']:
            break
    out['insert_tilt_deg'] = round(float(np.degrees(d)), 1)
    out['tilts_tried'] = tried
    return out


def _plan_plate(kin, jm, q0, ps, c, rs, sk, robot_id, limits, tilt):
    sk = load_skill() if sk is None else sk
    q0 = np.asarray(q0, float)
    if limits is None and robot_id:
        limits = real_limits(jm, robot_id)
    rb = _robot(kin, q0, limits)
    out = dict(ok=False, reason=None, plate=np.asarray(c, float).tolist(), slot=rs.slot.tolist())
    D, R_ = ps.diameter, ps.R
    gap_open = ps.brim + APPROACH_CLEAR + OPEN_EXTRA
    q_open = kin.q_for_gap(gap_open)
    q_close = kin.q_for_gap(0.0)               # closing fully tells a brim from nothing; plate.py then eases off
    g_open, g_closed, az, u = grasp_geometry(ps, c)
    above = g_open + [0, 0, ABOVE]
    Rg = topdown_R(az)
    ref = np.r_[np.asarray(c, float)[:2], ps.height / 2]                  # the plate's centre
    loc = Rg.T @ (ref - g_closed)                                         # ... in the gripper frame, once held
    tcp_for = lambda p, R: np.asarray(p, float) - R @ loc
    az_s = float(np.arctan2(rs.slot_y, rs.slot_x))
    Ru = upright_R(az_s)
    hover_c = max(rs.fin_top + 0.008, rs.fin_top + sk['hover_clearance_over_dish_height'] * D) + R_
    seat_c = rs.floor + SEAT_ABOVE + R_
    out['expected_gap_mm'] = round(ps.brim * 1000, 1)
    out['gap_open_mm'] = round(gap_open * 1000, 1)

    # ---------- the key poses ----------
    q_go, e_go, r_go = _ik(rb, g_open, Rg, _seeds(az, q_open))
    for h_above in (ABOVE, 0.025, 0.018):          # further from the base the wrist can't point down so high
        above = g_open + [0, 0, h_above]
        q_ab, e_ab, r_ab = _ik(rb, above, Rg, [q_go] + _seeds(az, q_open))
        if e_ab <= 0.003 and r_ab <= np.radians(4):
            break
    q_gc, e_gc, r_gc = _ik(rb, g_closed, Rg, [q_go] + _seeds(az, q_open))
    errs = dict(grasp_open=e_go, above_plate=e_ab, grasp_closed=e_gc)
    if max(e_go, e_ab, e_gc) > 0.003 or max(r_go, r_ab, r_gc) > np.radians(4):
        out['reason'] = ('unreachable: the gripper cannot point straight down at the plate\'s far edge '
                         f'(misses by {max(e_go, e_ab, e_gc) * 1000:.0f} mm); move the plate closer to the robot')
        out['ik_err_mm'] = {k: round(v * 1000, 1) for k, v in errs.items()}
        return out
    # carry height: the plate's bottom over the rack by the video's clearance, less if the arm can't lift it so high
    for clr in (sk['clearance_at_enter_over_dish_height'] * D, 0.035, 0.02, WALL_CLEAR_MIN):
        carry_c = rs.top + clr + R_
        p_carry = tcp_for(np.r_[rs.slot, carry_c], Ru)
        q_cs, e_cs, r_cs = _ik(rb, p_carry, Ru, _seeds(az_s, q_close))
        # turned up over where it was picked, or further out: close to the base the arm can't hold it upright high
        for out_r in (0.0, 0.02, 0.04, 0.06):
            p_up = np.r_[g_closed[:2] + u * out_r, tcp_for(np.r_[0, 0, carry_c], upright_R(az))[2]]
            q_cu, e_cu, r_cu = _ik(rb, p_up, upright_R(az), _seeds(az, q_close))
            if e_cu <= 0.003 and r_cu <= np.radians(4):
                break
        if max(e_cs, e_cu) <= 0.003 and max(r_cs, r_cu) <= np.radians(4):
            break
    out['carry_clearance_mm'] = round(clr * 1000)
    out['turn_up_out_mm'] = round(out_r * 1000)
    R_in = upright_R(az_s, np.pi / 2 - tilt)
    c_hover, c_seat = insert_centres(ps, rs, hover_c - seat_c, tilt)
    p_hover, p_seat = tcp_for(c_hover, R_in), tcp_for(c_seat, R_in)
    q_h, e_h, r_h = _ik(rb, p_hover, R_in, [q_cs] + _seeds(az_s, q_close))
    q_s, e_s, r_s = _ik(rb, p_seat, R_in, [q_h] + _seeds(az_s, q_close))
    errs.update(turned_up=e_cu, over_slot=e_cs, hover=e_h, seated=e_s)
    if max(e_cu, e_cs, e_h, e_s) > 0.003 or max(r_cu, r_cs, r_h, r_s) > np.radians(4):
        out['reason'] = ('unreachable: the arm cannot hold the plate upright high enough '
                         + ('over the rack' if max(e_cs, e_h, e_s) > 0.003 else 'where it picks it up'))
        out['ik_err_mm'] = {k: round(v * 1000, 1) for k, v in errs.items()}
        return out

    # ---------- approach ----------
    low_start = kin.cloud_world(q0)[:, 2].min() < 0.06
    if low_start:                                              # out of a folded rest: rise in front first
        r = 0.13
        q_ready, er, _ = _ik(rb, np.r_[r * np.cos(az), r * np.sin(az), 0.13], Rg, _seeds(az, q_open), w=SOFT)
        if er < 0.01:
            rb.move_joints(q_ready, max(1.5, float(np.abs(q_ready[:N_ARM] - q0[:N_ARM]).max()) / W_JOINT), jaw=q_open)
    rb.move_joints(q_ab, max(1.2, float(np.abs(q_ab[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q_open)
    i_desc = len(rb.traj) - 1                                  # above the plate, about to go down
    w_desc = line(rb, g_open, Rg, max(1.0, h_above / V_LINE), VERT)
    rb.cut('approach')

    # ---------- grasp: close while the fixed jaw slides out onto the well's edge ----------
    j0 = rb.q_des[5]
    w_close = track(rb, lambda s: g_open + min_jerk(s) * (g_closed - g_open), lambda s: Rg, 1.2, VERT,
                    jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- turn up: rise and turn together, the turn held back while the plate is low ----------
    p0 = g_closed.copy()
    z1 = p_up[2]

    # the turn: as planned, held back where the plate would come too close to the table, then smoothed (rate
    # limited both ways) so that the joints move smoothly
    ss = np.linspace(0, 1, 201)
    th_ok = np.zeros_like(ss)
    for i, s_ in enumerate(ss):
        z = p0[2] + min_jerk(s_) * (z1 - p0[2])
        th = np.pi / 2 * min_jerk(min(1.0, s_ / 0.85))
        while th > 0 and lowest_point(z, upright_R(az, th), loc, R_) < TABLE_CLEAR:
            th -= 0.01
        th_ok[i] = max(th, 0.0)
    rate = 2.5 * (np.pi / 2) / len(ss)                      # at most 2.5x the average turning rate
    for i in range(1, len(ss)):
        th_ok[i] = min(th_ok[i], th_ok[i - 1] + rate)
    for i in range(len(ss) - 2, -1, -1):
        th_ok[i] = min(th_ok[i], th_ok[i + 1] + rate)
    # smooth it without ever exceeding it: a running minimum, then a running mean over the same window
    pad = np.r_[np.full(10, th_ok[0]), th_ok, np.full(10, th_ok[-1])]
    low = np.array([pad[i:i + 21].min() for i in range(len(th_ok))])
    pad = np.r_[np.full(10, low[0]), low, np.full(10, low[-1])]
    th_ok = np.convolve(pad, np.ones(21) / 21, 'valid')
    th_ok[0] = 0.0
    theta = lambda s_: float(np.interp(s_, ss, th_ok))
    if theta(1.0) < np.pi / 2 - 0.05:
        out['reason'] = 'cannot turn the plate up at that height (the carry height is out of reach)'
        return out
    w_turn = track(rb, lambda s: p0 + min_jerk(s) * (p_up - p0), lambda s: upright_R(az, theta(s)), T_TURN, 0.5)
    rb.cut('turn_up')

    # ---------- carry: swing about the base to above the slot ----------
    pa, pb = rb.fk(rb.q_des)[0], p_carry
    ra, rb_r = np.hypot(*pa[:2]), np.hypot(*pb[:2])
    ta = np.arctan2(pa[1], pa[0])
    tb = ta + (np.arctan2(pb[1], pb[0]) - ta + np.pi) % (2 * np.pi) - np.pi
    arc = abs(tb - ta) * (ra + rb_r) / 2 + abs(rb_r - ra)
    daz = (az_s - az + np.pi) % (2 * np.pi) - np.pi

    def p_swing(s):
        k = min_jerk(s)
        r, t = ra + k * (rb_r - ra), ta + k * (tb - ta)
        return np.r_[r * np.cos(t), r * np.sin(t), pa[2] + k * (pb[2] - pa[2])]
    w_swing = track(rb, p_swing, lambda s: upright_R(az + min_jerk(s) * daz), max(2.0, arc / V_CARRY), 0.5)
    rb.cut('carry')

    # ---------- hover: down to just above the fins, wait ----------
    p_c = rb.fk(rb.q_des)[0]
    w_hover = track(rb, lambda s: p_c + min_jerk(s) * (p_hover - p_c),
                    lambda s: upright_R(az_s, np.pi / 2 - tilt * min_jerk(s)),
                    max(1.5, (p_carry[2] - p_hover[2]) / 0.05), 0.5)
    rb.hold(0.5)
    rb.cut('hover')
    q_hover = rb.q_des.copy()

    # ---------- insert: the video's final descent ----------
    v_desc = sk['final_descent_speed_mps'] / 2          # as in simulation (TIME_SCALE 2)
    w_ins = line(rb, p_seat, R_in, max(1.0, (p_hover[2] - p_seat[2]) / v_desc), 0.5)
    rb.hold(sk['release_wait_s'] * 2)
    rb.cut('insert')

    # ---------- release: open, set it down, pull the fixed jaw out of the well, rise ----------
    w_rel, backed = let_go(rb, kin, p_seat, R_in, ps)
    rb.cut('release')
    w_rise = rise(rb)

    # ---------- return ----------
    retreat(rb, rs)
    if low_start:
        r = 0.13
        q_r2, er2, _ = _ik(rb, np.r_[r * np.cos(az_s), r * np.sin(az_s), 0.15], topdown_R(az_s), [rb.q_des.copy()]
                           + _seeds(az_s, q_open), w=SOFT)
        if er2 < 0.01:
            rb.move_joints(q_r2, max(1.5, float(np.abs(q_r2[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))
    rb.move_joints(q0, max(2.0, float(np.abs(q0[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
    rb.cut('return')
    segs = rb.segments()

    # ---------- if the jaws miss the brim: open, back up, go home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, g_open, Rg, 0.8, VERT)
    line(ab, above, Rg, max(1.0, h_above / V_LINE), VERT, SOFT)
    ab.move_joints(q0, max(2.0, float(np.abs(q0[:N_ARM] - ab.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
    ab.cut('abort')

    # ---------- checks ----------
    names = [n for n, _ in segs]
    Q = np.vstack([s[1] for s in segs])
    vel = np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max(0) / 0.01)
    # the hand above the table, away from the rest pose (the grasp goes down to the plate on purpose)
    low_hand = []
    for name, Qs in segs:
        if name in ('grasp',):
            continue
        for q in Qs[::3]:
            if np.abs(q[:N_ARM] - q0[:N_ARM]).max() < np.radians(10):
                continue
            low_hand.append(kin.cloud_world(q)[:, 2].min())
    # the hand clear of the rack (its footprint, up to its top), and the plate clear of the table and of the rack
    # until the descent into the slot
    hand_in_rack, plate_low, plate_over_rack = [], [], []
    for name, Qs in segs:
        for q in Qs[::3]:
            X = kin.cloud_world(q)
            gap = X[:, 2] - rs.height_limit(X[:, :2], 0.005, plate_t=ps.height)
            if np.isfinite(gap).any():
                hand_in_rack.append((name, float(gap.min())))
            if name in ('turn_up', 'carry', 'hover'):
                tcp, Rq = rb.fk(q)
                if Rq[2, 0] < np.sin(np.radians(3)):        # not tilted yet: the plate is still flat, being lifted
                    continue
                rim = plate_rim_world(tcp, Rq, loc, R_)
                plate_low.append(float(rim[:, 2].min()))
                if name != 'hover':
                    over = rs.inside(rim[:, :2], 0.01)
                    if over.any():
                        plate_over_rack.append(float(rim[over, 2].min() - rs.top))
    hand_clear = min([h for _, h in hand_in_rack], default=None)
    pieces = dict(descent=w_desc, close=w_close, turn=w_turn, swing=w_swing, hover_path=w_hover, insert=w_ins,
                  release=w_rel, rise=w_rise)
    out['checks'] = dict(ik_err_mm={k: round(v * 1000, 1) for k, v in {**errs, **pieces}.items()},
                         max_joint_speed_deg_s=vel.round(0).tolist(),
                         min_hand_height_mm=round(min(low_hand) * 1000, 1) if low_hand else None,
                         hand_over_rack_top_mm=None if hand_clear is None else round(hand_clear * 1000, 1),
                         plate_lowest_mm=round(min(plate_low) * 1000, 1) if plate_low else None,
                         plate_over_rack_top_mm=round(min(plate_over_rack) * 1000, 1) if plate_over_rack else None,
                         carry_clearance_mm=round(clr * 1000), backed_out_mm=round(backed * 1000, 1),
                         duration_s=round(len(Q) * 0.01, 1), segments=names)
    out['grasp'] = dict(open_at=g_open.tolist(), closed_at=g_closed.tolist(), azimuth_deg=round(np.degrees(az), 1))
    out['loc'] = loc.tolist()
    out['hover_tcp'] = p_hover.tolist()
    out['seat_tcp'] = p_seat.tolist()
    out['R_insert'] = R_in.tolist()
    out['q_hover'] = q_hover.tolist()
    out['descent_start'] = i_desc
    out['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    out['segments'] = segs
    out['abort'] = ab.segments()
    worst_near = max(w_desc, w_close, w_ins)
    if vel.max() > 120:
        out['reason'] = f'a joint would move at {vel.max():.0f} deg/s (an IK jump)'
    elif worst_near > 0.003 or max(w_turn, w_swing, w_hover, w_rel) > 0.012 or w_rise > 0.02:
        out['reason'] = (f'the arm cannot follow the path closely (IK error '
                         f'{max(worst_near, w_turn, w_swing, w_hover, w_rel, w_rise) * 1000:.1f} mm)')
    elif low_hand and min(low_hand) < 0.004:
        out['reason'] = f'part of the gripper would come within {min(low_hand) * 1000:.1f} mm of the table'
    elif plate_low and min(plate_low) < 0.008:
        out['reason'] = f'the plate would come within {min(plate_low) * 1000:.0f} mm of the table while turned up'
    elif plate_over_rack and min(plate_over_rack) < 0.008:
        out['reason'] = f'the carried plate would pass {min(plate_over_rack) * 1000:.0f} mm over the rack\'s top'
    elif hand_clear is not None and hand_clear < 0.005:
        out['reason'] = f'the hand would come down into the rack ({hand_clear * 1000:.0f} mm from its top)'
    elif backed < ps.hook + 0.005:
        out['reason'] = f'the fixed jaw would come out of the well by only {backed * 1000:.0f} mm before rising'
    else:
        out['ok'] = True
    return out


def replan_descent(kin, q_now, ps, plate_plan, rs, shift_u=0.0, shift_v=0.0, sk=None, limits=None):
    """From the hover pose: the insert, release and return segments again, with the slot moved by shift_u along the
    row (away from the robot is +) and shift_v across it (to the robot's left is +), in metres. For a correction
    typed in at the pause above the slot."""
    sk = load_skill() if sk is None else sk
    az_s = float(np.arctan2(rs.slot_y, rs.slot_x))
    u, v = np.array([np.cos(az_s), np.sin(az_s), 0]), np.array([-np.sin(az_s), np.cos(az_s), 0])
    d = u * shift_u + v * shift_v
    Ru = np.array(plate_plan['R_insert'])
    p_hover, p_seat = np.array(plate_plan['hover_tcp']) + d, np.array(plate_plan['seat_tcp']) + d
    q0_rest = plate_plan['segments'][0][1][0]
    rb = _robot(kin, np.asarray(q_now, float), limits)
    q_open = kin.q_for_gap(plate_plan['gap_open_mm'] / 1000)
    w = line(rb, p_hover, Ru, 1.0, 0.5)
    rb.hold(0.3)
    rb.cut('shift')
    v_desc = sk['final_descent_speed_mps'] / 2
    w = max(w, line(rb, p_seat, Ru, max(1.0, (p_hover[2] - p_seat[2]) / v_desc), 0.5))
    rb.hold(sk['release_wait_s'] * 2)
    rb.cut('insert')
    w_rel, _ = let_go(rb, kin, p_seat, Ru, ps)
    w = max(w, w_rel)
    rb.cut('release')
    rise(rb)
    retreat(rb, rs)
    if kin.cloud_world(q0_rest)[:, 2].min() < 0.06:            # to a folded rest: through a raised pose in front
        r = 0.13
        q_r2, er2, _ = _ik(rb, np.r_[r * np.cos(az_s), r * np.sin(az_s), 0.15], topdown_R(az_s), [rb.q_des.copy()]
                           + _seeds(az_s, q_open), w=SOFT)
        if er2 < 0.01:
            rb.move_joints(q_r2, max(1.5, float(np.abs(q_r2[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))
    rb.move_joints(q0_rest, max(2.0, float(np.abs(q0_rest[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT),
                   jaw=q0_rest[5])
    rb.cut('return')
    segs = rb.segments()
    Q = np.vstack([q for _, q in segs])
    vmax = float(np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max() / 0.01))
    why = (f'the arm cannot follow the path closely ({w * 1000:.0f} mm off)' if w >= 0.006 else
           f'a joint would move at {vmax:.0f} deg/s' if vmax > 120 else None)
    return dict(ok=why is None, why=why, worst_mm=round(w * 1000, 1), max_joint_speed_deg_s=round(vmax),
                segments=segs)
