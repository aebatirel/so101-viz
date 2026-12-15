"""Plan putting a lid on a pot with the real arm (webcam home kit): pick the lid up by its knob from the table, carry
it over the pot along the V2D video's replacement path, hover, lower it slowly onto the pot, let go, back to rest.
The task decisions are sim/lid.py's (the simulated lid off / lid on, 98/100), with the numbers from the video
(skill_lid.json, episode 2 "Pot_with_lid"), planned ahead as joint paths for the kit's executor like pourplan.py.

  approach   out of the rest pose to above the knob, straight down with the jaws open, the jaws on the knob's two
             sides (closing across the line from the robot to the knob), slowing to a creep TOUCH_ABOVE over where
             the pads should touch the lid's top; the 'probe' continues the creep PROBE_DEPTH further down. lid.py
             stops the arm where the pads touch the lid (the hand falls behind its target) and moves the rest of the
             plan by how much higher or lower that is than planned (shift_z): the lid's height, the arm's sag and its
             calibration all at once (the first real run, 2026-12-13, closed the jaws ~1 cm above the knob)
  grasp      up off the lid to the grasp height, close while the fixed jaw slides in onto the knob (the moving jaw
             pushes the knob onto it)
  carry      the video's replacement path: up, across, and down to the hover height above the pot; wherever the lid
             is over the pot or its handles but not yet centred on it, its lowest point stays CARRY_CLEAR above the
             rim (the program can stop here and ask, see lid.py)
  lower      straight down towards the pot at the video's last-descent speed, creeping the last TOUCH_ABOVE onto
             the rim (and on, 'probe_seat', SEAT_DEPTH further: lid.py stops where the lid lands)
  release    open, the fixed jaw off the knob, straight up
  return     back to the start pose

The moves run into one another (KinRobot.flow) except where the arm must be still: closing on the knob (and the
grip check after it), letting go on the pot, the stop at the pause if asked for, and the end. Nowhere else does it stop.

From the video: the replacement path's shape (horizontal progress and height over time), its duration, the hover
height above the seat and the speed of the last descent. Lengths scale by this pot's diameter over the video pot's
(19 cm); times are slowed by TIME_SCALE for the small arm, as in sim/lid.py.

Positions in metres, robot frame (x forward from the pan axis, y left, z up from the table). Nothing here moves
hardware; the plan is checked (IK accuracy, the real servo ranges, joint speeds, the hand clear of the table, the pot
and the lid, the carried lid clear of the pot's rim and handles) before it is returned.
"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from sim.control import min_jerk
from sim.scene import PAD_HALF_H

from .planner import _clear_of, _path_clear, line, line_profile, shift_z, speed_profile, track, unfold  # noqa: F401
from .pourplan import BACK_LIFT, HIGH, LEAN_W, UNFOLD_W, VERT, V_LINE, _home, _ik, _robot, _seeds, line_turn, tilt_pose
from .rig import N_ARM
from .rimgrasp import real_limits

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.join(os.path.dirname(HERE), 'skill_lid.json')
TIME_SCALE = 2.0         # the video's timing, slowed for the small arm (as sim/lid.py)
CLEAR = 0.006            # fixed jaw this far outside the knob before closing (sim/lid.py KNOB_CLEAR: the camera's error
                         # at the knob, median 3 mm, 90th percentile 6 mm)
OPEN_EXTRA = 0.015       # jaws open this much wider than the knob + CLEAR
MAX_JAW = 0.09           # widest usable jaw opening
ABOVE = 0.010            # the jaws' lower ends this far above the knob's top before the straight descent
PAD_OVER_LID = 0.0015    # ... and at the grasp this far above the lid's top face (low rather than high: the pads
                         # touching the dome only press the lid onto the table; too high, they hold the knob's cap)
MIN_KNOB = 0.006         # the pads must reach at least this much of the knob's height
CARRY_CLEAR = 0.010      # the carried lid's lowest point this far above the pot's rim wherever it is over the pot or its
                         # handles but not centred on it (its skirt would catch the rim)
CENTRED = 0.003          # ... "centred": the lid's centre within this of the pot's
HOVER_MIN = 0.015        # hover at least this far above the seat (the video's 2.5 cm, scaled, may be less)
SEAT_ABOVE = 0.002       # let go with the lid this far above its seat (a short drop rather than pressing it on;
                         # the pot's and lid's heights are known to a few mm)
V_DESCENT_MIN = 0.012    # m/s: the last descent at least this fast (the video's, scaled, may be slower)
V_CARRY = 0.06           # m/s on average along the carry at most (else it takes longer than the video's)
V_TOUCH = 0.010          # m/s: the creep onto the lid and onto the rim (at full speed; the executor scales it)
TOUCH_ABOVE = 0.006      # ... from this far above where the touch should be
PROBE_DEPTH = 0.015      # ... and on down at most this much below it (the lid found that much lower than planned)
SEAT_DEPTH = 0.008       # ... at the pot
TIP_MIN = 0.005          # the pads' lower ends at least this far above the table while feeling for the lid
A_LINE = 0.10            # m/s^2: the straight moves' speed changes
FLOW = 0.6               # how much of the shorter of two moves overlaps (planner.KinRobot.flow)
LIFT_OFF = 0.004         # the first this-much of the lift goes straight up (the lid does not drag on the table)
EASE_CARRY = 0.4         # s: the carry's speed rises from rest and falls to rest over this (no kick out of the grasp)
SMOOTH_CARRY = 0.05      # s: the carry's path smoothed over this (sigma; rounds the corner where the lift-off turns
                         # into the video's path by about 1.5 mm, a few mm above the table)
V_LIFT_MIN = 0.02        # m/s: the straight lift-off at least this fast (else at the speed the video's path starts at)
W_CARRY = 0.02           # IK orientation weight in the middle of the carry: the gripper may lean there (pointing
                         # straight down, the wrist flex reaches its +94 deg stop with the hand 8-9 cm up at 21 cm from
                         # the base, lower further out); straight down again for the hover and the descent onto the pot
W_HIGH = 0.01            # ... and above the pot: the hover (the lid then turns level on the way down, level at the
                         # seat) and the poses above the knob after letting go
MAX_LEAN = np.radians(15)   # the carried lid tilted at most this much
MAX_SEAT_TILT = np.radians(2.5)   # ... and this much where it is let go onto the pot
WHERE = ('put the pot 16-21 cm from the robot\'s base (the pan axis): the gripper points straight down onto it, '
         'about 8 cm up, only that close; the lid flat on the table beside it, 15-25 cm from the base, its edge 3 cm '
         'or more from the pot\'s handles')


@dataclass
class PotSpec:
    """The pot, measured with a ruler (metres). rim_diameter: outside, at the rim (not the handles); height: the
    rim's top above the table; wall: the wall's thickness at the rim; handle_span: handle tip to handle tip (null:
    no handles). colour: a home.finder.COLOURS preset for its outside (the inside may look white to the webcam)."""
    colour: str = 'green'
    rim_diameter: float = 0.088        # (defaults: the owner's toy pot, 2026-12-13, from photos with a ruler and the
    height: float = 0.040              # webcam: the lid's flange is as wide as the rim and rests on it)
    wall: float = 0.0025
    handle_span: float = 0.125
    name: str = 'pot'

    @property
    def R(self):
        return self.rim_diameter / 2

    @property
    def R_in(self):
        return self.R - self.wall

    @property
    def R_out(self):
        """How far out from its axis the pot reaches (the handles' tips)."""
        return max(self.R, (self.handle_span or 0.0) / 2)


@dataclass
class LidSpec:
    """The lid (metres). diameter: its plate, outside; top: its top face above the table when it lies right side up;
    top_on_pot: its top face above the pot's rim when it sits on the pot; knob_diameter, knob_height: the knob in the
    middle of its top (the height above the top face). colour: a home.finder.COLOURS preset."""
    colour: str = 'white'
    diameter: float = 0.087            # (defaults: the owner's toy lid, a dome on a flat flange, 2026-12-13: the dome
    top: float = 0.0245                # 2.45 cm high at the knob's foot; it rests on its flange on the table and on
    top_on_pot: float = 0.0245         # the pot's rim alike; the knob a rounded post 14 mm wide, 12 mm tall; a photo
    knob_diameter: float = 0.014       # with a ruler for the heights, the webcam for the width: 8.7 cm fits it best)
    knob_height: float = 0.012
    name: str = 'lid'

    @property
    def R(self):
        return self.diameter / 2

    def bowl(self):
        """As a bowl, for home.finder.find_bowl (a flat disc lying on the table)."""
        from .finder import BowlSpec
        return BowlSpec(colour=self.colour, rim_diameter=self.diameter, height=self.top, foot_diameter=self.diameter,
                        wall=0.002, name=self.name)


def spec_dict(o):
    return asdict(o)


def load_skill(path=SKILL):
    return json.load(open(path))['main']


def video_path(s, progress, rise, xy0, xy1, z_ref, k_up, k_down, z0, z1):
    """Robot path from a path shape in the video (as actions/demo.py): horizontal progress along xy0 -> xy1;
    heights z_ref + k_up * rise above the reference, k_down * rise below it, corrected smoothly to start at z0 and
    end at z1. Returns points k x 3."""
    pr = np.clip(progress / progress[-1], 0, 1)
    z = z_ref + np.where(rise > 0, k_up * rise, k_down * rise)
    w = min_jerk(s)
    z = z + (z0 - z[0]) * (1 - w) + (z1 - z[-1]) * w
    return np.c_[np.asarray(xy0) + pr[:, None] * (np.asarray(xy1) - np.asarray(xy0)), z]


def raise_smooth(z, need, width=5):
    """z raised wherever it is below `need`, the raise spread over `width` samples on each side (no kinks)."""
    r = np.maximum(0.0, np.asarray(need) - np.asarray(z))
    if not r.any():
        return np.asarray(z, float)
    n = len(r)
    rm = np.array([r[max(0, i - width):i + width + 1].max() for i in range(n)])
    k = np.exp(-0.5 * (np.arange(-width, width + 1) / (width / 2)) ** 2)
    k /= k.sum()
    rs = np.convolve(np.pad(rm, width, mode='edge'), k, mode='valid')
    return np.asarray(z, float) + np.maximum(rs, r)


class Holder:
    """The held point (the knob's axis at the pads' height) -> the gripper pose that puts it there, the gripper
    pointing straight down with the jaws closing across the arm's plane (pourplan.tilt_pose: the only top-down poses a
    5-joint arm takes exactly)."""

    def __init__(self, knob_r, sc):
        self.local, self.sc = np.array([knob_r, 0.0, 0.0]), sc

    def pose(self, X, psi0=None):
        tcp, R, psi = tilt_pose(X, 0.0, self.local, self.sc, psi0)
        return tcp, R

    def knob(self, tcp, R):
        return np.asarray(tcp) + R @ self.local


def plan_lid(kin, jm, q0, lid, c_lid, pot, c_pot, sk=None, robot_id='my_follower', limits=None, flow=True,
             pause=False):
    """_plan_lid, unfolding off the arm's shoulder when leaving rest and folding in that way at the end
    (planner.unfold); where that brings the hand too close to the pot or the lid (a pot close to the folded arm),
    the same without folding in that way, then without either."""
    out = None
    for leave, fold in ((True, True), (True, False), (False, False)):
        out = _plan_lid(kin, jm, q0, lid, c_lid, pot, c_pot, sk, robot_id, limits, flow, pause, leave, fold)
        u = out.get('unfold')               # (None: it failed before that was planned; retrying would not help)
        if out['ok'] or u is None or not (u['leave'] or u['fold_in']):
            break
    return out


def _plan_lid(kin, jm, q0, lid, c_lid, pot, c_pot, sk=None, robot_id='my_follower', limits=None, flow=True,
              pause=False, leave=True, fold=True):
    """lid, pot: LidSpec, PotSpec; c_lid, c_pot: their centres (x, y) as seen. Returns a dict with ok, reason,
    segments (name, 100 Hz joint array), abort (segments for a missed grasp), back_off (for jaws that land on the
    knob), probe and probe_seat (the creeps on past the expected touches), touch (where they should come), checks,
    and what lid.py needs (the expected jaw gap, the pause pose, the context for replan_lower). limits: (lo, hi)
    joint ranges in model radians; default: from the LeRobot calibration of robot_id (None: the model's ranges).
    flow: the moves run into one another (False: each from rest to rest, as until 2026-12-13). pause: the arm
    stops hovering over the pot (lid.py asks there)."""
    sk = load_skill() if sk is None else sk
    q0 = np.asarray(q0, float)
    c_lid, c_pot = np.asarray(c_lid, float)[:2], np.asarray(c_pot, float)[:2]
    if limits is None and robot_id:
        limits = real_limits(jm, robot_id)
    out = dict(ok=False, reason=None, lid=c_lid.tolist(), pot=c_pot.tolist(),
               lid_from_base_cm=round(float(np.hypot(*c_lid)) * 100, 1),
               pot_from_base_cm=round(float(np.hypot(*c_pot)) * 100, 1))
    kr = lid.knob_diameter / 2
    gap_open = lid.knob_diameter + CLEAR + OPEN_EXTRA
    if gap_open > MAX_JAW:
        out['reason'] = f'the knob is too wide for the jaws ({lid.knob_diameter * 100:.1f} cm)'
        return out
    if lid.diameter < pot.rim_diameter - 2 * pot.wall:
        out['reason'] = (f'the lid ({lid.diameter * 100:.1f} cm) is narrower than the pot\'s opening '
                         f'({(pot.rim_diameter - 2 * pot.wall) * 100:.1f} cm) in lid.json / pot.json: it would fall in')
        return out
    d = float(np.hypot(*(c_lid - c_pot)))
    if d < pot.R_out + lid.R + 0.01:
        out['reason'] = (f'the lid lies {d * 100:.1f} cm from the pot (centre to centre): too close to its handles; '
                         + WHERE)
        return out
    # heights. z_g: the TCP (the pads' middle) at the grasp: the pads' lower ends PAD_OVER_LID over the lid's top,
    # or higher so that they reach no further down the knob than needed (as sim/lid.py)
    knob_top = lid.top + lid.knob_height
    z_g = max(lid.top + PAD_OVER_LID + PAD_HALF_H, knob_top - PAD_HALF_H + 0.003)
    grip_len = knob_top - (z_g - PAD_HALF_H)
    if grip_len < MIN_KNOB:
        out['reason'] = f'the knob is only {lid.knob_height * 1000:.0f} mm tall: the jaws would hold {grip_len * 1000:.0f} mm of it'
        return out
    dz_seat = pot.height + lid.top_on_pot - lid.top            # the lid goes this much higher than it lies
    k = pot.rim_diameter / sk['pot_diameter_m']                 # the video's lengths -> this pot
    hover = max(HOVER_MIN, sk['hover_above_seat_m'] * k, lid.top - lid.top_on_pot + CARRY_CLEAR)
    v_desc = max(V_DESCENT_MIN, sk['final_descent_speed_mps'] * k)
    out.update(expected_gap_mm=round(lid.knob_diameter * 1000, 1), gap_open_mm=round(gap_open * 1000, 1),
               grip_mm=round(grip_len * 1000, 1), hover_mm=round(hover * 1000, 1),
               descent_mm_s=round(v_desc * 1000, 1), scale=round(k, 3))
    q_open, q_close = kin.q_for_gap(gap_open), kin.q_for_gap(0.0)
    X_lid = np.r_[c_lid, z_g]                                   # the held point, lid on the table
    X_seat = np.r_[c_pot, z_g + dz_seat]                        # ... lid on the pot
    X_hov = X_seat + [0, 0, hover]
    up_pre = knob_top + ABOVE - (z_g - PAD_HALF_H)              # pre-grasp height over the grasp height

    def column(H, X, rb, w_pre=VERT):
        """Grasp-style poses at the held point X: closed (X), open (the fixed jaw CLEAR off the knob), above it
        (pre), HIGH over that, and the upper arm tilted back from there."""
        g1, Rg = H.pose(X)
        g0 = g1 - Rg[:, 0] * CLEAR
        pre = g0 + [0, 0, up_pre]
        az = float(np.arctan2(Rg[1, 0], Rg[0, 0]))
        q_g0, e0, r0 = _ik(rb, g0, Rg, _seeds(az, q_open))
        q_g1, e1, r1 = _ik(rb, g1, Rg, [q_g0] + _seeds(az, q_open))
        q_pre, e2, r2 = _ik(rb, pre, Rg, [q_g0] + _seeds(az, q_open), w=w_pre)
        q_hi, e3, _ = _ik(rb, pre + [0, 0, HIGH], Rg, [q_pre] + _seeds(az, q_open), w=LEAN_W)
        q_back = q_hi.copy()
        q_back[1] = max(q_back[1] - BACK_LIFT, rb.lo[1])
        return dict(g0=g0, g1=g1, pre=pre, hi=pre + [0, 0, HIGH], R_hi=rb.fk(q_hi)[1], R=Rg, az=az, q_g0=q_g0,
                    q_g1=q_g1, q_pre=q_pre, q_hi=q_hi, q_back=q_back, err=max(e0, e1, e2, e3), errs=(e0, e1, e2, e3),
                    rerr=max(r0, r1, r2 if w_pre == VERT else 0.0))

    rb0 = _robot(kin, q0, limits)
    best, tried = None, []
    for sc in (1, -1):
        H = Holder(kr, sc)
        G, S = column(H, X_lid, rb0), column(H, X_seat + [0, 0, SEAT_ABOVE], rb0, w_pre=LEAN_W)
        _, eh, rh = _ik(rb0, *H.pose(X_hov), [S['q_g1']] + _seeds(S['az'], q_close), w=W_HIGH)
        err = max(G['err'], S['err'], eh)
        tried.append(dict(side=sc, grasp_ik_mm=round(G['err'] * 1000, 1), seat_ik_mm=[round(e * 1000, 1) for e in S['errs']],
                          hover_ik_mm=round(eh * 1000, 1)))
        if best is None or err < best[0]:
            best = (err, sc, H, G, S)
        if err < 0.002 and max(G['rerr'], S['rerr'], rh) < MAX_LEAN:
            break
    out['tried'] = tried
    err, sc, H, G, S = best
    if err > 0.003:
        where = 'the knob' if G['err'] >= S['err'] else 'above the pot'
        out['reason'] = (f'unreachable: the gripper cannot point straight down at {where} (IK error {err * 1000:.0f} mm; '
                         f'the lid {np.hypot(*c_lid) * 100:.0f} cm, the pot {np.hypot(*c_pot) * 100:.0f} cm from the '
                         f'base); ' + WHERE)
        return out
    out['side'] = sc
    rb = _robot(kin, q0, limits)
    fl = FLOW if flow else 0.0

    # ---------- approach: off the arm's own shoulder (a folded rest), a joint move to above the knob (HIGH over the
    # pre-grasp pose), then straight down ----------
    # (only as far as the joint move between it and the upper arm's back pose keeps clear of the pot without its lid
    # and the lid on the table; the abort and the back-off come home that way too)
    q_free = None if not leave else unfold(rb, q0, ok=lambda q: _path_clear(kin, q, G['q_back'], [
        (c_pot, pot.R_out, pot.height), (c_lid, lid.R, lid.top + lid.knob_height)]))
    if q_free is not None:
        rb.move_joints(q_free, max(0.8, float(np.abs(q_free[:N_ARM] - q0[:N_ARM]).max()) / UNFOLD_W))
        rb.flow(0.3 if flow else 0.0)
    rb.move_joints(G['q_back'], max(1.5, float(np.abs(G['q_back'][:N_ARM] - q0[:N_ARM]).max()) / 0.8))
    rb.flow(fl)
    rb.move_joints(G['q_hi'], max(1.0, float(BACK_LIFT) / 0.8), jaw=q_open)
    rb.flow(fl)
    w_ready = line_turn(rb, G['pre'], G['R'], max(1.2, HIGH / V_LINE))
    i_desc = len(rb.traj) - 1
    # down, creeping the last TOUCH_ABOVE to where the pads' lower ends reach the lid's top (z_touch): the touch
    z_touch = z_g - PAD_OVER_LID
    depth = min(PROBE_DEPTH, z_touch - PAD_HALF_H - TIP_MIN)
    g_touch = G['g0'] + [0, 0, z_touch - z_g]
    X, n_steady = speed_profile(G['pre'][2] - z_touch, V_LINE, G['pre'][2] - z_touch - TOUCH_ABOVE, V_TOUCH, a=A_LINE)
    rb.flow(fl)
    w_desc = line_profile(rb, g_touch, G['R'], X, VERT)
    rb.cut('approach')
    q_touch = rb.q_des.copy()
    probe = _robot(kin, q_touch, limits)                    # ... and on down, if the lid is not there yet
    Xp, _ = speed_profile(depth, V_TOUCH, 0.0, V_TOUCH, x_stop=0.002, a=A_LINE, v_start=V_TOUCH)
    line_profile(probe, g_touch - [0, 0, depth], G['R'], Xp, VERT)
    probe.cut('probe')

    # ---------- grasp: up to the grasp height, close while the fixed jaw slides in onto the knob ----------
    g0, g1 = G['g0'], G['g1']
    line(rb, g0, G['R'], 0.5, VERT)
    rb.flow(0.5 if flow else 0.0)
    j0 = rb.q_des[5]
    w_close = track(rb, lambda s: g0 + min_jerk(s) * (g1 - g0), lambda s: G['R'], 1.2, VERT,
                    jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- carry: the video's replacement path, up, across, down to the hover height ----------
    X = carry_path(sk, X_lid, X_hov, X_seat, dz_seat, k, lid, pot, c_pot, z_g)
    T_carry = max(sk['replace_s'] * TIME_SCALE, path_len(X) / V_CARRY)
    w_carry = follow_held(rb, H, X, T_carry)
    if pause or not flow:
        rb.hold(0.3)
    else:
        rb.flow(fl)
    i_carry_end = len(rb.traj) - 1
    rb.cut('carry')
    q_pause = rb.q_des.copy()
    # folding in at the end: the same, but clear of the lid on the pot
    q_fold = None if not fold else unfold(rb, q0, ok=lambda q: _path_clear(kin, q, S['q_back'], [
        (c_pot, max(pot.R_out, lid.R), pot.height + lid.top_on_pot + lid.knob_height)]))
    ctx = dict(sc=sc, knob_r=kr, z_g=z_g, up_pre=up_pre, X_seat=X_seat.tolist(), X_hov=X_hov.tolist(), hover=hover,
               v_desc=v_desc, q_open=float(q_open), c_pot=c_pot.tolist(), c_lid=c_lid.tolist(), dz_seat=dz_seat,
               seat_hi=S['hi'].tolist(), seat_R_hi=S['R_hi'].tolist(), seat_q_back=S['q_back'].tolist(),
               q_free=None if q_fold is None else q_fold.tolist())
    w_tail = _tail(rb, q0, H, ctx, X_hov, kin, flow=flow, limits=limits)
    probe_seat, i_lower_watch = w_tail.pop('probe_seat'), w_tail.pop('lower_watch')
    segs = rb.segments()

    # ---------- if the jaws miss the knob: open, back up, go home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, G['g0'], G['R'], 0.6, VERT)
    ab.flow(fl)
    line(ab, G['pre'], G['R'], max(1.0, up_pre / V_LINE), VERT)
    i_abort_up = len(ab.traj) - 1
    ab.flow(fl)
    w_home_ab = _home(ab, q0, G['hi'], G['R_hi'], G['q_back'], flow=fl, q_free=q_free)
    ab.cut('abort')
    # ... and if the jaws land on something high (the knob's top): straight back up and home
    up = _robot(kin, q_touch, limits)
    line(up, G['pre'], G['R'], max(1.0, (G['pre'][2] - z_touch) / V_LINE), VERT)
    up.flow(fl)
    _home(up, q0, G['hi'], G['R_hi'], G['q_back'], flow=fl, q_free=q_free)
    up.cut('back_off')

    # ---------- checks ----------
    Q = np.vstack([s[1] for s in segs])
    abort_Q = ab.segments()[0][1]
    sd = dict(segs)
    abort_up = ab.new_index(i_abort_up, 'end')
    free = [('approach', sd['approach'][:rb.new_index(i_desc) + 1]), ('return', sd['return']),
            ('abort', abort_Q[abort_up:])]
    checks = check_segments(kin, rb, segs + [('probe', probe.segments()[0][1]), ('probe_seat', probe_seat)], H,
                            ctx, lid, pot, c_lid, q0, free)
    checks['seat_tilt_deg'] = round(float(np.degrees(w_tail.pop('seat_tilt'))), 1)
    pieces = dict(ready=w_ready, descent=w_desc, close=w_close, carry=w_carry, **w_tail, abort_home=w_home_ab)
    checks.update(ik_err_mm={k_: round(v * 1000, 1) for k_, v in pieces.items()}, duration_s=round(len(Q) * 0.01, 1),
                  segments=[n for n, _ in segs], carry_s=round(T_carry, 1))
    out['checks'] = checks
    out['grasp'] = dict(open_at=g0.tolist(), closed_at=g1.tolist(), azimuth_deg=round(np.degrees(G['az']), 1),
                        tcp_height_mm=round(z_g * 1000, 1))
    out['q_pause'] = q_pause.tolist()
    out['ctx'] = ctx
    out['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    out['segments'] = segs
    out['abort'] = ab.segments()
    out['back_off'] = up.segments()
    out['probe'] = probe.segments()[0][1]
    out['probe_seat'] = probe_seat
    # where the touches should come (TCP heights), and from where in 'approach' / 'lower' to feel for them (once the
    # hand moves steadily down: the speed only falls from there, so the hand's lag behind its target only shrinks)
    out['touch'] = dict(z=float(z_touch), depth=float(depth), watch_from=rb.new_index(i_desc + n_steady),
                        z_seat=float(ctx['X_seat'][2]), seat_depth=SEAT_DEPTH,
                        seat_watch_from=rb.new_index(i_lower_watch) - rb.new_index(i_carry_end, 'mid'))
    out['unfold'] = dict(leave=q_free is not None, fold_in=q_fold is not None)
    out['reason'] = verdict(checks, pieces)
    out['ok'] = out['reason'] is None
    return out


def carry_path(sk, X_lid, X_hov, X_seat, dz_seat, k, lid, pot, c_pot, z_g, n_up=None):
    """The held point's path from the grasp to the hover point: the video's replacement path (scaled: heights above
    the seat by k, below it so that the table maps to the table), raised smoothly wherever the lid would come within
    CARRY_CLEAR of the pot's rim while over the pot or its handles off-centre. A short straight lift-off first."""
    p = sk['paths']
    s = np.asarray(p['s'], float)
    prog, rise = np.asarray(p['replace']['progress'], float), np.asarray(p['replace']['rise'], float)
    # densify (the video samples 31 points; smoothly: straight lines between them change the speed at each)
    s2 = np.linspace(0, 1, 121)
    prog, rise = PchipInterpolator(s, prog)(s2), PchipInterpolator(s, rise)(s2)
    k_down = dz_seat / -sk['lid_on_table_rise_m']
    P = video_path(s2, prog, rise, X_lid[:2], X_seat[:2], X_seat[2], k, k_down, X_lid[2] + LIFT_OFF, X_hov[2])
    P = np.vstack([X_lid, P])
    off = np.linalg.norm(P[:, :2] - c_pot, axis=1)
    over = (off > CENTRED) & (off < pot.R_out + lid.R + 0.005)
    need = np.where(over, pot.height + CARRY_CLEAR + z_g, -np.inf)    # the lid's lowest point is z_g below the held point
    P[:, 2] = raise_smooth(P[:, 2], need)
    return P


def path_len(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def lean_w(u):
    """The IK orientation weight along the carry: straight down at both ends, free to lean in the middle."""
    a = min_jerk((u - 0.04) / 0.12)
    b = min_jerk((u - 0.72) / 0.18)
    return VERT + (W_CARRY - VERT) * a + (W_HIGH - W_CARRY) * b


def track_w(rb, p_fn, R_fn, T, w_fn):
    """planner.track with the IK's orientation weight w_fn(u) along the motion."""
    rb.piece()
    n = max(1, int(round(T / rb.ctrl_dt)))
    q = rb.q_des.copy()
    worst = 0.0
    for i in range(1, n + 1):
        u = i / n
        p = np.asarray(p_fn(u), float)
        q, ep, _ = rb.ik(p, R_fn(u), q, w_rot=w_fn(u), brake=True)
        rb.p_target = p
        worst = max(worst, ep)
        rb.tick(q[:N_ARM].copy(), rb.q_des[5])
    return worst


def follow_held(rb, H, P, T, ease=EASE_CARRY):
    """Track the held point along the points P, the gripper straight down at both ends and leaning if it must in
    the middle (lean_w). P[1:]: the video's path, evenly in time over T seconds; P[0]: where the straight lift-off
    starts, taken at the speed the path starts at (at least V_LIFT_MIN). The speed rises from rest and falls to rest
    over `ease` seconds at the ends (smoothly: no jump in the acceleration either), which adds `ease` to the time."""
    P = np.asarray(P, float)
    n = len(P) - 2
    dt_v = T / n
    v1 = max(float(np.linalg.norm(P[2] - P[1])) / dt_v, V_LIFT_MIN)
    t_nat = np.r_[0.0, float(np.linalg.norm(P[1] - P[0])) / v1 + dt_v * np.arange(n + 1)]
    T_nat = t_nat[-1]
    T_all = T_nat + ease
    N = max(1, int(round(T_all / rb.ctrl_dt)))
    tt = np.linspace(0, T_all, N + 1)
    sm = lambda x: (lambda c: 3 * c * c - 2 * c ** 3)(np.clip(x, 0, 1))
    env = sm(tt / ease) * sm((T_all - tt) / ease)
    W = np.r_[0.0, np.cumsum(0.5 * (env[1:] + env[:-1]) * np.diff(tt))]
    W *= T_nat / W[-1]                                     # natural time at each tick
    X = np.stack([np.interp(W, t_nat, P[:, c]) for c in range(3)], 1)
    X = gaussian_filter1d(X, SMOOTH_CARRY / rb.ctrl_dt, axis=0, mode='nearest')
    poses = {}

    def at(u):
        i = int(round(u * N))
        if i not in poses:
            poses.clear()
            poses[i] = H.pose(X[i])
        return poses[i]
    return track_w(rb, lambda u: at(u)[0], lambda u: at(u)[1], T_all,
                   lambda u: lean_w(W[int(round(u * N))] / T_nat))


def _tail(rb, q0, H, ctx, X_hov, kin, flow=True, limits=None):
    """From the hover pose (shifted by a correction, if any): lower onto the pot (creeping onto the rim), let go,
    return. Returns the worst IK errors per piece, the creep on below the seat (probe_seat) and where in the plan the
    hand starts to move steadily down onto the pot (lower_watch)."""
    fl = FLOW if flow else 0.0
    X_hov = np.asarray(X_hov, float)
    X_down = np.r_[X_hov[:2], ctx['X_seat'][2]]                  # the lid's flange on the rim
    s1, Rs = H.pose(X_down)
    D = float(X_hov[2] - X_down[2])
    X, n_steady = speed_profile(D, ctx['v_desc'], max(0.0, D - TOUCH_ABOVE), V_TOUCH, a=A_LINE)
    i_lower = len(rb.traj) - 1
    w_lower = line_profile(rb, s1, Rs, X, W_HIGH)                # level by itself once in reach
    rb.cut('lower')
    seat_tilt = float(np.arccos(np.clip(rb.fk(rb.q_des)[1][2, 2], -1, 1)))
    seat = _robot(kin, rb.q_des.copy(), limits)
    Xp, _ = speed_profile(SEAT_DEPTH, V_TOUCH, 0.0, V_TOUCH, x_stop=0.002, a=A_LINE, v_start=V_TOUCH)
    line_profile(seat, s1 - [0, 0, SEAT_DEPTH], Rs, Xp, W_HIGH)
    seat.cut('probe_seat')
    probe_seat = seat.segments()[0][1]
    # open, the fixed jaw off the knob, then straight up
    rb.move_joints(rb.q_des, 0.6, jaw=ctx['q_open'])
    if flow:
        rb.flow(0.5)
    else:
        rb.hold(0.2)
    s0 = s1 - Rs[:, 0] * CLEAR
    w_off = line(rb, s0, Rs, 0.6, VERT)
    rb.flow(fl)
    pre = s0 + [0, 0, ctx['up_pre']]
    w_up = max(w_off, line(rb, pre, Rs, max(1.0, ctx['up_pre'] / V_LINE), W_HIGH, LEAN_W, span=(0.2, 1.0)))
    rb.flow(fl)
    rb.cut('release', at='end')             # (the return starts with the jaws above the knob)
    hi = pre + [0, 0, HIGH]
    w_home = _home(rb, np.asarray(q0, float), hi, np.asarray(ctx['seat_R_hi']), np.asarray(ctx['seat_q_back']),
                   flow=fl, q_free=ctx.get('q_free'))
    rb.cut('return')
    return dict(lower=w_lower, release=w_up, home=w_home, seat_tilt=seat_tilt, probe_seat=probe_seat,
                lower_watch=i_lower + n_steady)


HOLDING = ('carry', 'shift', 'lower')


def lid_points(H, tcp, R, ctx, lid, n=24):
    """The held lid's centre (the knob's axis at the pads' height), its bottom edge (a ring, z_g below the held
    point in the gripper's frame: it tilts with the gripper) and its tilt (rad)."""
    X = H.knob(tcp, R)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    loc = np.c_[H.local[0] + lid.R * np.cos(a), lid.R * np.sin(a), np.full(n, -ctx['z_g'])]
    tilt = float(np.arccos(np.clip(R[2, 2], -1, 1)))
    return X, np.asarray(tcp) + loc @ R.T, tilt


def check_segments(kin, rb, segs, H, ctx, lid, pot, c_lid, q0, free=()):
    """Joint speeds; the hand above the table; the carried lid above the pot's rim wherever it is over the pot or
    its handles off-centre, and above the table; in the parts `free` [(name, joints)], where the hand holds nothing,
    the hand above the pot (and, once the lid is on, above its knob) and above the lid lying on the table."""
    vel = np.degrees(np.max([np.abs(np.diff(Qs[:, :N_ARM], axis=0)).max(0) for _, Qs in segs if len(Qs) > 1], 0)
                     / 0.01)
    lo_, hi_ = rb.lo[:N_ARM], rb.hi[:N_ARM]
    out_of_range = max(float(np.max(np.r_[lo_ - Qs[:, :N_ARM], Qs[:, :N_ARM] - hi_])) for _, Qs in segs)
    c_pot = np.asarray(ctx['c_pot'])
    low_hand, over_rim, lid_low, tilts = [], [], [], []
    for name, Qs in segs:
        for q in Qs[::3]:
            if np.abs(q[:N_ARM] - q0[:N_ARM]).max() > np.radians(10):
                low_hand.append(float(kin.cloud_world(q)[:, 2].min()))
            if name in HOLDING:
                tcp, R = rb.fk(q)
                X, ring, tilt = lid_points(H, tcp, R, ctx, lid)
                off = float(np.hypot(*(X[:2] - c_pot)))
                lid_low.append(float(ring[:, 2].min()))
                tilts.append(tilt)
                if CENTRED + 0.002 < off < pot.R_out + lid.R:
                    over_rim.append((name, float(ring[:, 2].min() - pot.height)))
    hand_pot, hand_lid = [], []
    top_pot = pot.height + lid.top_on_pot + lid.knob_height           # the knob's top, the lid on the pot
    for name, Qs in free:
        lid_on = name == 'return'
        for q in Qs[::2]:
            P = kin.cloud_world(q)
            near = np.linalg.norm(P[:, :2] - c_pot, axis=1) < (max(pot.R_out, lid.R) if lid_on else pot.R_out) + 0.003
            if near.any():
                hand_pot.append((name, float(P[near, 2].min() - (top_pot if lid_on else pot.height))))
            if not lid_on:
                near = np.linalg.norm(P[:, :2] - np.asarray(c_lid), axis=1) < lid.R + 0.003
                if near.any():
                    hand_lid.append((name, float(P[near, 2].min() - (lid.top + lid.knob_height))))
    w = lambda L: min(L, key=lambda x: x[1]) if L else None
    wr, wp, wl = w(over_rim), w(hand_pot), w(hand_lid)
    return dict(max_joint_speed_deg_s=vel.round(0).tolist(), beyond_limits_deg=round(float(np.degrees(out_of_range)), 2),
                lid_tilt_deg=round(float(np.degrees(max(tilts))), 1) if tilts else None,
                min_hand_height_mm=round(min(low_hand) * 1000, 1) if low_hand else None,
                lid_over_rim_mm=None if wr is None else round(wr[1] * 1000, 1), lid_over_rim_in=None if wr is None else wr[0],
                lid_lowest_mm=round(min(lid_low) * 1000, 1) if lid_low else None,
                hand_over_pot_mm=None if wp is None else round(wp[1] * 1000, 1), hand_over_pot_in=None if wp is None else wp[0],
                hand_over_lid_mm=None if wl is None else round(wl[1] * 1000, 1), hand_over_lid_in=None if wl is None else wl[0])


def verdict(checks, pieces):
    vel = max(checks['max_joint_speed_deg_s'])
    if vel > 120:
        return f'a joint would move at {vel:.0f} deg/s (an IK jump)'
    if checks.get('beyond_limits_deg', 0) > 0.5:
        return f'a joint would go {checks["beyond_limits_deg"]:.1f} deg past its planning range (where moves blend)'
    near = max(pieces.get('descent', 0), pieces.get('close', 0), pieces['lower'], pieces['release'])
    far = max(pieces.get('carry', 0), pieces.get('shift', 0))
    soft = max(pieces.get('ready', 0), pieces.get('home', 0), pieces.get('abort_home', 0))
    if near > 0.003 or far > 0.005 or soft > 0.01:
        return f'the arm cannot follow the path closely (IK error {max(near, far, soft) * 1000:.1f} mm); ' + WHERE
    if checks['min_hand_height_mm'] is not None and checks['min_hand_height_mm'] < 3:
        return f'part of the gripper would come within {checks["min_hand_height_mm"]:.1f} mm of the table'
    if checks.get('lid_tilt_deg') is not None and checks['lid_tilt_deg'] > np.degrees(MAX_LEAN):
        return (f'the gripper would tilt the lid {checks["lid_tilt_deg"]:.0f} deg on the way (the wrist\'s reach); '
                + WHERE)
    if checks.get('seat_tilt_deg') is not None and checks['seat_tilt_deg'] > np.degrees(MAX_SEAT_TILT):
        return (f'the arm cannot hold the lid level on the pot (tilted {checks["seat_tilt_deg"]:.1f} deg: the pot is too '
                f'far for this lid\'s height); ' + WHERE)
    if checks['lid_over_rim_mm'] is not None and checks['lid_over_rim_mm'] < 5:
        return (f'the carried lid would pass {checks["lid_over_rim_mm"]:.0f} mm over the pot\'s rim '
                f'({checks["lid_over_rim_in"]})')
    if checks['lid_lowest_mm'] is not None and checks['lid_lowest_mm'] < -0.5:
        return 'the carried lid would touch the table'
    if checks['hand_over_pot_mm'] is not None and checks['hand_over_pot_mm'] < 4:
        return (f'the hand would come {checks["hand_over_pot_mm"]:.0f} mm over the pot ({checks["hand_over_pot_in"]}); '
                + WHERE)
    if checks['hand_over_lid_mm'] is not None and checks['hand_over_lid_mm'] < 3:
        return (f'the hand would come {checks["hand_over_lid_mm"]:.0f} mm over the lid\'s knob '
                f'({checks["hand_over_lid_in"]})')
    return None


def replan_lower(kin, q_now, plan, lid, pot, du=0.0, dv=0.0, limits=None, dz=0.0, flow=True):
    """From the pause pose (hovering over the pot): the lid moved du along (away from the robot +) and dv across (the
    robot's left +) from where it was planned, then the descent, the release and the return again. For a correction
    typed in at the pause. dz: the plan's heights moved by this (the touch on the lid came that much higher)."""
    ctx = dict(plan['ctx'])
    ctx['X_seat'] = (np.asarray(ctx['X_seat']) + [0, 0, dz]).tolist()
    c_pot = np.asarray(ctx['c_pot'])
    u = c_pot / np.linalg.norm(c_pot)
    v = np.array([-u[1], u[0]])
    X_hov = np.asarray(ctx['X_hov']) + np.r_[du * u + dv * v, dz]
    q0 = plan['segments'][0][1][0]
    H = Holder(ctx['knob_r'], ctx['sc'])
    rb = _robot(kin, np.asarray(q_now, float), limits)
    p1, R1 = H.pose(X_hov)
    w_shift = line(rb, p1, R1, 1.0, W_HIGH)
    rb.hold(0.3)
    rb.cut('shift')
    w_tail = _tail(rb, q0, H, ctx, X_hov, kin, flow=flow, limits=limits)
    probe_seat = w_tail.pop('probe_seat')
    w_tail.pop('lower_watch')
    segs = rb.segments()
    checks = check_segments(kin, rb, segs, H, ctx, lid, pot, ctx['c_lid'], np.asarray(q0, float),
                            free=[('return', dict(segs)['return'])])
    checks['seat_tilt_deg'] = round(float(np.degrees(w_tail.pop('seat_tilt'))), 1)
    pieces = dict(shift=w_shift, **w_tail)
    why = verdict(checks, pieces)
    return dict(ok=why is None, why=why, worst_mm=round(max(pieces.values()) * 1000, 1), checks=checks, segments=segs,
                probe_seat=probe_seat, touch=dict(z_seat=float(ctx['X_seat'][2]), seat_watch_from=0))
