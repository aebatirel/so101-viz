"""Plan taking the lid off a pot, setting it down beside the pot and putting it back on, with the real arm (webcam
home kit): the same task as the simulation program programs/v2/lid.py and sim/lid.py, with the reference numbers
from the V2D video (skill_lid.json, episode 2), planned ahead as joint paths for the kit's executor, like
plateplan.py does for the plate.

Lid off (plan_off):
  approach  rise out of the rest pose, to above the knob, straight down with the jaws open across it: the fixed jaw
            on the robot's side of the knob, KNOB_CLEAR outside it, the fingertips just above the lid
  grasp     close the jaws while sliding the fixed jaw in by KNOB_CLEAR (the SO-101 has one moving jaw: both pads
            then converge on the knob, as with a two-finger gripper, and a camera error pushes the lid by that
            error only)
  lift      straight up 1.5 cm (lid.py checks the grip again here)
  remove    the video's removal path: up, sideways and down onto the table beside the pot, at the video's distance
            (1.31 pot diameters), the lid's flange kept above the pot's rim while it is over the pot
  release   ease the jaw just off the knob, step back, rise, open wide (opened wide at once, the jaw drags the lid)
  return    back to where the arm started

Lid on (plan_on):
  approach, grasp, lift  as above, at the lid lying on the table
  carry     the video's replacement path, to the video's hover height above the pot (lid.py stops here and asks)
  descend   down onto the pot at the video's final-descent speed
  release, return

Where the lid goes back: in a full run the lid is put back where the arm took it from, and picked up again where
the arm set it down, in the arm's own joint angles (plan_on with the off plan's lid positions). Errors of the
camera, of the arm's joint zeros and of the ruler then cancel: they are the same both ways. Only the arm's
repeatability and anything that moved the lid or the pot in between remain (lid.py looks before the lid goes back).

Why the gripper keeps its azimuth: the closing axis stays fixed in the world from the first grasp to the last
release, so the lid comes back to its seat turned as it was taken off, held the same way.

Positions in metres, robot frame (x forward from the pan axis, y left, z up from the table). Nothing here moves
hardware; every plan is checked (IK accuracy, the real servo ranges via rimgrasp.real_limits, joint speeds, the hand
clear of the table, the pot and the lid, the carried lid clear of the pot's rim) before it is returned.
"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from sim.control import min_jerk, topdown_R
from sim.scene import PAD_HALF_H

from .planner import line, track
from .plateplan import _ik, _robot, _seeds
from .rig import N_ARM

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.join(os.path.dirname(HERE), 'skill_lid.json')
TIME_SCALE = 2.0          # the video's path durations slowed for the small arm (as sim/lid.py)
KNOB_CLEAR = 0.008        # fixed pad this far outside the knob before the centring close (sim/lid.py: 6 mm for the
                          # depth camera; the webcam's error at the knob is larger)
OPEN_EXTRA = 0.020        # jaws open this much wider than the knob + KNOB_CLEAR
TIP_ABOVE_LID = 0.004     # fingertips (the pads' lower ends) this far above the lid's top next to the knob
ABOVE_KNOB = (0.015, 0.010, 0.006, 0.004)   # before the straight descent: fingertips this far above the knob's top (the
                          # first the arm can reach with the gripper vertical: near the base it cannot point down high)
LIFT_CHECK = 0.015        # after the close: straight up this far, then lid.py checks the grip again
SET_PRESS = 0.0015        # the lid is set down this far into the table (it stops on it; sim/lid.py)
SEAT_ABOVE = 0.0005       # the final descent ends with the lid this far above its seat (sim/lid.py)
KEEP_CLEAR = 0.005        # the flange's bottom at least this far above the pot's rim while over the pot (sim/lid.py)
EASE = 0.004              # to let go, the jaw first opens only this far wider than the knob: opened wide at once, the
                          # moving pad dragged the lid 0.3-25 mm along with it (home sim dev 9000-9019, mean 15 mm)
BACK_OFF = 0.002          # then the hand moves this far back (both pads then clear the knob), rises, and opens wide
RISE = 0.030              # then up this far
ASIDE_DIRS = ('left', 'right', 'left_in', 'right_in', 'in')   # tried in turn (sim/lid.py's order)
REACH = (0.12, 0.27)      # the lid's centre on the table within this distance of the pan axis
V_LINE = 0.03             # m/s, straight moves near the lid (full speed; the executor scales it)
W_JOINT = 0.8             # rad/s, joint moves
VERT = 0.25               # IK orientation weight: gripper vertical
SOFT = 0.1
PATH_W = 0.08             # ... along the video's paths: the gripper may lean (sim/lid.py follow_points), the lid with it
MAX_LEAN = np.radians(20) # ... at most this much (sim/lid.py: 0.35 rad)
RISE_SCALES = (1.0, 0.8, 0.6, 0.4, 0.2)   # the video's rise above the seat, scaled down in turn until the arm can
                          # follow the path: near the base the wrist (on its stop, less the kit's 3.5 deg margin) cannot
                          # hold the gripper down as high as the video lifts the lid. The flange stays KEEP_CLEAR over
                          # the rim whatever the scale


@dataclass
class PotSpec:
    """The pot, measured with a ruler (metres). Defaults: a toy pot of the size in sim/lid.py; measure yours.
    colour: a finder.COLOURS preset."""
    colour: str = 'yellow'
    diameter: float = 0.100        # across the rim, outside
    height: float = 0.045          # standing on the table: the rim's top above the table
    name: str = 'pot'

    @property
    def R(self):
        return self.diameter / 2


@dataclass
class LidSpec:
    """The lid, measured with a ruler (metres). Defaults: the lid of sim/lid.py's pot. thickness: on the pot, the
    lid's top at its edge above the pot's rim. rest_height: lying on the table the right way up, the lid's top at its
    edge above the table (it stands on its flange, the ring under it that goes inside the pot). knob_height: the
    knob's top above the lid's top next to it. dome: the lid's top next to the knob above its top at the edge (0 for
    a flat lid). flange_diameter: across the flange, outside (0: taken as 85 % of the lid's diameter; only used to
    draw the lid's outline). colour: a finder.COLOURS preset; the knob is taken to be the lid's colour."""
    colour: str = 'yellow'
    diameter: float = 0.106
    thickness: float = 0.004
    rest_height: float = 0.012
    knob_diameter: float = 0.022
    knob_height: float = 0.018
    dome: float = 0.0
    flange_diameter: float = 0.0
    name: str = 'lid'

    @property
    def R(self):
        return self.diameter / 2

    @property
    def knob_r(self):
        return self.knob_diameter / 2

    @property
    def flange_depth(self):
        """How far the lid reaches below the underside of its edge (its flange)."""
        return max(self.rest_height - self.thickness, 0.0)

    @property
    def flange_R(self):
        return (self.flange_diameter or 0.85 * self.diameter) / 2

    def top(self, zu):
        """The lid's top next to the knob for its edge's underside at height zu."""
        return zu + self.thickness + self.dome

    def knob_top(self, zu):
        return self.top(zu) + self.knob_height

    def zu_seated(self, pot):
        return pot.height

    def zu_table(self):
        return self.rest_height - self.thickness


def spec_dict(o):
    return asdict(o)


def load_skill(path=SKILL):
    return json.load(open(path))['main']


# ------------------------------------------------------------------------------------------------ outlines (rings)
def lid_on_pot_rings(lid, pot):
    """(radius, height) rings whose convex hull is what the camera sees of the pot with its lid on: the pot's body
    when it is the lid's colour, the lid's edge and its knob."""
    zu = lid.zu_seated(pot)
    r = [(lid.R, zu), (lid.R, zu + lid.thickness), (lid.knob_r, lid.knob_top(zu))]
    return ([(pot.R, 0.0), (pot.R, pot.height)] if pot.colour == lid.colour else []) + r


def lid_on_table_rings(lid):
    zu = lid.zu_table()
    return [(lid.flange_R, 0.0), (lid.R, zu), (lid.R, zu + lid.thickness), (lid.knob_r, lid.knob_top(zu))]


def open_pot_rings(pot):
    return [(pot.R, 0.0), (pot.R, pot.height)]


def ring_points(c, rings, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.vstack([np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full_like(a, z)] for r, z in rings])


# ------------------------------------------------------------------------------------------------ the video's paths
def video_path(sk, key, xy0, xy1, z_seat, k, k_down, z0, z1):
    """The lid's path (the underside of its edge) from the video's path shape (sim/lid.py mapped_path): horizontal
    progress along xy0 -> xy1; heights above the seat scaled by k above it and k_down below it, with a smooth
    correction so that the path starts at z0 and ends at z1. Returns (s, X), s uniform in time over [0, 1]."""
    prof = sk['paths']
    s = np.r_[0.0, np.array(prof['s']) * 0.97 + 0.03] if key == 'remove' else np.array(prof['s'])
    pr, rz = np.array(prof[key]['progress']), np.array(prof[key]['rise'])
    if key == 'remove':                       # the video's track starts at the lift event (1 cm up): start at the seat
        pr, rz = np.r_[0.0, pr], np.r_[0.0, rz]
    pr = np.clip(pr / pr[-1], 0, 1)
    z = z_seat + np.where(rz > 0, k * rz, k_down * rz)
    w = min_jerk(s)
    z = z + (z0 - z[0]) * (1 - w) + (z1 - z[-1]) * w
    xy = np.asarray(xy0, float) + pr[:, None] * (np.asarray(xy1, float) - np.asarray(xy0, float))
    return s, np.c_[xy, z]


def keep_clear(X, c, reach, z_min):
    """Wherever the lid is off its seat (more than 1.5 mm) but still over the pot (its centre within `reach` of the
    pot's), its underside stays at least z_min high (sim/lid.py keep_clear)."""
    X = X.copy()
    off = np.linalg.norm(X[:, :2] - np.asarray(c)[None], axis=1)
    sel = (off > 0.0015) & (off < reach)
    X[sel, 2] = np.maximum(X[sel, 2], z_min)
    return X


# ------------------------------------------------------------------------------------------------ helpers
def joint_time(rb, q, lo=1.2):
    return max(lo, float(np.abs(np.asarray(q)[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT)


def hand_clearance(kin, Qs, cyls, step=3):
    """Lowest height of any point of the hand over the vertical cylinders cyls [(xy, radius, top z)] it is above, for
    the joint path Qs (negative: inside one). inf when the hand is never over any of them."""
    best = np.inf
    for q in Qs[::step]:
        X = kin.cloud_world(q)
        for xy, r, top in cyls:
            inside = np.hypot(X[:, 0] - xy[0], X[:, 1] - xy[1]) < r
            if inside.any():
                best = min(best, float(X[inside, 2].min() - top))
    return best


def rest_clear(kin, q0, xy, radius, height, margin=0.010):
    """Is a disc of `radius` at xy (up to `height`) clear of the arm folded at rest (q0)?"""
    X = kin.cloud_world(q0)
    X = X[X[:, 2] < height + 0.02]
    return len(X) == 0 or float(np.hypot(X[:, 0] - xy[0], X[:, 1] - xy[1]).min()) > radius + margin


def aside_spots(c0, D, sk, names=ASIDE_DIRS):
    """Where the lid may go down beside the pot: the video's distance (pot diameters) in the directions of
    sim/lid.py, in its order: to the robot's left or right of the pot (seen from the base), then those turned 45
    degrees towards the robot, then straight towards the robot."""
    c0 = np.asarray(c0, float)
    radial = c0 / np.linalg.norm(c0)
    tang = np.array([-radial[1], radial[0]])
    dirs = dict(left=tang, right=-tang, left_in=(tang - radial) / np.sqrt(2), right_in=(-tang - radial) / np.sqrt(2),
                in_=-radial)
    dist = sk['aside_distance_over_pot_d'] * D
    return [(n, c0 + dist * dirs['in_' if n == 'in' else n]) for n in names]


def grasp_z(lid, zu):
    """The TCP's height (the pads' middle) for the lid's edge underside at zu: the fingertips TIP_ABOVE_LID over the
    lid's top next to the knob, the pads over the knob's top by at least 3 mm (sim/lid.py's rule)."""
    top = lid.top(zu)
    return max(top + PAD_HALF_H + TIP_ABOVE_LID, lid.knob_top(zu) - PAD_HALF_H + 0.003)


def lid_cyls(lid, c, zu, margin=0.003):
    """The lid at c (its edge's underside at zu) as obstacles for the hand: its plate and its knob."""
    c = np.asarray(c, float)[:2]
    return [(c, lid.R + margin, lid.top(zu) + margin), (c, lid.knob_r + margin + 0.002, lid.knob_top(zu) + margin)]


def _err_mm(d):
    return {k: round(v * 1000, 1) for k, v in d.items()}


# ------------------------------------------------------------------------------------------------ one part
def _plan_part(kind, kin, q0, limits, lid, pot, az, pick, zu_pick, place, zu_place, sk, k, obstacles_after):
    """kind 'off' or 'on'. pick: the lid's centre where it is picked up (its edge's underside at zu_pick); place: its
    centre where it goes (underside at zu_place). obstacles_after: cylinders for the return. Returns the plan dict."""
    out = dict(ok=False, reason=None, kind=kind, az_deg=round(float(np.degrees(az)), 1),
               pick=np.asarray(pick, float).tolist(), place=np.asarray(place, float).tolist())
    rb = _robot(kin, np.asarray(q0, float), limits)
    cv = np.array([np.cos(az), np.sin(az)])
    R = topdown_R(az)
    kr = lid.knob_r
    gap_open = lid.knob_diameter + KNOB_CLEAR + OPEN_EXTRA
    q_open, q_close = kin.q_for_gap(gap_open), kin.q_for_gap(0.0)   # closing fully tells a knob from nothing
    dz = grasp_z(lid, 0.0)                                           # TCP above the lid's edge underside
    tcp_of = lambda c, zu: np.r_[np.asarray(c, float)[:2] - cv * kr, zu + dz]
    g = tcp_of(pick, zu_pick)                                        # closed: the fixed pad against the knob
    g_open = g - np.r_[cv * KNOB_CLEAR, 0.0]
    g_up = g + [0, 0, LIFT_CHECK]
    seat = kind == 'on'
    if seat:
        hover = max(sk['hover_above_seat_m'] * k, lid.flange_depth + KEEP_CLEAR)
        p_hover, p_end = tcp_of(place, zu_place + hover), tcp_of(place, zu_place)
    else:
        p_end = tcp_of(place, zu_place)
    out.update(gap_open_mm=round(gap_open * 1000, 1), expected_gap_mm=round(lid.knob_diameter * 1000, 1))

    # ---------- the key poses ----------
    seeds = _seeds(az, q_open)
    q_g, e_g, r_g = _ik(rb, g, R, seeds)
    cands = []
    for h in ABOVE_KNOB:              # the highest the arm reaches exactly (a pose it reaches only roughly, the wrist
        ab = g_open + [0, 0, lid.knob_top(zu_pick) + h - (g[2] - PAD_HALF_H)]   # on its stop, makes the straight
        cands.append((h, ab) + tuple(_ik(rb, ab, R, [q_g] + seeds)))           # descent start with a joint jump)
        if cands[-1][3] <= 0.001 and cands[-1][4] <= np.radians(2):
            break
    exact = [c_ for c_ in cands if c_[3] <= 0.001 and c_[4] <= np.radians(2)]
    h, above, q_ab, e_ab, r_ab = (exact or sorted(cands, key=lambda c_: c_[3]))[0]
    out['above_knob_mm'] = round(h * 1000)
    q_up, e_up, r_up = _ik(rb, g_up, R, [q_g] + seeds)
    q_e, e_e, r_e = _ik(rb, p_end, R, _seeds(np.arctan2(p_end[1], p_end[0]), q_close))
    errs = dict(grasp=e_g, above_knob=e_ab, lifted=e_up, set_down=e_e)
    rots = [r_g, r_ab, r_up, r_e]
    if seat:
        q_h, e_h, r_h = _ik(rb, p_hover, R, [q_e] + _seeds(np.arctan2(p_hover[1], p_hover[0]), q_close))
        errs['hover'] = e_h
        rots.append(r_h)
    if max(errs.values()) > 0.003 or max(rots) > np.radians(4):
        bad = max(errs, key=errs.get)
        out['reason'] = (f'unreachable: the gripper cannot point straight down at the {bad.replace("_", " ")} pose '
                         f'(misses by {errs[bad] * 1000:.0f} mm)')
        out['ik_err_mm'] = _err_mm(errs)
        return out

    # ---------- approach ----------
    low_start = kin.cloud_world(q0)[:, 2].min() < 0.06
    if low_start:                                              # out of a folded rest: up, then round at that height
        via_ready(rb, -float(q0[0]), float(np.arctan2(g[1], g[0])), q_open)
    rb.move_joints(q_ab, joint_time(rb, q_ab), jaw=q_open)
    i_desc = len(rb.traj) - 1
    w_desc = line(rb, g_open, R, max(1.0, (above[2] - g_open[2]) / V_LINE), VERT)
    rb.cut('approach')

    # ---------- grasp: close while the fixed pad slides in onto the knob ----------
    j0 = rb.q_des[5]
    w_close = track(rb, lambda s: g_open + min_jerk(s) * (g - g_open), lambda s: R, 1.0, VERT,
                    jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- lift: straight up, to check the grip ----------
    w_lift = line(rb, g_up, R, max(0.6, LIFT_CHECK / V_LINE), VERT)
    rb.hold(0.3)
    rb.cut('lift')
    q_lifted = rb.q_des.copy()

    # ---------- the video's path ----------
    z_seat, z_table = pot.height, lid.zu_table()
    k_down = (z_seat - z_table) / -sk['lid_on_table_rise_m']
    c_pick = np.asarray(pick, float)[:2]
    c_place = np.asarray(place, float)[:2]
    pot_c = c_pick if not seat else c_place
    if seat:
        T_path = (sk['frames_events']['over_pot'] - sk['frames_events']['re_pick']) / sk['fps'] * TIME_SCALE
    else:
        T_path = sk['remove_s'] * TIME_SCALE
    off = np.r_[-cv * kr, dz]
    w_fn = lambda u: VERT + (PATH_W - VERT) * min_jerk(min(u, 1 - u) / 0.25)
    for scale in RISE_SCALES:                   # the video's rise, lower where the arm cannot lift the lid so high
        if seat:
            s_, X = video_path(sk, 'replace', c_pick, c_place, z_seat, k * scale, k_down, zu_pick + LIFT_CHECK,
                               zu_place + hover)
        else:
            s_, X = video_path(sk, 'remove', c_pick, c_place, z_seat, k * scale, k_down, zu_pick + LIFT_CHECK,
                               zu_place)
        X = keep_clear(X, pot_c, 2 * lid.R + 0.005, z_seat + lid.flange_depth + KEEP_CLEAR)
        p_path = lambda u, X=X, s_=s_: np.array([np.interp(u, s_, X[:, j]) for j in range(3)]) + off
        w_try, lean = track_w(_robot(kin, rb.q_des.copy(), limits), p_path, R, T_path, w_fn)
        if w_try <= 0.005 and lean <= MAX_LEAN:
            break
    out['rise_scale'] = scale
    w_path, lean = track_w(rb, p_path, R, T_path, w_fn)
    rb.hold(0.3)
    if seat:
        rb.cut('carry')
        q_hover = rb.q_des.copy()
        # ---------- descend: the video's final descent ----------
        v = sk['final_descent_speed_mps'] * k
        w_fin = line(rb, p_end + [0, 0, SEAT_ABOVE], R, max(0.5, (p_hover[2] - p_end[2]) / v), VERT)
        rb.hold(0.3)
        rb.cut('descend')
    else:
        rb.cut('remove')
        w_fin = 0.0
    q_release_at = rb.q_des.copy()

    # ---------- release: open, back off the knob, rise ----------
    need = lid.knob_top(zu_place) + 0.005 - (p_end[2] - PAD_HALF_H)     # fingertips over the knob's top
    w_rel = release(rb, kin, R, cv, gap_open, need, lid.knob_diameter)
    rb.cut('release')

    # ---------- return ----------
    w_ret = go_back(rb, kin, q0, low_start)
    rb.cut('return')
    segs = rb.segments()

    # ---------- if the jaws miss the knob: open, back off, go home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, g_open, R, 0.8, VERT)
    line(ab, above, R, max(1.0, (above[2] - g_open[2]) / V_LINE), VERT, SOFT)
    go_back(ab, kin, q0, low_start)
    ab.cut('abort')
    # ... or lose it in the lift (it fell back): open, rise, go home
    al = _robot(kin, q_lifted, limits)
    al.move_joints(q_lifted, 0.6, jaw=q_open)
    line(al, g_up - np.r_[cv * KNOB_CLEAR, 0.0], R, 0.8, VERT)
    line(al, above + [0, 0, LIFT_CHECK], R, 1.0, VERT, SOFT)
    go_back(al, kin, q0, low_start)
    al.cut('abort_lift')

    # ---------- checks ----------
    names = [n for n, _ in segs]
    Q = np.vstack([s[1] for s in segs])
    vel = np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max(0) / 0.01)
    S = dict(segs)
    # the hand above the table, away from the rest pose
    low = [kin.cloud_world(q)[:, 2].min() for q in Q[::3] if np.abs(q[:N_ARM] - q0[:N_ARM]).max() > np.radians(10)]
    # the hand clear of the lid and the pot
    zu0_top, zu0_knob = lid.top(zu_pick), lid.knob_top(zu_pick)
    lid_at_pick = [(c_pick, lid.R + 0.003, zu0_top + 0.002), (c_pick, kr + 0.002, zu0_knob + 0.002)]
    if not seat:                                                    # the pot under the lid
        lid_at_pick.append((c_pick, max(lid.R, pot.R) + 0.003, max(pot.height, zu0_top) + 0.002))
    else:                                                           # the open pot beside it
        lid_at_pick.append((c_place, pot.R + 0.003, pot.height + 0.003))
    clr = dict(approach=hand_clearance(kin, S['approach'], lid_at_pick),
               grasp=hand_clearance(kin, S['grasp'], [(c_pick, lid.R + 0.003, zu0_top + 0.002)]),
               release=hand_clearance(kin, S['release'], [(c_place, lid.R + 0.003, lid.top(zu_place) + 0.002)]),
               return_=hand_clearance(kin, S['return'], obstacles_after),
               abort=hand_clearance(kin, ab.segments()[0][1], [(c_pick, lid.R + 0.003, zu0_top + 0.002)]))
    hand_clear = min(clr.values())
    pieces = dict(descent=w_desc, close=w_close, lift=w_lift, path=w_path, final=w_fin, release=w_rel, ret=w_ret)
    out['checks'] = dict(ik_err_mm=_err_mm({**errs, **pieces}),
                         max_joint_speed_deg_s=vel.round(0).tolist(),
                         min_hand_height_mm=round(min(low) * 1000, 1) if low else None,
                         hand_clearance_mm={k_.rstrip('_'): (None if not np.isfinite(v) else round(v * 1000, 1))
                                            for k_, v in clr.items()},
                         lid_lowest_over_pot_mm=round(float(_lowest_over(X, pot_c, lid, pot)) * 1000, 1),
                         path_lean_deg=round(float(np.degrees(lean)), 1), rise_scale=scale,
                         seg_max_speed_deg_s={n: round(float(np.degrees(np.abs(np.diff(Qs[:, :N_ARM], axis=0)).max()
                                                                       / 0.01)), 0) if len(Qs) > 1 else 0
                                              for n, Qs in segs},
                         duration_s=round(len(Q) * 0.01, 1), segments=names)
    out['grasp_tcp'] = g.tolist()
    out['end_tcp'] = p_end.tolist()
    out['above_tcp'] = above.tolist()
    out['R'] = R.tolist()
    out['lid_path'] = X.tolist()
    out['descent_start'] = i_desc
    out['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    out['segments'] = segs
    out['abort'] = ab.segments()
    out['abort_lift'] = al.segments()
    out['q_release_at'] = q_release_at.tolist()
    if seat:
        out['hover_tcp'] = p_hover.tolist()
        out['q_hover'] = q_hover.tolist()
        out['hover_mm'] = round(hover * 1000, 1)
    near = max(w_desc, w_close, w_lift, w_fin, w_rel)
    if vel.max() > 120:
        out['reason'] = f'a joint would move at {vel.max():.0f} deg/s (an IK jump)'
    elif near > 0.003 or w_path > 0.005 or w_ret > 0.02:
        out['reason'] = f'the arm cannot follow the path closely (IK error {max(near, w_path) * 1000:.1f} mm)'
    elif lean > MAX_LEAN:
        out['reason'] = f'the lid would lean {np.degrees(lean):.0f} deg on the way (the arm cannot keep it level there)'
    elif low and min(low) < 0.004:
        out['reason'] = f'part of the gripper would come within {min(low) * 1000:.1f} mm of the table'
    elif hand_clear < 0.0:
        where = min(clr, key=clr.get).rstrip('_')
        out['reason'] = f'the hand would touch the lid or the pot during {where} ({hand_clear * 1000:.0f} mm)'
    else:
        out['ok'] = True
    return out


def track_w(rb, p_fn, R, T, w_fn):
    """planner.track with the IK's orientation weight given along the motion (w_fn(u), u in [0, 1]): vertical at
    both ends, leaning allowed in the middle, changed smoothly so that the joints move smoothly. Returns (worst
    position error, worst lean from vertical in rad)."""
    n = max(1, int(round(T / rb.ctrl_dt)))
    q = rb.q_des.copy()
    worst, lean = 0.0, 0.0
    for i in range(1, n + 1):
        u = i / n
        q, ep, _ = rb.ik(p_fn(u), R, q, w_rot=w_fn(u))
        worst = max(worst, ep)
        lean = max(lean, float(np.arccos(np.clip(rb.fk(q)[1][2, 2], -1, 1))))
        rb.tick(q[:N_ARM].copy(), rb.q_des[5])
    return worst, lean


def _lowest_over(X, c, lid, pot):
    """The carried lid's flange bottom above the pot's rim, lowest while over the pot (off its seat)."""
    off = np.linalg.norm(X[:, :2] - np.asarray(c)[None], axis=1)
    sel = (off > 0.0015) & (off < 2 * lid.R + 0.005)
    return (X[sel, 2] - lid.flange_depth - pot.height).min() if sel.any() else np.inf


def release(rb, kin, R, cv, gap_open, need=0.0, knob_d=0.0):
    """Let go of the knob without dragging the lid: open just off the knob (EASE), move back BACK_OFF, rise (RISE,
    or less where the arm cannot hold the gripper down so high, but at least `need` (the fingertips over the knob's
    top) if the gripper leaning a little more gets it there, as plateplan.rise lets it lean), then open wide.
    Returns the worst IK error of the opening and the back-off."""
    rb.move_joints(rb.q_des, 0.5, jaw=kin.q_for_gap(knob_d + EASE))
    rb.hold(0.2)
    p, _ = rb.fk(rb.q_des)
    p_off = p - np.r_[cv * BACK_OFF, 0.0]
    w = line(rb, p_off, R, 0.5, VERT)
    best = None
    for up in sorted({RISE, 0.025, 0.02, 0.015, 0.01, max(need, 0.01)}, reverse=True):
        for w_up in (SOFT, 0.03):
            _, e, _ = _ik(rb, p_off + [0, 0, up], R, [rb.q_des.copy()], w=w_up)
            if e <= 0.002:
                best = (up, w_up)
                break
        if best is not None:                       # the highest the arm reaches
            break
    up, w_up = best or (0.01, 0.03)
    line(rb, p_off + [0, 0, up], R, max(1.0, up / V_LINE), VERT, w_up)
    rb.move_joints(rb.q_des, 0.4, jaw=kin.q_for_gap(gap_open))
    return w


READY_R, READY_Z = 0.13, 0.13    # the hand raised in front of the base (TCP), on the way out of and back to a folded rest


def ready_q(rb, az, jaw):
    """Joints for the hand raised at azimuth az (READY_R out, READY_Z up, gripper down), or None."""
    q, e, _ = _ik(rb, np.r_[READY_R * np.cos(az), READY_R * np.sin(az), READY_Z], topdown_R(az),
                  [rb.q_des.copy()] + _seeds(az, jaw), w=SOFT)
    return q if e < 0.01 else None


def via_ready(rb, az_from, az_to, jaw=None):
    """Up to the raised pose at az_from, then round the base at that height to the one at az_to (joint moves): a
    straight joint move between a folded rest and a pose by the pot sweeps the hand low across the table."""
    for a in (az_from, az_to):
        q = ready_q(rb, a, rb.q_des[5] if jaw is None else jaw)
        if q is not None:
            rb.move_joints(q, joint_time(rb, q, 1.5), jaw=jaw)


def go_back(rb, kin, q0, low_start):
    """Back to the rest pose q0, for a folded rest through the raised poses (via_ready). Returns 0 (kept for the
    checks' table)."""
    if low_start:
        p, _ = rb.fk(rb.q_des)
        via_ready(rb, float(np.arctan2(p[1], p[0])), -float(q0[0]))
    rb.move_joints(q0, joint_time(rb, q0, 2.0), jaw=q0[5])
    return 0.0


# ------------------------------------------------------------------------------------------------ the two parts
def size_ratio(pot, sk):
    return pot.diameter / sk['pot_diameter_m']


def azimuths(c):
    """Closing azimuths to try: along the line from the robot to the lid first (wrist roll near 0), then turned
    (sim/lid.py grasp_knob's order)."""
    a = float(np.arctan2(c[1], c[0]))
    return [a + np.radians(o) for o in (0, 20, -20, 40, -40, 60, -60)]


def plan_off(kin, q0, lid, pot, c0, spot, sk=None, limits=None, az=None):
    """Lid off: from the pot at c0 (the lid's centre) to the table at spot. Tries the azimuths in turn (or only az).
    Returns the plan dict (see _plan_part) with, on success, lid_held (where the lid's centre is once held: the seat,
    in the arm's terms) and lid_set (where it is set down)."""
    sk = load_skill() if sk is None else sk
    k = size_ratio(pot, sk)
    after = [(np.asarray(c0, float), pot.R + 0.003, pot.height + 0.003)] + lid_cyls(lid, spot, lid.zu_table())
    out = None
    for a in ([az] if az is not None else azimuths(c0)):
        out = _plan_part('off', kin, q0, limits, lid, pot, a, c0, lid.zu_seated(pot), spot,
                         lid.zu_table() - SET_PRESS, sk, k, after)
        if out['ok']:
            break
    if out['ok']:
        cv = np.array([np.cos(np.radians(out['az_deg'])), np.sin(np.radians(out['az_deg']))])
        out['lid_held'] = (np.array(out['grasp_tcp'][:2]) + cv * lid.knob_r).tolist()
        out['lid_set'] = (np.array(out['end_tcp'][:2]) + cv * lid.knob_r).tolist()
        out['size_ratio'] = round(k, 3)
    return out


def plan_on(kin, q0, lid, pot, lid_xy, seat_xy, sk=None, limits=None, az=None):
    """Lid on: from the table at lid_xy (the lid's centre) onto the pot at seat_xy (where the lid's centre goes).
    az: the closing azimuth (the off plan's, to put the lid back the way it was taken off); None tries several."""
    sk = load_skill() if sk is None else sk
    k = size_ratio(pot, sk)
    after = lid_cyls(lid, seat_xy, lid.zu_seated(pot))
    out = None
    for a in ([az] if az is not None else azimuths(seat_xy)):
        out = _plan_part('on', kin, q0, limits, lid, pot, a, lid_xy, lid.zu_table(), seat_xy, lid.zu_seated(pot),
                         sk, k, after)
        if out['ok']:
            break
    out['size_ratio'] = round(k, 3)
    return out


def plan_lid(kin, q0, lid, pot, c0, sk=None, limits=None, spot_ok=None):
    """The whole task planned ahead: the lid off to a spot beside the pot (the video's distance, in the first
    direction of aside_spots that is free (spot_ok(xy) -> None or a reason), within reach, clear of the folded arm
    and planned through), then back on from there, put back where it was taken off. Returns dict(ok, reason, spot,
    side, off, on, tried)."""
    sk = load_skill() if sk is None else sk
    tried = []
    last = None
    for side, spot in aside_spots(c0, pot.diameter, sk):
        why = None
        r = float(np.hypot(*spot))
        if not REACH[0] < r < REACH[1]:
            why = f'{r * 100:.0f} cm from the base'
        elif not rest_clear(kin, q0, spot, lid.R, lid.knob_top(lid.zu_table())):
            why = 'where the arm rests'
        elif spot_ok is not None:
            why = spot_ok(spot)
        if why is None:
            off = plan_off(kin, q0, lid, pot, c0, spot, sk, limits)
            if not off['ok']:
                why, last = f'off: {off["reason"]}', off
            else:
                on = plan_on(kin, q0, lid, pot, off['lid_set'], off['lid_held'], sk, limits,
                             az=np.radians(off['az_deg']))
                if not on['ok']:
                    why, last = f'on: {on["reason"]}', on
                else:
                    tried.append(dict(side=side, spot=np.round(spot, 4).tolist(), ok=True))
                    return dict(ok=True, reason=None, side=side, spot=spot.tolist(), off=off, on=on, tried=tried)
        tried.append(dict(side=side, spot=np.round(spot, 4).tolist(), ok=False, why=why))
    reason = 'no place beside the pot to set the lid down: ' + '; '.join(f'{t["side"]}: {t["why"]}' for t in tried)
    return dict(ok=False, reason=reason, tried=tried, last=last)


def replan_descent(kin, q_now, lid, pot, on_plan, shift_u=0.0, shift_v=0.0, sk=None, limits=None, q_rest=None):
    """From the hover pose above the pot: the descent, release and return again, with the seat moved by shift_u
    away from the robot (along the line from the base through the pot) and shift_v to the robot's left, in metres.
    For a correction typed in at the pause above the pot."""
    sk = load_skill() if sk is None else sk
    seat = np.asarray(on_plan['place'], float)[:2]
    az_p = float(np.arctan2(seat[1], seat[0]))
    u, v = np.array([np.cos(az_p), np.sin(az_p), 0]), np.array([-np.sin(az_p), np.cos(az_p), 0])
    d = u * shift_u + v * shift_v
    R = np.array(on_plan['R'])
    az = np.radians(on_plan['az_deg'])
    cv = np.array([np.cos(az), np.sin(az)])
    p_hover, p_end = np.array(on_plan['hover_tcp']) + d, np.array(on_plan['end_tcp']) + d
    q_rest = np.asarray(on_plan['segments'][0][1][0] if q_rest is None else q_rest, float)
    rb = _robot(kin, np.asarray(q_now, float), limits)
    w = line(rb, p_hover, R, 1.0, VERT)
    rb.hold(0.3)
    rb.cut('shift')
    v_d = sk['final_descent_speed_mps'] * size_ratio(pot, sk)
    w = max(w, line(rb, p_end + [0, 0, SEAT_ABOVE], R, max(0.5, (p_hover[2] - p_end[2]) / v_d), VERT))
    rb.hold(0.3)
    rb.cut('descend')
    need = lid.knob_top(pot.height) + 0.005 - (p_end[2] - PAD_HALF_H)
    w = max(w, release(rb, kin, R, cv, on_plan['gap_open_mm'] / 1000, need, lid.knob_diameter))
    rb.cut('release')
    go_back(rb, kin, q_rest, kin.cloud_world(q_rest)[:, 2].min() < 0.06)
    rb.cut('return')
    segs = rb.segments()
    Q = np.vstack([q for _, q in segs])
    vmax = float(np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max() / 0.01))
    why = (f'the arm cannot follow the path closely ({w * 1000:.0f} mm off)' if w >= 0.004 else
           f'a joint would move at {vmax:.0f} deg/s' if vmax > 120 else None)
    return dict(ok=why is None, why=why, worst_mm=round(w * 1000, 1), max_joint_speed_deg_s=round(vmax),
                segments=segs)
