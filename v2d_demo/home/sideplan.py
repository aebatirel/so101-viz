"""Plate into a dish rack whose dividers point at the robot (rack.json "slots": "along"): the side pinch.

The owner's toy plate has a rim that is a thin sheet (~2 mm) overhanging the dish's body by ~17 mm, hollow
underneath. Clamping the rim from above (plateplan.py) squeezed the plate out sideways three times (Dec 12 2026),
so this grip takes the sheet itself, the way a hand picks a plate off the table: one jaw under it, one on top.

  approach  down in front of the plate's near edge (on the robot's side), the fingers pointing away from the robot
            and tilted PHI_GRASP below level, the fixed jaw underneath, the jaws open
  grasp     straight out until the fixed jaw is S_IN under the rim (UNDER below the rim's underside, a few mm over
            the table), then the moving jaw closes onto the rim's top, to 0 % (past the model's closed angle: the
            jaws only touch at ~1.7 %, a 2 mm sheet stops them at ~3 %)
  turn_up   straight up until the plate (swung down to lie along the jaws) is clear of the table at any roll, then
            roll the wrist a quarter turn, the fingers to PHI_CARRY below level, rising to the carry height and
            moving in to the slot's distance: the plate stands edge-on, in the vertical plane through the hand. A
            5-joint arm can only stand a plate held by its rim sheet edge-on to its base, hence the dividers
            pointing at the base.
  carry     round the base at that height to above the slot, the plate's lowest point over the rack's top
  hover     down until the plate's lowest point is just over the rack's walls
  insert    straight down between two dividers, to SEAT_LOW over the floor (it drops the last few mm when let go)
  release   open, the fixed jaw off the sheet, back along the fingers off the rim, up
  return    back towards the base, off the rack, and to rest

The plate in the hand: once lifted it lies along the jaw faces (its weight and the squeeze turn it there), its
centre on the finger axis. Positions in metres, robot frame (x forward from the pan axis, y left, z up from the
table). Nothing here moves hardware.
"""
import numpy as np
import mujoco

from sim.control import min_jerk, topdown_R
from sim.scene import PAD_HALF_H

from .planner import A_LINE, FLOW, FLOW_CORNER, line, line_profile, speed_profile, track, unfold
from .pourplan import UNFOLD_W
from .plateplan import (SEAT_ABOVE, SOFT, TABLE_CLEAR, V_LINE, W_JOINT, _ik, _robot, load_skill, real_limits,  # noqa
                        rot, upright_R)
from .rig import JAW_RANGE, N_ARM

PHI_GRASP = np.radians([20, 25, 30, 35, 40])    # fingers below level at the grasp: the first that plans. Level is out of
                                        # reach at table height; 20-30 deg keeps the jaws 2-4 mm over the table
S_IN = 0.013             # the fixed jaw's tip this far in under the rim (past its edge, along the fingers); the
                         # body starts at the overhang (17 mm): 4 mm to spare. Was 10; the owner (2026-12-13): "grab
                         # it a bit closer to the inside". 14 fits only plates far out (the jaw meets the table)
UNDER = 0.0012           # the fixed jaw's highest point under the rim this far below the rim's underside: a bit
                         # high is harmless (it lifts the rim's edge), too low drags the jaw on the table
BACK = 0.040             # the hand comes down this far in front of the grasp (towards the robot) ...
DROP = 0.025             # ... from this far above it, then slides out
GAP_APPROACH = 0.022     # model jaw gap while sliding in: the moving jaw clears the rim's top by a few mm
PINCH_PAST = 0.069       # gripper target for the pinch: this fraction of the jaw's closed..open span past closed. On
                         # the owner's arm (readings 5.78 % closed, 89.31 % open) it is LeRobot 0 %, the target used
                         # until 2026-12-13; written as LeRobot 0 % it opened the jaw on an arm whose gripper reads
                         # the other way round (open < closed), as some simulated ones do
V_SLIDE = 0.012          # m/s, sliding in under the rim (full speed; the executor scales it)
T_CLOSE = 1.2
LIFT_CLEAR = 0.020       # before the roll: the plate's centre this much more than its radius over the table
PHI_CARRY = np.radians([40, 30, 50])    # fingers below level with the plate edge-on (it turns in its own plane)
CARRY_CLEAR = 0.032      # the plate's lowest point over the rack's top while carried. Pinched by the rim and edge-on,
                         # the plate may swing in the jaws until it hangs under the pinch: ~17 mm lower than planned
                         # (carried at 40 deg); this keeps it ~15 mm over the rack even then
RIM_AT = 0.0             # the rim's sheet (the standing plate's lowest part) this far across from the slot's centre
                         # line, towards the dish's body. Until 2026-12-13 the plate's mid-thickness went there,
                         # which put the rim (6.5 mm off it) at the edge of the owner's 14 mm slot: a few mm of error
                         # and the rim came down on a divider's top (in the simulation, 3 of 4 lifted plates). The
                         # dish's body (15 mm deep) cannot follow the rim between the dividers anyway: let go, the
                         # plate leans back onto the next divider
HOVER_CLEAR = 0.025      # ... over the rack's walls at the hover (as much again)
SEAT_LOW = -0.004       # let go with the plate's lowest point this far over the rack's floor (rack.json's floor, a guess
                         # in the arch section): 4 mm past it, so the plate touches down even if the floor is lower
                         # than that guess (the pinch gives). Was +8 mm: run 6's phone video showed the plate let go
                         # above the floor, then falling flat; the owner: "bring it down further so it enters the slot"
RELEASE_GAP = 0.020
SIDE_OFF = 0.0025        # after opening, the fixed jaw moves this far off the sheet
BACK_OFF = S_IN + 0.012  # then slides back along the fingers this far (off the rim)
RISE = 0.04
T_TURN = 3.5
VERT_W = 0.5             # IK orientation weight on the paths
MAX_SKEW = np.radians(5)   # the plate's face off the dividers' line at most (was 4; raised for a 4.1 deg plan on 2026-12-13)
TCP_S = np.array([-0.009, 0.0, -0.0875])     # the tcp site in the gripper frame (on the fixed jaw's face)
# feeling for the table (2026-12-13): the fixed jaw's tip comes down onto the table in front of the plate, so the
# slide under the rim (UNDER below it, 1.5-4 mm over the table) starts at the table's real height, not the one the
# camera calibration believes (a few mm off; the lid's first real run closed ~1 cm above its knob)
V_DROP = 0.020           # m/s, coming down in front of the plate
V_TOUCH = 0.012          # m/s, the creep onto the table (full speed; the executor scales it)
TOUCH_ABOVE = 0.006      # ... from this far above where the touch should be
PROBE_DEPTH = 0.008      # ... and on down at most this much below it


# ------------------------------------------------------------------------------------------------ geometry
def pinch_R(az, phi, roll=0.0):
    """Fingers pointing away from the base at azimuth az, phi below level; roll 0: the closing axis (fixed ->
    moving jaw) up, the fixed jaw underneath; rolled about the fingers by `roll`."""
    return upright_R(az, np.pi / 2 - phi) @ rot([0, 0, 1], roll)


def jaw_q_for_pct(jm, pct):
    u = (pct - jm.grip_closed) / (jm.grip_open - jm.grip_closed)
    return JAW_RANGE[0] + u * (JAW_RANGE[1] - JAW_RANGE[0])


def pinch_q():
    """The model jaw angle the pinch squeezes towards (past closed; the sheet stops the jaw before it)."""
    return JAW_RANGE[0] - PINCH_PAST * (JAW_RANGE[1] - JAW_RANGE[0])


_JAW_CACHE = {}


def jaw_points(kin, gap):
    """Mesh vertices of the static gripper (fixed jaw) and of the moving jaw at `gap`, relative to the TCP in the
    gripper's axes."""
    key = round(gap, 4)
    if key not in _JAW_CACHE:
        m, d = kin.m, kin.d
        d.qpos[:6] = 0.0
        d.qpos[5] = kin.q_for_gap(gap)
        mujoco.mj_kinematics(m, d)
        g6 = m.body('gripper').id
        Rg, pg = d.xmat[g6].reshape(3, 3), d.xpos[g6]
        out = []
        for name in ('gripper', 'moving_jaw_so101_v1'):
            b = m.body(name).id
            pts = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    pw = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                    pts.append((pw - pg) @ Rg - TCP_S)
            out.append(np.vstack(pts))
        _JAW_CACHE[key] = tuple(out)
    return _JAW_CACHE[key]


def edge_ahead(ps=None):
    """How far ahead of the TCP (along the fingers) the rim's edge is once held."""
    return PAD_HALF_H - S_IN


def plate_local(ps):
    """The held plate in the gripper's axes relative to the TCP: (the centre of its mid-thickness plane, points on
    its outline: the rim's edge, the top of the body, the foot). The rim's underside lies on the fixed jaw's face,
    the body on that side of it; the centre on the finger axis."""
    zc = -(edge_ahead(ps) + ps.R)
    centre = np.array([ps.sheet - ps.height / 2, 0.0, zc])
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts = []
    for x, r in ((ps.sheet / 2, ps.R), (0.0, ps.R - ps.overhang), (ps.sheet - ps.height, ps.foot_diameter / 2)):
        pts.append(np.c_[np.full_like(t, x), r * np.cos(t), zc + r * np.sin(t)])
    return centre, np.vstack(pts)


def grasp_tcp(kin, ps, c, phi):
    """The TCP for the pinch: tips S_IN past the rim's edge along the fingers, the fixed jaw's highest point under
    the rim UNDER below its underside. Also the orientation, the azimuth and the radial unit vector."""
    c = np.r_[np.asarray(c, float)[:2], 0.0]
    az = float(np.arctan2(c[1], c[0]))
    u = np.array([np.cos(az), np.sin(az), 0.0])
    R = pinch_R(az, phi)
    f = -R[:, 2]
    p = c - ps.R * u + f * (S_IN - PAD_HALF_H)
    p[2] = 0.0
    F, _ = jaw_points(kin, GAP_APPROACH)
    W = p + F @ R.T
    rho = np.hypot(W[:, 0] - c[0], W[:, 1] - c[1])
    band = (rho < ps.R) & (rho > ps.R - ps.overhang)
    p[2] = (ps.height - ps.sheet) - UNDER - W[band, 2].max()
    return p, R, az, u


def jaw_margins(kin, ps, c, p, R, gap):
    """Clearances (m) of the jaws at TCP p, orientation R, jaws at `gap`, against the lying plate and the table:
    table (lowest point), under_rim (the fixed jaw below the rim's underside where it is under the rim), body (the
    fixed jaw outside the dish's body), over_rim (the moving jaw above the rim's top)."""
    F, M = jaw_points(kin, gap)
    F, M = p + F @ R.T, p + M @ R.T
    rho = lambda P: np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
    rF, rM = rho(F), rho(M)
    z_u = ps.height - ps.sheet
    out = dict(table=float(min(F[:, 2].min(), M[:, 2].min())))
    under = (rF < ps.R + 0.001) & (F[:, 2] < ps.height + 0.003)
    out['under_rim'] = float(z_u - F[under, 2].max()) if under.any() else 1.0
    low = F[:, 2] < z_u
    r_body = ps.foot_diameter / 2 + (ps.R - ps.overhang - ps.foot_diameter / 2) * np.clip(F[low, 2] / z_u, 0, 1)
    out['body'] = float((rF[low] - r_body).min()) if low.any() else 1.0
    over = rM < ps.R + 0.002
    out['over_rim'] = float(M[over, 2].min() - ps.height) if over.any() else 1.0
    return out


def slot_frame(rs):
    """The slot's line: a point on it at the floor (where the plate's centre goes along it) and its unit vectors:
    s along the dividers (away from the robot), n across (to the robot's left)."""
    th = rs.axis_az()
    s = np.array([np.cos(th), np.sin(th), 0.0])
    n = np.array([-np.sin(th), np.cos(th), 0.0])
    return np.r_[rs.slot, rs.floor], s, n


# ------------------------------------------------------------------------------------------------ IK helpers
def _seeds(az, roll, jaw):
    """IK starts for the hand at azimuth az (the pan joint turns the other way: q0 = -az)."""
    return [np.r_[-az, a, b, c, roll, jaw] for a, b, c in ((-0.3, 0.6, 1.2), (0.0, 0.3, 1.4), (-0.6, 1.0, 1.0),
                                                           (0.2, -0.1, 1.6), (-0.5, 0.9, 0.4), (-0.8, 0.8, 0.8),
                                                           (0.3, 1.2, -0.3), (-0.4, 0.5, 0.8))]


def hand_for(C, a, phi, roll, loc):
    R = pinch_R(a, phi, roll)
    return C - R @ loc, R


def solve_az(rb, C, a0, phi, roll, loc, jaw, warm=None, span=np.radians(8)):
    """The hand azimuth (near a0) at which the arm holds the plate's centre at C with the fingers phi below level,
    rolled `roll`: the TCP sits off the arm's plane, so the plate's plane turns a little with it. Returns
    (a, q, position error, rotation error)."""
    best = None
    q_prev = warm
    for a in a0 + np.arange(-span, span + 1e-9, np.radians(0.5)):
        p, R = hand_for(C, a, phi, roll, loc)
        az_p = float(np.arctan2(p[1], p[0]))
        seeds = ([q_prev] if q_prev is not None else []) + (_seeds(az_p, roll, jaw) if best is None or best[2] > 0.01
                                                             else [])
        q, ep, er = _ik(rb, p, R, seeds, iters=200)
        q_prev = q
        if best is None or ep + 0.02 * er < best[2] + 0.02 * best[3]:
            best = (float(a), q, ep, er)
    a = best[0]
    for da in np.radians([-0.25, 0.25, -0.1, 0.1]):              # refine
        p, R = hand_for(C, a + da, phi, roll, loc)
        q, ep, er = _ik(rb, p, R, [best[1]], iters=200)
        if ep + 0.02 * er < best[2] + 0.02 * best[3]:
            best = (float(a + da), q, ep, er)
    return best


def plate_world(p, R, pts):
    return p + pts @ R.T


UP_DEG = (0.0, -80.0, -10.0, 70.0)    # pan, lift, elbow, wrist flex (LeRobot degrees): the gripper ~29 cm up over
                                       # the base, the way in and out of a folded rest (as pose_shots.py)


def up_pose(jm, q0):
    """UP_DEG as model angles (the owner's LeRobot degrees are the model's: joint_map.json is the identity), the wrist
    roll and the jaw as in q0. (Until 2026-12-13 UP_DEG went through jm as LeRobot degrees: the same on the owner's
    arm, but on an arm whose readings count the other way it pointed the arm down through the table; the simulated
    rig's hidden joint maps do.)"""
    q = np.asarray(q0, float).copy()
    q[:len(UP_DEG)] = np.radians(UP_DEG)
    return q


def _via_up(rb, jm, q0, jaw=None):
    q_up = up_pose(jm, q0)
    rb.move_joints(q_up, max(1.5, float(np.abs(q_up[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT),
                   jaw=rb.q_des[5] if jaw is None else jaw)


def home(rb, kin, jm, q0, fl=0.0, q_fold=None):
    """Back to the rest pose q0: by way of UP into a folded rest; through q_fold if given (the pose just off the arm's
    own shoulder, planner.unfold), from which the last few degrees into the rest go slowly."""
    if kin.cloud_world(q0)[:, 2].min() < 0.06:
        _via_up(rb, jm, q0)
        rb.flow(fl)
    if q_fold is not None:
        rb.move_joints(q_fold, max(2.0, float(np.abs(q_fold[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
        rb.flow(0.3 if fl else 0.0)
        rb.move_joints(q0, max(0.8, float(np.abs(q0[:N_ARM] - q_fold[:N_ARM]).max()) / UNFOLD_W), jaw=q0[5])
    else:
        rb.move_joints(q0, max(2.0, float(np.abs(q0[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])


def descend_release_return(rb, kin, jm, ps, rs, q0, sk, side, C_from, a_from, C_hover, C_seat, q_open, flow=False,
                           pause=True, q_fold=None):
    """From the plate held at C_from (hand azimuth a_from): to the hover, down into the slot, let go, back off the
    rim, up, back to rest. Cuts 'hover' (or 'shift'), 'insert', 'release', 'return'. Returns (dict of worst IK
    errors, q_hover, a_hover, a_seat) or raises ValueError (out of reach). flow: the moves run into one another
    except where the plate is let go; pause: the arm stops at the hover (plate.py asks there). q_fold: the last pose
    before a folded rest (planner.unfold), approached first and left slowly into the rest."""
    fl = FLOW if flow else 0.0
    phi, roll = side['phi_c'], side['roll']
    loc = np.array(side['loc'])
    jaw = rb.q_des[5]
    a_h, q_h, e_h, r_h = solve_az(rb, C_hover, a_from, phi, roll, loc, jaw, warm=rb.q_des.copy())
    a_s, q_s, e_s, r_s = solve_az(rb, C_seat, a_h, phi, roll, loc, jaw, warm=q_h)
    if max(e_h, e_s) > 0.0015 or max(r_h, r_s) > np.radians(1.5):
        raise ValueError(f'the arm cannot hold the plate edge-on over the slot ({max(e_h, e_s) * 1000:.0f} mm off)')
    errs = {}

    def move_plate(C0, C1, a0, a1, T):
        return track(rb, lambda s: hand_for(C0 + min_jerk(s) * (C1 - C0), a0 + min_jerk(s) * (a1 - a0), phi, roll,
                                            loc)[0],
                     lambda s: pinch_R(a0 + min_jerk(s) * (a1 - a0), phi, roll), T, VERT_W)
    errs['hover'] = move_plate(C_from, C_hover, a_from, a_h, max(1.5, float(np.linalg.norm(C_hover - C_from)) / 0.04))
    if pause or not flow:
        rb.hold(0.5)
    else:                                                 # on down into the slot without stopping
        rb.flow(0.5)
    rb.cut(side.get('first_cut', 'hover'))
    q_hover = rb.q_des.copy()
    v_desc = sk['final_descent_speed_mps'] / 2
    errs['insert'] = move_plate(C_hover, C_seat, a_h, a_s, max(1.0, (C_hover[2] - C_seat[2]) / v_desc))
    rb.hold(sk['release_wait_s'] * 2)
    rb.cut('insert')
    # release: open, the fixed jaw off the sheet, back along the fingers, up
    rb.move_joints(rb.q_des, 0.6, jaw=kin.q_for_gap(RELEASE_GAP))
    rb.hold(0.2)
    p_now, R_now = rb.fk(rb.q_des)
    x_g, f = R_now[:, 0], -R_now[:, 2]
    p1 = p_now - x_g * SIDE_OFF
    w = line(rb, p1, R_now, 0.6, VERT_W)
    rb.flow(fl)
    w = max(w, line(rb, p1 - f * BACK_OFF, R_now, max(1.0, BACK_OFF / V_LINE), VERT_W))
    errs['release'] = w
    p_up = rb.fk(rb.q_des)[0] + [0, 0, RISE]
    q_up, e_up, _ = _ik(rb, p_up, R_now, [rb.q_des.copy()], w=SOFT)
    rb.flow(fl)
    rb.move_joints(q_up, max(1.0, float(np.abs(q_up[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))
    errs['rise'] = e_up
    rb.cut('release')
    # return: straight back towards the base at this height until the hand is off the rack, then to rest
    p, R = rb.fk(rb.q_des)
    az = float(np.arctan2(p[1], p[0]))
    r_now = float(np.hypot(*p[:2]))
    for r_to in np.arange(r_now - 0.02, 0.10, -0.01):
        q_t, e_t, _ = _ik(rb, np.r_[r_to * np.cos(az), r_to * np.sin(az), p[2]], R, [rb.q_des.copy()], w=SOFT)
        if not rs.inside(kin.cloud_world(q_t)[:, :2], 0.02).any():
            break
    rb.flow(fl)
    rb.move_joints(q_t, max(1.0, float(np.abs(q_t[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))
    rb.flow(fl)
    home(rb, kin, jm, q0, fl, q_fold)
    rb.cut('return')
    return errs, q_hover, a_h, a_s


# ------------------------------------------------------------------------------------------------ the plan
def plan_side(kin, jm, q0, ps, c, rs, sk=None, robot_id='my_follower', limits=None, flow=True, pause=True):
    """As plateplan.plan_plate, for the side pinch and a rack whose dividers point at the base. Tries the grasp
    tilts PHI_GRASP in turn and keeps the first plan that passes. flow: the moves run into one another except where
    the arm must be still (the touch on the table, the pinch and its check, the plate settling in the slot, letting
    go); False: each from rest to rest, as until 2026-12-13. pause: stop at the hover (plate.py asks there)."""
    sk = load_skill() if sk is None else sk
    if limits is None and robot_id:
        limits = real_limits(jm, robot_id)
    tried = []
    for phi_g in PHI_GRASP:
        out = _plan_side(kin, jm, np.asarray(q0, float), ps, c, rs, sk, limits, phi_g, flow, pause)
        tried.append(dict(phi_grasp_deg=round(float(np.degrees(phi_g)), 1), ok=out['ok'], reason=out['reason']))
        if out['ok']:
            break
    out['tilts_tried'] = tried
    out['insert_tilt_deg'] = 0.0
    return out


def _plan_side(kin, jm, q0, ps, c, rs, sk, limits, phi_g, flow=True, pause=True):
    rb = _robot(kin, q0, limits)
    fl = FLOW if flow else 0.0
    out = dict(ok=False, reason=None, grip='side', plate=np.asarray(c, float)[:2].tolist(), slot=rs.slot.tolist(),
               phi_grasp_deg=round(float(np.degrees(phi_g)), 1))
    R_ = ps.R
    q_open = kin.q_for_gap(GAP_APPROACH)
    q_pinch = pinch_q()
    out['q_pinch'] = float(q_pinch)
    out['gap_open_mm'] = round(GAP_APPROACH * 1000, 1)
    out['expected_gap_mm'] = round(ps.sheet * 1000, 1)
    c3 = np.r_[np.asarray(c, float)[:2], 0.0]
    loc, pts = plate_local(ps)
    out['loc'] = loc.tolist()

    # ---------- the grasp ----------
    p_g, Rg, az, u = grasp_tcp(kin, ps, c3, phi_g)
    jm_ = jaw_margins(kin, ps, c3, p_g, Rg, GAP_APPROACH)
    out['jaw_margins_mm'] = {k: round(v * 1000, 1) for k, v in jm_.items()}
    if jm_['table'] < 0.0015 or jm_['body'] < 0.003 or jm_['over_rim'] < 0.0015 or jm_['under_rim'] < 0.0005:
        out['reason'] = (f'the jaws do not fit under the rim at {np.degrees(phi_g):.0f} deg '
                         f'(mm: {out["jaw_margins_mm"]})')
        return out
    p_down = p_g - u * BACK
    p_pre = p_down + [0, 0, DROP]
    seeds = _seeds(az, 0.0, q_open)
    q_g, e_g, r_g = _ik(rb, p_g, Rg, seeds)
    q_dn, e_dn, r_dn = _ik(rb, p_down, Rg, [q_g] + seeds)
    q_pre, e_pre, r_pre = _ik(rb, p_pre, Rg, [q_dn] + seeds)
    errs = dict(grasp=e_g, slid_back=e_dn, above=e_pre)
    if max(errs.values()) > 0.002 or max(r_g, r_dn, r_pre) > np.radians(2):
        out['reason'] = (f'unreachable: the hand cannot reach under the plate\'s near rim at '
                         f'{np.degrees(phi_g):.0f} deg (misses by {max(errs.values()) * 1000:.0f} mm); '
                         f'move the plate further out (it worked with its centre 30-35 cm from the base)')
        out['ik_err_mm'] = {k: round(v * 1000, 1) for k, v in errs.items()}
        return out
    out['grasp'] = dict(tcp=p_g.tolist(), azimuth_deg=round(np.degrees(az), 1),
                        lowest_arm_mm=round(float(kin.cloud_world(np.r_[q_g[:5], q_open])[:, 2].min()) * 1000, 1))

    # ---------- the slot: roll and finger tilt with the least skew ----------
    S, s_u, s_n = slot_frame(rs)
    C_seat = S + [0, 0, SEAT_LOW + R_]
    C_hover = S + [0, 0, max(rs.wall_top, rs.fin_top) + HOVER_CLEAR + R_]
    z_carry = rs.top + CARRY_CLEAR + R_
    C_carry = np.r_[S[:2], z_carry]
    a_slot = float(np.arctan2(s_u[1], s_u[0]))
    best = None
    for phi_c in PHI_CARRY:
        rolls = (np.pi / 2, -np.pi / 2) if rs.side_roll_deg is None else (float(np.radians(rs.side_roll_deg)),)
        for roll in rolls:
            a_c, q_c, e_c, r_c = solve_az(rb, C_carry, a_slot, phi_c, roll, loc, q_pinch)
            a_s, q_s, e_s, r_s = solve_az(rb, C_seat, a_c, phi_c, roll, loc, q_pinch, warm=q_c)
            if max(e_c, e_s) > 0.0015 or max(r_c, r_s) > np.radians(1.5):
                continue
            n_pl = pinch_R(a_s, phi_c, roll)[:, 0]
            skew = float(np.arcsin(min(1.0, abs(n_pl @ s_u))))
            if best is None or skew < best['skew'] - np.radians(0.3):
                best = dict(phi_c=phi_c, roll=roll, a_c=a_c, q_c=q_c, a_s=a_s, skew=skew)
        if best is not None and best['skew'] <= MAX_SKEW:
            break
    if best is None:
        out['reason'] = 'unreachable: the arm cannot hold the plate edge-on over the slot (move the rack closer)'
        return out
    out['skew_deg'] = round(float(np.degrees(best['skew'])), 2)
    if best['skew'] > MAX_SKEW:
        out['reason'] = (f'the plate would stand {np.degrees(best["skew"]):.1f} deg across the slot: turn the rack '
                         f'so that its dividers point at the base, or use another slot')
        return out
    phi_c, roll = best['phi_c'], best['roll']
    rim = float(pinch_R(best['a_s'], phi_c, roll) @ np.array([ps.sheet / 2 - loc[0], 0.0, 0.0]) @ s_n)
    shift = (-np.sign(rim) * RIM_AT - rim) * s_n                # the mid-thickness centre so that the rim is there
    C_seat, C_hover = C_seat + shift, C_hover + shift
    out['rim_across_mm'] = dict(from_mid=round(rim * 1000, 1), shift=round(float(shift @ s_n) * 1000, 1))
    side = dict(phi_c=float(phi_c), roll=float(roll), loc=loc.tolist(), C_hover=C_hover.tolist(),
                C_seat=C_seat.tolist(), a_slot=a_slot)
    out['side'] = side
    out['roll_deg'] = round(float(np.degrees(roll)))
    out['phi_carry_deg'] = round(float(np.degrees(phi_c)))

    # ---------- approach ----------
    low_start = kin.cloud_world(q0)[:, 2].min() < 0.06
    # off the arm's own shoulder first (a folded rest: the owner's has the palm on it), never towards the rack
    clear_of_rack = lambda q: (not rs.inside(kin.cloud_world(q)[:, :2], 0.02).any()
                               and kin.cloud_world(q)[:, 2].min() > 0.005)
    q_free = unfold(rb, q0, ok=clear_of_rack) if low_start else None
    if q_free is not None:
        rb.move_joints(q_free, max(0.8, float(np.abs(q_free[:N_ARM] - q0[:N_ARM]).max()) / UNFOLD_W))
        rb.flow(0.3 if flow else 0.0)
    if low_start:                                     # out of a folded rest: up over the base first, never a low sweep
        _via_up(rb, jm, q0, jaw=q_open)
        rb.flow(fl)
    q_high, e_high, _ = _ik(rb, p_pre + [0, 0, 0.05], Rg, [q_pre] + seeds)
    if e_high < 0.002:                                # above the pre-grasp first, then straight down to it
        rb.move_joints(q_high, max(1.5, float(np.abs(q_high[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT),
                       jaw=q_open)
        rb.flow(fl)
        line(rb, p_pre, Rg, 1.5, VERT_W)
    else:
        rb.move_joints(q_pre, max(1.5, float(np.abs(q_pre[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q_open)
    rb.flow(fl)
    i_desc = i_desc_raw = len(rb.traj) - 1
    # down in front of the plate until the fixed jaw's tip reaches the table (the touch), creeping the last
    # TOUCH_ABOVE; plate.py stops there and shifts the rest of the plan by how much higher or lower that came
    tip = jm_['table']                                # the jaw's tip over the table at the slide's height
    z_touch = p_down[2] - tip
    g_touch = np.r_[p_down[:2], z_touch]
    X, n_steady = speed_profile(p_pre[2] - z_touch, V_DROP, p_pre[2] - z_touch - TOUCH_ABOVE, V_TOUCH, a=A_LINE)
    w_down = line_profile(rb, g_touch, Rg, X, VERT_W)
    rb.cut('approach')
    q_touch = rb.q_des.copy()
    probe = _robot(kin, q_touch, limits)              # ... and on down, if the table is not there yet
    Xp, _ = speed_profile(PROBE_DEPTH, V_TOUCH, 0.0, V_TOUCH, x_stop=0.002, a=A_LINE, v_start=V_TOUCH)
    line_profile(probe, g_touch - [0, 0, PROBE_DEPTH], Rg, Xp, VERT_W)
    probe.cut('probe')

    # ---------- grasp: up off the table to the slide's height, slide in under the rim, close on it ----------
    line(rb, p_down, Rg, 0.5, VERT_W)
    rb.flow(FLOW_CORNER if flow else 0.0)
    w_slide = line(rb, p_g, Rg, max(2.0, BACK / V_SLIDE), 1.0)
    rb.flow(FLOW_CORNER if flow else 0.0)
    j0 = rb.q_des[5]
    w_close = track(rb, lambda s: p_g, lambda s: Rg, T_CLOSE, 1.0, jaw_fn=lambda s: j0 + min_jerk(s) * (q_pinch - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- turn up: lift clear, then roll edge-on while rising and moving in ----------
    C_rel = Rg @ loc
    z_lift = max(p_g[2] + 0.02, R_ + LIFT_CLEAR - C_rel[2])          # the plate's centre R + LIFT_CLEAR up
    p_lift = np.r_[p_g[:2], z_lift]
    w_lift = line(rb, p_lift, Rg, max(1.5, (z_lift - p_g[2]) / 0.03), 1.0)
    i_lifted = len(rb.traj) - 1
    rb.flow(FLOW_CORNER if flow else 0.0)             # the plate clear of the table before it rolls
    C_lift = p_lift + C_rel
    r_seat = float(np.hypot(*C_seat[:2]))
    az_c = float(np.arctan2(C_lift[1], C_lift[0]))
    C_up = np.r_[r_seat * np.cos(az_c), r_seat * np.sin(az_c), z_carry]
    a_up, q_up, e_up, r_up = solve_az(rb, C_up, az_c, phi_c, roll, loc, q_pinch, warm=rb.q_des.copy())
    if e_up > 0.0015 or r_up > np.radians(1.5):
        out['reason'] = f'cannot stand the plate up over where it was picked ({e_up * 1000:.0f} mm off)'
        return out

    def turn_pose(s):
        k = min_jerk(s)
        a, ph, ro = az + k * (a_up - az), phi_g + k * (phi_c - phi_g), k * roll
        return hand_for(C_lift + k * (C_up - C_lift), a, ph, ro, loc)
    w_turn = track(rb, lambda s: turn_pose(s)[0], lambda s: turn_pose(s)[1], T_TURN, VERT_W)
    rb.flow(fl)
    rb.cut('turn_up')

    # ---------- carry: round the base at the carry height to above the slot ----------
    t0, t1 = float(np.arctan2(C_up[1], C_up[0])), float(np.arctan2(C_carry[1], C_carry[0]))
    r0, r1 = r_seat, float(np.hypot(*C_carry[:2]))

    def carry_pose(s):
        k = min_jerk(s)
        t, r = t0 + k * (t1 - t0), r0 + k * (r1 - r0)
        return hand_for(np.r_[r * np.cos(t), r * np.sin(t), z_carry], a_up + k * (best['a_c'] - a_up), phi_c, roll,
                        loc)
    arc = abs(t1 - t0) * r_seat
    w_carry = track(rb, lambda s: carry_pose(s)[0], lambda s: carry_pose(s)[1], max(2.0, arc / 0.06), VERT_W)
    rb.flow(fl)
    rb.cut('carry')

    # ---------- hover, insert, release, return ----------
    try:
        errs2, q_hover, a_h, a_s = descend_release_return(rb, kin, jm, ps, rs, q0, sk, side, C_carry, best['a_c'],
                                                          C_hover, C_seat, q_open, flow, pause, q_free)
    except ValueError as e:
        out['reason'] = str(e)
        return out
    side.update(a_hover=a_h, a_seat=a_s, flow=bool(flow), q_fold=None if q_free is None else q_free.tolist())
    segs = rb.segments()
    i_desc, i_lifted = rb.new_index(i_desc), rb.new_index(i_lifted)

    # ---------- if the jaws miss the rim: open, slide back out, up, home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, p_down, Rg, max(1.5, BACK / V_SLIDE * 0.6), 1.0)
    ab.flow(FLOW_CORNER if flow else 0.0)
    line(ab, p_pre, Rg, 1.0, VERT_W)
    ab.flow(fl)
    line(ab, p_pre + [0, 0, 0.05], Rg, 1.5, VERT_W)
    ab.flow(fl)
    home(ab, kin, jm, q0, fl, q_free)
    ab.cut('abort')
    # ... and if the jaw lands on something high (the plate's rim, found further in than it is): back up, home
    up = _robot(kin, q_touch, limits)
    line(up, p_pre, Rg, max(1.0, (p_pre[2] - z_touch) / V_DROP), VERT_W)
    up.flow(fl)
    home(up, kin, jm, q0, fl, q_free)
    up.cut('back_off')

    # ---------- checks ----------
    names = [n for n, _ in segs]
    Q = np.vstack([s[1] for s in segs])
    vel = np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max(0) / 0.01)
    low_hand, over_rack, plate_low, plate_over = [], [], [], []
    k0 = 0
    for name, Qs in segs:
        for j, q in enumerate(Qs[::3]):
            k = k0 + 3 * j
            X = kin.cloud_world(q)
            near_rest = np.abs(q[:N_ARM] - q0[:N_ARM]).max() < np.radians(10)
            if (name not in ('approach', 'grasp') or (name == 'approach' and k < i_desc)) and not near_rest \
                    and not (name == 'turn_up' and k < i_lifted):
                low_hand.append((float(X[:, 2].min()), name))
            ins = rs.inside(X[:, :2], 0.005)
            if ins.any():
                over_rack.append((name, float(X[ins, 2].min() - rs.top)))
            if name in ('turn_up', 'carry', 'hover') and not (name == 'turn_up' and k < i_lifted):
                tcp, Rq = rb.fk(q)
                P = plate_world(tcp, Rq, pts)
                plate_low.append(float(P[:, 2].min()))
                inr = rs.inside(P[:, :2], 0.01)
                if inr.any():
                    lim = rs.top if name != 'hover' else max(rs.wall_top, rs.fin_top)
                    plate_over.append((name, float(P[inr, 2].min() - lim)))
        k0 += len(Qs) - 1
    pieces = dict(down=w_down, slide=w_slide, close=w_close, lift=w_lift, turn=w_turn, carry=w_carry, **errs2)
    hand_rack = min([h for _, h in over_rack], default=None)
    pl_over = min([h for _, h in plate_over], default=None)
    out['checks'] = dict(ik_err_mm={k: round(v * 1000, 1) for k, v in {**errs, **pieces}.items()},
                         max_joint_speed_deg_s=vel.round(0).tolist(),
                         min_hand_height_mm=round(min(low_hand)[0] * 1000, 1) if low_hand else None,
                         min_hand_height_in=min(low_hand)[1] if low_hand else None,
                         hand_over_rack_top_mm=None if hand_rack is None else round(hand_rack * 1000, 1),
                         plate_lowest_mm=round(min(plate_low) * 1000, 1) if plate_low else None,
                         plate_over_rack_top_mm=None if pl_over is None else round(pl_over * 1000, 1),
                         jaw_margins_mm=out['jaw_margins_mm'], skew_deg=out['skew_deg'],
                         carry_clearance_mm=round(CARRY_CLEAR * 1000), duration_s=round(len(Q) * 0.01, 1),
                         segments=names)
    p_h, R_h = hand_for(C_hover, a_h, phi_c, roll, loc)
    p_s, _ = hand_for(C_seat, a_s, phi_c, roll, loc)
    out.update(touch=dict(z=float(z_touch), depth=PROBE_DEPTH, watch_from=rb.new_index(i_desc_raw + n_steady),
                          tip_mm=round(tip * 1000, 1)),
               probe=probe.segments()[0][1], back_off=up.segments(), unfold=q_free is not None, flow=bool(flow),
               hover_tcp=p_h.tolist(), seat_tcp=p_s.tolist(), R_insert=R_h.tolist(), q_hover=q_hover.tolist(),
               descent_start=i_desc, tcp_path=np.array([rb.fk(q)[0] for q in Q[::5]]).tolist(), segments=segs,
               abort=ab.segments(), carry_clearance_mm=round(CARRY_CLEAR * 1000), turn_up_out_mm=0)
    worst_near = max(w_down, w_slide, w_close, errs2['insert'])
    if vel.max() > 120:
        out['reason'] = f'a joint would move at {vel.max():.0f} deg/s (an IK jump)'
    elif worst_near > 0.003 or max(w_lift, w_turn, w_carry, errs2['hover'], errs2['release']) > 0.010:
        out['reason'] = (f'the arm cannot follow the path closely (IK error '
                         f'{max(worst_near, w_lift, w_turn, w_carry, errs2["hover"], errs2["release"]) * 1000:.1f} mm)')
    elif low_hand and min(low_hand)[0] < 0.004:
        out['reason'] = (f'part of the gripper would come within {min(low_hand)[0] * 1000:.1f} mm of the table '
                         f'({min(low_hand)[1]})')
    elif plate_low and min(plate_low) < TABLE_CLEAR - 0.003:
        out['reason'] = f'the plate would come within {min(plate_low) * 1000:.0f} mm of the table while turned'
    elif pl_over is not None and pl_over < 0.004:
        out['reason'] = f'the carried plate would pass {pl_over * 1000:.0f} mm over the rack'
    elif hand_rack is not None and hand_rack < 0.005:
        out['reason'] = f'the hand would come down into the rack ({hand_rack * 1000:.0f} mm from its top)'
    else:
        out['ok'] = True
    return out


def replan_side(kin, q_now, ps, plan, rs, shift_u=0.0, shift_v=0.0, sk=None, limits=None, jm=None):
    """From the hover pose: to the slot moved by shift_u along the dividers (away from the robot +) and shift_v
    across (to the robot's left +), in metres, then insert, release, return. For a correction typed at the pause."""
    sk = load_skill() if sk is None else sk
    side = dict(plan['side'])
    _, s_u, s_n = slot_frame(rs)
    d = s_u * shift_u + s_n * shift_v
    C_hover, C_seat = np.array(side['C_hover']) + d, np.array(side['C_seat']) + d
    rb = _robot(kin, np.asarray(q_now, float), limits)
    loc = np.array(side['loc'])
    p, R = rb.fk(rb.q_des)
    C_now = p + R @ loc
    q0_rest = plan['segments'][0][1][0]
    side['first_cut'] = 'shift'
    try:
        q_fold = side.get('q_fold')
        errs, _, _, _ = descend_release_return(rb, kin, jm, ps, rs, q0_rest, sk, side, C_now, side['a_hover'],
                                               C_hover, C_seat, kin.q_for_gap(GAP_APPROACH),
                                               flow=side.get('flow', False), pause=True,
                                               q_fold=None if q_fold is None else np.asarray(q_fold, float))
    except ValueError as e:
        return dict(ok=False, why=str(e), segments=[])
    segs = rb.segments()
    Q = np.vstack([q for _, q in segs])
    vmax = float(np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max() / 0.01))
    w = max(errs.values())
    why = (f'the arm cannot follow the path closely ({w * 1000:.0f} mm off)' if w >= 0.010 else
           f'a joint would move at {vmax:.0f} deg/s' if vmax > 120 else None)
    return dict(ok=why is None, why=why, worst_mm=round(w * 1000, 1), max_joint_speed_deg_s=round(vmax),
                segments=segs)
