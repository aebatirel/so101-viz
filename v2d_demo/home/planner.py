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
from sim.control import Robot, min_jerk, topdown_R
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


class KinRobot(Robot):
    """The simulation's controller (move_joints, move_line, follow ...) with the physics replaced by recording:
    each control tick appends the commanded joint angles to the plan."""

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

    def tick(self, q_arm_des, jaw_des):
        self.q_des[:N_ARM], self.q_des[5] = q_arm_des, jaw_des
        self.d.qpos[:6] = self.q_des
        self.t += self.ctrl_dt
        self.traj.append(self.q_des.copy())
        for h in self.hooks:
            h(self)

    def gap_now(self):
        return float(np.interp(self.q_des[5], self.jaw_q, self.jaw_gap))

    def cut(self, name):
        self.marks.append((name, len(self.traj) - 1))

    def segments(self):
        out, i0 = [], 0
        for name, i1 in self.marks:
            out.append((name, np.array(self.traj[i0:i1 + 1])))
            i0 = i1
        return out


def track(rb, p_fn, R_fn, T, w0, w1=None, jaw_fn=None, span=(0.0, 1.0)):
    """Robot.follow with the IK's orientation weight ramped from w0 to w1 over the motion: changing the weight
    between motions makes the IK re-solve abruptly (a joint jump); ramping it keeps the joints smooth. The ramp runs
    over the part `span` of the motion."""
    w1 = w0 if w1 is None else w1
    n = max(1, int(round(T / rb.ctrl_dt)))
    q = rb.q_des.copy()
    worst = 0.0
    for i in range(1, n + 1):
        u = i / n
        r = min_jerk(float(np.clip((u - span[0]) / (span[1] - span[0]), 0, 1)))
        q, ep, _ = rb.ik(p_fn(u), R_fn(u), q, w_rot=w0 + (w1 - w0) * r)
        worst = max(worst, ep)
        rb.tick(q[:N_ARM].copy(), rb.q_des[5] if jaw_fn is None else jaw_fn(u))
    return worst


def line(rb, p1, R, T, w0, w1=None, span=(0.0, 1.0)):
    p0, _ = rb.fk(rb.q_des)
    return track(rb, lambda u: p0 + min_jerk(u) * (np.asarray(p1) - p0), lambda u: R, T, w0, w1, span=span)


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
