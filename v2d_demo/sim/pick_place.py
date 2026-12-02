"""One pick-and-place trial: camera -> cup detection -> grasp plan from the video demo -> Roman's DS carry ->
place in the basket -> scoring.

Only the scoring at the end reads the simulator's object state. Everything the controller uses comes from the
rendered depth image, the calibrated camera pose, the joint encoders and the demo file.
"""
import json
import os
from dataclasses import asdict

import mujoco
import numpy as np

from .control import Robot, min_jerk, roman_ds_path, topdown_R
from .perception import Camera, detect_cup
from .scene import PAD_HALF_H, ROBOT_BOX, CupSpec, SceneSpec, build, look_at_xyaxes

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = np.array([-1.9, -1.75, 0.9, 1.4, 0.0, 0.0])       # folded up to the left, out of the camera's view
CAM_NOMINAL = dict(pos=np.array([0.20, -0.30, 0.52]), target=np.array([0.19, -0.03, 0.0]))
ROI = (0.08, 0.32, -0.22, 0.10)
BASKET_XY, BASKET_WALL_H = (0.02, 0.185), 0.03
PRE_PLACE_CLEAR = 0.02         # cup bottom this far above the basket rim before the final descent
FIXED_CLEAR = 0.006            # fixed-jaw pad face this far outside the detected cup wall
SQUEEZE = 0.004                # jaw target this far inside the detected cup diameter (force-limited servo)
CAL_ERR = dict(pos_mm=1.5, target_mm=2.5)   # residual camera calibration error (1 sigma); target 2.5 mm ~ 0.25 deg
HANDLE_TARGET_AZ = 0.0                                     # place every cup with its handle pointing +x
PLAN_EXTENT = dict(x=(-0.12, 0.40), y=(-0.30, 0.38), z=(-0.03, 0.30))
FAILURES = ('perception', 'unreachable', 'knocked_over', 'grasp_miss', 'dropped', 'tipped', 'outside_basket')


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def cam_R(pos, target):
    xy = look_at_xyaxes(pos, target)
    x, y = xy[:3], xy[3:]
    return np.stack([x, y, np.cross(x, y)], 1)


def load_demo(path=None):
    return json.load(open(path or os.path.join(HERE, 'demo_ep11.json')))


def task_from_demo(demo, time_scale=1.0):
    """What the robot takes from the human video (all in object-relative units or seconds)."""
    return dict(
        grasp_high=demo['grasp']['height_on_cup_over_H'] > 0.6,     # human grasped at the rim -> grasp high
        rim_clearance_over_H=demo['lift']['clearance_over_container_rim_over_H'],  # clear the container rim by this
        place_offset_over_D=demo['place']['offset_xy_over_D'],     # set down centred on the target
        descent_speed=demo['place']['descent_speed_mps_last_5cm'],  # slow final descent
        close_s=demo['phases_s']['close'] * time_scale,
        release_wait_s=demo['phases_s']['release_wait'] * time_scale,
        lower_s_per_m=demo['phases_s']['lower'] / max(demo['lift']['peak_m'], 1e-3),
    )


def sample_scene(rng, conveyor=False, cal_err=None):
    cal_err = cal_err or CAL_ERR
    c = CupSpec(radius=rng.uniform(0.019, 0.026), height=rng.uniform(0.055, 0.07), mass=rng.uniform(0.02, 0.08),
                friction=rng.uniform(0.5, 1.1),
                rgba=tuple(rng.choice([(0.86, 0.80, 0.68, 1), (0.85, 0.2, 0.2, 1), (0.2, 0.6, 0.3, 1),
                                       (0.95, 0.95, 0.95, 1), (0.95, 0.75, 0.2, 1)])))
    r, a = np.sqrt(rng.uniform(0.12 ** 2, 0.21 ** 2)), rng.uniform(np.radians(-40), np.radians(20))
    cam_pos = CAM_NOMINAL['pos'] + rng.normal(0, cal_err['pos_mm'] / 1000, 3)      # true pose != calibrated pose
    cam_tgt = CAM_NOMINAL['target'] + rng.normal(0, cal_err['target_mm'] / 1000, 3)
    s = SceneSpec(cup=c, cup_xy=(r * np.cos(a), r * np.sin(a)), cup_yaw=rng.uniform(-np.pi, np.pi),
                  basket_xy=BASKET_XY, basket_wall_h=BASKET_WALL_H, cam_pos=tuple(cam_pos), cam_target=tuple(cam_tgt), conveyor=conveyor)
    return s


def run_trial(seed, demo=None, recorder=None, s=None, max_retries=2, cal_err=None):
    rng = np.random.default_rng(seed)
    demo = demo or load_demo()
    task = task_from_demo(demo)
    s = s or sample_scene(rng, cal_err=cal_err)
    m, _ = build(s)
    d = mujoco.MjData(m)
    d.qpos[:6] = HOME
    d.ctrl[:6] = HOME
    mujoco.mj_forward(m, d)
    rb = Robot(m, d)
    cup_id = m.body('cup').id
    log = dict(seed=seed, scene=dict(cup=asdict(s.cup), cup_xy=list(s.cup_xy), cup_yaw=s.cup_yaw), events=[])
    truth = lambda: (d.xpos[cup_id].copy(), d.xmat[cup_id].reshape(3, 3).copy())   # scoring only
    if recorder:
        rb.hooks.append(recorder.hook)
        recorder.begin(m, d, rb)
    rb.hold(0.3, jaw=HOME[5])

    cam = Camera(m, 'cam')
    Rcal = cam_R(CAM_NOMINAL['pos'], CAM_NOMINAL['target'])
    result = dict(success=False, failure=None)

    for attempt in range(max_retries + 1):
        # ---------- perceive ----------
        det = None
        for _ in range(2):
            rgb, depth = cam.render(d, rng=rng)
            det = detect_cup(cam.backproject(depth, CAM_NOMINAL['pos'], Rcal), ROI, rng)
            if det:
                break
        if recorder:
            recorder.camera_frame(rgb, det, cam, CAM_NOMINAL['pos'], Rcal)
        if det is None:
            result['failure'] = 'perception'
            break
        c, R_cup, H = det['center'], det['radius'], det['height']
        P0 = cam.backproject(depth, CAM_NOMINAL['pos'], Rcal)
        if attempt == 0:
            first = det
        elif H < 0.8 * first['height'] or abs(R_cup - first['radius']) > 0.3 * first['radius']:
            result['failure'] = 'knocked_over'           # no longer an upright cup of the same size: stop
            break
        handle = det['handle_az']
        if handle is None:                       # not visible: assume it is on the far side from the camera
            handle = float(np.arctan2(*(c - CAM_NOMINAL['pos'][:2])[::-1]))
        tp, _ = truth()
        log['events'].append(dict(t=rb.t, ev='detect', attempt=attempt, center=c.tolist(), radius=R_cup, height=H,
                                  handle_az=det['handle_az'], n=det['n_points'],
                                  err_center_mm=float(np.linalg.norm(c - tp[:2]) * 1000)))

        # ---------- plan the grasp (demo: grasp high on the cup, fingers clear of the handle) ----------
        z_high = H - 0.003 - PAD_HALF_H if task['grasp_high'] else 0.5 * H
        lift_h = s.basket_wall_h + task['rim_clearance_over_H'] * H
        best = None
        z_low = max(0.45 * H, PAD_HALF_H + 0.006)
        heights = (z_high, 0.5 * (z_high + z_low), z_low)[attempt:] or (z_low,)     # a retry grasps lower
        sides = (np.pi / 2, -np.pi / 2) if attempt % 2 == 0 else (-np.pi / 2, np.pi / 2)  # ... and from the other side
        cands = [(z_tcp, o, side) for z_tcp in heights for o in (0, 15, -15, 30, -30, 45, -45) for side in sides]
        # fingers perpendicular to the handle if the wrist roll allows (it stops at +-160 deg); else up to 45 deg off
        for z_tcp, o, side in cands:
            c_az = handle + side + np.radians(o)
            cv = np.array([np.cos(c_az), np.sin(c_az)])
            off = -cv * (R_cup + FIXED_CLEAR)                 # fixed-pad face outside the cup wall
            g = np.r_[c + off, z_tcp]
            pl = place_pose(rb, s, task, c_az, handle, R_cup, z_tcp)
            seed_q = HOME.copy()
            seed_q[:4] = [-np.arctan2(g[1], g[0]), -0.3, 0.6, 1.2]
            qg, eg, rg = rb.ik(g, topdown_R(c_az), seed_q)
            # pre-grasp: fingertips 8 mm above the rim, gripper vertical (a tilted approach catches the rim)
            qpre, ep_, rpre = rb.ik(np.r_[g[:2], H + PAD_HALF_H + 0.008], topdown_R(c_az), qg)
            # the lift point must be reachable with the gripper vertical too
            _, el, rl = rb.ik(g + [0, 0, lift_h], topdown_R(c_az), qg)
            ok = pl['ok'] and max(eg, ep_, el) < 0.003 and max(rg, rl, rpre) < 0.05
            cost = (0 if ok else 10) + abs(qg[4]) + abs(pl['qp'][4])
            if best is None or cost < best[0]:
                best = (cost, ok, c_az, pl, g, qg, qpre, z_tcp)
            if ok:
                break
        _, ok, c_az, pl, g, qg, qpre, z_tcp = best
        if not ok:
            result['failure'] = 'unreachable'
            break
        Rg = topdown_R(c_az)
        gap_open = 2 * R_cup + FIXED_CLEAR + 0.02
        rb.move_joints(qpre, 1.6, jaw=rb.q_for_gap(gap_open))
        rb.move_line(g, Rg, 1.0)
        # close (demo: close time), squeeze 6 mm past the detected wall
        jaw_close = rb.q_for_gap(2 * R_cup - SQUEEZE)
        j0 = rb.q_des[5]
        rb.follow(lambda u: g, lambda u: Rg, task['close_s'], jaw_fn=lambda u: j0 + min_jerk(u) * (jaw_close - j0))
        rb.hold(0.3)
        gap = rb.gap_now()
        log['events'].append(dict(t=rb.t, ev='closed', gap=gap, expected=2 * R_cup))
        empty = gap < 2 * R_cup - SQUEEZE + 0.0015  # the jaw reached its squeeze target: nothing stopped it
        if not empty:
            # lift (demo: just enough for the cup bottom to clear the container rim)
            rb.move_line(g + [0, 0, lift_h], Rg, max(0.8, lift_h / 0.08), w_rot=0.08)
            # check with the camera that the cup has left the table (points below the lifted cup, at its old place)
            _, depth = cam.render(d, rng=rng)
            P = cam.backproject(depth, CAM_NOMINAL['pos'], Rcal)
            band = lambda Q: ((np.linalg.norm(Q[:, :2] - c, axis=1) < R_cup + 0.008) & (Q[:, 2] > 0.012)
                              & (Q[:, 2] < lift_h - 0.012)).sum()
            n0, n1 = band(P0), band(P)
            log['events'].append(dict(t=rb.t, ev='lift_check', points_before=int(n0), points_left=int(n1)))
            empty = n1 > 0.25 * n0
        if empty:
            rb.move_joints(rb.q_des, 0.4, jaw=rb.q_for_gap(gap_open))
            rb.move_line(rb.fk(rb.q_des)[0] + [0, 0, 0.05], Rg, 0.8, w_rot=0.08)
            rb.move_joints(HOME, 1.5, jaw=HOME[5])
            rb.hold(0.5)
            result['failure'] = 'grasp_miss'
            log['events'].append(dict(t=rb.t, ev='retry', attempt=attempt))
            continue
        result['failure'] = None
        break
    if result['failure']:
        return finish(rb, d, truth, s, log, result, recorder, None)
    result['attempts'] = attempt + 1

    target = carry_and_place(rb, s, task, log, c, g, c_az, R_cup, H, z_tcp, lift_h, handle, pl)
    return finish(rb, d, truth, s, log, result, recorder, target)


def place_pose(rb, s, task, c_az, handle, R_cup, z_tcp):
    """Place pose in the basket: centred (demo), handle turned to HANDLE_TARGET_AZ, gripper vertical."""
    place_xy = np.array(s.basket_xy) + np.array(task['place_offset_over_D']) * 2 * R_cup
    c_place = c_az + wrap(HANDLE_TARGET_AZ - handle)      # rotate the cup so its handle ends at the target
    cvp = np.array([np.cos(c_place), np.sin(c_place)])
    p_place = np.r_[place_xy - cvp * (R_cup + FIXED_CLEAR), 0.006 + z_tcp]
    seed_q = HOME.copy()
    seed_q[:4] = [-np.arctan2(p_place[1], p_place[0]), -0.3, 0.6, 1.2]
    qp, epl, rpl = rb.ik(p_place, topdown_R(c_place), seed_q)
    p_pre = p_place + [0, 0, s.basket_wall_h + PRE_PLACE_CLEAR - 0.006]
    _, epp, rpp = rb.ik(p_pre, topdown_R(c_place), qp)
    return dict(place_xy=place_xy, c_place=c_place, p_place=p_place, qp=qp,
                ok=max(epl, epp) < 0.003 and max(rpl, rpp) < 0.05)


def carry_and_place(rb, s, task, log, c, g, c_az, R_cup, H, z_tcp, lift_h, handle, pl=None):
    """Carry the lifted cup with Roman's DS, lower it slowly into the basket, release, go home.
    Returns the placement target (xy, handle azimuth), or None if the place pose is out of reach."""
    pl = pl or place_pose(rb, s, task, c_az, handle, R_cup, z_tcp)
    if not pl['ok']:
        return None
    place_xy, c_place, p_place, qp = pl['place_xy'], pl['c_place'], pl['p_place'], pl['qp']
    Rp = topdown_R(c_place)
    bx, by = s.basket_xy
    ix, iy = s.basket_inner
    boxes = [(bx - ix / 2 - 0.006, by - iy / 2 - 0.006, 0, bx + ix / 2 + 0.006, by + iy / 2 + 0.006, s.basket_wall_h),
             ROBOT_BOX]
    cup_bottom0 = np.r_[c, 0.0]
    tcp_off = g - cup_bottom0
    start = cup_bottom0 + [0, 0, lift_h]
    pre_place = np.r_[place_xy, s.basket_wall_h + PRE_PLACE_CLEAR]
    m_safe = R_cup + 0.006
    path, clear = roman_ds_path(start, pre_place, boxes, m_safe, PLAN_EXTENT)
    log['events'].append(dict(t=rb.t, ev='ds_path', n=len(path), min_clearance=clear))
    path = np.vstack([path, pre_place])
    tau = np.linspace(0, 1, len(path))
    Tds = len(path) * 0.01 + 0.4
    # rotate the closing axis smoothly from c_az to c_place during the carry
    dphi = wrap(c_place - c_az)

    def p_fn(u):
        w = min_jerk(u)
        return np.array([np.interp(w, tau, path[:, k]) for k in range(3)]) + rot_z(dphi * w) @ tcp_off

    _, worst = rb.follow(p_fn, lambda u: topdown_R(c_az + dphi * min_jerk(u)), Tds, w_rot=0.08)
    # settle into the arm configuration solved for the place pose (same IK branch as the descent)
    p_pre = p_place + [0, 0, pre_place[2] - 0.006]
    q_pre, e_pre, _ = rb.ik(p_pre, Rp, qp)
    rb.move_joints(q_pre, 0.5)
    log['events'].append(dict(t=rb.t, ev='carry', worst_ik_err_mm=round(worst * 1000, 1), pre_place_ik_err_mm=round(e_pre * 1000, 1)))
    # lower (demo: slow set-down), wait (demo: release wait), open wide, retreat until the fingertips clear the rim
    T_lower = max(0.8, task['lower_s_per_m'] * (p_pre[2] - p_place[2]))
    rb.move_line(p_place, Rp, T_lower)
    rb.hold(task['release_wait_s'])
    rb.move_joints(rb.q_des, 0.3, jaw=rb.q_for_gap(min(2 * R_cup + 0.03, rb.jaw_gap[-1] - 0.005)))
    rb.hold(0.2)
    rb.move_line(p_place + [0, 0, H - z_tcp + PAD_HALF_H + 0.015], Rp, 0.8, w_rot=0.08)
    rb.move_joints(HOME, 1.6, jaw=HOME[5])
    rb.hold(0.5)
    return place_xy, HANDLE_TARGET_AZ


def rot_z(a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])


def finish(rb, d, truth, s, log, result, recorder, target):
    """Scoring: reads the true cup state (after the run)."""
    p, R = truth()
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    bx, by = s.basket_xy
    ix, iy = s.basket_inner
    inside = abs(p[0] - bx) < ix / 2 and abs(p[1] - by) < iy / 2 and p[2] < 0.03
    result.update(cup_final=p.round(4).tolist(), tilt_deg=round(tilt, 1), sim_time_s=round(rb.t, 2))
    if result['failure'] is None:
        if not inside:
            result['failure'] = 'dropped' if not (abs(p[0] - bx) < ix and abs(p[1] - by) < iy) else 'outside_basket'
        elif tilt > 20:
            result['failure'] = 'tipped'
        else:
            result['success'] = True
    if target is not None:
        result['place_err_mm'] = round(float(np.linalg.norm(p[:2] - target[0]) * 1000), 1)
        handle_now = float(np.arctan2(R[1, 0], R[0, 0]))       # cup x axis = handle direction
        result['handle_err_deg'] = round(float(np.degrees(abs(wrap(handle_now - target[1])))), 1)
    result['log'] = log
    if recorder:
        recorder.end(result)
    return result
