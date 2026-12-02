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
from .demo_motion import DemoMotion, path_features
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


def run_trial(seed, demo=None, recorder=None, s=None, max_retries=2, cal_err=None, carry='planner'):
    """carry: 'planner' (Roman's FMM + DS planner, then a straight lowering), 'learned' (the motion model fitted
    to the cup's path in the video, objective 4) or 'copy' (the human's path in metres, no generalisation)."""
    rng = np.random.default_rng(seed)
    demo = demo or load_demo()
    task = task_from_demo(demo)
    dm = DemoMotion(demo) if carry != 'planner' else None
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
        plan = None
        if not empty:
            if carry == 'planner':
                # lift (demo: just enough for the cup bottom to clear the container rim)
                rb.move_line(g + [0, 0, lift_h], Rg, max(0.8, lift_h / 0.08), w_rot=0.08)
                z_chk = lift_h
            else:
                # lift along the learned motion (or the copied human path) up to the check point
                plan = demo_carry_plan(rb, dm, s, c, g, c_az, R_cup, H, pl, carry, lift_h)
                log['events'].append(dict(t=rb.t, ev='demo_plan', mode=carry, T=round(plan['T'], 2),
                                          n=len(plan['x']), cbf_steps=plan['cbf_steps'],
                                          min_clearance=plan['min_clearance'],
                                          planned=path_features(plan['x'], plan['start'], plan['goal']),
                                          route=plan['route']))
                follow_plan(rb, plan, 0, plan['i_check'])
                z_chk = float(plan['x'][plan['i_check'], 2])
            # check with the camera that the cup has left the table (points below the lifted cup, at its old place)
            _, depth = cam.render(d, rng=rng)
            P = cam.backproject(depth, CAM_NOMINAL['pos'], Rcal)
            band = lambda Q: ((np.linalg.norm(Q[:, :2] - c, axis=1) < R_cup + 0.008) & (Q[:, 2] > 0.012)
                              & (Q[:, 2] < z_chk - 0.012)).sum()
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

    target = carry_and_place(rb, s, task, log, c, g, c_az, R_cup, H, z_tcp, lift_h, handle, pl, plan=plan)
    return finish(rb, d, truth, s, log, result, recorder, target)


def footprint_obstacles(s, R_cup):
    """Obstacles for the cup's bottom point: basket walls and the robot base, grown by the cup's radius + 6 mm
    sideways (the cup is a vertical cylinder) and by 8 mm above the walls."""
    bx, by = s.basket_xy
    ix, iy = s.basket_inner
    t, h, m = 0.006, s.basket_wall_h, R_cup + 0.006
    walls = [(bx + ix / 2, by - iy / 2 - t, 0, bx + ix / 2 + t, by + iy / 2 + t, h),
             (bx - ix / 2 - t, by - iy / 2 - t, 0, bx - ix / 2, by + iy / 2 + t, h),
             (bx - ix / 2, by + iy / 2, 0, bx + ix / 2, by + iy / 2 + t, h),
             (bx - ix / 2, by - iy / 2 - t, 0, bx + ix / 2, by - iy / 2, h)]
    grow = lambda b, up: (b[0] - m, b[1] - m, b[2], b[3] + m, b[4] + m, b[5] + up)
    return [grow(w, 0.008) for w in walls] + [grow(ROBOT_BOX, 0.0)]


def carry_route(s, c, place_xy, R_cup, lift_h):
    """Horizontal route around the obstacles, from Roman's planner (the same call as the planner carry),
    resampled every 5 mm from the cup to the place point."""
    bx, by = s.basket_xy
    ix, iy = s.basket_inner
    boxes = [(bx - ix / 2 - 0.006, by - iy / 2 - 0.006, 0, bx + ix / 2 + 0.006, by + iy / 2 + 0.006, s.basket_wall_h),
             ROBOT_BOX]
    path, _ = roman_ds_path(np.r_[c, lift_h], np.r_[place_xy, s.basket_wall_h + PRE_PLACE_CLEAR], boxes,
                            R_cup + 0.006, PLAN_EXTENT)
    xy = np.vstack([c, path[:, :2], place_xy])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    xy, d = xy[keep], d[keep]
    u = np.linspace(0, d[-1], max(2, int(d[-1] / 0.005) + 1))
    return np.c_[np.interp(u, d, xy[:, 0]), np.interp(u, d, xy[:, 1])]


def demo_carry_plan(rb, dm, s, c, g, c_az, R_cup, H, pl, mode, lift_h):
    """Cup-bottom path from the table to the place point, rolled out from the learned dynamical system.
    learned: the video's profiles along Roman's route; copy: the human's path in metres, straight at the basket."""
    start, goal = np.r_[c, 0.0], np.r_[pl['place_xy'], 0.006]
    route = carry_route(s, c, pl['place_xy'], R_cup, lift_h) if mode == 'learned' else None
    P = dm.plan(start, goal, s.basket_wall_h, H, footprint_obstacles(s, R_cup), mode=mode, route=route,
                lateral=False)
    P.update(start=start, goal=goal, tcp_off=g - start, c_az=c_az, dphi=turn_direction(rb, pl, c_az), exec=[],
             route=None if route is None else route[::4].round(4).tolist())
    return P


def turn_direction(rb, pl, c_az):
    """Gripper turn from the grasp azimuth to the place azimuth, in the direction the joints actually move
    (from the grasp configuration to the place configuration), so that the wrist roll never runs into its
    +-160 deg stop. Returns the signed turn in radians (may exceed pi)."""
    qg, qp = rb.q_des.copy(), np.asarray(pl['qp'])
    az = lambda q: np.arctan2(*rb.fk(q)[1][[1, 0], 0])
    c0 = az(qg)
    k = [wrap(az(qg + 1e-3 * np.eye(6)[j]) - c0) / 1e-3 for j in (0, 4)]   # d(azimuth)/d(pan), d(azimuth)/d(roll)
    joint_turn = k[0] * (qp[0] - qg[0]) + k[1] * (qp[4] - qg[4])
    d = wrap(pl['c_place'] - c_az)
    return d + 2 * np.pi * np.round((joint_turn - d) / (2 * np.pi))


def follow_plan(rb, P, i0, i1, w_rot=0.08):
    """Track the planned cup-bottom path from index i0 to i1 (0.01 s per index). The gripper turns from the grasp
    azimuth to the place azimuth before the cup goes down into the basket."""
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

    def rec(r):                  # executed cup-bottom path, from the joint encoders (for the comparison plots)
        if len(P['exec']) == 0 or r.t - P['exec'][-1][0] >= 0.1 - 1e-9:
            p, R = r.fk(r.d.qpos[:6])
            turn = np.arctan2(R[1, 0], R[0, 0]) - P['c_az']          # gripper turn since the grasp
            P['exec'].append((r.t, p - rot_z(turn) @ P['tcp_off']))
    rb.hooks.append(rec)
    out = rb.follow(p_fn, lambda u: topdown_R(P['c_az'] + P['dphi'] * ramp(at(u)[0])), max(1, i1 - i0) * 0.01,
                    w_rot=w_rot)
    rb.hooks.remove(rec)
    return out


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


def carry_and_place(rb, s, task, log, c, g, c_az, R_cup, H, z_tcp, lift_h, handle, pl=None, plan=None):
    """Carry the lifted cup with Roman's DS, lower it slowly into the basket, release, go home.
    Returns the placement target (xy, handle azimuth), or None if the place pose is out of reach."""
    pl = pl or place_pose(rb, s, task, c_az, handle, R_cup, z_tcp)
    if not pl['ok']:
        return None
    place_xy, c_place, p_place, qp = pl['place_xy'], pl['c_place'], pl['p_place'], pl['qp']
    Rp = topdown_R(c_place)
    if plan is not None:                       # learned motion (or copy): carry and lower along the plan
        _, w2 = follow_plan(rb, plan, plan['i_check'], plan['i_lower'], w_rot=0.08)
        _, w3 = follow_plan(rb, plan, plan['i_lower'], len(plan['x']) - 1, w_rot=0.25)
        p_end = plan['x'][-1] + rot_z(plan['dphi']) @ plan['tcp_off']
        ex = np.array([p for _, p in plan['exec']])
        log['events'].append(dict(t=rb.t, ev='carry', mode=plan['mode'], worst_ik_err_mm=round(max(w2, w3) * 1000, 1),
                                  executed=path_features(ex, plan['start'], plan['goal'], dt=0.1),
                                  planned_xyz=plan['x'][::10].round(4).tolist(), executed_xyz=ex.round(4).tolist()))
        release_and_home(rb, task, p_end, Rp, R_cup, H, z_tcp)
        return place_xy, HANDLE_TARGET_AZ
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
    release_and_home(rb, task, p_place, Rp, R_cup, H, z_tcp)
    return place_xy, HANDLE_TARGET_AZ


def release_and_home(rb, task, p_place, Rp, R_cup, H, z_tcp):
    """Wait (demo: release wait), open wide, retreat until the fingertips clear the rim, go home."""
    rb.hold(task['release_wait_s'])
    rb.move_joints(rb.q_des, 0.3, jaw=rb.q_for_gap(min(2 * R_cup + 0.03, rb.jaw_gap[-1] - 0.005)))
    rb.hold(0.2)
    rb.move_line(p_place + [0, 0, H - z_tcp + PAD_HALF_H + 0.015], Rp, 0.8, w_rot=0.08)
    rb.move_joints(HOME, 1.6, jaw=HOME[5])
    rb.hold(0.5)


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
