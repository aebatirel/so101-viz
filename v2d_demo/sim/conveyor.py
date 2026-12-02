"""Objective 5: pick cups from a moving conveyor belt and place them in the basket.

The camera sees the cup arrive, estimates its velocity from successive detections, and the arm intercepts it:
it hovers over the predicted position, then descends, closes and holds while following the cup at the belt speed.
The carry and place are the same as for a static cup. The belt speed is unknown to the controller (estimated from the
camera only).
"""
from dataclasses import asdict

import mujoco
import numpy as np

from .control import Robot, min_jerk, topdown_R
from .perception import Camera, detect_cup
from .pick_place import (CAM_NOMINAL, FIXED_CLEAR, HOME, SQUEEZE,
                         cam_R, carry_and_place, finish, load_demo, place_pose, sample_scene, task_from_demo)
from .scene import PAD_HALF_H, build

BELT_X, BELT_W = 0.17, 0.09
ROI_BELT = (BELT_X - 0.07, BELT_X + 0.07, -0.30, 0.16)
Y_MEET = -0.03                 # where the grasp should happen (centre of the arm's vertical-reach band)
T_REACH, T_DESC, T_HOLD = 1.6, 0.9, 0.3


def build_conveyor(s, belt_speed):
    """Static scene + a belt plate on a slide joint driven by a velocity servo; the cup sits on the plate."""
    _, spec = build(s)
    belt = spec.worldbody.add_body(name='belt', pos=[BELT_X, 0.0, 0.0])
    belt.add_joint(name='belt', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], damping=1.0)
    belt.explicitinertial = True
    belt.mass, belt.inertia = 2.0, [0.2, 0.01, 0.2]
    belt.add_geom(name='belt_plate', type=mujoco.mjtGeom.mjGEOM_BOX, size=[BELT_W / 2, 0.6, 0.002],
                  pos=[0, 0, -0.0015], rgba=[0.13, 0.13, 0.14, 1], contype=2, conaffinity=2,
                  friction=[1.0, 0.005, 0.0001])
    for k, y in enumerate(np.arange(-0.6, 0.6, 0.06)):        # stripes so the motion is visible
        belt.add_geom(name=f'belt_stripe{k}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[BELT_W / 2, 0.005, 0.0003],
                      pos=[0, y, 0.0003], rgba=[0.35, 0.35, 0.37, 1], contype=0, conaffinity=0)
    kv = 60.0
    spec.add_actuator(name='belt', target='belt', trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[kv] + [0] * 9,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, 0, -kv] + [0] * 7, ctrlrange=[-0.2, 0.2])
    for g in ('cup_body', 'cup_handle'):          # the cup touches the table (bit 1) and the belt (bit 2)
        if spec.geom(g) is not None:
            spec.geom(g).contype = 3
            spec.geom(g).conaffinity = 3
    spec.body('cup').pos = [s.cup_xy[0], s.cup_xy[1], 0.0005]
    return spec.compile()


def run_conveyor_trial(seed, demo=None, recorder=None, max_retries=1, cal_err=None):
    rng = np.random.default_rng(seed)
    demo = demo or load_demo()
    task = task_from_demo(demo)
    s = sample_scene(rng, cal_err=cal_err)
    s.cup_xy = (BELT_X + rng.uniform(-0.012, 0.012), -0.25)
    v_belt = rng.uniform(0.02, 0.05)
    m = build_conveyor(s, v_belt)
    d = mujoco.MjData(m)
    d.qpos[:6] = HOME
    d.ctrl[:6] = HOME
    d.ctrl[m.actuator('belt').id] = v_belt
    mujoco.mj_forward(m, d)
    rb = Robot(m, d)
    cup_id = m.body('cup').id
    log = dict(seed=seed, scene=dict(cup=asdict(s.cup), cup_xy=list(s.cup_xy), cup_yaw=s.cup_yaw, belt_speed=v_belt),
               events=[])
    truth = lambda: (d.xpos[cup_id].copy(), d.xmat[cup_id].reshape(3, 3).copy())   # scoring only
    if recorder:
        rb.hooks.append(recorder.hook)
        recorder.begin(m, d, rb)
    cam = Camera(m, 'cam')
    Rcal = cam_R(CAM_NOMINAL['pos'], CAM_NOMINAL['target'])
    result = dict(success=False, failure=None, belt_speed=round(v_belt, 3))

    for attempt in range(max_retries + 1):
        # ---------- watch the cup: track it with the camera until the arm has to start moving ----------
        # (the velocity is fitted over the whole track, so the extrapolation over the reach is short)
        track, T_grasp = [], T_DESC + task['close_s'] + T_HOLD
        while rb.t < 30.0:
            rgb, depth = cam.render(d, rng=rng)
            det = detect_cup(cam.backproject(depth, CAM_NOMINAL['pos'], Rcal), ROI_BELT, rng)
            if det:
                track.append((rb.t, det))
                if recorder:
                    recorder.camera_frame(rgb, det, cam, CAM_NOMINAL['pos'], Rcal)
            if len(track) >= 4 and track[-1][0] - track[0][0] >= 0.6:
                ts = np.array([t for t, _ in track])
                C = np.array([dd['center'] for _, dd in track])
                coef, *_ = np.linalg.lstsq(np.c_[np.ones_like(ts), ts - ts[-1]], C, rcond=None)
                c_last, v, t_last = coef[0], coef[1], ts[-1]       # c(t) = c_last + v (t - t_last)
                t_mid = t_last + (Y_MEET - c_last[1]) / v[1] if v[1] > 1e-3 else rb.t
                if t_mid - T_grasp / 2 - T_REACH <= rb.t + 0.25:   # time to go
                    break
            rb.hold(0.25)
        if len(track) < 4:
            result['failure'] = 'perception'
            break
        dets = [dd for _, dd in track]
        R_cup = float(np.median([dd['radius'] for dd in dets]))
        H = float(np.median([dd['height'] for dd in dets]))
        hs = [dd['handle_az'] for dd in dets if dd['handle_az'] is not None]
        handle = float(np.angle(np.mean(np.exp(1j * np.array(hs))))) if hs else float(
            np.arctan2(*(c_last - CAM_NOMINAL['pos'][:2])[::-1]))
        c_at = lambda t: c_last + v * (t - t_last)
        tp, _ = truth()
        log['events'].append(dict(t=rb.t, ev='track', attempt=attempt, n=len(track), span_s=round(ts[-1] - ts[0], 2),
                                  v_est=v.round(4).tolist(),
                                  v_err_mm_s=float(abs(np.linalg.norm(v) - v_belt) * 1000), radius=R_cup, height=H,
                                  handle_az=handle, err_center_mm=float(np.linalg.norm(c_at(rb.t) - tp[:2]) * 1000)))

        # ---------- choose the meeting time ----------
        t_hover = max(t_mid - T_grasp / 2, rb.t + T_REACH)
        # ---------- plan the grasp at both ends of the tracking interval ----------
        z_high = H - 0.003 - PAD_HALF_H
        z_low = max(0.45 * H, PAD_HALF_H + 0.006)
        heights = (z_high, 0.5 * (z_high + z_low), z_low)[attempt:] or (z_low,)
        best = None
        for z_tcp in heights:
            for o in (0, 15, -15, 30, -30, 45, -45):
                for side in (np.pi / 2, -np.pi / 2):
                    c_az = handle + side + np.radians(o)
                    cv = np.array([np.cos(c_az), np.sin(c_az)])
                    off = -cv * (R_cup + FIXED_CLEAR)
                    Rg = topdown_R(c_az)
                    seed_q = HOME.copy()
                    p0 = np.r_[c_at(t_hover) + off, H + PAD_HALF_H + 0.008]
                    p1 = np.r_[c_at(t_hover + T_grasp) + off, z_tcp]
                    seed_q[:4] = [-np.arctan2(p0[1], p0[0]), -0.3, 0.6, 1.2]
                    q0, e0, r0 = rb.ik(p0, Rg, seed_q)
                    q1, e1, r1 = rb.ik(p1, Rg, q0)
                    _, e2, r2 = rb.ik(p1 + [0, 0, s.basket_wall_h + task['rim_clearance_over_H'] * H], Rg, q1)
                    pl = place_pose(rb, s, task, c_az, handle, R_cup, z_tcp)
                    ok = pl['ok'] and max(e0, e1, e2) < 0.003 and max(r0, r1, r2) < 0.05
                    if ok:
                        best = (c_az, off, z_tcp, q0, pl)
                        break
                if best:
                    break
            if best:
                break
        if best is None:
            result['failure'] = 'unreachable'
            break
        c_az, off, z_tcp, q_hover, pl = best
        Rg = topdown_R(c_az)
        gap_open = 2 * R_cup + FIXED_CLEAR + 0.02
        # wait, then reach the hover pose exactly when the cup arrives under it
        if t_hover - T_REACH > rb.t:
            rb.hold(t_hover - T_REACH - rb.t)
        rb.move_joints(q_hover, T_REACH, jaw=rb.q_for_gap(gap_open))
        t0 = rb.t
        z_hover = H + PAD_HALF_H + 0.008
        rb.follow(lambda u: np.r_[c_at(t0 + u * T_DESC) + off, z_hover + min_jerk(u) * (z_tcp - z_hover)],
                  lambda u: Rg, T_DESC)
        t1, j0, jc = rb.t, rb.q_des[5], rb.q_for_gap(2 * R_cup - SQUEEZE)
        rb.follow(lambda u: np.r_[c_at(t1 + u * task['close_s']) + off, z_tcp], lambda u: Rg, task['close_s'],
                  jaw_fn=lambda u: j0 + min_jerk(u) * (jc - j0))
        t2 = rb.t
        rb.follow(lambda u: np.r_[c_at(t2 + u * T_HOLD) + off, z_tcp], lambda u: Rg, T_HOLD)
        gap = rb.gap_now()
        g = np.r_[c_at(rb.t) + off, z_tcp]
        log['events'].append(dict(t=rb.t, ev='closed', gap=gap, expected=2 * R_cup))
        lift_h = s.basket_wall_h + task['rim_clearance_over_H'] * H
        empty = gap < 2 * R_cup - SQUEEZE + 0.0015
        if not empty:
            rb.move_line(g + [0, 0, lift_h], Rg, max(0.8, lift_h / 0.08), w_rot=0.08)
            _, depth = cam.render(d, rng=rng)                  # is a cup still riding on the belt?
            det2 = detect_cup(cam.backproject(depth, CAM_NOMINAL['pos'], Rcal),
                              (ROI_BELT[0], ROI_BELT[1], ROI_BELT[2], ROI_BELT[3]), rng, min_h=0.012)
            still = det2 is not None and det2['height'] < lift_h - 0.01
            log['events'].append(dict(t=rb.t, ev='lift_check', cup_on_belt=bool(still)))
            empty = still
        if empty:
            rb.move_joints(rb.q_des, 0.4, jaw=rb.q_for_gap(gap_open))
            rb.move_line(rb.fk(rb.q_des)[0] + [0, 0, 0.05], Rg, 0.6, w_rot=0.08)
            rb.move_joints(HOME, 1.2, jaw=HOME[5])
            result['failure'] = 'grasp_miss'
            log['events'].append(dict(t=rb.t, ev='retry', attempt=attempt))
            continue
        result['failure'] = None
        break
    if result['failure']:
        return finish(rb, d, truth, s, log, result, recorder, None)
    result['attempts'] = attempt + 1
    target = carry_and_place(rb, s, task, log, c=g[:2] - off, g=g, c_az=c_az, R_cup=R_cup, H=H, z_tcp=z_tcp,
                             lift_h=lift_h, handle=handle, pl=pl)
    if target is None:
        result['failure'] = 'unreachable'
        return finish(rb, d, truth, s, log, result, recorder, None)
    return finish(rb, d, truth, s, log, result, recorder, target)
