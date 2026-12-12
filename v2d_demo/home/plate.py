"""Put a plate into a dish rack, standing up in a slot, the way the person in the V2D videos does it (episodes 27, 12
and 13; skill_rack.json): pick it up by the brim, stand it up while lifting, carry it over the rack, lower it into
the slot and let go. One command, the webcam and the arm, like auto.py for the bowl.

    python -m home.plate                          # dry run: look, plan, save home_calib/plate_preview.jpg; no motion
    python -m home.plate --slot-cm 27,5           # the slot to use: its middle, x,y in cm from the pan axis (saved)
    python -m home.plate --execute                # do it: asks to confirm, pauses above the slot (see below)
    python -m home.plate --execute --no-pause     # no pause above the slot
    python -m home.plate --rest --execute         # after a stop partway: back to rest, motors off

Set-up (README, "Plate into a dish rack"):
  - the rack's row of slots must point at the robot's base (the SO-101 has 5 joints: it can only stand a plate up
    facing its base), within about 5 degrees; use the farthest free slot, with the slots nearer the robot empty
  - plate.json: the plate's size (ruler); rack.json: where the slot is and how tall the rack is (written with
    defaults on the first run: edit them)
  - the plate flat on the table, well up, 15-25 cm from the base, not under the rack
  - home_calib/joint_map.json and camera.json from the kit's calibration (step 1 + 3, or calib_from_poses.py)

What it does:
  1. finds the plate by colour and fits the plate's outline to it; the rack, the plates standing in it (the same
     colour) and the arm are left out of the fit. Then turns rack.json about the pan axis to fit the rack's colour
     (up to 8 deg; the pan joint's zero is a few degrees off after calibration, the ruler is not)
  2. plans the whole move (plateplan.py) and checks it: reach, servo ranges, joint speeds, the hand and the plate
     clear of the table and of the rack; saves a preview picture
  3. with --execute: runs it at half speed. After closing on the brim it checks the jaw gap: on nothing, or on the
     edge only, it opens and backs off. It checks again once the plate is turned up.
  4. above the slot it stops and asks: Enter puts the plate in; or type a correction in mm, "along,across" (along
     the row away from the robot is +, across to the robot's left is +, e.g. 4,-2), and it moves there and asks
     again. Look from the side: the plate should hang over the middle of the gap between two dividers.
  5. lets go, backs out of the plate's well, comes back to rest and goes limp; looks again and reports whether the
     plate has left the table and whether something plate-coloured now stands in the slot
Every run is logged to home_calib/runs/<time>_plate.json. Ctrl-C stops the arm where it is.
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.executor import Abort, Executor  # noqa: E402
from home.finder import bowl_outline, colour_mask, find_bowl  # noqa: E402
from home.plateplan import (PlateSpec, RackSpec, load_skill, plan_plate, replan_descent,  # noqa: E402
                            spec_dict)
from home.rig import N_ARM, Clock, JointMap, Kin  # noqa: E402
from home.vision import CamModel  # noqa: E402

MIN_FIT = 0.6            # outline match below which a coloured patch is not taken for the plate
MIN_VISIBLE = 0.5        # share of the plate's outline that must be outside the arm's silhouette
GAP_NOTHING = 0.004      # jaws closer than this: closed on nothing
GAP_BELOW, GAP_ABOVE = 0.010, 0.008     # jaw gap accepted around the brim's width (the encoder reads a few mm off)
MAX_SHIFT = 0.03         # a correction typed in at the pause, at most (more: measure the slot again)
GRIP_SQUEEZE = 0.008     # once the brim is found, the jaw is held this far inside the gap it closed to: a firm
                         # pinch without the full force, which in simulation pushed the brim slowly out of the jaws
                         # (seed 3002; 4 and 8 mm held still, 12 mm and fully closed let it creep 7 mm and drop).
                         # Dev seeds 3000-3019: 4 mm 16/20 (plates pushed round in the jaws by the insert), 6 mm
                         # 18/20, 8 mm 18/20 (3019 crept out after 21 s held, a soft-contact effect of the
                         # simulator). The firmer of the two is kept. On the real arm firm_grip also raises the
                         # gripper's torque cap and P gain while it holds
HOLD_SEGMENTS = ('turn_up', 'carry', 'hover', 'shift', 'insert')
RACK_TURN_MAX = np.radians(8)   # the rack seen by the camera may be this far round the pan axis from rack.json
RACK_MIN_FIT = 0.7       # outline match of the rack below which rack.json is used as measured


# ------------------------------------------------------------------------------------------------ seeing
def rack_outline_px(cam, rs, margin=0.01, top=None):
    """The rack in the image: the convex hull of its footprint (grown by margin) from the table up to `top`."""
    az = np.arctan2(rs.slot_y, rs.slot_x)
    u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
    F = rs.footprint()
    c = F.mean(0)
    F = F + np.sign((F - c) @ u)[:, None] * u * margin + np.sign((F - c) @ v)[:, None] * v * margin
    top = rs.top if top is None else top
    P = np.vstack([np.c_[F, np.zeros(4)], np.c_[F, np.full(4, top)]])
    return cv2.convexHull(cam.project(P).astype(np.float32)).reshape(-1, 2)


def rack_hide_px(cam, rs, shape, margin=0.01, lean=np.radians(20)):
    """Where the rack and the plates standing in it may show in the image (uint8 mask, 1 = there): the rack's box up
    to wall_top, and beyond the slot used, up to `top` (leaning away from the base up to `lean`). A plate lying on the
    table may be partly behind this; those pixels count for neither the blob nor the outline."""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(rack_outline_px(cam, rs, margin, rs.wall_top)).astype(np.int32), 1)
    if rs.top > rs.wall_top:
        az = np.arctan2(rs.slot_y, rs.slot_x)
        u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
        r_slot = float(np.hypot(*rs.slot))
        far = (r_slot + 0.05 if rs.far is None else rs.far) + margin
        a0 = r_slot + rs.slot_gap / 2
        b = rs.width / 2 + margin
        P = [np.r_[u * a + v * bb, 0.0] for a in (a0, far) for bb in (-b, b)]
        P += [np.r_[u * (a + (rs.top - rs.floor) * np.tan(lean)) + v * bb, rs.top] for a in (a0, far) for bb in (-b, b)]
        hull = cv2.convexHull(cam.project(np.array(P)).astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return m


def find_plate(img, cam, ps, rs, ignore=None):
    """The plate lying on the table: the largest blob of its colour, with its outline fitted. Pixels where the rack
    and the plates standing in it may show (rack_hide_px), and those in `ignore` (where the arm covers the image),
    count for neither the blob nor the outline. Returns find_bowl's dict (with 'visible': the share of the fitted
    outline outside those pixels) or None."""
    hide = rack_hide_px(cam, rs, img.shape)
    if ignore is not None:
        hide |= (ignore > 0).astype(np.uint8)
    return find_bowl(img, cam, ps.bowl(), z0=0.0, ignore=hide)


def moved_rack(rs, turn, shift):
    """rack.json's rack turned by `turn` (rad) about the pan axis and moved `shift` (m) along its row, away from the
    base. A pan zero that is a few degrees off turns the arm's whole frame about the pan axis; the ruler's numbers
    are in the base's true frame, so the camera (calibrated in the arm's frame) is used to move them into it."""
    r = float(np.hypot(*rs.slot))
    az = float(np.arctan2(rs.slot_y, rs.slot_x)) + turn
    return dataclasses.replace(rs, slot_x=(r + shift) * np.cos(az), slot_y=(r + shift) * np.sin(az),
                               near=None if rs.near is None else rs.near + shift,
                               far=None if rs.far is None else rs.far + shift)


def fit_rack(img, cam, rs, ps, ignore=None):
    """How far the rack is turned about the pan axis in the arm's frame from where rack.json puts it: rack.json's
    outline (a box from the table to wall_top) is turned until it matches the rack's colour in the image best
    (overlap of the outline with the hull of the coloured pixels; pixels the arm covers and plate-coloured pixels
    count for neither). Only the turn: along the row the ruler is better (in simulation the camera's estimate along
    the row was off by up to 13 mm, the ruler's 2 mm; the turn fixed misses of up to 22 mm across the row).
    Returns dict(turn_deg, iou, ok, at_ruler_iou) or None when the rack's colour is not seen near rack.json's place."""
    H, W = img.shape[:2]
    pts = np.vstack([rack_outline_px(cam, moved_rack(rs, t, 0.0), 0.0, rs.wall_top)
                     for t in (-RACK_TURN_MAX - 0.03, 0.0, RACK_TURN_MAX + 0.03)])
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int) - 10, 0)
    x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 10, [W, H])
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    crop = img[y0:y1, x0:x1]
    teal = colour_mask(crop, rs_colour(rs)) > 0
    teal = cv2.morphologyEx(teal.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(teal)
    keep_lab = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 30]
    if not keep_lab or sum(stats[i, cv2.CC_STAT_AREA] for i in keep_lab) < 400:
        return None
    ys, xs = np.nonzero(np.isin(lab, keep_lab))
    blob = np.zeros(teal.shape, np.uint8)
    cv2.fillConvexPoly(blob, cv2.convexHull(np.c_[xs, ys].astype(np.int32)).reshape(-1, 2), 1)
    unknown = cv2.dilate((colour_mask(crop, ps.colour) > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    if ignore is not None:
        unknown |= ignore[y0:y1, x0:x1] > 0
    known = unknown == 0
    blob = (blob > 0) & known

    def iou(t):
        m = np.zeros(teal.shape, np.uint8)
        poly = rack_outline_px(cam, moved_rack(rs, t, 0.0), 0.0, rs.wall_top) - [x0, y0]
        cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 1)
        m = (m > 0) & known
        return (m & blob).sum() / max((m | blob).sum(), 1)
    ts = np.radians(np.arange(-10, 10.01, 0.5))
    f = np.array([iou(t) for t in ts])
    k = int(np.argmax(f))
    t = ts[k]
    for step in np.radians([0.25, 0.1, 0.05]):                  # refine around the best
        t = max((t - step, t, t + step), key=iou)
    fit = iou(t)
    ok = fit >= RACK_MIN_FIT and abs(t) <= RACK_TURN_MAX
    return dict(turn_deg=round(float(np.degrees(t)), 2), iou=round(float(fit), 3), ok=bool(ok),
                at_ruler_iou=round(float(iou(0.0)), 3))


def slot_region_px(cam, rs, ps):
    """Where a plate standing in the slot shows in the image (a band over the slot, up to most of its height)."""
    az = np.arctan2(rs.slot_y, rs.slot_x)
    v = np.array([-np.sin(az), np.cos(az)])
    s = rs.slot
    P = np.array([np.r_[s + v * b * ps.R * 0.7, rs.floor + z] for b in (-1, 1)
                  for z in (0.3 * ps.diameter, 0.8 * ps.diameter)])
    return cv2.convexHull(cam.project(P).astype(np.float32)).reshape(-1, 2)


def colour_fraction(img, poly, colour):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 1)
    c = colour_mask(img, colour) > 0
    return float((c & (m > 0)).sum() / max(m.sum(), 1))


def preview(img, cam, plate, ps, rs, plan):
    vis = img.copy()
    cv2.polylines(vis, [np.round(rack_outline_px(cam, rs, 0.0, rs.wall_top)).astype(np.int32)], True,
                  (255, 255, 0), 2, cv2.LINE_AA)
    cv2.polylines(vis, [np.round(slot_region_px(cam, rs, ps)).astype(np.int32)], True, (0, 255, 255), 2,
                  cv2.LINE_AA)
    if plate is not None:
        cv2.polylines(vis, [np.round(np.asarray(plate['outline_px'])).astype(np.int32)], True, (0, 255, 0), 2,
                      cv2.LINE_AA)
    if plan is not None and 'segments' in plan:
        try:
            from home.preview import Ghost
            segs = dict(plan['segments'])
            g = Ghost(cam)
            vis = g.overlay(vis, [segs['grasp'][-1], segs['turn_up'][-1], segs['insert'][-1]],
                            [(60, 200, 60), (200, 200, 200), (255, 120, 60)])
            g.r.close()
        except Exception as e:                                  # no OpenGL: the path alone still helps
            cv2.putText(vis, f'(no ghost: {type(e).__name__})', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        uv = cam.project(np.array(plan['tcp_path'])).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, 'green: plate found; cyan: rack (as in rack.json); yellow: the slot; magenta: hand path',
                (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


# ------------------------------------------------------------------------------------------------ the grip
def grip_state(arm, jm, kin, ps):
    """Did the jaws close on the brim? Not on nothing, not stopped wide on the rim's edge alone, not slid off it
    (gap well under the brim's width); with the raw backend also a load on the gripper."""
    q = jm.to_q(arm.read())
    gap = float(kin.gap(q[5]))
    g = dict(gap_mm=round(gap * 1000, 1), brim_mm=round(ps.brim * 1000, 1))
    if hasattr(arm, 'gripper'):
        g.update(arm.gripper())
    if gap < max(GAP_NOTHING, float(kin.rb.jaw_gap[0]) + 0.001):    # the model's jaw reads >= 5.9 mm shut
        return False, {**g, 'why': 'closed on nothing'}
    if gap > ps.brim + GAP_ABOVE:
        return False, {**g, 'why': 'stopped wide: caught the edge of the rim only'}
    if gap < ps.brim - GAP_BELOW:
        return False, {**g, 'why': 'closed further than the brim is wide: slipped off it'}
    if 'load' in g and g['load'] <= 8:
        return False, {**g, 'why': 'no squeeze on the gripper'}
    return True, g


def ease_grip(segs, q_hold):
    """The jaw's target in the segments that carry the plate set to q_hold (the release only opens from there)."""
    out = []
    for name, Q in segs:
        Q = np.array(Q, float)
        if name in HOLD_SEGMENTS:
            Q[:, 5] = q_hold
        elif name == 'release':
            Q[:, 5] = np.maximum(Q[:, 5], q_hold)
        out.append((name, Q))
    return out


class HoldingExecutor(Executor):
    """The kit's executor, except that a stop (Ctrl-C, a stall) keeps the jaw's last target. Executor.stop_here sends
    the measured position of every joint, the gripper's too: with the jaws resting on the brim that is a target with
    no squeeze left, and a plate hanging from its brim would slide out."""

    def stop_here(self):
        try:
            q = self.read_q()
            if self.log:
                q[5] = self.log[-1]['q_des'][5]
            self.send_q(q)
        except Exception:
            pass


def parse_shift(ans):
    """A correction typed at the pause: "along,across" in mm -> (along, across) in metres, or None."""
    ans = ans.replace(' ', '').replace('\u2212', '-')
    parts = ans.split(',')
    if len(parts) != 2:
        return None
    try:
        a_, b_ = (float(x) / 1000 for x in parts)
    except ValueError:
        return None
    return (a_, b_) if np.isfinite(a_) and np.isfinite(b_) else None


# ------------------------------------------------------------------------------------------------ the run
def run(arm, camera, clock, cam, jm, kin, ps, rs, q0, opts, say=print, ask=None, log=None):
    """Look, plan and (opts['execute']) do it. opts: speed, execute, yes, pause, robot_id, limits, preview (a path),
    executor (an Executor to use instead of a new one). Returns the log dict; log['result'] is one of no_plate,
    no_plan, dry_run, cancelled, grasp_miss, dropped, stopped, done."""
    log = {} if log is None else log
    ask = ask or (lambda prompt: input(prompt))           # looked up when asked (a test may stand in for input)
    sk = load_skill()
    img = camera.read()
    t0 = time.time()
    arm_px = kin.silhouette_px(cam, q0, img.shape)          # the arm may hide part of the plate
    plate = find_plate(img, cam, ps, rs, ignore=arm_px)
    if plate is not None:
        log['plate_fit'] = dict(iou=round(plate['iou'], 3), visible=round(plate['visible'], 3))
    if opts.get('rack_fit', True):
        rf = log['rack_fit'] = fit_rack(img, cam, rs, ps, ignore=arm_px)
        if rf is None:
            say(f'warning: no {rs_colour(rs)} seen near where rack.json puts the rack: using rack.json as measured')
        elif not rf['ok']:
            say(f'warning: the rack in the image does not match rack.json (best {rf["iou"]:.0%}, '
                f'{rf["turn_deg"]:+.1f} deg round the base): using rack.json as measured; check it and the preview')
        else:
            rs = moved_rack(rs, np.radians(rf['turn_deg']), 0.0)
            say(f'rack seen {rf["turn_deg"]:+.1f} deg round the base from where rack.json puts it (outline fit '
                f'{rf["iou"]:.0%}); using that')
        log['rack_used'] = spec_dict(rs)
    rack_seen = colour_fraction(img, rack_outline_px(cam, rs, 0.0, rs.wall_top), rs_colour(rs))
    log['rack_colour_seen'] = round(rack_seen, 2)
    if rack_seen < 0.3:
        say(f'warning: only {rack_seen:.0%} of where rack.json puts the rack looks {rs_colour(rs)} in the image: '
            f'check the slot position (--slot-cm) and the preview')
    if plate is None or plate['iou'] < MIN_FIT or plate['visible'] < MIN_VISIBLE:
        if opts.get('preview'):
            cv2.imwrite(opts['preview'], preview(img, cam, plate, ps, rs, None))
        log['result'] = 'no_plate'
        say(f'no {ps.colour} plate found on the table' + ('' if plate is None else
                                                         f' (the best patch matches its outline {plate["iou"]:.0%}, '
                                                         f'{plate["visible"]:.0%} of it not behind the arm)'))
        return log
    c = plate['center']
    log['plate'] = {k: v for k, v in plate.items() if k != 'outline_px'}
    say(f'plate at x {c[0] * 100:.1f}, y {c[1] * 100:.1f} cm (outline fit {plate["iou"]:.2f})')
    plan = plan_plate(kin, jm, q0, ps, c, rs, sk, robot_id=opts.get('robot_id'), limits=opts.get('limits'))
    log['plan_s'] = round(time.time() - t0, 1)
    log['plan'] = {k: plan.get(k) for k in ('ok', 'reason', 'checks', 'grasp', 'carry_clearance_mm', 'turn_up_out_mm',
                                            'expected_gap_mm', 'ik_err_mm', 'loc', 'R_insert', 'insert_tilt_deg', 'tilts_tried')}
    if opts.get('preview'):
        cv2.imwrite(opts['preview'], preview(img, cam, plate, ps, rs, plan if plan['ok'] else None))
    if not plan['ok']:
        log['result'] = 'no_plan'
        say(f'no plan: {plan["reason"]}')
        return log
    ck = plan['checks']
    say(f'plan ({log["plan_s"]} s): {ck["duration_s"]:.0f} s at full speed; the plate carried '
        f'{ck["plate_over_rack_top_mm"]:.0f} mm over the rack\'s top; joints at most '
        f'{max(ck["max_joint_speed_deg_s"]):.0f} deg/s')
    if not opts.get('execute'):
        log['result'] = 'dry_run'
        return log
    speed = opts.get('speed', 0.5)
    try:
        go = opts.get('yes') or ask(f'\nRun it at {speed:.0%} speed? The arm will move. [type yes] ').strip() == 'yes'
    except (KeyboardInterrupt, EOFError):
        go = False
    if not go:
        say('cancelled: nothing moved')
        log['result'] = 'cancelled'
        return log
    ex = opts.get('executor') or HoldingExecutor(arm, jm, clock, kin, speed=speed)
    limits = opts.get('limits')
    if limits is None and opts.get('robot_id'):              # the same joint ranges the plan was checked against
        from home.rimgrasp import real_limits
        limits = real_limits(jm, opts['robot_id'])
    segs = dict(plan['segments'])
    res = log.setdefault('execution', {})
    firm = hasattr(arm, 'firm_grip')
    try:
        say('approach')
        ex.run(segs['approach'], 'approach')
        say('grasp the brim')
        ex.run(segs['grasp'], 'grasp')
        ok, g = grip_state(arm, jm, kin, ps)
        res['grip_after_close'] = g
        if not ok:
            say(f'the jaws stopped at a {g["gap_mm"]:.0f} mm gap ({g["why"]}): letting go and backing off')
            ex.run(plan['abort'][0][1], 'abort')
            log['result'] = 'grasp_miss'
            return log
        if firm:
            res['firm_grip'] = arm.firm_grip(True)
        q_hold = kin.q_for_gap(max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - GRIP_SQUEEZE))
        segs = dict(ease_grip(list(segs.items()), q_hold))
        res['hold_gap_mm'] = round(max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - GRIP_SQUEEZE) * 1000, 1)
        say(f'holding the brim (gap {g["gap_mm"]:.0f} mm); standing it up')
        ex.run(segs['turn_up'], 'turn_up')
        ok, g = grip_state(arm, jm, kin, ps)
        res['grip_after_turn'] = g
        if not ok:
            say(f'lost the plate while turning it up ({g["why"]}); stopping here (the arm holds where it is)')
            log['result'] = 'dropped'
            return log
        say('carry over the rack')
        ex.run(segs['carry'], 'carry')
        ex.run(segs['hover'], 'hover')
        tail = [('insert', segs['insert']), ('release', segs['release']), ('return', segs['return'])]
        if opts.get('pause', True):
            du = dv = 0.0
            q_now = plan['q_hover']
            while True:
                ans = ask('\nThe plate is above the slot. Enter: put it in. Or a correction in mm, "along,across" '
                          '(along the row away from the robot +, across to the robot\'s left +), e.g. 4,-2: ').strip()
                if not ans:
                    break
                sh = parse_shift(ans)
                if sh is None:
                    say('type two numbers in mm, like -5,0 (or just Enter)')
                    continue
                a_, b_ = sh
                if max(abs(du + a_), abs(dv + b_)) > MAX_SHIFT:
                    say(f'that is more than {MAX_SHIFT * 1000:.0f} mm from the planned slot: measure the slot again '
                        f'(--slot-cm) and start over')
                    continue
                rp = replan_descent(kin, q_now, ps, plan, rs, du + a_, dv + b_, sk, limits)
                if not rp['ok']:
                    say(f'cannot go there ({rp.get("why", "")}); try a smaller correction')
                    continue
                du, dv = du + a_, dv + b_
                rsegs = dict(ease_grip(rp['segments'], q_hold))
                ex.run(rsegs['shift'], 'shift')
                q_now = rsegs['shift'][-1]
                tail = [('insert', rsegs['insert']), ('release', rsegs['release']), ('return', rsegs['return'])]
                res['shift_mm'] = [round(du * 1000, 1), round(dv * 1000, 1)]
                say(f'moved: now {du * 1000:+.0f} mm along, {dv * 1000:+.0f} mm across')
        for name, Q in tail:
            if name == 'release' and firm:
                arm.firm_grip(False)
            say({'insert': 'into the slot', 'release': 'let go', 'return': 'back to rest'}[name])
            ex.run(Q, name)
        log['result'] = 'done'
    except Abort as e:
        say(f'\nSTOPPED: {e}')
        log['result'] = 'stopped'
        res['reason'] = str(e)
        return log
    except (KeyboardInterrupt, EOFError):
        ex.stop_here()
        say('\nSTOPPED: stopped by you (Ctrl-C); the arm holds its position')
        log['result'] = 'stopped'
        res['reason'] = 'Ctrl-C'
        return log
    finally:
        log['executor'] = ex.log[::5]
    # look again: is the plate off the table, and does something plate-coloured stand in the slot?
    clock.sleep_until(clock.now() + 0.5)
    img2 = camera.read()
    p2 = find_plate(img2, cam, ps, rs, ignore=kin.silhouette_px(cam, jm.to_q(arm.read()), img2.shape))
    on_table = p2 is not None and p2['iou'] >= MIN_FIT and np.hypot(*(p2['center'] - c)) < ps.R
    in_slot = colour_fraction(img2, slot_region_px(cam, rs, ps), ps.colour)
    log['after'] = dict(still_on_table=bool(on_table), slot_plate_colour=round(in_slot, 2))
    if opts.get('preview'):
        cv2.imwrite(opts['preview'].replace('.jpg', '_after.jpg'), preview(img2, cam, p2, ps, rs, None))
    say('the plate is still on the table!' if on_table else 'the plate has left the table; '
        + (f'the slot shows plate colour ({in_slot:.0%})' if in_slot > 0.25 else
           f'but the slot shows little plate colour ({in_slot:.0%}): look at the rack'))
    return log


def rs_colour(rs):
    return getattr(rs, 'colour', None) or 'teal'


# ------------------------------------------------------------------------------------------------ command line
def load_or_default(path, cls, **over):
    if os.path.exists(path):
        obj = cls(**json.load(open(path)))
    else:
        obj = cls(**over)
        json.dump(spec_dict(obj), open(path, 'w'), indent=1)
        print(f'wrote default {path}: measure your {"plate" if cls is PlateSpec else "rack"} and edit it')
    return obj


LEROBOT_CAL = os.path.expanduser('~/.cache/huggingface/lerobot/calibration/robots/so_follower/{}.json')
AFTER_STOP = ('The arm holds where it is (motors on). If the plate is still in the jaws, hold it and pull it out (the '
              'gripper softens a few seconds after a stop); then ./plate --rest (python -m home.plate --rest --execute)')


def missing_setup(a):
    """What the run needs before it opens anything: [(what, how to fix)], empty when all is there."""
    d, out = a.calib_dir, []
    if not os.path.isdir(d):
        out.append((f'{os.path.abspath(d)} (the calibration folder)', 'run from v2d_demo/, or pass --calib-dir'))
    for f, how in (('joint_map.json', 'kit step 1 (python -m home.step1_joints), or calib_from_poses.py'),
                   ('camera.json', 'kit step 3 (python -m home.step3_camera), or calib_from_poses.py')):
        if os.path.isdir(d) and not os.path.exists(os.path.join(d, f)):
            out.append((os.path.join(d, f), how))
    cal = LEROBOT_CAL.format(a.robot_id)
    if not os.path.exists(cal):
        out.append((cal, f'lerobot-calibrate --robot.type=so101_follower --robot.id={a.robot_id} (or --robot-id)'))
    if not os.path.exists(a.port):
        import glob
        cands = sorted(glob.glob('/dev/tty.usbmodem*') + glob.glob('/dev/ttyACM*'))
        out.append((f'{a.port} (the arm\'s USB port)', 'is the arm plugged in and powered? ' + (
            f'ports there now: {", ".join(cands)}' if cands else 'no USB serial port found at all (ls /dev/tty.usbmodem*)')
            + '; pass the follower\'s port with --port'))
    return out


def check(a):
    """--check: everything a run needs, without moving the arm (it only reads the servos; torque is not touched)."""
    ok = True

    def line(good, what, note=''):
        nonlocal ok
        ok &= bool(good)
        print(f'  [{"ok" if good else "!!"}] {what}' + (f': {note}' if note else ''))
    print('python packages:')
    for mod in ('numpy', 'cv2', 'scipy', 'mujoco', 'trimesh', 'robot_descriptions', 'scservo_sdk'):
        try:
            __import__(mod)
            line(True, mod)
        except Exception as e:
            line(False, mod, f'{type(e).__name__}: {e}' + (' (pip install feetech-servo-sdk)'
                                                             if mod == 'scservo_sdk' else ''))
    print('files:')
    miss = missing_setup(a)
    for what, how in miss:
        line(False, what, how)
    d = a.calib_dir
    for f in ('plate.json', 'rack.json'):
        p = os.path.join(d, f)
        line(True, p, 'there' if os.path.exists(p) else 'missing: written with defaults on the first run; measure '
                                                         'and edit it')
    if miss:
        print('fix the files above first')
        return 1
    try:
        jm = JointMap.load(os.path.join(d, 'joint_map.json'))
        cam = CamModel.load(os.path.join(d, 'camera.json'))
        kin = Kin()
        line(True, 'calibration files load')
    except Exception as e:
        line(False, 'calibration files load', f'{type(e).__name__}: {e}')
        return 1
    print('arm (read only):')
    from home.auto import at_rest_pose, open_arm, open_camera
    arm = camera = None
    try:
        a.execute = False                                   # connect without switching torque on
        try:
            arm = open_arm(a)
            q = jm.to_q(arm.read())
            line(True, f'all 6 servos answer on {a.port}')
            line(at_rest_pose(kin, q), 'the arm is at rest', '' if at_rest_pose(kin, q) else
                 'fold it onto its rest stops by hand (or ./plate --rest)')
            if hasattr(arm, 'gripper'):
                g = arm.gripper()
                line(g['temp_c'] < 50, f'gripper at {g["pct"]:.1f} %, {g["temp_c"]} C')
        except Exception as e:
            line(False, f'servos on {a.port}', f'{type(e).__name__}: {e}')
        print('webcam:')
        try:
            camera = open_camera(a)
            img = camera.read()
            line(True, f'frames arrive ({img.shape[1]}x{img.shape[0]})')
            if tuple(cam.size) != (img.shape[1], img.shape[0]):
                line(False, 'frame size', f'camera.json was calibrated at {cam.size[0]}x{cam.size[1]}')
            ps = PlateSpec(**json.load(open(os.path.join(d, 'plate.json')))) if os.path.exists(
                os.path.join(d, 'plate.json')) else PlateSpec()
            n_plate = int((colour_mask(img, ps.colour) > 0).sum())
            line(n_plate > 500, f'{ps.colour} pixels in view: {n_plate}', '' if n_plate > 500 else 'is the plate there?')
        except Exception as e:
            line(False, 'webcam', f'{type(e).__name__}: {e} (open the "robot webcam" tab in Chrome)')
    finally:
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()
    print('all good: next ./plate --dry' if ok else 'not ready: see the [!!] lines')
    return 0 if ok else 1


def main():
    try:
        return _main()
    except KeyboardInterrupt:                               # outside the run (opening the arm or the webcam, looking)
        print('\nstopped by you (Ctrl-C) before the arm moved')
        return 1
    except Abort as e:                                      # --rest stopped on the way (Ctrl-C, a stall)
        print(f'\nSTOPPED: {e}\n{AFTER_STOP}')
        return 1


def _main():
    from home.auto import at_rest_pose, go_rest, lock_arm, open_arm, open_camera
    from home.camtrack import follow
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', default='/dev/tty.usbmodem5B3E0890521')
    ap.add_argument('--robot-id', default='my_follower')
    ap.add_argument('--backend', default='raw', choices=['raw', 'lerobot'])
    ap.add_argument('--camera', default='browser', help='"browser" (macOS without camera permission), or an index')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--calib-dir', default='home_calib')
    ap.add_argument('--slot-cm', default=None, help='x,y of the slot\'s middle in cm from the pan axis (saved)')
    ap.add_argument('--speed', type=float, default=0.5, help='fraction of the planned speed')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--yes', action='store_true', help='do not ask before moving')
    ap.add_argument('--no-pause', dest='pause', action='store_false', help='do not stop above the slot')
    ap.add_argument('--rest', action='store_true', help='only bring the arm back to rest and switch it off')
    ap.add_argument('--check', action='store_true', help='check the set-up (packages, files, port, servos, webcam) '
                                                          'without moving the arm')
    a = ap.parse_args()
    d = a.calib_dir
    if a.check:
        return check(a)
    miss = missing_setup(a)
    if miss:
        raise SystemExit('not ready:\n' + '\n'.join(f'  - missing {w}: {h}' for w, h in miss))
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    kin = Kin()
    ps = load_or_default(os.path.join(d, 'plate.json'), PlateSpec)
    rack_path = os.path.join(d, 'rack.json')
    rs = load_or_default(rack_path, RackSpec, slot_x=0.27, slot_y=0.0)
    if a.slot_cm:
        try:
            rs.slot_x, rs.slot_y = (float(v) / 100 for v in a.slot_cm.replace(' ', '').split(','))
        except ValueError:
            raise SystemExit(f'--slot-cm takes x,y in cm, like 27,5 (got {a.slot_cm!r})')
        if not (0.10 < rs.slot_x < 0.45 and abs(rs.slot_y) < 0.35):
            raise SystemExit(f'--slot-cm {a.slot_cm}: x is forward from the pan axis and y to the robot\'s left, in '
                             f'cm; that slot is out of the arm\'s reach')
        json.dump(spec_dict(rs), open(rack_path, 'w'), indent=1)
        print(f'slot at x {rs.slot_x * 100:.1f}, y {rs.slot_y * 100:.1f} cm (saved in {rack_path})')
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'), plate_spec=spec_dict(ps), rack_spec=spec_dict(rs))
    arm = camera = None
    try:
        arm = open_arm(a)
        q0 = jm.to_q(arm.read())
        if not at_rest_pose(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): ./plate --rest '
                             '(python -m home.plate --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        img = camera.read()
        ref_path = os.path.join(d, 'camera_ref.jpg')
        if os.path.exists(ref_path):
            cam2, rep = follow(cam, cv2.imread(ref_path), img)
            log['camera_check'] = rep
            if cam2 is not cam:
                print(f'the webcam view moved {rep["view_shift_px"]:.0f} px since calibration: followed it')
                cam = cam2
                cam.save(os.path.join(d, 'camera.json'))
                cv2.imwrite(ref_path, img)
        opts = dict(speed=a.speed, execute=a.execute, yes=a.yes, pause=a.pause, robot_id=a.robot_id,
                    preview=os.path.join(d, 'plate_preview.jpg'))
        run(arm, camera, Clock(), cam, jm, kin, ps, rs, q0, opts, log=log)
        print(f'preview: {opts["preview"]}')
        if log.get('result') in ('done', 'grasp_miss') and a.backend == 'raw':
            arm.release()
            print('at rest: motors off')
        elif log.get('result') in ('stopped', 'dropped'):
            print(AFTER_STOP)
    finally:
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        p = os.path.join(d, 'runs', f'{stamp}_plate.json')
        json.dump(log, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    sys.exit(main())
