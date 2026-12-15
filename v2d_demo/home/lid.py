"""Put the lid on the pot, the way the person in the V2D video does (episode 2 "Pot_with_lid"; skill_lid.json): pick
the lid up from the table by its knob, carry it over the pot along the video's path, hover, lower it slowly onto the
pot, let go. One command, the webcam and the arm, like plate.py and pour.py.

    python -m home.lid                     # dry run: look, plan, save home_calib/lid_preview.jpg; no motion
    python -m home.lid --execute           # do it: asks to confirm, pauses above the pot (see below)
    python -m home.lid --execute --record  # ... and film it with the webcam (home_calib/runs/<time>_lid/webcam.mp4)
    python -m home.lid --rest --execute    # after a stop partway: back to rest, motors off

Set-up:
  - the pot, open, 17-24 cm from the base (the pan axis); the lid lying flat, right side up, on the table beside it,
    16-26 cm from the base, its edge 3 cm or more from the pot's handles
  - pot.json, lid.json: their sizes (ruler; written with the webcam's estimates of the owner's toy pot on the first
    run). The lid needs a knob in the middle of its top: the jaws hold it from above.
  - home_calib/joint_map.json and camera.json from the kit's calibration

What it does:
  1. finds the pot (the bright blob that holds the pot's colour, fitted with the pot's body and handles) and the lid
     (the other bright blob, a disc at its height); the arm at rest is left out of both
  2. plans the whole move (lidplan.py) and checks it: reach, servo ranges, joint speeds, the hand clear of the table,
     the pot and the lid, the carried lid clear of the pot's rim and handles; saves a preview
  3. with --execute: runs it at half speed. After closing on the knob it checks the jaw gap: on nothing, it opens and
     backs off
  4. hovering over the pot it stops and asks: Enter puts the lid on; or type a correction in mm, "along,across"
     (away from the robot +, to the robot's left +, e.g. -5,0), and it moves the lid there and asks again. Look from
     the side: the lid should be right above the pot
  5. lowers it at the video's last-descent speed, lets go, comes back to rest and goes limp; looks again and says
     whether the lid has left the table and covers the pot's opening
Every run is logged to home_calib/runs/<time>_lid.json. Ctrl-C stops the arm where it is.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.executor import Abort  # noqa: E402
from home.finder import COLOURS  # noqa: E402
from home.kitrun import (HoldingExecutor, add_kit_args, after_stop, check, fade, feel, missing_setup,  # noqa: E402,F401
                         paper_white, parse_shift, shifted, start_camera)
from home.lidplan import LidSpec, PotSpec, load_skill, plan_lid, replan_lower, spec_dict  # noqa: E402
from home.lidsee import find_lid, find_pot, lid_polys, opening_colour  # noqa: E402
from home.rig import Clock, JointMap, Kin  # noqa: E402
from home.vision import CamModel  # noqa: E402

MIN_FIT_POT = 0.70       # model match below which the pot is not taken as found
MIN_FIT_LID = 0.80       # ... the lid
GOOD_FIT_POT, LOOK_TRIES = 0.82, 4      # a pot fit below this: look again at new frames, up to this many in all (best kept)
MIN_VISIBLE = 0.6        # share of the outline that must be outside the arm
GAP_NOTHING = 0.0075     # jaws closer than this: closed on nothing. An empty close reads the model's 5.9 mm limit;
                         # the 14 mm knob read 11.1 mm closed and 9.3 mm (load 58) after the carry under firm_grip, so
                         # the old 10 mm called a held lid "lost" (real run 2026-12-13 20:53)
GAP_BELOW, GAP_ABOVE = 0.012, 0.010     # jaw gap accepted around the knob's width (the reading is a few mm off)
GRIP_SQUEEZE = 0.010     # once the knob is found, the jaw is held this far inside the gap it closed to (firm_grip
                         # also raises the gripper's torque cap while it holds): the lid hangs from the knob and must not
                         # turn in the jaws
HOLD_SEGMENTS = ('carry', 'shift', 'lower', 'probe_seat')
TOUCH_HIGH = 0.015       # a touch this much higher than the lid's top should be: not the lid (the descent starts
                         # ABOVE over the knob's top): back off. Lower than that it may be the lid (its height in
                         # lid.json, the arm's calibration) or a jaw on the knob's top: the grasp goes on, and the grip
                         # check after it finds the jaws closed on nothing if it was the knob
MAX_SHIFT = 0.03         # a correction typed in at the pause, at most
FILES = ('lid.json', 'pot.json')


def good(f, min_fit):
    return f is not None and f['iou'] >= min_fit and f['visible'] >= MIN_VISIBLE


def preview(img, cam, pot_fit, lid_fit, plan):
    vis = img.copy()
    for f, col in ((pot_fit, (0, 200, 255)), (lid_fit, (0, 255, 0))):
        if f is not None:
            for poly in f['outline_px']:
                cv2.polylines(vis, [np.round(np.asarray(poly)).astype(np.int32)], True, col, 2, cv2.LINE_AA)
    if plan is not None and 'segments' in plan:
        segs = dict(plan['segments'])
        try:
            from home.preview import Ghost
            g = Ghost(cam)
            vis = g.overlay(vis, [segs['grasp'][-1], segs['carry'][-1]], [(60, 200, 60), (200, 200, 200)])
            g.r.close()
        except Exception as e:                                  # no OpenGL: the path alone still helps
            cv2.putText(vis, f'(no ghost: {type(e).__name__})', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        uv = cam.project(np.array(plan['tcp_path'])).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, 'green: the lid; orange: the pot (body and handles); magenta: hand path', (10, vis.shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(vis, 'arm ghosts: green at the grasp, grey hovering over the pot', (10, vis.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


def look(img, cam, kin, q, pot, lid, near_lid=None):
    arm_px = kin.silhouette_px(cam, q, img.shape, pad_px=6)
    pf = find_pot(img, cam, pot, ignore=arm_px)
    lf = find_lid(img, cam, lid, pot_mask=None if pf is None else pf['mask'], ignore=arm_px,
                  near=near_lid, near_r=None if near_lid is None else lid.R + 0.03)
    return pf, lf


# ------------------------------------------------------------------------------------------------ the grip
def grip_state(arm, jm, kin, lid):
    """Did the jaws close on the knob? Not on nothing, not stopped wider than the knob, not closed further than the
    knob is wide; with the raw backend also a load on the gripper."""
    q = jm.to_q(arm.read())
    gap = float(kin.gap(q[5]))
    g = dict(gap_mm=round(gap * 1000, 1), knob_mm=round(lid.knob_diameter * 1000, 1))
    if hasattr(arm, 'gripper'):
        g.update(arm.gripper())
    if gap < max(GAP_NOTHING, float(kin.rb.jaw_gap[0]) + 0.001):
        return False, {**g, 'why': 'closed on nothing'}
    if gap > lid.knob_diameter + GAP_ABOVE:
        return False, {**g, 'why': 'stopped wider than the knob: on something else'}
    if gap < lid.knob_diameter - GAP_BELOW:
        return False, {**g, 'why': 'closed further than the knob is wide: slipped off it'}
    if 'load' in g and g['load'] <= 8:
        return False, {**g, 'why': 'no squeeze on the gripper'}
    return True, g


def ease_grip(segs, q_hold):
    """The jaw's target in the segments that carry the lid set to q_hold (the release only opens from there)."""
    out = []
    for name, Q in segs:
        Q = np.array(Q, float)
        if name in HOLD_SEGMENTS:
            Q[:, 5] = q_hold
        elif name == 'release':
            Q[:, 5] = np.maximum(Q[:, 5], q_hold)
        out.append((name, Q))
    return out


# ------------------------------------------------------------------------------------------------ touches
# ------------------------------------------------------------------------------------------------ the run
SAY = dict(lower='down onto the pot', release='let go', **{'return': 'back to rest'})


def run(arm, camera, clock, cam, jm, kin, lid, pot, q0, opts, say=print, ask=None, log=None):
    """Look, plan and (opts['execute']) do it. opts: speed, execute, yes, pause, robot_id, limits, preview (a path),
    executor. Returns the log dict; log['result'] is one of not_found, no_plan, dry_run, cancelled, grasp_miss,
    dropped, stopped, done."""
    log = {} if log is None else log
    ask = ask or (lambda prompt: input(prompt))
    sk = load_skill()
    img = camera.read()
    paper_white(img, cam, opts.get('calib_dir'), log)
    t0 = time.time()
    pf, lf = look(img, cam, kin, q0, pot, lid)
    for _ in range(LOOK_TRIES - 1):         # a weak pot fit can be the handle model stuck ~12 deg turned, its centre
        if pf is not None and pf['iou'] >= GOOD_FIT_POT:        # ~1 cm off (2026-12-13 21:31/21:34: 0.73/0.72 at
            break                                              # phi 79-85 deg, 0.86 at 94-97 on the next frame)
        img2 = camera.read()
        paper_white(img2, cam, opts.get('calib_dir'), log)
        pf2, lf2 = look(img2, cam, kin, q0, pot, lid)
        if pf2 is not None and (pf is None or pf2['iou'] > pf['iou']):
            img, pf, lf = img2, pf2, lf2
    for key, f in (('pot_fit', pf), ('lid_fit', lf)):
        if f is not None:
            log[key] = dict(iou=round(f['iou'], 3), visible=round(f['visible'], 3))
    if not (good(pf, MIN_FIT_POT) and good(lf, MIN_FIT_LID)):
        if opts.get('preview'):
            cv2.imwrite(opts['preview'], preview(img, cam, pf, lf, None))
        log['result'] = 'not_found'
        for f, s, mf in ((pf, pot, MIN_FIT_POT), (lf, lid, MIN_FIT_LID)):
            if not good(f, mf):
                say(f'no {s.name} found on the table' + ('' if f is None else
                    f' (the best blob matches its outline {f["iou"]:.0%}, {f["visible"]:.0%} of it not behind the arm)'))
        return log
    c_pot, c_lid = pf['center'], lf['center']
    log['pot'] = dict(center=c_pot.tolist(), phi_deg=round(float(np.degrees(pf['phi'])), 1))
    log['lid'] = dict(center=c_lid.tolist())
    open0 = opening_colour(img, cam, pot, c_pot)
    say(f'pot at x {c_pot[0] * 100:.1f}, y {c_pot[1] * 100:.1f} cm ({np.hypot(*c_pot) * 100:.1f} cm from the base, fit '
        f'{pf["iou"]:.2f}); lid at x {c_lid[0] * 100:.1f}, y {c_lid[1] * 100:.1f} cm ({np.hypot(*c_lid) * 100:.1f} cm, '
        f'fit {lf["iou"]:.2f})')
    limits = opts.get('limits')
    if limits is None and opts.get('robot_id'):
        from home.rimgrasp import real_limits
        limits = real_limits(jm, opts['robot_id'])
    c_aim = c_pot                           # where the hand puts the lid down: the pot's centre, or moved by --aim
    if opts.get('aim') is not None:         # (a known offset seen at an earlier run's pause: the lid hung that far
        u = c_pot / np.linalg.norm(c_pot)   # off the hand's mark, from the camera/arm calibration or the grasp)
        c_aim = c_pot + opts['aim'][0] * u + opts['aim'][1] * np.array([-u[1], u[0]])
        log['aim_mm'] = [round(x * 1000, 1) for x in opts['aim']]
        say(f'aiming {opts["aim"][0] * 1000:+.0f} mm along, {opts["aim"][1] * 1000:+.0f} mm across from the pot\'s '
            f'centre (--aim)')
    plan = plan_lid(kin, jm, q0, lid, c_lid, pot, c_aim, sk, robot_id=None, limits=limits,
                    flow=opts.get('flow', True), pause=opts.get('pause', True))
    log['plan_s'] = round(time.time() - t0, 1)
    log['plan'] = {k: plan.get(k) for k in ('ok', 'reason', 'checks', 'grasp', 'side', 'tried', 'expected_gap_mm',
                                            'grip_mm', 'hover_mm', 'descent_mm_s', 'scale', 'lid_from_base_cm',
                                            'pot_from_base_cm')}
    if opts.get('preview'):
        cv2.imwrite(opts['preview'], preview(img, cam, pf, lf, plan if plan['ok'] else None))
    if not plan['ok']:
        log['result'] = 'no_plan'
        say(f'no plan: {plan["reason"]}')
        return log
    ck = plan['checks']
    say(f'plan ({log["plan_s"]} s): {ck["duration_s"]:.0f} s at full speed; the lid carried {ck["lid_over_rim_mm"]:.0f} '
        f'mm over the pot\'s rim, tilted at most {ck["lid_tilt_deg"]:.0f} deg; hover {plan["hover_mm"]:.0f} mm, down at '
        f'{plan["descent_mm_s"]:.0f} mm/s; joints at most {max(ck["max_joint_speed_deg_s"]):.0f} deg/s')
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
    segs = dict(plan['segments'])
    tc = plan['touch']
    res = log.setdefault('execution', {})
    firm = hasattr(arm, 'firm_grip')
    try:
        say('approach, then feel for the lid')
        dz, touched = feel(ex, kin, [('approach', segs['approach'], tc['watch_from']), ('probe', plan['probe'], 0)],
                           tc['z'])
        res['touch_mm'], res['touched'] = round(dz * 1000, 1), touched
        if touched and dz > TOUCH_HIGH:
            say(f'the jaws touched something {dz * 1000:.0f} mm higher than the lid\'s top should be (the knob\'s top?): '
                f'backing off')
            ex.run(shifted(kin, plan['back_off'], dz)[0][1], 'back_off')
            log['result'] = 'landed_on_knob'
            return log
        say(f'{"touched the lid" if touched else "felt nothing down to"} {dz * 1000:+.0f} mm from where planned: '
            f'grasp the knob there')
        rest = [(n, Q) for n, Q in plan['segments'] if n != 'approach']
        segs = dict(shifted(kin, rest + [('probe_seat', plan['probe_seat'])], dz))
        abort = shifted(kin, plan['abort'], dz)
        ex.run(segs['grasp'], 'grasp')
        ok, g = grip_state(arm, jm, kin, lid)
        res['grip_after_close'] = g
        if not ok:
            say(f'the jaws stopped at a {g["gap_mm"]:.0f} mm gap ({g["why"]}): letting go and backing off')
            ex.run(abort[0][1], 'abort')
            log['result'] = 'grasp_miss'
            return log
        if firm:
            res['firm_grip'] = arm.firm_grip(True)
        hold_gap = max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - GRIP_SQUEEZE)
        q_hold = kin.q_for_gap(hold_gap)
        segs = dict(ease_grip(list(segs.items()), q_hold))
        res['hold_gap_mm'] = round(hold_gap * 1000, 1)
        say(f'holding the knob (gap {g["gap_mm"]:.0f} mm); lift it and carry it over the pot')
        ex.run(segs['carry'], 'carry')
        ok, g = grip_state(arm, jm, kin, lid)
        res['grip_after_carry'] = g
        if not ok:
            say(f'lost the lid on the way ({g["why"]}); stopping here (the arm holds where it is)')
            log['result'] = 'dropped'
            return log
        tail = [(n, segs[n]) for n in ('lower', 'release', 'return')]
        seat = dict(probe=segs['probe_seat'], z=tc['z_seat'] + dz, watch_from=tc['seat_watch_from'])
        if opts.get('pause', True):
            du = dv = 0.0
            q_now = plan['q_pause']
            if opts.get('preview'):                     # the webcam at the pause: the pot's outline (orange) and
                try:                                    # where the hovering lid should be (green)
                    shot = camera.read()
                    z_hov = pot.height + lid.top_on_pot - lid.top + plan['hover_mm'] / 1000
                    for P, col in [(P, (0, 165, 255)) for P in pf['outline_px']] + \
                                  [(P, (0, 255, 0)) for P in lid_polys(cam, lid, c_pot, z_hov)]:
                        cv2.polylines(shot, [np.round(np.asarray(P)).astype(np.int32)], True, col, 1)
                    cv2.imwrite(opts['preview'].replace('_preview', '_pause'), shot)
                except Exception as e:
                    say(f'(no picture at the pause: {e})')
            while True:
                ans = ask('\nThe lid is hovering over the pot. Look from the side: it should be right above it. Enter: '
                          'put it on. Or a correction in mm, "along,across" (away from the robot +, to the robot\'s '
                          'left +), e.g. -5,0: ').strip()
                if not ans:
                    break
                sh = parse_shift(ans)
                if sh is None:
                    say('type two numbers in mm, like -5,0 (or just Enter)')
                    continue
                a_, b_ = sh
                if max(abs(du + a_), abs(dv + b_)) > MAX_SHIFT:
                    say(f'that is more than {MAX_SHIFT * 1000:.0f} mm from the planned spot: put the lid back on the '
                        f'table, move the pot and start over')
                    continue
                rp = replan_lower(kin, q_now, plan, lid, pot, du + a_, dv + b_, limits, dz=dz,
                                  flow=opts.get('flow', True))
                if not rp['ok']:
                    say(f'cannot put it there ({rp.get("why", "")}); try a smaller correction')
                    continue
                du, dv = du + a_, dv + b_
                rsegs = dict(ease_grip(rp['segments'] + [('probe_seat', rp['probe_seat'])], q_hold))
                ex.run(rsegs['shift'], 'shift')
                q_now = rsegs['shift'][-1]
                tail = [(n, rsegs[n]) for n in ('lower', 'release', 'return')]
                seat = dict(probe=rsegs['probe_seat'], z=rp['touch']['z_seat'], watch_from=0)
                res['shift_mm'] = [round(du * 1000, 1), round(dv * 1000, 1)]
                say(f'moved: now {du * 1000:+.0f} mm along, {dv * 1000:+.0f} mm across')
        say(SAY['lower'])
        dz2, touched2 = feel(ex, kin, [('lower', tail[0][1], seat['watch_from']), ('probe_seat', seat['probe'], 0)],
                             seat['z'])
        res['seat_touch_mm'], res['seat_touched'] = round(dz2 * 1000, 1), touched2
        say(f'{"the lid landed" if touched2 else "felt no landing down to"} {dz2 * 1000:+.0f} mm from where planned')
        for name, Q in shifted(kin, tail[1:], dz2):
            if name == 'release' and firm:
                arm.firm_grip(False)
            say(SAY[name])
            ex.run(Q, name)
        log['result'] = 'done'
    except Abort as e:
        say(f'\nSTOPPED: {e}')
        log['result'] = 'stopped'
        res['reason'] = str(e)
        res['stopped_in'] = ex.log[-1]['seg'] if ex.log else None
        return log
    except (KeyboardInterrupt, EOFError):
        ex.stop_here()
        say('\nSTOPPED: stopped by you (Ctrl-C); the arm holds its position')
        log['result'] = 'stopped'
        res['reason'] = 'Ctrl-C'
        res['stopped_in'] = ex.log[-1]['seg'] if ex.log else None
        return log
    finally:
        log['executor'] = ex.log[::5]
    # look again: is the lid off the table, and does it cover the pot's opening?
    clock.sleep_until(clock.now() + 0.5)
    img2 = camera.read()
    paper_white(img2, cam, opts.get('calib_dir'))
    q_end = jm.to_q(arm.read())
    pf2, lf2 = look(img2, cam, kin, q_end, pot, lid, near_lid=c_lid)
    open1 = opening_colour(img2, cam, pot, c_pot)
    after = log['after'] = dict(lid_still_on_table=bool(good(lf2, MIN_FIT_LID)),
                                opening_colour_before=round(open0, 3), opening_colour_after=round(open1, 3))
    if opts.get('preview'):
        cv2.imwrite(opts['preview'].replace('.jpg', '_after.jpg'), preview(img2, cam, pf2, lf2, None))
    if after['lid_still_on_table']:
        say('the lid is still on the table where it was: look at it')
    elif open0 > 0.05 and open1 < 0.5 * open0:
        say(f'the lid has left the table and covers the pot (the pot\'s inside showed {open0:.0%} of its colour, now '
            f'{open1:.0%})')
    else:
        say(f'the lid has left the table; the pot\'s opening shows {open1:.0%} of its colour (before: {open0:.0%}): '
            f'look whether it sits on the pot')
    return log


# ------------------------------------------------------------------------------------------------ command line
def load_or_default(path, cls):
    if os.path.exists(path):
        return cls(**json.load(open(path)))
    obj = cls()
    json.dump(spec_dict(obj), open(path, 'w'), indent=1)
    print(f'wrote default {path}: measure your {obj.name} and edit it')
    return obj


AFTER_STOP = after_stop('the lid', './lid', 'home.lid')


def main():
    try:
        return _main()
    except KeyboardInterrupt:
        print('\nstopped by you (Ctrl-C) before the arm moved')
        return 1
    except Abort as e:
        print(f'\nSTOPPED: {e}\n{AFTER_STOP}')
        return 1


def camera_check(cam, kin, q0, img, d, log):
    """plate.py's check that the webcam has not moved: follow the calibration picture; if that disagrees, the arm at
    rest (in both pictures at the same pose) decides. Returns the camera model to use."""
    from home.camtrack import edge_shift_px, follow, region_shift_px
    ref_path = os.path.join(d, 'camera_ref.jpg')
    if not os.path.exists(ref_path):
        return cam
    ref = cv2.imread(ref_path)
    try:
        cam2, rep = follow(cam, ref, img)
    except RuntimeError as e:                               # too little left to match (the scene changed)
        cam2, rep = None, dict(error=str(e))
    if cam2 is not cam:
        arm_mask = kin.silhouette_px(cam, q0, img.shape, pad_px=25)
        (dx, dy), peak = region_shift_px(ref, img, arm_mask)
        rep['arm_shift_px'], rep['arm_shift_peak'] = [round(dx, 1), round(dy, 1)], round(peak, 3)
        still = np.hypot(dx, dy) < 3.0 and peak > 0.2
        if not still:
            (ex, ey), sc = edge_shift_px(ref, img, arm_mask)
            rep['arm_edge_shift_px'], rep['arm_edge_score'] = [ex, ey], round(sc, 3)
            if np.hypot(ex, ey) < 3.0 and sc > 0.3:
                still, dx, dy = True, ex, ey
        if still:
            print(f'the things on the table changed since calibration, not the webcam (the arm at rest moved '
                  f'{np.hypot(dx, dy):.1f} px in the image): calibration kept')
            cam2 = cam
        elif cam2 is None:
            raise RuntimeError(rep['error'] + f' (and the arm at rest moved {np.hypot(dx, dy):.1f} px in the image, '
                               f'match {peak:.2f})')
    log['camera_check'] = rep
    if cam2 is not cam:
        print(f'the webcam view moved {rep["view_shift_px"]:.0f} px since calibration: followed it')
        cam2.save(os.path.join(d, 'camera.json'))
        cv2.imwrite(ref_path, img)
    return cam2


def _main():
    from home.auto import at_rest_pose, go_rest, lock_arm, open_arm, open_camera
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap)
    ap.add_argument('--no-pause', dest='pause', action='store_false', help='do not stop above the pot')
    ap.add_argument('--aim', default=None, help='put the lid down this far from the pot centre the webcam sees, '
                                               '"along,across" in mm (away from the robot +, to its left +), at most '
                                               '15 mm: an offset seen at an earlier run\'s pause (e.g. --aim=-8,4)')
    ap.add_argument('--no-flow', dest='flow', action='store_false',
                    help='stop between the moves, as until 2026-12-13 (default: they blend into one another)')
    ap.add_argument('--record', action='store_true', help='film the run with the webcam, captioned with the stages: '
                                                         'home_calib/runs/<time>_lid/webcam.mp4')
    ap.add_argument('--knob-clear', type=float, default=None,
                    help='mm the fixed jaw stays off the knob before closing (lidplan.CLEAR, default 6): more when the '
                         'hand lands beside where it was planned (4-20)')
    a = ap.parse_args()
    if a.knob_clear is not None:
        if not 4 <= a.knob_clear <= 20:
            raise SystemExit(f'--knob-clear {a.knob_clear}: between 4 and 20 mm')
        import home.lidplan as _lp
        _lp.CLEAR = a.knob_clear / 1000
    aim = None
    if a.aim is not None:
        aim = parse_shift(a.aim)
        if aim is None or max(abs(aim[0]), abs(aim[1])) > 0.015:
            raise SystemExit(f'--aim {a.aim!r}: two numbers in mm, each at most 15, like --aim=-8,4')
    d = a.calib_dir
    paths = [os.path.join(d, f) for f in FILES]
    if a.check:
        return check(a, files=FILES, in_view=[('the pot', PotSpec().colour)], cmd='./lid')
    miss = missing_setup(a)
    if miss:
        raise SystemExit('not ready:\n' + '\n'.join(f'  - missing {w}: {h}' for w, h in miss))
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    kin = Kin()
    lid = load_or_default(paths[0], LidSpec)
    pot = load_or_default(paths[1], PotSpec)
    for s, p in ((lid, paths[0]), (pot, paths[1])):
        if s.colour not in COLOURS:
            raise SystemExit(f'{p}: colour {s.colour!r} is not one of {", ".join(COLOURS)}')
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'), lid_spec=spec_dict(lid), pot_spec=spec_dict(pot))
    arm = camera = film = None
    say = print
    try:
        arm = open_arm(a)
        q0 = jm.to_q(arm.read())
        if not at_rest_pose(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): ./lid --rest '
                             '(python -m home.lid --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        cam = start_camera(cam, camera.read(), d, kin, q0, log)
        opts = dict(speed=a.speed, execute=a.execute, yes=a.yes, pause=a.pause, flow=a.flow, robot_id=a.robot_id, aim=aim,
                    preview=os.path.join(d, 'lid_preview.jpg'), calib_dir=d)
        if a.record:
            from home.filmrun import Film
            film = Film(camera)
            film.start()
            say = film.say(print)
        run(arm, camera, Clock(), cam, jm, kin, lid, pot, q0, opts, say=say, log=log)
        print(f'preview: {opts["preview"]}')
        if log.get('result') in ('done', 'grasp_miss', 'cancelled', 'no_plan', 'not_found') and a.execute \
                and a.backend == 'raw':
            arm.release()
            print('at rest: motors off')
        elif log.get('result') in ('stopped', 'dropped'):
            print(AFTER_STOP)
    finally:
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        p = os.path.join(d, 'runs', f'{stamp}_lid.json')
        json.dump(log, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
        if film is not None:
            try:
                v = film.save(os.path.join(d, 'runs', f'{stamp}_lid'))
                print(f'video: {v}' if v else 'no webcam frames recorded')
            except Exception as e:
                print(f'could not save the video: {e}')
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    sys.exit(main())
