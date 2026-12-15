"""Pour beads from one cup into another, the way the person in the V2D video pours (episode 21; skill_pour.json):
pick up the cup with the beads, carry it over the target cup, tilt it until it is empty, tilt it back, put it back
where it stood. One command, the webcam and the arm, like plate.py for the plate.

    python -m home.pour                           # dry run: look, plan, save home_calib/pour_preview.jpg; no motion
    python -m home.pour --colours yellow,red      # the cups' colours: the cup with the beads, then the target (saved)
    python -m home.pour --execute                 # do it: asks to confirm, pauses above the target (see below)
    python -m home.pour --execute --no-pause      # no pause above the target
    python -m home.pour --rest --execute          # after a stop partway: back to rest, motors off
    python -m home.pour --into pot --execute      # pour into the pot (lid.py's pot.json and its finder) instead of a cup
    python -m home.pour --into pot --rice --execute   # rice (grains): tipped further (~105-110 deg) and held there
    python -m home.pour --execute --no-flow       # every move from rest to rest (as until 2026-12-13)

Set-up (home/README.md, the pour section):
  - two cups of different colours (home.finder.COLOURS presets; defaults: the cup with the beads yellow, the target
    red), straight or slightly tapered, rigid (the jaws squeeze), the cup with the beads at most 6.0 cm across; or
    the cup and the pot (--into pot: the pot as lid.py knows it, pot.json, and its finder)
  - pour_cup.json, pour_target.json: their sizes (ruler) and colours (written with defaults on the first run: edit)
  - where: the target cup 19-22 cm from the base (the pan axis); the cup with the beads 14-18 cm from the base, 35-45
    deg round to either side of the target, 9 cm or more from it. The arm pours by pitching its wrist, the cup's
    mouth tipping towards the robot, so the target is poured into from its far side. The plan says if it can't.
    With --into pot: the pot's centre 17.5-20.5 cm from the base, from 30 deg right of straight ahead to 5 deg left;
    the cup 14-18 cm from the base, 38-50 deg round from the pot, 11 cm or more from its centre (clear of the
    handles), and no more than 62 deg right of straight ahead (beyond, the owner's webcam may not see it).
  - home_calib/joint_map.json and camera.json from the kit's calibration (step 1 + 3, or calib_from_poses.py)

What it does:
  1. finds both cups by colour and fits their outlines at their measured heights; the arm, and where the nearer cup
     may hide the farther one, are left out of the fits
  2. plans the whole move (pourplan.py) and checks it: reach (the full tilt needs the lip 20-23 cm from the base),
     servo ranges, joint speeds, the hand and the cup clear of the table and of the target cup; saves a preview
  3. with --execute: runs it at half speed. After closing on the cup it checks the jaw gap: on nothing, it opens and
     backs off. It checks again once the cup is lifted.
  4. above the target, tilted to 40 deg (nothing pours yet), it stops and asks: Enter pours; or type a correction in
     mm, "along,across" (away from the robot +, to the robot's left +, e.g. -5,0), and it moves the lip there and
     asks again. Look from the side: the lip should be over the target cup, a little past its middle.
  5. pours, tilts back, puts the cup back where it stood, lets go, comes back to rest and goes limp; looks again and
     reports where the two cups are
With --rice the cup is taken with the gripper leaning back 5-15 deg (it turns into the lean on the way down; the cup
sits tilted that much in the jaws), so the same wrist pitch tips it 5-15 deg further, and the peak is held 2 s longer
(4 s at half speed): a heap of grains stays in a straight cup until its wall slopes down by about the grains' angle of
repose (pourplan.LEAN_RICE, WALL_SLOPE_RICE, HOLD_RICE).
Every run is logged to home_calib/runs/<time>_pour.json. Ctrl-C stops the arm where it is.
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
from home.finder import COLOURS, find_bowl  # noqa: E402
from home.kitrun import (HoldingExecutor, add_kit_args, after_stop, check, missing_setup,  # noqa: E402
                         paper_white, parse_shift, start_camera)
from home.lidplan import PotSpec  # noqa: E402
from home.pourplan import (CupSpec, default_cup, default_target, gap_for_edge, load_skill, plan_pour,  # noqa: E402
                           replan_tail, spec_dict)
from home.rig import Clock, JointMap, Kin  # noqa: E402
from home.vision import CamModel  # noqa: E402

MIN_FIT = 0.6            # outline match below which a coloured patch is not taken for a cup
MIN_VISIBLE = 0.5        # share of a cup's outline that must be outside the arm (and the other cup)
GAP_NOTHING = 0.010      # jaws closer than this: closed on nothing
GAP_BELOW, GAP_ABOVE = 0.012, 0.010     # jaw gap accepted around the cup's width (the encoder reads a few mm off,
                         # more at wide openings: the moving jaw turns as it opens)
GRIP_SQUEEZE = 0.016     # once the cup is found, the jaw is held this far inside the gap it closed to; on the real
                         # arm firm_grip also raises the gripper's torque cap and P gain while it holds. The pour turns
                         # the cup about the jaws' closing axis, and only the squeeze stops it turning in the jaws.
                         # The jaw reading over-reads a 46 mm cup by ~6 mm, so plate.py's 8 mm was ~2 mm past the wall:
                         # home sim dev seed 11011, the cup turned 4.3 deg in the jaws and stayed below 90 deg (not
                         # poured); 16 mm: 1.0 deg, all poured (fully closed: the same)
GRIP_SQUEEZE_TAPERED = 0.004   # a cup wider at the mouth (the owner's: light, thin), with P kept at 32 (firm_grip):
                         # the squeeze's load is about 0.025 % per P x tick of shortfall (the lid's knob: load 58 at P 64,
                         # 36 ticks; it overheated, 2026-12-13), so 4 mm (40 ticks) ~32 %, 6 mm ~49 %, 10 mm ~81 %. Home
                         # sim, rice into the pot, cup centred first (seeds 14000/1/3/4): 4, 6, 8 and 10 mm all held 4 of
                         # 4; the harder, the further the cone creeps out of the jaws (4 mm: 11-14 mm by the tilt back,
                         # 10 mm: 18-24). Not centred, 6 mm dropped 2 of 2 (off the pads' middle); 16 mm slid out lifting
GRIP_HOT_C = 50           # the gripper's temperature (C) above which the pause says so
HOLD_SEGMENTS = ('lift', 'carry', 'shift', 'pour', 'tilt_back', 'put_back')
TILTED = ('carry', 'shift', 'pour', 'tilt_back')
MAX_SHIFT = 0.03         # a correction typed in at the pause, at most (more: move the cups and start over)
FILES = ('pour_cup.json', 'pour_target.json')
POT_FILE = 'pot.json'    # --into pot: the pot as lid.py measures it
TILTED_NOTE = ('The cup may still be tilted, with beads in it. Hold it upright over the target cup (or the towel) '
               'with one hand before you pull it out of the jaws.')


# ------------------------------------------------------------------------------------------------ seeing
def outline_mask(shape, poly):
    """poly: one convex polygon, or (the pot's outline) a list of them."""
    m = np.zeros(shape[:2], np.uint8)
    polys = poly if len(poly) and np.ndim(poly[0]) == 2 else [poly]
    for q in polys:
        cv2.fillConvexPoly(m, np.round(np.asarray(q)).astype(np.int32), 1)
    return m


def is_pot(ts):
    return isinstance(ts, PotSpec)


def find_target(img, cam, ts, ignore=None):
    """The target: a cup (home.finder.find_bowl at its measured height) or the pot (home.lidsee.find_pot, handles and
    all). ignore: uint8, 1 where the picture is covered."""
    if is_pot(ts):
        from home.lidsee import find_pot
        return find_pot(img, cam, ts, ignore=ignore)
    return find_bowl(img, cam, ts.bowl(), z0=0.0, ignore=ignore)


def find_cups(img, cam, cs, ts, ignore=None):
    """Both cups: the largest blob of each colour with its outline fitted (home.finder.find_bowl at the measured
    height). `ignore`: pixels where the arm covers the image. Where the cup nearer the webcam may hide the farther one,
    those pixels are left out of the farther one's fit (a second pass). Returns (cup, target): find_bowl's dicts or
    None."""
    ign = None if ignore is None else (ignore > 0).astype(np.uint8)
    a = find_bowl(img, cam, cs.bowl(), z0=0.0, ignore=ign)
    b = find_target(img, cam, ts, ignore=ign)
    if a is None or b is None:
        return a, b
    C = cam.center
    da = np.linalg.norm(np.r_[a['center'], cs.height / 2] - C)
    db = np.linalg.norm(np.r_[b['center'], ts.height / 2] - C)
    base = np.zeros(img.shape[:2], np.uint8) if ign is None else ign
    if da < db:          # the cup with the beads is nearer the webcam: it may hide part of the target
        b = find_target(img, cam, ts, ignore=base | outline_mask(img.shape, a['outline_px'])) or b
    else:
        a = find_bowl(img, cam, cs.bowl(), z0=0.0, ignore=base | outline_mask(img.shape, b['outline_px'])) or a
    return a, b


def good(f):
    return f is not None and f['iou'] >= MIN_FIT and f['visible'] >= MIN_VISIBLE


def preview(img, cam, cup, tgt, cs, ts, plan):
    vis = img.copy()
    for f, col in ((cup, (0, 255, 0)), (tgt, (0, 200, 255))):
        if f is not None:
            P = f['outline_px']
            P = P if len(P) and np.ndim(P[0]) == 2 else [P]
            cv2.polylines(vis, [np.round(np.asarray(q)).astype(np.int32) for q in P], True, col, 2, cv2.LINE_AA)
    if plan is not None and 'segments' in plan:
        segs = dict(plan['segments'])
        try:
            from home.preview import Ghost
            Q = segs['pour']
            k = Kin()
            q_peak = Q[int(np.argmin([k.tcp(q)[1][2, 2] for q in Q[::5]])) * 5]
            g = Ghost(cam)
            vis = g.overlay(vis, [segs['grasp'][-1], segs['carry'][-1], q_peak],
                            [(60, 200, 60), (200, 200, 200), (255, 120, 60)])
            g.r.close()
        except Exception as e:                                  # no OpenGL: the path alone still helps
            cv2.putText(vis, f'(no ghost: {type(e).__name__})', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        uv = cam.project(np.array(plan['tcp_path'])).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 0, 255), 2, cv2.LINE_AA)
    if plan is not None and plan.get('lip') is not None:
        p = cam.project(np.array(plan['lip']))[0]
        cv2.drawMarker(vis, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
    cv2.putText(vis, f'green: {cs.name}; orange: {ts.name}; red cross: where the lip pours from; magenta: hand path',
                (10, vis.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(vis, 'arm ghosts: green at the grasp, grey at the pause above the target, blue at the peak tilt',
                (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


# ------------------------------------------------------------------------------------------------ the grip
def grip_state(arm, jm, kin, cs):
    """Did the jaws close on the cup? Not on nothing, not stopped wider than the cup (on something else), not closed
    further than the cup is wide (slipped off it); with the raw backend also a load on the gripper."""
    q = jm.to_q(arm.read())
    gap = float(kin.gap(q[5]))
    d = cs.grip_diameter                                      # where the pads touch it (a tapered cup: below the rim)
    g = dict(gap_mm=round(gap * 1000, 1), cup_mm=round(d * 1000, 1))
    if hasattr(arm, 'gripper'):
        g.update(arm.gripper())
    if gap < max(GAP_NOTHING, float(kin.rb.jaw_gap[0]) + 0.001):
        return False, {**g, 'why': 'closed on nothing'}
    hi = d
    if cs.tapered:                                            # the moving pad leans: its top edge, where it meets a
        hi = gap_for_edge(kin, d)                             # tapered cup, is inside the pads' middles that the gap
    if gap > hi + GAP_ABOVE:                                  # reads (owner cup: 43 mm held, up to 52 mm read)
        return False, {**g, 'why': 'stopped wider than the cup: on something else'}
    if gap < d - GAP_BELOW:
        return False, {**g, 'why': 'closed further than the cup is wide: slipped off it'}
    if 'load' in g and g['load'] <= 8:
        return False, {**g, 'why': 'no squeeze on the gripper'}
    return True, g


def ease_grip(segs, q_hold):
    """The jaw's target in the segments that carry the cup set to q_hold (the release only opens from there)."""
    out = []
    for name, Q in segs:
        Q = np.array(Q, float)
        if name in HOLD_SEGMENTS:
            Q[:, 5] = q_hold
        elif name == 'release':
            Q[:, 5] = np.maximum(Q[:, 5], q_hold)
        out.append((name, Q))
    return out


# ------------------------------------------------------------------------------------------------ the run
SAY = dict(pour='pour', tilt_back='tilt back', put_back='put it back where it stood', release='let go',
           **{'return': 'back to rest'})


def run(arm, camera, clock, cam, jm, kin, cs, ts, q0, opts, say=print, ask=None, log=None):
    """Look, plan and (opts['execute']) do it. opts: speed, execute, yes, pause, robot_id, limits, preview (a path),
    executor (an Executor to use instead of a new one). Returns the log dict; log['result'] is one of no_cups,
    no_plan, dry_run, cancelled, grasp_miss, dropped, stopped, done."""
    log = {} if log is None else log
    ask = ask or (lambda prompt: input(prompt))           # looked up when asked (a test may stand in for input)
    sk = load_skill()
    img = camera.read()
    paper_white(img, cam, opts.get('calib_dir'), log)
    t0 = time.time()
    arm_px = kin.silhouette_px(cam, q0, img.shape)          # the arm may hide part of a cup
    cup, tgt = find_cups(img, cam, cs, ts, ignore=arm_px)
    for key, f in (('cup_fit', cup), ('target_fit', tgt)):
        if f is not None:
            log[key] = dict(iou=round(f['iou'], 3), visible=round(f['visible'], 3))
    if not (good(cup) and good(tgt)):
        if opts.get('preview'):
            cv2.imwrite(opts['preview'], preview(img, cam, cup, tgt, cs, ts, None))
        log['result'] = 'no_cups'
        for f, s in ((cup, cs), (tgt, ts)):
            if not good(f):
                say(f'no {s.colour} {s.name} found on the table' + (
                    '' if f is None else f' (the best patch matches its outline {f["iou"]:.0%}, {f["visible"]:.0%} '
                                         f'of it not behind the arm or the other cup)'))
        return log
    c, ct = cup['center'], tgt['center']
    log['cup'] = {k: v for k, v in cup.items() if k != 'outline_px'}
    log['target'] = {k: v for k, v in tgt.items() if k != 'outline_px'}
    say(f'{cs.name} at x {c[0] * 100:.1f}, y {c[1] * 100:.1f} cm ({np.hypot(*c) * 100:.1f} cm from the base); '
        f'{ts.name} at x {ct[0] * 100:.1f}, y {ct[1] * 100:.1f} cm ({np.hypot(*ct) * 100:.1f} cm from the base)')
    limits = opts.get('limits')
    if limits is None and opts.get('robot_id'):              # the joint ranges from the servo calibration
        from home.rimgrasp import real_limits
        limits = real_limits(jm, opts['robot_id'])
    plan = plan_pour(kin, jm, q0, cs, c, ts, ct, sk, robot_id=None, limits=limits, flow=opts.get('flow', True),
                     pause=opts.get('pause', True), rice=opts.get('rice', False))
    log['plan_s'] = round(time.time() - t0, 1)
    log['plan'] = {k: plan.get(k) for k in ('ok', 'reason', 'checks', 'grasp', 'side', 'peak_deg', 'lean_deg', 'lip',
                                            'lip_from_base_cm', 'cup_from_base_cm', 'target_from_base_cm',
                                            'expected_gap_mm', 'tried', 'centre', 'centred_to')}
    if opts.get('preview'):
        cv2.imwrite(opts['preview'], preview(img, cam, cup, tgt, cs, ts, plan if plan['ok'] else None))
    if not plan['ok']:
        log['result'] = 'no_plan'
        say(f'no plan: {plan["reason"]}')
        return log
    ck = plan['checks']
    say(f'plan ({log["plan_s"]} s): {ck["duration_s"]:.0f} s at full speed; peak tilt {plan["peak_deg"]:.0f} deg, the '
        f'lip {plan["lip_from_base_cm"]:.0f} cm from the base; the cup and the hand pass {ck["over_target_mm"]:.0f} mm '
        f'over the target\'s rim; joints at most {max(ck["max_joint_speed_deg_s"]):.0f} deg/s')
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
    res = log.setdefault('execution', {})
    firm = hasattr(arm, 'firm_grip')
    try:
        say('approach')
        ex.run(segs['approach'], 'approach')
        if 'centre' in segs:
            say('push the cup straight out a little (where it stands across the jaws is then known), then over it')
            ex.run(segs['centre'], 'centre')
        say('grasp the cup')
        ex.run(segs['grasp'], 'grasp')
        ok, g = grip_state(arm, jm, kin, cs)
        res['grip_after_close'] = g
        if not ok:
            say(f'the jaws stopped at a {g["gap_mm"]:.0f} mm gap ({g["why"]}): letting go and backing off')
            ex.run(plan['abort'][0][1], 'abort')
            log['result'] = 'grasp_miss'
            return log
        if firm:     # the overload protection raised (it would let go partway); the P gain doubled only for a
            # straight cup: the squeeze's load is about P x the jaw's shortfall, and a tapered cup keeps LeRobot's P 32
            saved = getattr(arm, 'grip_saved', None)
            res['firm_grip'] = (arm.firm_grip(True, p_gain=saved[3]) if cs.tapered and saved
                                else arm.firm_grip(True))
        squeeze = GRIP_SQUEEZE_TAPERED if cs.tapered else GRIP_SQUEEZE
        hold_gap = max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - squeeze)
        q_hold = kin.q_for_gap(hold_gap)
        segs = dict(ease_grip(list(segs.items()), q_hold))
        res['hold_gap_mm'] = round(hold_gap * 1000, 1)
        say(f'holding the cup (gap {g["gap_mm"]:.0f} mm); lift')
        ex.run(segs['lift'], 'lift')
        ok, g = grip_state(arm, jm, kin, cs)
        res['grip_after_lift'] = g
        if not ok:
            say(f'lost the cup while lifting it ({g["why"]}); stopping here (the arm holds where it is)')
            log['result'] = 'dropped'
            return log
        say(f'carry it over the {ts.name}')
        ex.run(segs['carry'], 'carry')
        if hasattr(arm, 'gripper'):          # the squeeze's load and the gripper's temperature (it overheated holding
            gr = res['gripper_after_carry'] = arm.gripper()             # the lid's knob at load 58, 2026-12-13)
            say(f'gripper: load {gr["load"]:.0f} %, {gr["temp_c"]} C' +
                (' (hot: do not wait long at the pause)' if gr['temp_c'] >= GRIP_HOT_C else ''))
        tail = [(n, segs[n]) for n in ('pour', 'tilt_back', 'put_back', 'release', 'return')]
        if opts.get('pause', True):
            du = dv = 0.0
            q_now = plan['q_pause']
            while True:
                ans = ask(f'\nThe cup is over the {ts.name}, tilted 40 deg (nothing pours yet). Look from the side: '
                          f'the lip should be above the {ts.name}, a little past its middle. Enter: pour. Or a '
                          'correction in mm, "along,across" (away from the robot +, to the robot\'s left +), e.g. -5,0: '
                          ).strip()
                if not ans:
                    break
                sh = parse_shift(ans)
                if sh is None:
                    say('type two numbers in mm, like -5,0 (or just Enter)')
                    continue
                a_, b_ = sh
                if max(abs(du + a_), abs(dv + b_)) > MAX_SHIFT:
                    say(f'that is more than {MAX_SHIFT * 1000:.0f} mm from the planned spot: put the cups back, move '
                        f'the target cup and start over')
                    continue
                rp = replan_tail(kin, q_now, plan, cs, ts, du + a_, dv + b_, sk, limits)
                if not rp['ok']:
                    say(f'cannot pour from there ({rp.get("why", "")}); try a smaller correction')
                    continue
                du, dv = du + a_, dv + b_
                rsegs = dict(ease_grip(rp['segments'], q_hold))
                ex.run(rsegs['shift'], 'shift')
                q_now = rsegs['shift'][-1]
                tail = [(n, rsegs[n]) for n in ('pour', 'tilt_back', 'put_back', 'release', 'return')]
                res['shift_mm'] = [round(du * 1000, 1), round(dv * 1000, 1)]
                say(f'moved: now {du * 1000:+.0f} mm along, {dv * 1000:+.0f} mm across')
        for name, Q in tail:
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
    # look again: where are the two cups now?
    clock.sleep_until(clock.now() + 0.5)
    img2 = camera.read()
    paper_white(img2, cam, opts.get('calib_dir'))
    cup2, tgt2 = find_cups(img2, cam, cs, ts, ignore=kin.silhouette_px(cam, jm.to_q(arm.read()), img2.shape))
    after = log['after'] = {}
    if good(cup2):
        after['cup_back_mm'] = round(float(np.hypot(*(cup2['center'] - c))) * 1000, 1)
    if good(tgt2):
        after['target_moved_mm'] = round(float(np.hypot(*(tgt2['center'] - ct))) * 1000, 1)
    if opts.get('preview'):
        cv2.imwrite(opts['preview'].replace('.jpg', '_after.jpg'), preview(img2, cam, cup2, tgt2, cs, ts, None))
    say((f'the cup is back, {after["cup_back_mm"]:.0f} mm from where it stood' if 'cup_back_mm' in after else
         f'the {cs.name} is not seen on the table: look at it') + '; ' +
        (f'the {ts.name} has moved {after["target_moved_mm"]:.0f} mm' if 'target_moved_mm' in after else
         f'the {ts.name} is not seen: look at it'))
    return log


# ------------------------------------------------------------------------------------------------ command line
def load_or_default(path, make):
    if os.path.exists(path):
        return CupSpec(**json.load(open(path)))
    obj = make()
    json.dump(spec_dict(obj), open(path, 'w'), indent=1)
    print(f'wrote default {path}: measure your {obj.name} and edit it')
    return obj


AFTER_STOP = after_stop('the cup', './pour', 'home.pour')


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap)
    ap.add_argument('--colours', default=None, help='the cups\' colours, the cup with the beads first, e.g. yellow,red '
                                                    '(home.finder.COLOURS names; saved)')
    ap.add_argument('--no-pause', dest='pause', action='store_false', help='do not stop above the target')
    ap.add_argument('--into', choices=('cup', 'pot'), default='cup',
                    help='pour into the target cup (pour_target.json) or the pot (pot.json, as lid.py)')
    ap.add_argument('--rice', action='store_true',
                    help='rice or other grains: the cup taken leaning in the jaws and tipped further (to ~105-110 '
                         'deg, not ~95), held at the peak (pourplan.LEAN_RICE, WALL_SLOPE_RICE, HOLD_RICE)')
    ap.add_argument('--no-flow', dest='flow', action='store_false',
                    help='every move from rest to rest (as until 2026-12-13), not run into one another')
    a = ap.parse_args()
    d = a.calib_dir
    paths = [os.path.join(d, f) for f in FILES]
    if a.into == 'pot':
        paths[1] = os.path.join(d, POT_FILE)
    if a.check:
        cols = [json.load(open(p)).get('colour') if os.path.exists(p) else mk().colour
                for p, mk in zip(paths, (default_cup, PotSpec if a.into == 'pot' else default_target))]
        return check(a, files=(FILES[0], POT_FILE) if a.into == 'pot' else FILES,
                     in_view=[('the cup with the beads', cols[0]), ('the pot' if a.into == 'pot' else 'the target cup',
                                                                    cols[1])], cmd='./pour')
    miss = missing_setup(a)
    if miss:
        raise SystemExit('not ready:\n' + '\n'.join(f'  - missing {w}: {h}' for w, h in miss))
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    kin = Kin()
    cs = load_or_default(paths[0], default_cup)
    if a.into == 'pot':
        if not os.path.exists(paths[1]):
            raise SystemExit(f'--into pot: no {paths[1]} (measure the pot as for ./lid: home/README.md)')
        ts = PotSpec(**json.load(open(paths[1])))
    else:
        ts = load_or_default(paths[1], default_target)
    if a.colours:
        cols = [x.strip().lower() for x in a.colours.split(',')]
        if len(cols) != 2 or any(x not in COLOURS for x in cols):
            raise SystemExit(f'--colours takes two colour names, the cup with the beads first, like yellow,red (got '
                             f'{a.colours!r}); known colours: {", ".join(COLOURS)}')
        if cols[0] == cols[1]:
            raise SystemExit('--colours: the two must have different colours (the camera tells them apart by it)')
        cs.colour, ts.colour = cols
        for p, s in zip(paths, (cs, ts)):
            json.dump(spec_dict(s), open(p, 'w'), indent=1)
        print(f'{cs.name}: {cs.colour}; {ts.name}: {ts.colour} (saved in {paths[0]} and {paths[1]})')
    for s, p in zip((cs, ts), paths):
        if s.colour not in COLOURS:
            raise SystemExit(f'{p}: colour {s.colour!r} is not one of {", ".join(COLOURS)}')
    if cs.colour == ts.colour:
        raise SystemExit(f'the {cs.name} and the {ts.name} are both {cs.colour} in {paths[0]} and {paths[1]}: they '
                         f'must differ (./pour --colours yellow,red)')
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'), cup_spec=spec_dict(cs), target_spec=spec_dict(ts))
    arm = camera = None
    try:
        arm = open_arm(a)
        q0 = jm.to_q(arm.read())
        if not at_rest_pose(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): ./pour --rest '
                             '(python -m home.pour --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        cam = start_camera(cam, camera.read(), d, kin, q0, log)
        opts = dict(speed=a.speed, execute=a.execute, yes=a.yes, pause=a.pause, flow=a.flow, rice=a.rice,
                    robot_id=a.robot_id,
                    preview=os.path.join(d, 'pour_preview.jpg'), calib_dir=d)
        run(arm, camera, Clock(), cam, jm, kin, cs, ts, q0, opts, log=log)
        print(f'preview: {opts["preview"]}')
        if log.get('result') in ('done', 'grasp_miss', 'cancelled', 'no_plan', 'no_cups') and a.execute \
                and a.backend == 'raw':                 # back at rest, or never left it
            arm.release()
            print('at rest: motors off')
        elif log.get('result') in ('stopped', 'dropped'):
            if (log.get('execution') or {}).get('stopped_in') in TILTED:
                print(TILTED_NOTE)
            print(AFTER_STOP)
    finally:
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        p = os.path.join(d, 'runs', f'{stamp}_pour.json')
        json.dump(log, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    sys.exit(main())
