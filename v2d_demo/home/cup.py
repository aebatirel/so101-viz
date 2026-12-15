"""Pick a cup up and put it down somewhere else on the table (cupplan.py), in one blended motion: like pour.py without
the pour. The webcam finds the cup by its colour (pour_cup.json: the same small cup the pour uses); you say where it
goes, in cm in the robot's frame (x forward from the base, y to the robot's left).

    python -m home.cup --to 18,-6                 # dry run: look, plan, save home_calib/cup_preview.jpg; no motion
    python -m home.cup --to 18,-6 --execute       # do it: asks to confirm first
    python -m home.cup --to 18,-6 --execute --no-flow    # every move from rest to rest
    python -m home.cup --to 18,-6 --execute --no-center  # the plain grasp, without centring the cup first
    python -m home.cup --rest --execute           # after a stop partway: back to rest, motors off

The pot (pot.json), if it is in view, is kept clear of: the destination must not be on it, and the hand and the cup
pass over it with room to spare. Before taking the cup it centres it: the fixed jaw pushes it slowly at its foot a
little way straight out from the base (where it stands along that line is then known to a mm or two, whatever the
webcam's error), and the hand comes down beside it again a quarter turn round (--no-center: straight to the grasp;
the log's plan.grasp_kind says which ran). After closing on the cup it checks the jaw gap (on
nothing: it opens and backs off), again once the cup is lifted; it sets the cup down, lets go, comes back to rest,
looks again and reports how far from the destination the cup stands. Every run is logged to
home_calib/runs/<time>_cup.json. Ctrl-C stops the arm.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.cupplan import plan_place  # noqa: E402
from home.executor import Abort  # noqa: E402
from home.finder import COLOURS, find_bowl  # noqa: E402
from home.kitrun import (HoldingExecutor, add_kit_args, after_stop, check, missing_setup, paper_white,  # noqa: E402
                         start_camera)
from home.lidplan import PotSpec  # noqa: E402
from home.pour import FILES, GRIP_SQUEEZE, good, grip_state, load_or_default  # noqa: E402
from home.pourplan import default_cup, spec_dict  # noqa: E402
from home.rig import Clock, JointMap, Kin  # noqa: E402
from home.vision import CamModel  # noqa: E402

HOLD = ('lift', 'carry', 'put_down')
HOLD_SQUEEZE_TAPERED = 0.006   # once the cup is found, the jaw is held this far inside the gap it closed to: a
                               # tapered cup (light, thin) gently, as the pour does (about 60 servo ticks short of its
                               # goal); the pour's GRIP_SQUEEZE (16 mm, straight cups) squeezes the owner's 10 g cup up
                               # and out of the jaws in sim
SAY = dict(lift='lift', carry='carry it over and set it down', put_down='set down', release='let go',
           **{'return': 'back to rest'})


def find_things(img, cam, cs, pot, ignore=None):
    """The cup (home.finder.find_bowl at its measured height) and, if pot is given, the pot (home.lidsee.find_pot)."""
    ign = None if ignore is None else (ignore > 0).astype(np.uint8)
    cup = find_bowl(img, cam, cs.bowl(), z0=0.0, ignore=ign)
    pf = None
    if pot is not None:
        from home.lidsee import find_pot
        pf = find_pot(img, cam, pot, ignore=ign)
    return cup, pf


def preview(img, cam, cup, dest, cs, plan, pot=None):
    vis = img.copy()
    for f, col in ((cup, (0, 255, 0)), (pot, (0, 200, 255))):
        if f is not None:
            P = f['outline_px']
            P = P if len(P) and np.ndim(P[0]) == 2 else [P]
            cv2.polylines(vis, [np.round(np.asarray(q)).astype(np.int32) for q in P], True, col, 2, cv2.LINE_AA)
    t = np.linspace(0, 2 * np.pi, 48)
    ring = np.c_[dest[0] + cs.R * np.cos(t), dest[1] + cs.R * np.sin(t), np.zeros_like(t)]
    cv2.polylines(vis, [cam.project(ring).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
    if plan is not None and 'tcp_path' in plan:
        uv = cam.project(np.array(plan['tcp_path'])).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, f'green: {cs.name}; red ring: where it goes; orange: the pot (kept clear of); magenta: hand path',
                (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


def run(arm, camera, clock, cam, jm, kin, cs, dest, q0, opts, say=print, ask=None, log=None, pot=None):
    """Look, plan and (opts['execute']) do it. opts: speed, execute, yes, flow, robot_id, limits, preview (a path),
    executor, calib_dir. Returns the log dict; log['result'] is one of no_cup, no_plan, dry_run, cancelled,
    grasp_miss, dropped, stopped, done."""
    log = {} if log is None else log
    ask = ask or (lambda prompt: input(prompt))
    img = camera.read()
    paper_white(img, cam, opts.get('calib_dir'), log)
    t0 = time.time()
    arm_px = kin.silhouette_px(cam, q0, img.shape)
    cup, pf = find_things(img, cam, cs, pot, ignore=arm_px)
    dest = np.asarray(dest, float)
    if cup is not None:
        log['cup_fit'] = dict(iou=round(cup['iou'], 3), visible=round(cup['visible'], 3))
    if not good(cup):
        if opts.get('preview'):
            cv2.imwrite(opts['preview'], preview(img, cam, cup, dest, cs, None, pf))
        log['result'] = 'no_cup'
        say(f'no {cs.colour} {cs.name} found on the table' + ('' if cup is None else
            f' (the best patch matches its outline {cup["iou"]:.0%}, {cup["visible"]:.0%} of it not behind the arm)'))
        return log
    c = cup['center']
    log['cup'] = {k: v for k, v in cup.items() if k != 'outline_px'}
    avoid = []
    if pf is not None and pf['iou'] >= 0.5:
        avoid.append((pf['center'], pot.R_out, pot.height))
        log['pot'] = dict(center=np.round(pf['center'], 4).tolist(), iou=round(pf['iou'], 3))
    say(f'{cs.name} at x {c[0] * 100:.1f}, y {c[1] * 100:.1f} cm; to go to x {dest[0] * 100:.1f}, y {dest[1] * 100:.1f}'
        f' cm ({np.hypot(*(dest - c)) * 100:.1f} cm away)' + ('; keeping clear of the pot' if avoid else ''))
    plan = plan_place(kin, jm, q0, cs, c, dest, robot_id=opts.get('robot_id'), limits=opts.get('limits'),
                      flow=opts.get('flow', True), avoid=avoid, center=opts.get('center', True))
    log['plan_s'] = round(time.time() - t0, 1)
    log['plan'] = {k: plan.get(k) for k in ('ok', 'reason', 'checks', 'grasp', 'place', 'side', 'expected_gap_mm',
                                            'tried', 'tried_plans', 'move_cm', 'carry_top_mm', 'route', 'near_rest_mm',
                                            'grasp_kind', 'centre_reason', 'centre_lean_deg')}
    if opts.get('preview'):
        cv2.imwrite(opts['preview'], preview(img, cam, cup, dest, cs, plan if plan['ok'] else None, pf))
    if not plan['ok']:
        log['result'] = 'no_plan'
        say(f'no plan: {plan["reason"]}')
        return log
    ck = plan['checks']
    say(f'plan ({log["plan_s"]} s): {ck["duration_s"]:.0f} s at full speed; the carried cup at least '
        f'{ck["cup_lowest_mm"]:.0f} mm over the table; joints at most {max(ck["max_joint_speed_deg_s"]):.0f} deg/s'
        + ('' if ck['over_others_mm'] is None else f'; the hand and the cup pass {ck["over_others_mm"]:.0f} mm over '
           f'the pot (the cup\'s bottom up to {plan.get("carry_top_mm", 0):.0f} mm over the table)')
        + ('' if not plan.get('near_rest_mm') else '; the pot stands so close to the folded arm that the hand only '
           'keeps as far from it as it rests')
        + ('; centring the cup first' if plan.get('grasp_kind') == 'centred' else
           f'; the plain grasp (centring: {plan["centre_reason"]})' if plan.get('centre_reason') else
           '; the plain grasp'))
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
            say('centre the cup')
            ex.run(segs['centre'], 'centre')
        say('grasp the cup')
        ex.run(segs['grasp'], 'grasp')
        ok, g = grip_state(arm, jm, kin, cs)      # against its width where the pads hold it (cs.grip_diameter, the
                                                  # plan's expected_gap_mm; a tapered cup: as the leant pad reads it)
        res['grip_after_close'] = g
        if not ok:
            say(f'the jaws stopped at a {g["gap_mm"]:.0f} mm gap ({g["why"]}): letting go and backing off')
            ex.run(plan['abort'][0][1], 'abort')
            log['result'] = 'grasp_miss'
            return log
        if firm:     # the gripper's overload protection raised (it would let go partway); its P gain (the squeeze:
            # P x the jaw's 60-tick shortfall) doubled only for a straight cup: a thin 10 g tapered one keeps LeRobot's
            saved = getattr(arm, 'grip_saved', None)
            res['firm_grip'] = (arm.firm_grip(True, p_gain=saved[3]) if cs.tapered and saved
                                else arm.firm_grip(True))
        squeeze = HOLD_SQUEEZE_TAPERED if cs.tapered else GRIP_SQUEEZE
        hold_gap = max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - squeeze)
        q_hold = kin.q_for_gap(hold_gap)
        for n in HOLD:
            segs[n] = np.array(segs[n], float)
            segs[n][:, 5] = q_hold
        segs['release'] = np.array(segs['release'], float)
        segs['release'][:, 5] = np.maximum(segs['release'][:, 5], q_hold)
        res['hold_gap_mm'] = round(hold_gap * 1000, 1)
        say(f'holding the cup (gap {g["gap_mm"]:.0f} mm); lift')
        ex.run(segs['lift'], 'lift')
        ok, g = grip_state(arm, jm, kin, cs)
        res['grip_after_lift'] = g
        if not ok:
            say(f'lost the cup while lifting it ({g["why"]}); stopping here (the arm holds where it is)')
            log['result'] = 'dropped'
            return log
        for name in ('carry', 'put_down', 'release', 'return'):
            if name == 'release' and firm:
                arm.firm_grip(False)
            say(SAY[name])
            ex.run(segs[name], name)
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
        return log
    finally:
        log['executor'] = ex.log[::5]
    clock.sleep_until(clock.now() + 0.5)
    img2 = camera.read()
    paper_white(img2, cam, opts.get('calib_dir'))
    cup2, _ = find_things(img2, cam, cs, None, ignore=kin.silhouette_px(cam, jm.to_q(arm.read()), img2.shape))
    after = log['after'] = {}
    if good(cup2):
        after['from_dest_mm'] = round(float(np.hypot(*(cup2['center'] - dest))) * 1000, 1)
    if opts.get('preview'):
        cv2.imwrite(opts['preview'].replace('.jpg', '_after.jpg'), preview(img2, cam, cup2, dest, cs, None))
    say(f'the cup stands {after["from_dest_mm"]:.0f} mm from where it was to go' if 'from_dest_mm' in after else
        f'the {cs.name} is not seen on the table: look at it')
    return log


AFTER_STOP = after_stop('the cup', './cup', 'home.cup')


def main():
    try:
        return _main()
    except KeyboardInterrupt:
        print('\nstopped by you (Ctrl-C) before the arm moved')
        return 1
    except Abort as e:
        print(f'\nSTOPPED: {e}\n{AFTER_STOP}')
        return 1


def _main():
    from home.auto import at_rest_pose, go_rest, lock_arm, open_arm, open_camera
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap)
    ap.add_argument('--to', default=None, help='where the cup goes: "x,y" in cm, robot frame (x forward, y left); '
                    'a negative x needs the = form: --to=-5,20')
    ap.add_argument('--colour', default=None, help='the cup\'s colour (home.finder.COLOURS name; saved in pour_cup.json)')
    ap.add_argument('--no-flow', dest='flow', action='store_false', help='every move from rest to rest')
    ap.add_argument('--no-center', dest='center', action='store_false',
                    help='take the cup straight away, without first pushing it a little way out to centre it')
    a = ap.parse_args()
    d = a.calib_dir
    path = os.path.join(d, FILES[0])
    if a.check:
        col = json.load(open(path)).get('colour') if os.path.exists(path) else default_cup().colour
        return check(a, files=(FILES[0],), in_view=[('the cup', col)], cmd='./cup')
    if not a.rest and a.to is None:
        raise SystemExit('say where the cup goes: --to x,y (cm, x forward from the base, y to the robot\'s left)')
    miss = missing_setup(a)
    if miss:
        raise SystemExit('not ready:\n' + '\n'.join(f'  - missing {w}: {h}' for w, h in miss))
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    kin = Kin()
    cs = load_or_default(path, default_cup)
    if a.colour:
        if a.colour not in COLOURS:
            raise SystemExit(f'--colour: one of {", ".join(COLOURS)}')
        cs.colour = a.colour
        json.dump(spec_dict(cs), open(path, 'w'), indent=1)
    pot_path = os.path.join(d, 'pot.json')
    pot = PotSpec(**json.load(open(pot_path))) if os.path.exists(pot_path) else None
    if pot is not None and pot.colour == cs.colour:
        pot = None                                       # the camera could not tell them apart: not looked for
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    try:
        dest = np.array([float(v) for v in a.to.split(',')]) / 100
        assert dest.shape == (2,)
    except (ValueError, AssertionError):
        raise SystemExit(f'--to takes "x,y" in cm, like 18,-6 (got {a.to!r})')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'), cup_spec=spec_dict(cs), dest=dest.tolist())
    arm = camera = None
    try:
        arm = open_arm(a)
        q0 = jm.to_q(arm.read())
        if not at_rest_pose(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): ./cup --rest '
                             '(python -m home.cup --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        cam = start_camera(cam, camera.read(), d, kin, q0, log)
        opts = dict(speed=a.speed, execute=a.execute, yes=a.yes, flow=a.flow, center=a.center, robot_id=a.robot_id,
                    calib_dir=d, preview=os.path.join(d, 'cup_preview.jpg'))
        run(arm, camera, Clock(), cam, jm, kin, cs, dest, q0, opts, log=log, pot=pot)
        print(f'preview: {opts["preview"]}')
        if log.get('result') in ('done', 'grasp_miss', 'cancelled', 'no_plan', 'no_cup') and a.execute \
                and a.backend == 'raw':
            arm.release()
            print('at rest: motors off')
        elif log.get('result') in ('stopped', 'dropped'):
            print(AFTER_STOP)
    finally:
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        json.dump(log, open(os.path.join(d, 'runs', f'{stamp}_cup.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    sys.exit(main())
