"""Find the bowl on the table and put it in the tray, with no clicks: one command, the webcam and the arm.

    python -m home.auto                        # dry run: look, plan, save home_calib/auto_preview.jpg; nothing moves
    python -m home.auto --execute              # do it (asks to confirm; --yes skips that)
    python -m home.auto --execute --place-cm 18,-20     # put it at a point on the table instead of in the tray
    python -m home.auto --execute --record     # also film it: home_calib/runs/<time>/webcam.mp4, sim.mp4, overlay.mp4
    python -m home.auto --to table --execute   # the other way: take it out of the tray, onto a free spot on the table
    python -m home.auto --to auto --execute    # whichever way it is: into the tray, or out of it if it is in (./bowl)
    python -m home.auto --rest --execute       # after a stop partway: back to the rest pose, motors off (./bowl --rest)
    python -m home.auto --bowl orange ...      # that bowl only (./bowl orange); without --bowl: whichever known
                                               # bowl in view can be moved (./bowl). A bowl's size is in
                                               # bowl_orange.json (made from the blue one's bowl.json if missing).
                                               # Other bowls in view are kept clear of when choosing a spot.

What it does:
  1. checks that the webcam still sees the table as it did at calibration, and follows it if it was nudged
  2. finds the bowl (by colour, fitting its shape) and the tray (by colour), wherever they are within reach
  3. picks a spot inside the tray where the whole bowl fits, and plans a rim grasp, a lift, a swing about the
     base and a set-down there (rimgrasp.py), checking reach, servo ranges and clearances
  4. with --execute: runs it at half speed. Above the bowl, before going down, it looks once more: if the bowl
     is not where it was (someone moved it), the arm goes back the way it came, looks again and plans afresh
     (up to 3 times). After closing it checks that the jaws stopped on the wall, not on
     nothing and not on the rim's edge alone (then it lets go and backs off instead of lifting), checks again after
     the lift, tightens the grip for the carry, lets go, comes back and goes limp at rest
  5. looks again and reports where the bowl ended up
  6. with --record: keeps the webcam frames and the commanded and measured joint angles of the run, and makes two
     videos (video_overlay.py): the webcam as it was, and the same with the arm model drawn over it at the angles
     the plan commanded (the simulation), seen through the calibrated camera; then reports how well the arm
     model covers the real arm in the film and what a refit would change (selfcal.py; --selfcal-save keeps it,
     but see selfcal.py on why its joint zeros are not to be trusted with one webcam looking down at an angle)

Setup it relies on (once): home_calib/joint_map.json and camera.json (step 1 + 3, or calib_from_poses.py),
camera_ref.jpg (written here), bowl.json and target.json (written here with defaults on the first run; edit them
for another bowl or tray). Safety as in step 5: arm at rest, workspace clear, Ctrl-C stops the arm where it is.
"""
import argparse
from dataclasses import asdict
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.camtrack import follow  # noqa: E402
from home.executor import Abort, Executor  # noqa: E402
from home.finder import (BOWL_COLOURS, COLOURS, BowlSpec, TargetSpec, bowl_outline, colour_mask, draw, find_bowl, find_target,  # noqa: E402
                         place_candidates, spec_dict, table_candidates)
from home.rig import N_ARM, Clock, JointMap, Kin  # noqa: E402
from home.rimgrasp import MAX_CARRY_OVER, carried_over, plan_bowl  # noqa: E402
from home.vision import CamModel  # noqa: E402


def load_or_default(path, cls):
    if os.path.exists(path):
        return cls(**json.load(open(path)))
    obj = cls()
    json.dump(spec_dict(obj), open(path, 'w'), indent=1)
    print(f'wrote default {path} (edit it to match your object)')
    return obj


def open_camera(a):
    if a.camera.startswith('browser'):
        from home.browsercam import BrowserCam
        port = int(a.camera.split(':')[1]) if ':' in a.camera else 8931
        return BrowserCam(port, a.width, a.height)
    from home.rig import Webcam
    return Webcam(a.camera, a.width, a.height)


def open_arm(a):
    if a.backend == 'raw':
        from home.rawarm import RawArm
        arm = RawArm(a.port, a.robot_id)
        arm.connect(hold=a.execute)                     # a dry run only reads: motors stay as they are
        return arm
    from home.rig import RealArm
    arm = RealArm(a.port, a.robot_id)
    arm.connect()
    return arm


def load_bowl(d, colour, create=True):
    """The bowl of that colour: bowl.json is the first bowl's (blue); another colour's is bowl_<colour>.json, made
    from the first one's size when missing (with create; edit it if that bowl is another size)."""
    base = load_or_default(os.path.join(d, 'bowl.json'), BowlSpec)
    if colour == base.colour:
        return base
    path = os.path.join(d, f'bowl_{colour}.json')
    if os.path.exists(path):
        return BowlSpec(**json.load(open(path)))
    spec = BowlSpec(**{**asdict(base), 'colour': colour})
    if create:
        json.dump(asdict(spec), open(path, 'w'), indent=1)
        print(f'{path}: made from the {base.colour} bowl\'s size (rim {base.rim_diameter * 100:.1f} cm, height '
              f'{base.height * 100:.1f} cm); edit it if this bowl is another size')
    return spec


def other_bowls(img, cam, d, spec, tspec, in_target, this=None, min_fit=0.5):
    """Bowls of the other colours in view: [(colour, centre, R, in the tray, top z)]. this: the centre of the bowl being
    moved (a colour preset that also takes in some of it is not another bowl)."""
    out = []
    for c in BOWL_COLOURS:
        if c == spec.colour:
            continue
        s2 = load_bowl(d, c, create=False)
        b = find_bowl(img, cam, s2, z0=0.0)
        if b is None or b['iou'] < min_fit:
            continue
        if this is not None and np.hypot(*(b['center'] - this)) < spec.R:
            continue
        inside = in_target(b['center'])
        if inside:
            b = find_bowl(img, cam, s2, z0=tspec.surface)
        out.append((c, b['center'], s2.R, inside, b['z0'] + s2.height))
    return out


def lock_arm(d):
    """One program at a time on the arm (a second one's bus traffic and its gripper resets would cut into a run).
    The lock goes with the process, also when it crashes."""
    import fcntl
    f = open(os.path.join(d, '.arm.lock'), 'w')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another run is using the arm: wait for it to finish')
    return f


MIN_FIT = 0.6        # outline match below which a coloured patch is not taken for a bowl (bowls: 0.87-0.97)


FOLDED_LIFT = np.radians(-70)   # at rest the upper arm leans back on its stop: the owner's arm -96.5 deg (rest_pose.json,
                                # 2026-12-08), the simulated rigs -100 deg; in the plate, pour and lid plans it is past
                                # -70 deg only within a few degrees of rest (results/plate_home/dev/rest_test_check.log)


def at_rest_pose(kin, q):
    """Folded down on its rest stops: the lowest point of the arm near the table and the upper arm leaning back on its
    stop. The height alone also passes a hand working low over the table (gripping a plate or a cup, the plate down in
    the rack, the cup pouring), and --rest then switched the motors off there."""
    return kin.cloud_world(q)[:, 2].min() < 0.06 and q[1] < FOLDED_LIFT


def go_rest(a, jm, kin, d):
    """From wherever a stopped run left the arm, a slow joint move back to the rest pose a run started from, then
    motors off. Refuses when the jaws hold something (folding the arm with the bowl in it would hit the table)."""
    path = os.path.join(d, 'rest_pose.json')
    if not os.path.exists(path):
        raise SystemExit(f'no rest pose saved yet ({path} is written by a run that starts at rest)')
    q_rest = np.array(json.load(open(path))['q'])
    a.execute = True
    arm = open_arm(a)
    try:
        q = jm.to_q(arm.read())
        if hasattr(arm, 'gripper'):                     # first: holding something, it is not at rest whatever the pose
            g = arm.gripper()
            if g['load'] > 8 and g['pct'] > jm.notes.get('gripper_contact_pct', 1.7) + 1.0:
                raise SystemExit(f'the jaws hold something (at {g["pct"]:.1f} %, load {g["load"]:.0f}): take it '
                                 f'out by hand first; the arm stays where it is')
        if np.abs(q[:N_ARM] - q_rest[:N_ARM]).max() < np.radians(4) or at_rest_pose(kin, q):
            print('the arm is at rest')
        else:
            from home.planner import KinRobot
            T = max(3.0, float(np.abs(q_rest[:N_ARM] - q[:N_ARM]).max()) / 0.5)
            rb = KinRobot(kin.m, q)
            rb.move_joints(q_rest, T, jaw=q_rest[5])
            rb.cut('rest')
            Q = rb.segments()[0][1]
            low = min(kin.cloud_world(Q[0])[:, 2].min(), kin.cloud_world(Q[-1])[:, 2].min())
            if min(kin.cloud_world(p)[:, 2].min() for p in Q[::10]) < low - 0.005:
                raise SystemExit('the straight way back to rest would dip toward the table: move the arm by hand')
            ex = Executor(arm, jm, Clock(), kin, speed=0.5)
            print(f'back to rest ({len(Q) * 0.01 / ex.speed:.0f} s, slowly)')
            ex.run(Q, 'rest')
        arm.release()
        print('at rest: motors off')
    finally:
        arm.disconnect()


def preview(img, cam, kin, bowl, target, place, spec, plan):
    vis = draw(img, cam, bowl, target, place, spec.R)
    if plan is not None and 'segments' in plan:
        try:
            from home.preview import Ghost
            segs = dict(plan['segments'])
            g = Ghost(cam)
            vis = g.overlay(vis, [segs['approach'][0], segs['grasp'][-1], segs['carry'][-1]],
                            [(200, 200, 200), (60, 200, 60), (255, 120, 60)])
            g.r.close()
        except Exception as e:                                # no OpenGL: the path alone still helps
            cv2.putText(vis, f'(no ghost: {type(e).__name__})', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        uv = cam.project(np.array(plan['tcp_path'])).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(vis, 'ghosts: start grey, grasp green, set-down blue; cyan: hand path', (10, vis.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


class Recorder:
    """What happened when: the angles the plan commanded, the angles the arm measured, the phases, and (when the
    camera can) every webcam frame, all on the same clock (time.monotonic)."""

    def __init__(self, camera):
        self.camera, self.cmd, self.meas, self.phases = camera, [], [], []
        self.filming = hasattr(camera, 'record')

    def start(self):
        if self.filming:
            self.camera.record(True)

    def phase(self, name):
        self.phases.append((time.monotonic(), name))

    def save(self, run_dir, cam, extra):
        """Write frames/, rec.json and camera.json to run_dir; returns the number of frames."""
        frames = self.camera.record(False) if self.filming else []
        os.makedirs(os.path.join(run_dir, 'frames'), exist_ok=True)
        for i, (_, jpg) in enumerate(frames):
            with open(os.path.join(run_dir, 'frames', f'{i:05d}.jpg'), 'wb') as f:
                f.write(jpg)
        cam.save(os.path.join(run_dir, 'camera.json'))
        if 'jm' in extra:
            extra.pop('jm').save(os.path.join(run_dir, 'joint_map.json'))
        rec = dict(frames_t=[t for t, _ in frames], cmd=self.cmd, meas=self.meas, phases=self.phases, **extra)
        json.dump(rec, open(os.path.join(run_dir, 'rec.json'), 'w'), default=lambda o: np.asarray(o).tolist())
        return len(frames)


class RecExecutor(Executor):
    """The kit's executor, noting every command (the plan's angles, without the sag correction) and every reading."""
    rec = None

    def read_q(self):
        q = super().read_q()
        if self.rec is not None:
            self.rec.meas.append([time.monotonic(), *np.round(q, 5).tolist()])
        return q

    def send_q(self, q):
        super().send_q(q)
        if self.rec is not None:
            q_plan = np.array(q, float)
            q_plan[:N_ARM] -= self.I
            self.rec.cmd.append([time.monotonic(), *np.round(q_plan, 5).tolist()])

    def run(self, Q, name):
        if self.rec is not None:
            self.rec.phase(name)
        return super().run(Q, name)


WALL_GRIP_PCT = 3.0     # the jaws close on the 3 mm wall at 2-2.3 % above contact; more means they caught the rim


def gripper_ok(arm, jm, contact_pct, empty=1.0):
    """Did the jaws stop on the wall? Not closed on nothing (position at contact), and not stopped wide on the
    rim's edge alone (the bowl then hangs from one point and swings). With the raw backend also the load.
    empty: how close to contact counts as nothing in the jaws (less once the firm grip squeezes the wall harder)."""
    if hasattr(arm, 'gripper'):
        g = arm.gripper()
    else:
        g = dict(pct=arm.read()['gripper.pos'], load=99)
    if g['pct'] <= contact_pct + empty or g['load'] <= 8:
        return False, {**g, 'why': 'closed on nothing'}
    if g['pct'] > contact_pct + WALL_GRIP_PCT:
        return False, {**g, 'why': 'caught only the rim'}
    return True, g


MAX_LOOKS = 3


def still_there(img, cam, q, bowl, spec):
    """With the arm above the bowl: how much of the bowl's expected outline that the arm does not hide is bowl-
    coloured (about 1 when it is still there, 0 when it was moved), and how much of it the arm leaves visible."""
    from home.selfcal import Silhouette, cam_params
    s = Silhouette(cam.size, 1.0)
    s.set_camera(*cam_params(cam))
    arm = cv2.dilate((s.mask(q) > 0.5).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    s.close()
    exp = np.zeros(arm.shape, np.uint8)
    cv2.fillConvexPoly(exp, np.round(bowl_outline(cam, spec, bowl['center'], bowl['z0'])).astype(np.int32), 1)
    vis = (exp > 0) & ~arm
    blue = colour_mask(img, spec.colour) > 0
    return float((blue & vis).sum() / max(vis.sum(), 1)), float(vis.sum() / max(exp.sum(), 1))


def look_and_plan(a, img, cam, kin, jm, q0, spec, tspec, d, log):
    """Find the target and the bowl in img and plan the move. None when there is nothing to do; SystemExit when
    it can't be done."""
    target = find_target(img, cam, tspec)
    poly = None if target is None else np.asarray(target['poly'], np.float32).reshape(-1, 1, 2)
    # where a bowl stands: inside the tray's overall shape (the gaps between its petals filled in), since a bowl on
    # the tray hides some of it and its shadow and colour change what is left near it
    hull = None if poly is None else cv2.convexHull(poly)
    in_target = lambda xy: hull is not None and cv2.pointPolygonTest(hull, tuple(map(float, xy)), False) >= 0
    if a.place_cm:
        p = np.array([float(v) for v in a.place_cm.split(',')]) / 100
        place_list, z1 = [(p, None)], (tspec.surface if in_target(p) else 0.0)
    elif a.to in ('table', 'auto'):
        z1 = 0.0
    elif target is None:
        raise SystemExit(f'no {tspec.name} found ({tspec.colour}): check the light, or use --place-cm')
    else:
        z1 = tspec.surface
    bowl = find_bowl(img, cam, spec, z0=0.0)
    if bowl is None or bowl['iou'] < MIN_FIT:
        cv2.imwrite(os.path.join(d, 'auto_preview.jpg'), draw(img, cam, None, target))
        raise SystemExit(f'no {spec.colour} {spec.name} found within reach'
                         + ('' if bowl is None else f' (the best {spec.colour} patch matches a bowl\'s outline only '
                                                    f'{bowl["iou"]:.0%})'))
    if a.to == 'auto':                              # the other way from where it is
        a.to = 'table' if in_target(bowl['center']) else 'tray'
        print(f'the {spec.name} is {"in the " + tspec.name if a.to == "table" else "on the table"}: '
              f'moving it {"out onto the table" if a.to == "table" else "into the " + tspec.name}')
        if a.to == 'table':
            z1 = 0.0
        elif target is None:
            raise SystemExit(f'no {tspec.name} found ({tspec.colour}): check the light')
        else:
            z1 = tspec.surface
    if in_target(bowl['center']):                   # standing in the tray: it stands on the tray's floor
        bowl = find_bowl(img, cam, spec, z0=tspec.surface)
        if not a.place_cm and a.to == 'tray':
            print(f'the {spec.name} is already in the {tspec.name} '
                  f'(x {bowl["center"][0] * 100:.1f}, y {bowl["center"][1] * 100:.1f} cm): nothing to do')
            cv2.imwrite(os.path.join(d, 'auto_preview.jpg'), draw(img, cam, bowl, target))
            log['result'] = 'already_there'
            return None
    if a.to == 'table' and not a.place_cm and bowl['z0'] == 0:
        print(f'the {spec.name} is already on the table, not in the {tspec.name}: nothing to do')
        cv2.imwrite(os.path.join(d, 'auto_preview.jpg'), draw(img, cam, bowl, target))
        log['result'] = 'already_there'
        return None
    where = f' (in the {tspec.name})' if bowl['z0'] > 0 else ''
    print(f'{spec.name} at x {bowl["center"][0] * 100:.1f}, y {bowl["center"][1] * 100:.1f} cm{where} '
          f'(outline fit {bowl["iou"]:.2f})')
    log['bowl'] = {k: v for k, v in bowl.items() if k != 'outline_px'}
    others = other_bowls(img, cam, d, spec, tspec, in_target, this=bowl['center'])
    for c, oc, _, inside, _ in others:
        print(f'also {"an" if c[0] in "aeiou" else "a"} {c} bowl at x {oc[0] * 100:.1f}, y {oc[1] * 100:.1f} cm{" (in the " + tspec.name + ")" if inside else ""}: '
              f'keeping clear of it')
    log['other_bowls'] = [dict(colour=c, center=oc, R=r, in_target=i, top=t) for c, oc, r, i, t in others]
    keep_out = lambda p: (np.hypot(*p) < spec.R + 0.10                 # not over the robot's base
                          or any(np.hypot(*(p - oc)) < spec.R + r + 0.02 for _, oc, r, _, _ in others))
    if a.to == 'table' and not a.place_cm:
        edge = spec.radius_at(tspec.rim_height + 0.005) + 0.012             # clear of the tray's rim
        place_list = table_candidates(img, cam, target, spec.R, edge, keep_out=keep_out, near=bowl['center'],
                                      height=spec.height + 0.01)
        if not place_list:
            raise SystemExit(f'no free spot on the table within easy reach for the {spec.name}')
        print(f'{len(place_list)} free spots on the table within easy reach')
    elif not a.place_cm:
        place_list = place_candidates(target, spec.R + tspec.margin, keep_out=keep_out, near=bowl['center'])
        if not place_list:
            raise SystemExit(f'the {spec.name} does not fit inside the {tspec.name} as seen')
        print(f'{tspec.name} found ({target["area_m2"] * 1e4:.0f} cm2), {len(place_list)} spots where the '
              f'{spec.name} fits')
    # spots it can reach without carrying the bowl over another (too tall to clear) first, the rest after
    obst = [(oc, r, t, c) for c, oc, r, _, t in others]
    blocked = lambda p: [o[3] for o in carried_over(spec, bowl['center'], bowl['z0'], p, z1, obst) if o[2] > MAX_CARRY_OVER]
    if obst and not a.place_cm:
        place_list.sort(key=lambda pd: bool(blocked(pd[0])))
        if blocked(place_list[0][0]):
            sets = [set(blocked(pd[0])) for pd in place_list]
            names = sorted(set.intersection(*sets) or set.union(*sets))     # in the way of every spot, if any is
            log['result'] = 'no_plan'
            raise SystemExit(f'no plan: every way there passes over the {" and ".join(names)} '
                             f'bowl{"s" if len(names) > 1 else ""}, and the arm cannot carry a bowl over another one '
                             f'(only over things up to {MAX_CARRY_OVER * 100:.0f} cm tall): move '
                             f'{"them" if len(names) > 1 else "it"} out of the way')
    plan, place, reasons = None, None, []
    t0 = time.time()
    for p, _ in place_list[:a.max_tries]:
        pl = plan_bowl(kin, jm, q0, spec, bowl['center'], bowl['z0'], p, z1, a.robot_id,
                       obstacles=obst)
        if pl['ok']:
            plan, place = pl, p
            break
        reasons.append(pl['reason'])
        if 'rim of the bowl' in (pl['reason'] or ''):     # the grasp itself is out of reach: no spot helps
            break
    log['plan_s'] = round(time.time() - t0, 1)
    if plan is None:
        cv2.imwrite(os.path.join(d, 'auto_preview.jpg'), draw(img, cam, bowl, target))
        log['result'] = 'no_plan'
        log['reasons'] = reasons
        raise SystemExit('no plan: ' + (reasons[0] if reasons else 'no place spot to try'))
    c = plan['checks']
    print(f'plan ({log["plan_s"]} s): put it at x {place[0] * 100:.1f}, y {place[1] * 100:.1f} cm; '
          f'{c["duration_s"]:.0f} s at full speed, carried {c["carry_height_mm"] / 10:.1f} cm up'
          f'{" (over the other bowl)" if c.get("carried_over_other_bowls") else ""}, '
          f'gripper at least {c["min_gripper_height_mm"]:.0f} mm above the table')
    log.setdefault('plans', []).append({k: plan[k] for k in ('pick', 'place', 'z0', 'z1', 'checks', 'grasp', 'place_tcp')})
    log['plan'] = log['plans'][-1]
    return dict(bowl=bowl, target=target, poly=poly, place=place, z1=z1, plan=plan, spec=spec)


def bowls_in_view(img, cam, d, tspec):
    """The known bowls the camera sees: [(colour, spec)], those on the table first (nearest the robot first), then
    those in the tray."""
    target = find_target(img, cam, tspec)
    hull = None if target is None else cv2.convexHull(np.asarray(target['poly'], np.float32).reshape(-1, 1, 2))
    out = []
    for c in BOWL_COLOURS:
        s = load_bowl(d, c, create=False)
        b = find_bowl(img, cam, s, z0=0.0)
        if b is None or b['iou'] < MIN_FIT:
            continue
        inside = hull is not None and cv2.pointPolygonTest(hull, tuple(map(float, b['center'])), False) >= 0
        out.append((inside, float(np.hypot(*b['center'])), c, s))
    out.sort(key=lambda t: t[:2])
    return [(c, s) for _, _, c, s in out]


def look_and_plan_any(a, img, cam, kin, jm, q0, spec, tspec, d, log):
    """look_and_plan for the bowl asked for, or (spec None: --bowl any) for whichever bowl in view can be moved:
    one on the table into the tray first, else one out of the tray. Afterwards a.bowl names the one chosen."""
    if spec is not None:
        return look_and_plan(a, img, cam, kin, jm, q0, spec, tspec, d, log)
    cands = bowls_in_view(img, cam, d, tspec)
    if not cands:
        cv2.imwrite(os.path.join(d, 'auto_preview.jpg'), img)
        raise SystemExit(f'no bowl found within reach (looked for {", ".join(BOWL_COLOURS)})')
    print('bowls in view: ' + ', '.join(c for c, _ in cands))
    why, to0, nothing = [], a.to, 0
    for c, s in cands:
        a.to = to0
        print(f'-- the {c} bowl')
        try:
            r = look_and_plan(a, img, cam, kin, jm, q0, s, tspec, d, log)
        except SystemExit as e:
            why.append(f'{c}: {e}')
            continue
        if r is None:
            nothing += 1
            continue
        a.bowl = c                                         # the looks after a move stay with this one
        log['bowl_colour'] = c
        return r
    if nothing == len(cands):
        return None
    raise SystemExit('none of the bowls can be moved now:\n  ' + '\n  '.join(why))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', default='/dev/tty.usbmodem5B3E0890521')
    ap.add_argument('--robot-id', default='my_follower')
    ap.add_argument('--backend', default='raw', choices=['raw', 'lerobot'],
                    help='raw: straight over the servo bus, never drops torque (default); lerobot: SO101Follower')
    ap.add_argument('--camera', default='browser', help='"browser" (macOS without camera permission), or an index')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--calib-dir', default='home_calib')
    ap.add_argument('--place-cm', default=None, help='x,y on the table (robot frame, cm) instead of the tray')
    ap.add_argument('--to', default='tray', choices=['tray', 'table', 'auto'],
                    help='tray: put the bowl in the tray (default); table: take it out onto a free spot on the table; '
                         'auto: the tray if it is on the table, the table if it is in the tray')
    ap.add_argument('--speed', type=float, default=0.8,
                    help='fraction of the planned speed (0.8: lift joint ~72 deg/s, under its 88 deg/s servo cap)')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--bowl', default='any', choices=['any'] + [c for c in COLOURS if c != 'green'],
                    help='which bowl to move, by colour; any (default): whichever one in view can be moved')
    ap.add_argument('--rest', action='store_true', help='only bring the arm back to its rest pose and switch it off')
    ap.add_argument('--yes', action='store_true', help='do not ask before moving')
    ap.add_argument('--max-tries', type=int, default=12, help='place spots to plan before giving up')
    ap.add_argument('--record', action='store_true', help='film the run and make the videos (see 6. above)')
    ap.add_argument('--no-selfcal', dest='selfcal', action='store_false',
                    help='with --record: do not run the calibration check on the film (selfcal.py)')
    ap.add_argument('--selfcal-save', action='store_true', help='keep what the calibration check fits (see 6.)')
    a = ap.parse_args()
    d = a.calib_dir
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    spec = None if a.bowl == 'any' else load_bowl(d, a.bowl)
    tspec = load_or_default(os.path.join(d, 'target.json'), TargetSpec)
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'))
    stamp = time.strftime('%Y%m%d_%H%M%S')
    kin = Kin()
    camera = arm = rec = None
    place = plan = target = None
    z1 = 0.0
    run_dir = os.path.join(d, 'runs', stamp)
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    try:
        arm = open_arm(a)                               # first: a camera check with the arm in the view would go wrong
        q0 = jm.to_q(arm.read())
        if not at_rest_pose(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): bring it back first with '
                             './bowl --rest (python -m home.auto --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        img = camera.read()
        # ---- 1. has the webcam moved? ----
        ref_path = os.path.join(d, 'camera_ref.jpg')
        if os.path.exists(ref_path):
            cam2, rep = follow(cam, cv2.imread(ref_path), img)
            log['camera_check'] = rep
            if cam2 is not cam:
                print(f'the webcam view moved {rep["view_shift_px"]:.0f} px since calibration: followed it '
                      f'(camera moved {rep["camera_moved_cm"]} cm, {rep["features"]} table features agree)')
                cam = cam2
                cam.info = {**(cam.info or {}), 'followed': rep}
                cam.save(os.path.join(d, 'camera.json'))
                cv2.imwrite(ref_path, img)
            else:
                print(f'webcam unmoved ({rep["features"]} table features agree)')
        else:
            cv2.imwrite(ref_path, img)
            print(f'saved {ref_path}: the view the calibration belongs to')

        # ---- 2. + 3. what is where, and a plan (again whenever the bowl was moved meanwhile) ----
        contact = jm.notes.get('gripper_contact_pct', 1.7)
        res, ex, at_rest = dict(), None, False
        for attempt in range(1, MAX_LOOKS + 1):
            try:
                sc = look_and_plan_any(a, img, cam, kin, jm, q0, spec, tspec, d, log)
                if sc is not None:
                    spec = sc['spec']
            except SystemExit as e:
                if attempt == 1:
                    raise
                print(e)                                     # after a move: the arm is back at rest
                res['result'], at_rest = 'lost_it', True
                break
            if sc is None:                                   # nothing to do
                if attempt == 1:
                    return
                res['result'], at_rest = 'nothing_to_do', True
                break
            bowl, target, poly, place, z1, plan = (sc[k] for k in ('bowl', 'target', 'poly', 'place', 'z1', 'plan'))
            if attempt == 1:
                pv = os.path.join(d, 'auto_preview.jpg')
                cv2.imwrite(pv, preview(img, cam, kin, bowl, target, place, spec, plan))
                print(f'preview: {pv}')
                if not a.execute:
                    log['result'] = 'dry_run'
                    return
                if not a.yes and input(f'\nRun it at {a.speed:.0%} speed? The arm will move. [type yes] ').strip() != 'yes':
                    return
                ex = RecExecutor(arm, jm, Clock(), kin, speed=a.speed)
                if a.record:
                    rec = ex.rec = Recorder(camera)
                    rec.start()
                    rec.phase('start')
                    time.sleep(1.0)                          # a second of the scene before anything moves
                    ex.read_q()

            # ---- 4. do it ----
            segs = dict(plan['segments'])
            k = plan['descent_start']
            try:
                print('approach')
                ex.run(segs['approach'][:k + 1], 'approach')
                # a last look before going down: is the bowl still where it was planned for?
                seen, visible = still_there(camera.read(), cam, ex.read_q(), bowl, spec)
                res.setdefault('checks_above', []).append(dict(blue=round(seen, 2), visible=round(visible, 2)))
                if visible >= 0.05 and seen < 0.6:
                    print(f'the {spec.name} is not where it was ({seen:.0%} of it seen there): going back to look again')
                    ex.run(segs['approach'][:k + 1][::-1], 'back')      # the same way back, to rest
                    res['moved'] = res.get('moved', 0) + 1
                    time.sleep(0.5)
                    img = camera.read()
                    continue
                print('down to the rim')
                ex.run(segs['approach'][k:], 'descend')
                print('grasp')
                ex.run(segs['grasp'], 'grasp')
                ok, g = gripper_ok(arm, jm, contact)
                res['grip_after_close'] = g
                if not ok:
                    print(f'the jaws stopped at {g["pct"]:.1f} % ({g["why"]}): letting go and backing off')
                    ex.run(plan['abort'][0][1], 'abort')
                    res['result'] = 'grasp_miss'
                    at_rest = True
                    break
                if hasattr(arm, 'firm_grip'):
                    res['firm_grip'] = arm.firm_grip(True)
                    time.sleep(0.3)                             # let the jaws take up the harder squeeze
                    res['grip_firm'] = arm.gripper()
                print(f'holding the rim (jaws at {g["pct"]:.1f} %); carrying')
                carry = segs['carry']
                n_lift = max(10, len(carry) // 6)               # check the grip once it is off the table
                ex.run(carry[:n_lift], 'lift')
                ok, g = gripper_ok(arm, jm, contact, empty=0.5)
                res['grip_after_lift'] = g
                if not ok:
                    print('the bowl slipped out while lifting; stopping here (the arm holds where it is)')
                    res['result'] = 'dropped'
                    break
                ex.run(carry[n_lift - 1:], 'carry')
                if hasattr(arm, 'firm_grip'):
                    arm.firm_grip(False)
                print('release')
                ex.run(segs['release'], 'release')
                print('return')
                ex.run(segs['return'], 'return')
                res['result'] = 'done'
                at_rest = True
                if rec is not None:
                    rec.phase('done')
                break
            except Abort as e:
                print(f'\nSTOPPED: {e}')
                res['result'] = 'stopped'
                res['reason'] = str(e)
                break
        else:
            print(f'the {spec.name} kept moving: gave up after {MAX_LOOKS} looks')
            res['result'] = 'kept_moving'
            at_rest = True
        log['execution'] = res
        log['executor'] = ex.log[::5]
        if at_rest and a.backend == 'raw' and at_rest_pose(kin, q0):
            arm.release()                                    # back on its rest stops: let it go limp
            print('at rest: motors off')
            if rec is not None:
                rec.phase('motors off')
                ex.read_q()
                time.sleep(1.0)
                ex.read_q()

        # ---- 5. look again ----
        if res.get('result') == 'done':
            time.sleep(0.5)
            img2 = camera.read()
            b2 = find_bowl(img2, cam, spec, z0=z1)
            if b2 is not None:
                err = float(np.linalg.norm(b2['center'] - place))
                ins = poly is not None and cv2.pointPolygonTest(poly, tuple(map(float, b2['center'])), True)
                log['after'] = dict(center=b2['center'], err_mm=round(err * 1000, 1),
                                    inside_by_mm=None if poly is None else round(float(ins) * 1000, 1))
                if poly is None:
                    where = ''
                elif z1 == 0.0:
                    where = f', on the table, clear of the {tspec.name}' if ins < 0 else f', touching the {tspec.name}!'
                else:
                    where = f', inside the {tspec.name}' if ins > 0 else f', NOT inside the {tspec.name}'
                print(f'the camera sees the {spec.name} at x {b2["center"][0] * 100:.1f}, y {b2["center"][1] * 100:.1f} cm: '
                      f'{err * 1000:.0f} mm from the spot{where}')
            else:
                print(f'the camera does not see the {spec.name} afterwards')
            cv2.imwrite(os.path.join(d, 'auto_after.jpg'), draw(img2, cam, b2, target, place, spec.R))
    finally:
        if rec is not None:                                  # whatever happened, keep the film
            try:
                n = rec.save(run_dir, cam, dict(
                    place=place, place_radius=spec.R, z_place=z1, tcp_path=plan['tcp_path'], speed=a.speed,
                    bowl=log.get('bowl'), target_px=None if target is None else target['contour_px'],
                    result=log.get('execution', {}).get('result'), jm=jm))
                log['recording'] = dict(dir=run_dir, frames=n)
                print(f'recorded {n} webcam frames: {run_dir}')
            except Exception as e:
                print(f'could not save the recording: {e}')
                rec = None
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        p = os.path.join(d, 'runs', f'{stamp}_auto.json')
        json.dump(log, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()
    if rec is not None and rec.filming:                      # the arm is let go of by now: render at leisure
        from home.video_overlay import render
        print('making the videos (about a minute; Ctrl-C skips them, the run is saved)')
        try:
            for path in render(run_dir):
                print(f'video: {path}')
        except KeyboardInterrupt:
            print(f'videos skipped: python -m home.video_overlay {run_dir} makes them later')
            return
        if a.selfcal:                                        # learn the camera and joint zeros from this run
            from home.selfcal import calibrate, save, worth_saving
            try:
                res = calibrate(run_dir, verbose=lambda *m: None)
                r = res['report']
                keep, gain = worth_saving(r)
                print(f'self-calibration: arm outline match {r["outline_match_check"][0]:.2f} -> '
                      f'{r["outline_match_check"][1]:.2f} on frames it did not use; joint zeros {r["joint_zero_deg"]}; '
                      f'dashes {r["dash_cm_new"]}')
                if keep and a.selfcal_save:
                    save(res, d)
                    print(f'  saved for the next run (old files in {d}/old)')
                elif keep:
                    print('  not saved (add --selfcal-save to keep it)')
                else:
                    print('  not saved: no clear gain')
            except Exception as e:
                print(f'self-calibration skipped: {e}')


if __name__ == '__main__':
    main()
