"""The cup program's real-arm path (home/cup.py: pick the cup up, put it down elsewhere), end to end, with no
hardware: `./cup --to x,y --dry`, the full `--execute` run (the "yes" prompt answered by a script; the cup centred
first), the same with the plain grasp (--no-center), the owner's tapered cup (pour_sim.OWNER_CUP: a gentle squeeze,
LeRobot's gripper P gain) and a missed grasp of it (caught by the gripper's load: the jaws stop short of shut), a
cancel, a missed grasp, no cup in view, destinations it must refuse, and a start away from the rest pose.

    python -m home.test_cup_real              # all scenarios
    python -m home.test_cup_real full miss    # some of them

The real code runs from cup.main() down: argument parsing, the file checks, the arm lock, rawarm.RawArm (its units,
its 8-degree clip, its torque and gripper-register handling) over a fake Feetech bus, browsercam.BrowserCam fed JPEG
frames over HTTP the way the Chrome tab sends them, the colour finder on a synthetic webcam picture, the planner with
the joint ranges from the servo calibration, the executor, the grip checks, firm_grip, the after-look and the run log.
Fake (home/mockarm.py, unchanged): the servos (they follow their goals, no gravity, no physics of the cup), the
picture (the cup drawn in its colour through the camera model: where it stands, nothing while it is held, at the
destination once it is let go) and the clock (no waiting).

The calibration is the owner's from 2026-12-08 (results/owner_arm_2026-12-08: joint_map.json, camera.json, the rest
pose and the LeRobot servo calibration my_follower.json); the cup is the pour test's (the pour task's scene for dev
seed 11000, as the owner would measure it).

What it cannot tell: anything about the real servos' following and sag, the real grip on a real cup, the real
webcam's colours, or whether the cup stands still when it is let go (home/cup_sim.py does those in simulation).
"""
import builtins
import contextlib
import glob
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from home import mockarm  # noqa: E402

OWNER = os.path.join(ROOT, 'results', 'owner_arm_2026-12-08')
SEED = 11000
DEST_CM = (17.0, -6.0)            # where the cup goes in the scenarios that move it (x, y; cm, robot frame)
TABLE_BGR = (150, 150, 150)
YELLOW = mockarm.hsv_bgr(28, 220, 220)


def _no_ghost(cam):
    raise RuntimeError('no OpenGL in this test')


class World:
    """The fake arm, webcam and calibration folder for one scenario."""

    def __init__(self, tmp, cup_in_reach=True, start_at_rest=True, cup_in_view=True, owner_cup=False):
        from sim import pour as simpour
        from home import auto, cup, kitrun, rawarm, rimgrasp
        from home.finder import bowl_outline
        from home.pour_sim import measured_specs
        from home.pourplan import spec_dict
        from home.rig import JointMap, Kin
        from home.vision import CamModel
        self.tmp = tmp
        self.calib = os.path.join(tmp, 'home_calib')
        os.makedirs(self.calib)
        for f in ('joint_map.json', 'camera.json'):
            shutil.copy(os.path.join(OWNER, 'calib', f), self.calib)
        caldir = os.path.join(tmp, 'lerobot_cal')
        os.makedirs(caldir)
        shutil.copy(os.path.join(OWNER, 'lerobot_calibration', 'my_follower.json'), caldir)
        cal_fmt = os.path.join(caldir, '{}.json')
        rawarm.CAL = rimgrasp.LEROBOT_CAL = kitrun.LEROBOT_CAL = cal_fmt
        cup.Clock = auto.Clock = mockarm.FakeClock
        import home.preview                                     # the arm "ghost" in the preview needs OpenGL; made
        home.preview.Ghost = _no_ghost                         # again and again in one headless process it aborts
        self.port = os.path.join(tmp, 'tty.usbmodemFAKE')
        open(self.port, 'w').close()

        rng = np.random.default_rng(SEED)
        s = simpour.sample_scene(rng)
        if owner_cup:                                           # the owner's tapered cup, as pour_sim builds it
            from home.pour_sim import owner_cup as oc
            r, rf, h = oc()[:3]
            s.vessel_r, s.vessel_h, s.vessel_rf = s.target_r, s.target_h, s.target_rf = r, h, rf
        self.cs, _ = measured_specs(s, rng)
        self.cup_xy = np.asarray(s.vessel_xy, float)
        self.dest = np.array(DEST_CM) / 100
        json.dump(spec_dict(self.cs), open(os.path.join(self.calib, 'pour_cup.json'), 'w'), indent=1)

        jm = JointMap.load(os.path.join(self.calib, 'joint_map.json'))
        cam = CamModel.load(os.path.join(self.calib, 'camera.json'))
        self.kin = kin = Kin()
        self.jm = jm
        q_rest = np.array(json.load(open(os.path.join(OWNER, 'calib', 'rest_pose.json')))['q'])
        if not start_at_rest:
            q_rest = q_rest + np.radians([0, 40, -40, 0, 0, 0])
        self.bus = mockarm.FakeBus({})
        mockarm.install(self.bus)
        conv = self.conv = rawarm.RawArm(self.port, 'my_follower')
        act = jm.to_action(q_rest)
        self.bus.__init__({conv.ids[m]: conv.to_ticks(m, act[m + '.pos']) for m in rawarm.MOTORS})
        stop = self.cs.grip_diameter + 0.002 if self.cs.tapered else self.cs.diameter   # where the jaws stop on it
        cup_pct = jm.to_action(np.r_[q_rest[:5], kin.q_for_gap(stop)])['gripper.pos']   # (tapered: as in home sim)
        self.cup_tick = conv.to_ticks('gripper', cup_pct)
        self.bus.jaw_stop_tick = self.cup_tick if cup_in_reach else None
        self.state = 'table'
        self.bus.on_grip = lambda: setattr(self, 'state', 'held')
        self.bus.on_release = lambda: setattr(self, 'state', 'placed' if self.state == 'held' else self.state)

        # the webcam's pictures: the yellow cup drawn through the owner's camera model where it stands, nothing while
        # it is held, at the destination once let go there
        W, H = cam.size
        base = np.full((H, W, 3), TABLE_BGR, np.uint8)
        base[:] += np.random.default_rng(0).integers(0, 12, (H, W, 1)).astype(np.uint8)   # a little texture
        draw = lambda xy: cv2.fillConvexPoly(
            base.copy(), np.round(bowl_outline(cam, self.cs.bowl(), xy, 0.0)).astype(np.int32), YELLOW)
        self.images = dict(table=draw(self.cup_xy) if cup_in_view else base, held=base, placed=draw(self.dest))
        self.cam_port = mockarm.free_port()
        self.tab = mockarm.FakeBrowserTab(self.cam_port, lambda: self.images[self.state])

    def args(self, *extra, to=DEST_CM):
        a = ['cup', '--calib-dir', self.calib, '--port', self.port, '--camera', f'browser:{self.cam_port}']
        return a + ([] if to is None else [f'--to={to[0]},{to[1]}']) + list(extra)     # = : x may be negative

    def run(self, argv, answers=(), on_prompt=None):
        """cup.main() with argv and scripted answers. Returns (exit code or SystemExit message, printed text, the
        run log or None, the Script)."""
        from home import cup
        for f in glob.glob(os.path.join(self.calib, 'runs', '*_cup.json')):
            os.remove(f)
        script = mockarm.Script(answers, on_prompt)
        old_input, old_argv = builtins.input, sys.argv
        builtins.input, sys.argv = script, argv
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                try:
                    code = cup.main()
                except SystemExit as e:
                    code = e.code
        finally:
            builtins.input, sys.argv = old_input, old_argv
        logs = sorted(glob.glob(os.path.join(self.calib, 'runs', '*_cup.json')))
        log = json.load(open(logs[-1])) if logs else None
        return code, out.getvalue(), log, script

    def torque(self):
        return [self.bus.torque_on(i) for i in range(1, 7)]

    def q_now(self):
        """The arm's joints now (model radians), from the fake servos' positions."""
        from home import rawarm
        act = {f'{m}.pos': self.conv.to_units(m, self.bus.reg[self.conv.ids[m]][56]) for m in rawarm.MOTORS}
        return self.jm.to_q(act)

    def close(self):
        self.tab.stop()


# ------------------------------------------------------------------------------------------------ scenarios
def expect(cond, what):
    if not cond:
        raise AssertionError(what)


def nothing_moved(w, what):
    expect(w.bus.n_goal_writes == 0 and not any(w.torque()), f'{what}: a servo moved or was switched on')


def sc_dry(w):
    """./cup --to x,y --dry: looks, plans, writes the preview; no torque, no goal written."""
    code, out, log, _ = w.run(w.args())
    expect(log and log['result'] == 'dry_run', f'result {log and log.get("result")}:\n{out}')
    nothing_moved(w, 'the dry run')
    expect(os.path.exists(os.path.join(w.calib, 'cup_preview.jpg')), 'no preview picture')
    expect(log['plan']['ok'], log['plan'])
    err = np.hypot(*(np.asarray(log['cup']['center']) - w.cup_xy)) * 1000
    expect(err < 3, f'cup found {err:.1f} mm off')
    expect('Traceback' not in out and 'plan (' in out, out)
    ck = log['plan']['checks']
    expect(log['plan'].get('grasp_kind') == 'centred', f'grasp {log["plan"].get("grasp_kind")}: '
           f'{log["plan"].get("centre_reason")}')
    return (f'plan ok ({ck["duration_s"]} s, joints at most {max(ck["max_joint_speed_deg_s"]):.0f} deg/s, side '
            f'{log["plan"]["side"]}, {log["plan"]["grasp_kind"]}); cup found {err:.1f} mm off; nothing moved')


def sc_cancel(w):
    """Anything but yes at the prompt, or Ctrl-C / Ctrl-D there: nothing moves."""
    for ans in ('no', KeyboardInterrupt, EOFError):
        code, out, log, _ = w.run(w.args('--execute'), [ans])
        expect(log['result'] == 'cancelled', f'{ans}: {log["result"]}\n{out}')
        expect('Traceback' not in out, out)
    nothing_moved(w, 'a cancel')
    return 'no / Ctrl-C / Ctrl-D: cancelled, no goal sent, motors off'


def sc_full(w, extra=(), kind='centred'):
    """The whole run: yes. The cup centred first (pushed out a little), done, the cup let go at the destination, back
    at rest, motors off, the gripper's registers back to LeRobot's; while it carries the cup the firm grip is on."""
    seen = {}
    orig = w.bus.write_goals

    def write_goals(goals):
        if w.state == 'held' and 'held' not in seen:
            seen['held'] = dict(grip=w.bus.gripper_regs(), torque=w.torque())
        return orig(goals)
    w.bus.write_goals = write_goals
    code, out, log, script = w.run(w.args('--execute', *extra), ['yes'])
    ex = log.get('execution', {})
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(log['plan'].get('grasp_kind') == kind, f'grasp {log["plan"].get("grasp_kind")}, not {kind}')
    segs = [e['seg'] for e in log['executor']]
    order = [s for i, s in enumerate(segs) if i == 0 or segs[i - 1] != s]
    expect(order == ['approach'] + (['centre'] if kind == 'centred' else []) +
           ['grasp', 'lift', 'carry', 'put_down', 'release', 'return'], order)
    expect(('centre the cup' in out) == (kind == 'centred') and ('the plain grasp' in out) == (kind == 'plain'), out)
    h = seen.get('held')
    expect(h and all(h['torque']), f'while held: {h}')
    expect(w.state == 'placed', f'the cup ended up {w.state}')
    expect(not any(w.torque()), f'motors still on at the end: {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect(log['after'].get('from_dest_mm', 99) < 4, log['after'])
    expect('Traceback' not in out and 'the cup stands' in out, out)
    g = ex["grip_after_close"]
    return (f'done, {kind}; grip {g["gap_mm"]} mm (cup {g["cup_mm"]}), held at '
            f'{ex["hold_gap_mm"]} mm; seen {log["after"]["from_dest_mm"]} mm from the destination afterwards; '
            f'{w.bus.n_goal_writes} goal writes, motors off')


def sc_plain(w):
    """--no-center: the plain grasp (no push first), logged and said as such; otherwise as the full run."""
    return sc_full(w, ('--no-center',), 'plain')


def sc_owner(w):
    """The owner's tapered cup: centred and done as the full run; the jaws, once on it, never told to shut (they
    close to SQUEEZE_IN inside its width), held 6 mm inside where they stopped, the gripper's P gain left at
    LeRobot's."""
    from home import rawarm
    from home.cupplan import SQUEEZE_IN
    from home.pourplan import gap_for_edge
    expect(w.cs.tapered, f'not tapered: {w.cs}')
    goals = []
    orig = w.bus.write_goals

    def write_goals(g):
        if w.state == 'held' and w.conv.ids['gripper'] in g:     # from the jaws' touch to the let-go (the rest
            goals.append(g[w.conv.ids['gripper']])                # pose has them shut)
        return orig(g)
    w.bus.write_goals = write_goals
    msg = sc_full(w)
    log = json.load(open(sorted(glob.glob(os.path.join(w.calib, 'runs', '*_cup.json')))[-1]))
    ex = log['execution']
    closed = min(goals) if w.conv.to_ticks('gripper', 100) > w.conv.to_ticks('gripper', 0) else max(goals)
    act = {f'{m}.pos': w.conv.to_units(m, w.bus.reg[w.conv.ids[m]][56]) for m in rawarm.MOTORS}
    act['gripper.pos'] = w.conv.to_units('gripper', closed)
    gap_min = w.kin.gap(w.jm.to_q(act)[5]) * 1000
    target = min(gap_for_edge(w.kin, w.cs.grip_diameter - SQUEEZE_IN), ex['hold_gap_mm'] / 1000) * 1000
    expect(gap_min > target - 1.0, f'the jaws were told to close to {gap_min:.1f} mm (no further than {target:.1f})')
    g = ex['grip_after_close']
    expect(abs(g['gap_mm'] - 6.0 - ex['hold_gap_mm']) < 0.2, f'held at {ex["hold_gap_mm"]} after {g["gap_mm"]}')
    fg = ex.get('firm_grip') or {}
    expect(fg.get('p_gain') == mockarm.LEROBOT_GRIP[21], f'gripper P gain {fg}')
    return f'{msg}; jaw goal never under {gap_min:.1f} mm; P gain {fg.get("p_gain")}'


def sc_owner_miss(w):
    """The tapered cup missed: the jaws stop at their goal short of shut, inside the gap the cup's width allows, so
    the gripper's load (none) tells: lets go, backs off, rest, motors off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    g = (log.get('execution') or {}).get('grip_after_close', {})
    expect(log['result'] == 'grasp_miss' and 'no squeeze' in g.get('why', ''), f'{log["result"]} {g}\n{out}')
    expect(not any(w.torque()), 'motors on after a missed grasp')
    segs = [e['seg'] for e in log['executor']]
    expect(segs[-1] == 'abort' and 'lift' not in segs, segs[-5:])
    expect('Traceback' not in out, out)
    return f'grasp_miss ({g["why"]}: gap {g["gap_mm"]} mm, load {g.get("load")}), motors off'


def sc_miss(w):
    """Nothing between the jaws (the cup is seen but the jaws close on air): opens, backs off, rest, motors off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    g = (log.get('execution') or {}).get('grip_after_close', {})
    expect(log['result'] == 'grasp_miss' and 'nothing' in g.get('why', ''), f'{log["result"]}\n{out}')
    expect(not any(w.torque()), 'motors on after a missed grasp')
    segs = [e['seg'] for e in log['executor']]
    expect(segs[-1] == 'abort' and 'lift' not in segs, segs[-5:])
    from home.auto import at_rest_pose
    expect(at_rest_pose(w.kin, w.q_now()), 'not back at rest after the miss')
    expect('Traceback' not in out, out)
    return f'grasp_miss ({g["why"]}), back at rest, motors off'


def sc_nocup(w):
    """No cup in the webcam's picture: says so, plans nothing, moves nothing."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(log['result'] == 'no_cup' and 'found on the table' in out, f'{log["result"]}\n{out}')
    expect('plan' not in log, 'planned without a cup')
    nothing_moved(w, 'no cup')
    return out.strip().splitlines()[-2] if len(out.strip().splitlines()) > 1 else out.strip()


def sc_reject(w):
    """Destinations the planner must refuse before anything moves, each with a reason that says where it can go:
    out of reach, where the folded arm rests, on the cup itself, behind the base."""
    from home.cupplan import WHERE
    said = []
    for to, why in (((30.0, 0.0), 'cannot reach'), ((12.5, -1.0), 'folded arm rests'),
                    ((w.cup_xy[0] * 100 + 1, w.cup_xy[1] * 100), 'already stands there'),
                    ((-15.0, 5.0), 'cannot reach')):
        code, out, log, _ = w.run(w.args('--execute', to=to), ['yes'])
        expect(log['result'] == 'no_plan' and why in out, f'--to {to}: {log["result"]}\n{out}')
        expect(why == 'already stands there' or WHERE[:20] in out, f'--to {to}: no WHERE in\n{out}')
        expect('Traceback' not in out, out)
        said.append(f'{to[0]:.0f},{to[1]:.0f}: {why}')
    nothing_moved(w, 'a refused destination')
    code, out, _, _ = w.run(w.args('--execute', to=None))
    expect(isinstance(code, str) and '--to' in code, f'no --to: {code}')
    code, out, _, _ = w.run(w.args('--execute', to=('abc', '')))
    expect(isinstance(code, str) and '--to takes' in code, f'--to abc: {code}')
    nothing_moved(w, 'a bad --to')
    return '; '.join(said) + '; missing and malformed --to refused'


def sc_not_at_rest(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(isinstance(code, str) and './cup --rest' in code, code)
    expect(w.bus.n_goal_writes == 0, 'moved although not at rest')
    return code


SCENARIOS = dict(dry=(sc_dry, {}), cancel=(sc_cancel, {}), full=(sc_full, {}), plain=(sc_plain, {}),
                 owner=(sc_owner, dict(owner_cup=True)),
                 ownermiss=(sc_owner_miss, dict(owner_cup=True, cup_in_reach=False)),
                 miss=(sc_miss, dict(cup_in_reach=False)),
                 nocup=(sc_nocup, dict(cup_in_view=False)), reject=(sc_reject, {}),
                 notrest=(sc_not_at_rest, dict(start_at_rest=False)))


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    fails = 0
    for name in names:
        fn, kw = SCENARIOS[name]
        tmp = tempfile.mkdtemp(prefix=f'cup_{name}_')
        t0 = time.time()
        w = None
        try:
            w = World(tmp, **kw)
            msg = fn(w)
            print(f'PASS {name:8s} ({time.time() - t0:5.1f} s) {msg}', flush=True)
        except Exception:
            fails += 1
            print(f'FAIL {name:8s} ({time.time() - t0:5.1f} s)\n{traceback.format_exc()}', flush=True)
        finally:
            if w is not None:
                w.close()
            shutil.rmtree(tmp, ignore_errors=True)
    print(f'{len(names) - fails}/{len(names)} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
