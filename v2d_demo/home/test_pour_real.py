"""The pour program's real-arm path, end to end, with no hardware: `./pour --check`, `--dry`, `--colours`, the full
`--execute` run (the "yes" prompt and the pause above the target answered by a script), Ctrl-C in the middle of the
tilt and `--rest` afterwards, a missed grasp, the cup slipping out in the lift, a target out of reach, the set-up
errors a first run on a Mac can hit, the rice pour into the pot, and the owner's cups (wider at the mouth: centred
first).

    python -m home.test_pour_real              # all scenarios (about a minute)
    python -m home.test_pour_real full tilt    # some of them

The real code runs from pour.main() down: argument parsing, the file checks, the arm lock, rawarm.RawArm (its units,
its 8-degree clip, its torque and gripper-register handling) over a fake Feetech bus, browsercam.BrowserCam fed JPEG
frames over HTTP the way the Chrome tab sends them, the colour finder on a synthetic webcam picture, the planner with
the joint ranges from the servo calibration, the executor, the grip checks, firm_grip, the correction re-plan, the
after-look and the run log. Fake (home/mockarm.py, unchanged): the servos (they follow their goals, no gravity, no
physics of the cup or the beads), the picture (the two cups drawn in their colours through the camera model) and the
clock (no waiting).

The calibration is the owner's from 2026-12-08 (results/owner_arm_2026-12-08: joint_map.json, camera.json, the rest
pose and the LeRobot servo calibration my_follower.json); the cups are the pour task's scene for dev seed 11000
(sim/pour.py's distribution), as the owner would measure them.

What it cannot tell: anything about the real servos' following and sag, the real grip on a real cup (does it turn in
the jaws as it tilts?), the real webcam's colours, or how real beads pour.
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
TABLE_BGR = (150, 150, 150)
YELLOW, RED = mockarm.hsv_bgr(28, 220, 220), mockarm.hsv_bgr(0, 220, 200)
MAGENTA = mockarm.hsv_bgr(160, 220, 220)     # --owner: the owner's hot pink cup as the target
POT_BGR = (200, 238, 196)          # test_lid_real.py's pale mint pot (pot.json: the owner's toy pot)
CLOTH_BGR = (28, 28, 30)           # ... on the black cloth (the pot finder looks for pale things)
POT_XY = (0.195, -0.06)            # --into pot: where the pot stands (the cup as for the other scenarios)


def _no_ghost(cam):
    raise RuntimeError('no OpenGL in this test')


class World:
    """The fake arm, webcam and calibration folder for one scenario."""

    def __init__(self, tmp, cup_in_reach=True, start_at_rest=True, target_xy=None, into='cup', owner=False):
        from sim import pour as simpour
        from home import auto, kitrun, pour, rawarm, rimgrasp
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
        pour.Clock = auto.Clock = mockarm.FakeClock
        import home.preview                                     # the arm "ghost" in the preview needs OpenGL; made
        home.preview.Ghost = _no_ghost                         # again and again in one headless process it aborts
        self.port = os.path.join(tmp, 'tty.usbmodemFAKE')
        open(self.port, 'w').close()

        rng = np.random.default_rng(SEED)
        s = simpour.sample_scene(rng)
        if owner:                                               # the owner's cups (pour_sim.OWNER_CUP): wider at the
            from home.pour_sim import owner_cup                 # mouth, the cup and the target the same model
            r_o, rf_o, h_o, *_ = owner_cup()
            s.vessel_r, s.vessel_rf, s.vessel_h = s.target_r, s.target_rf, s.target_h = r_o, rf_o, h_o
        self.cs, self.ts = measured_specs(s, rng)
        self.cup_xy = np.asarray(s.vessel_xy, float)
        self.target_xy = np.asarray(s.target_xy if target_xy is None else target_xy, float)
        json.dump(spec_dict(self.cs), open(os.path.join(self.calib, 'pour_cup.json'), 'w'), indent=1)
        json.dump(spec_dict(self.ts), open(os.path.join(self.calib, 'pour_target.json'), 'w'), indent=1)
        self.into = into
        if into == 'pot':                                       # the owner's pot (lid.py's pot.json) as the target
            from home.lidplan import PotSpec
            self.ts = PotSpec()
            self.target_xy = np.asarray(POT_XY if target_xy is None else target_xy, float)
            json.dump(spec_dict(self.ts), open(os.path.join(self.calib, 'pot.json'), 'w'), indent=1)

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
        from home.pourplan import gap_for_edge                  # a tapered cup stops the moving pad's top edge
        stop = gap_for_edge(kin, self.cs.grip_diameter) if self.cs.tapered else self.cs.diameter
        cup_pct = jm.to_action(np.r_[q_rest[:5], kin.q_for_gap(stop)])['gripper.pos']
        self.cup_tick = conv.to_ticks('gripper', cup_pct)
        self.bus.jaw_stop_tick = self.cup_tick if cup_in_reach else None
        self.state = 'table'
        self.bus.on_grip = lambda: setattr(self, 'state', 'held')
        self.bus.on_release = lambda: setattr(self, 'state', 'table')

        # the webcam's pictures: the two cups (yellow with the beads, red the target) drawn through the owner's
        # camera model; while the cup is in the air only the target is drawn
        W, H = cam.size
        base = np.full((H, W, 3), TABLE_BGR if into != 'pot' else CLOTH_BGR, np.uint8)
        base[:] += np.random.default_rng(0).integers(0, 12, (H, W, 1)).astype(np.uint8)   # a little texture
        draw = lambda img, spec, xy, col: cv2.fillConvexPoly(
            img, np.round(bowl_outline(cam, spec.bowl(), xy, 0.0)).astype(np.int32), col)
        held = base.copy()
        if into == 'pot':
            from home.lidsee import pot_polys
            phi = np.pi / 2 + np.arctan2(self.target_xy[1], self.target_xy[0])
            for poly in pot_polys(cam, self.ts, self.target_xy, phi):
                cv2.fillConvexPoly(held, np.round(np.asarray(poly)).astype(np.int32), POT_BGR)
        else:
            draw(held, self.ts, self.target_xy, MAGENTA if owner else RED)
        table = held.copy()
        draw(table, self.cs, self.cup_xy, YELLOW)
        self.images = dict(table=table, held=held)
        self.cam_port = mockarm.free_port()
        self.tab = mockarm.FakeBrowserTab(self.cam_port, lambda: self.images[self.state])

    def args(self, *extra):
        return ['pour', '--calib-dir', self.calib, '--port', self.port, '--camera', f'browser:{self.cam_port}',
                *extra]

    def run(self, argv, answers=(), on_prompt=None):
        """pour.main() with argv and scripted answers. Returns (exit code or SystemExit message, printed text, the
        run log or None, the Script)."""
        from home import pour
        for f in glob.glob(os.path.join(self.calib, 'runs', '*_pour.json')):
            os.remove(f)
        script = mockarm.Script(answers, on_prompt)
        old_input, old_argv = builtins.input, sys.argv
        builtins.input, sys.argv = script, argv
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                try:
                    code = pour.main()
                except SystemExit as e:
                    code = e.code
        finally:
            builtins.input, sys.argv = old_input, old_argv
        logs = sorted(glob.glob(os.path.join(self.calib, 'runs', '*_pour.json')))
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


def sc_check(w):
    """./pour --check: all [ok], nothing switched on."""
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 0, f'--check returned {code}:\n{out}')
    expect('[!!]' not in out and 'all good' in out and 'yellow pixels' in out and 'red pixels' in out, out)
    moving = [x for x in w.bus.writes if x[1] in (40, 42) or w.bus.reg[x[0]][x[1]] != x[2]]
    expect(not any(w.torque()) and not moving and w.bus.n_goal_writes == 0, f'--check changed the servos: {moving[:5]}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, w.bus.gripper_regs())
    return out.strip().splitlines()[-1]


def sc_dry(w):
    """./pour --dry: looks, plans, writes the preview; no torque, no goal written."""
    code, out, log, _ = w.run(w.args())
    expect(log and log['result'] == 'dry_run', f'result {log and log.get("result")}:\n{out}')
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, 'the dry run moved or switched on a servo')
    expect(os.path.exists(os.path.join(w.calib, 'pour_preview.jpg')), 'no preview picture')
    expect(log['plan']['ok'], log['plan'])
    err = [np.hypot(*(np.asarray(log[k]['center']) - xy)) * 1000 for k, xy in (('cup', w.cup_xy), ('target', w.target_xy))]
    expect(max(err) < 3, f'cups found {err} mm off')
    return (f'plan ok, peak {log["plan"]["peak_deg"]} deg, lip {log["plan"]["lip_from_base_cm"]} cm from the base; cups '
            f'found {err[0]:.1f} / {err[1]:.1f} mm off')


def sc_colours(w):
    """./pour --colours: saved in both files, then a dry run; bad values refused, nothing changed."""
    p = [os.path.join(w.calib, f) for f in ('pour_cup.json', 'pour_target.json')]
    code, out, log, _ = w.run(w.args('--colours', 'yellow,red'))
    expect(log and log['result'] == 'dry_run', out)
    expect([json.load(open(x))['colour'] for x in p] == ['yellow', 'red'], [json.load(open(x)) for x in p])
    before = [open(x).read() for x in p]
    for bad, msg in (('red,red', 'different colours'), ('beige,red', 'known colours'), ('yellow', 'two colour names')):
        code, out, _, _ = w.run(w.args('--colours', bad))
        expect(isinstance(code, str) and msg in code, f'{bad}: {code}')
    expect([open(x).read() for x in p] == before, 'a refused --colours changed the files')
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, '--colours moved the arm')
    return 'saved yellow,red, then a dry run; "red,red", "beige,red" and "yellow" refused, files unchanged'


def sc_cancel(w):
    """Anything but yes at the prompt, or Ctrl-C / Ctrl-D there: nothing moves."""
    for ans in ('no', KeyboardInterrupt, EOFError):
        code, out, log, _ = w.run(w.args('--execute'), [ans])
        expect(log['result'] == 'cancelled', f'{ans}: {log["result"]}\n{out}')
        expect('Traceback' not in out, out)
    expect(w.bus.n_goal_writes == 0, 'the arm moved after a cancel')
    expect(not any(w.torque()), f'motors left on after a cancel: {w.torque()}')
    return 'no / Ctrl-C / Ctrl-D: cancelled, no goal sent, motors off'


def sc_full(w):
    """The whole run: yes, then at the pause a bad answer, a too-big one, -5,0, then Enter. Done, the cup put back,
    back at rest, motors off, gripper registers back to LeRobot's."""
    seen = {}

    def at_prompt(p):
        if 'over the target cup' in p and 'pause' not in seen:
            seen['pause'] = dict(grip=w.bus.gripper_regs(), state=w.state, torque=w.torque(), q=w.q_now())
    code, out, log, script = w.run(w.args('--execute'), ['yes', 'abc', '40,0', '-5,0', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(ex.get('shift_mm') == [-5.0, 0.0], ex.get('shift_mm'))
    p = seen.get('pause')
    expect(p and p['state'] == 'held' and all(p['torque']), f'at the pause: {p}')
    expect(p['grip'][48] == 850 and p['grip'][21] == 64, f'firm grip not on while carrying: {p["grip"]}')
    tilt = np.degrees(np.arccos(np.clip(w.kin.tcp(p['q'])[1][2, 2], -1, 1)))
    expect(30 < tilt < 50, f'at the pause the cup is tilted {tilt:.0f} deg (planned 40)')
    segs = [e['seg'] for e in log['executor']]
    order = [s for i, s in enumerate(segs) if i == 0 or segs[i - 1] != s]
    expect(order == ['approach', 'grasp', 'lift', 'carry', 'shift', 'pour', 'tilt_back', 'put_back', 'release',
                     'return'], order)
    expect(w.state == 'table', f'the cup ended up {w.state}')
    expect(not any(w.torque()), f'motors still on at the end: {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect('type two numbers' in out and 'more than 30 mm' in out, out)
    expect(log['after'].get('cup_back_mm', 99) < 3 and log['after'].get('target_moved_mm', 99) < 3, log['after'])
    expect('Traceback' not in out, out)
    peak = max(np.degrees(np.arccos(np.clip(w.kin.tcp(np.array(e['q']))[1][2, 2], -1, 1)))
               for e in log['executor'] if e['seg'] == 'pour')
    return (f'done; grip {ex["grip_after_close"]["gap_mm"]} mm (cup {ex["grip_after_close"]["cup_mm"]}), paused at '
            f'{tilt:.0f} deg, shift {ex["shift_mm"]}, peak {peak:.0f} deg (measured), {w.bus.n_goal_writes} goal '
            f'writes, motors off')


def sc_ctrlc_tilt(w):
    """Ctrl-C in the middle of the tilt: stops holding the cup, tilted (jaw still squeezing); --rest refuses while the
    jaws hold it; Ctrl-C in --rest holds; once it is taken out by hand, --rest brings the arm back and switches it
    off."""
    def at_prompt(p):
        if 'over the target cup' in p:
            w.bus.interrupt_after = 90                          # ~3 s into the pour at half speed
    code, out, log, _ = w.run(w.args('--execute'), ['yes', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['result'] == 'stopped' and 'Ctrl-C' in ex.get('reason', ''), f'{log["result"]}:\n{out}')
    expect(ex.get('stopped_in') == 'pour', f'stopped in {ex.get("stopped_in")}')
    expect('Traceback' not in out, out)
    tilt = np.degrees(np.arccos(np.clip(w.kin.tcp(w.q_now())[1][2, 2], -1, 1)))
    expect(tilt > 60, f'stopped at {tilt:.0f} deg: not mid-tilt')
    expect(all(w.torque()), 'torque dropped after a stop mid-air')
    g = w.bus.reg[6]
    expect(g[42] < g[56] - 5, f'the jaw no longer squeezes the cup (goal {g[42]}, at {g[56]})')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, 'gripper registers not restored on exit')
    expect('may still be tilted' in out and './pour --rest' in out, out)
    q_stop = w.q_now()
    code, out2, _, _ = w.run(w.args('--rest', '--execute'))
    expect(isinstance(code, str) and 'hold something' in code, f'--rest with the cup in the jaws: {code}\n{out2}')
    expect(all(w.torque()) and np.abs(w.q_now() - q_stop).max() < 0.01, '--rest refused but moved or let go')
    w.bus.jaw_stop_tick, w.bus.blocked = None, False          # the person holds the cup upright and pulls it out
    w.state = 'table'
    for _ in range(10):
        w.bus.write_goals({})                                  # the jaw closes to its goal meanwhile
    w.bus.interrupt_after = 20                                # Ctrl-C on the way back
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code == 1 and 'STOPPED' in out3 and 'Traceback' not in out3 and all(w.torque()), f'{code}\n{out3}')
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code in (None, 0) and 'motors off' in out3, f'{code}\n{out3}')
    expect(not any(w.torque()), 'motors on after --rest')
    return (f'stopped in the pour at {tilt:.0f} deg, holding, jaw squeezing; --rest refused with the cup in the jaws; '
            f'Ctrl-C in --rest held; then home, motors off')


def sc_ctrlc_pause(w):
    """Ctrl-D at the pause above the target: stops holding the cup, tilted 40 deg."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes', EOFError])
    ex = log.get('execution', {})
    expect(log['result'] == 'stopped' and ex.get('stopped_in') == 'carry' and 'Traceback' not in out, f'{out}')
    expect(all(w.torque()) and 'may still be tilted' in out, out)
    return 'stopped at the pause (Ctrl-D), holding'


def sc_miss(w):
    """Nothing between the jaws (the cup is seen but the jaws close on air): opens, backs off, rest, motors off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    g = (log.get('execution') or {}).get('grip_after_close', {})
    expect(log['result'] == 'grasp_miss' and 'nothing' in g.get('why', ''), f'{log["result"]}\n{out}')
    expect(not any(w.torque()), 'motors on after a missed grasp')
    segs = [e['seg'] for e in log['executor']]
    expect(segs[-1] == 'abort', segs[-1])
    return f'grasp_miss ({g["why"]}), back at rest, motors off'


def sc_drop(w):
    """The cup slips out of the jaws as the lift starts (right after the firm grip goes on): the check after the lift
    stops the run, the arm holds where it is; --rest then brings it back (the jaws hold nothing) and switches off."""
    orig = w.bus.write_goals

    def write_goals(goals):
        if w.bus.jaw_stop_tick is not None and w.bus.reg[6][48] == 850:     # firm grip on: the cup slips out
            w.bus.jaw_stop_tick, w.bus.blocked = None, False
            w.state = 'table'
        return orig(goals)
    w.bus.write_goals = write_goals
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    ex = log.get('execution', {})
    expect(log['result'] == 'dropped' and 'slipped' in ex.get('grip_after_lift', {}).get('why', ''), f'{out}')
    expect(all(w.torque()) and 'Traceback' not in out and './pour --rest' in out, out)
    expect('may still be tilted' not in out, 'tilted note after a drop in the lift')
    code, out2, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code in (None, 0) and 'motors off' in out2 and not any(w.torque()), f'{code}\n{out2}')
    return f'dropped ({ex["grip_after_lift"]["why"]}, gap {ex["grip_after_lift"]["gap_mm"]} mm), held; --rest: home'


def sc_reach(w):
    """The target cup too close to the base for the pour: refused before moving, with where to put the cups."""
    code, out, log, _ = w.run(w.args('--execute'), [])
    expect(log['result'] == 'no_plan' and '19-22 cm' in out, f'{log["result"]}\n{out}')
    expect(w.bus.n_goal_writes == 0 and not any(w.torque()), 'moved without a plan')
    return log['plan']['reason'][:90] + '...'


def sc_not_at_rest(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(isinstance(code, str) and './pour --rest' in code, code)
    expect(w.bus.n_goal_writes == 0, 'moved although not at rest')
    return code


def sc_missing(w):
    """Missing calibration files, servo calibration and USB port: one clear message, nothing opened."""
    from home import kitrun
    os.remove(os.path.join(w.calib, 'joint_map.json'))
    code, out, _, _ = w.run(w.args('--execute'))
    expect(isinstance(code, str) and 'joint_map.json' in code and 'step1_joints' in code, code)
    shutil.copy(os.path.join(OWNER, 'calib', 'joint_map.json'), w.calib)
    code, out, _, _ = w.run(['pour', '--calib-dir', w.calib, '--port', '/dev/tty.usbmodemNOPE', '--execute'])
    expect('joint_map' not in code, code)
    expect('/dev/tty.usbmodemNOPE' in code and '--port' in code, code)
    kitrun.LEROBOT_CAL = os.path.join(w.tmp, 'nowhere', '{}.json')
    code, out, _, _ = w.run(w.args('--execute'))
    expect('lerobot-calibrate' in code, code)
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 1 and '[!!]' in out, out)
    expect(not w.bus.writes and w.bus.n_goal_writes == 0, 'the servos were written to')
    return 'missing joint_map.json, port and servo calibration: clear messages'


def sc_defaults(w):
    """No pour_cup.json / pour_target.json yet: written with the defaults (yellow, red) on the first dry run."""
    for f in ('pour_cup.json', 'pour_target.json'):
        os.remove(os.path.join(w.calib, f))
    code, out, log, _ = w.run(w.args())
    expect('wrote default' in out and log is not None, out)
    cols = [json.load(open(os.path.join(w.calib, f)))['colour'] for f in ('pour_cup.json', 'pour_target.json')]
    expect(cols == ['yellow', 'red'], cols)
    return f'defaults written ({", ".join(cols)}); then {log["result"]}'


def sc_pot(w):
    """./pour --into pot --rice --execute: the cup into the owner's pot (pot.json, found by lidsee.find_pot), the
    rice pour (the cup taken leaning in the jaws, tipped past 100 deg, held at the peak); at the pause a correction
    (-5,0: the re-planned rice pour), then Enter. Done, the cup put back, the pot not moved, back at rest, motors off."""
    seen = {}

    def at_prompt(p):
        if 'over the pot' in p and 'pause' not in seen:
            seen['pause'] = dict(state=w.state, q=w.q_now())
    code, out, log, _ = w.run(w.args('--into', 'pot', '--rice', '--execute'), ['yes', '-5,0', ''], at_prompt)
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(log['execution'].get('shift_mm') == [-5.0, 0.0], log['execution'].get('shift_mm'))
    expect(seen.get('pause', {}).get('state') == 'held', f'no pause over the pot with the cup held: {seen}\n{out}')
    pl = log['plan']
    expect(pl['lean_deg'] > 0 and pl['peak_deg'] > 100, f'not the rice pour: lean {pl["lean_deg"]}, peak {pl["peak_deg"]}')
    err = np.hypot(*(np.asarray(log['target']['center']) - w.target_xy)) * 1000
    expect(err < 4, f'pot found {err:.1f} mm off')
    segs = [e['seg'] for e in log['executor']]
    order = [s for i, s in enumerate(segs) if i == 0 or segs[i - 1] != s]
    expect(order == ['approach', 'grasp', 'lift', 'carry', 'shift', 'pour', 'tilt_back', 'put_back', 'release',
                     'return'], order)
    peak = max(np.degrees(np.arccos(np.clip(w.kin.tcp(np.array(e['q']))[1][2, 2], -1, 1)))
               for e in log['executor'] if e['seg'] == 'pour') + pl['lean_deg']
    expect(peak > 100, f'the cup tipped to {peak:.0f} deg only (the gripper {peak - pl["lean_deg"]:.0f} + lean)')
    expect(w.state == 'table' and not any(w.torque()), f'cup {w.state}, torque {w.torque()}')
    expect(log['after'].get('cup_back_mm', 99) < 3 and log['after'].get('target_moved_mm', 99) < 4, log['after'])
    expect('Traceback' not in out, out)
    return (f'done; pot found {err:.1f} mm off; lean {pl["lean_deg"]} deg, peak {pl["peak_deg"]} deg planned, '
            f'{peak:.0f} measured (the cup); shift -5,0; cup back {log["after"]["cup_back_mm"]} mm')


def sc_owner(w):
    """The owner's cups (one model, wider at the mouth: yellow with the beads into the hot pink one): the planner
    pushes the cup to centre it across the jaws first ('centre' between the approach and the grasp), the two-step
    close, the hold. Done, the cup put back, back at rest, motors off."""
    seen = {}

    def at_prompt(p):
        if 'over the target cup' in p and 'pause' not in seen:
            seen['pause'] = dict(grip=w.bus.gripper_regs(), state=w.state)
    code, out, log, _ = w.run(w.args('--execute'), ['yes', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(w.cs.tapered and log['plan'].get('centred_to'), f'not the tapered cup or not centred: {log["plan"]}')
    p = seen.get('pause')
    expect(p and p['state'] == 'held' and p['grip'][48] == 850 and p['grip'][21] == 32,
           f'at the pause (protection raised, P kept at 32 for a tapered cup): {p}')
    segs = [e['seg'] for e in log['executor']]
    order = [s for i, s in enumerate(segs) if i == 0 or segs[i - 1] != s]
    expect(order == ['approach', 'centre', 'grasp', 'lift', 'carry', 'pour', 'tilt_back', 'put_back', 'release',
                     'return'], order)
    expect(w.state == 'table' and not any(w.torque()), f'cup {w.state}, torque {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect('Traceback' not in out, out)
    g = ex['grip_after_close']
    return (f'done; centred, grip {g["gap_mm"]} mm read (cup {g["cup_mm"]} where the pads touch it), hold '
            f'{ex["hold_gap_mm"]} mm, cup back {log["after"].get("cup_back_mm")} mm, motors off')


SCENARIOS = dict(check=(sc_check, {}), dry=(sc_dry, {}), colours=(sc_colours, {}), defaults=(sc_defaults, {}),
                 cancel=(sc_cancel, {}), full=(sc_full, {}), tilt=(sc_ctrlc_tilt, {}), pause=(sc_ctrlc_pause, {}),
                 miss=(sc_miss, dict(cup_in_reach=False)), drop=(sc_drop, {}), reach=(sc_reach, dict(target_xy=(0.155, -0.05))),
                 notrest=(sc_not_at_rest, dict(start_at_rest=False)), missing=(sc_missing, {}),
                 pot=(sc_pot, dict(into='pot')), owner=(sc_owner, dict(owner=True)))


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    fails = 0
    for name in names:
        fn, kw = SCENARIOS[name]
        tmp = tempfile.mkdtemp(prefix=f'pour_{name}_')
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
