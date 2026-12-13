"""The plate program's real-arm path, end to end, with no hardware: `./plate --check`, `--dry`, the full `--execute`
run (the "yes" prompt and the pause above the slot answered by a script), Ctrl-C at the pause and in mid-carry,
`--rest` afterwards, a missed grasp, and the set-up errors a first run on a Mac can hit.

    python -m home.test_plate_real              # all scenarios (about 30 s)
    python -m home.test_plate_real full ctrlc   # some of them

The real code runs from plate.main() down: argument parsing, the file checks, the arm lock, rawarm.RawArm (its
units, its 8-degree clip, its torque and gripper-register handling) over a fake Feetech bus, browsercam.BrowserCam
fed JPEG frames over HTTP the way the Chrome tab sends them, the colour finder and rack fit on a synthetic webcam
picture, the planner with the joint ranges from the servo calibration, the executor, the grip checks, firm_grip, the
correction re-plan, the after-look and the run log. Fake: the servos (home/mockarm.py: they follow their goals, no
gravity, no physics of the plate), the picture (the plate and the rack drawn in their colours through the
camera model) and the clock (no waiting).

The calibration is the owner's from 2026-12-08 (results/owner_arm_2026-12-08: joint_map.json, camera.json, the
rest pose and the LeRobot servo calibration my_follower.json); the plate and rack are the home simulation's scene
for dev seed 3000, as the owner would measure them.

What it cannot tell: anything about the real servos' following, sag and the 5 Hz pan buzz, the real grip on a real
brim, the real webcam's colours, or whether the slot measured with a ruler is where the plate goes.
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
SEED = 3000
# The side-pinch scenarios: the plate and rack as measured on 2026-12-13 (home_calib then), the rest pose of that day
SIDE_PLATE = dict(colour='pink', diameter=0.103, height=0.015, foot_diameter=0.061, brim=0.02, hook=0.007,
                  name='plate', sheet=0.002, overhang=0.017)
SIDE_RACK = dict(slot_x=0.2885, slot_y=0.0001, colour='white', floor=0.015, fin_top=0.05, wall_top=0.06, top=0.07,
                 slot_gap=0.014, near=0.196, far=0.499, width=0.29, slots='along', slot_az_deg=3.5, left=0.1925,
                 right=0.0975)
SIDE_PLATE_XY = (0.231, -0.236)
SIDE_REST = [-0.12505, -1.68549, 1.49907, 1.42925, 1.552, -0.18920]
SIDE_SHEET_PCT = 2.07           # the gripper's reading closed on the rim's 2 mm sheet (run 20261213_001523)
TABLE_BGR = (150, 150, 150)


def _no_ghost(cam):
    raise RuntimeError('no OpenGL in this test')


class World:
    """The fake arm, webcam and calibration folder for one scenario."""

    def __init__(self, tmp, plate_in_reach=True, start_at_rest=True, side=False):
        from sim import rack as simrack
        from home import auto, kitrun, plate, rawarm, rimgrasp
        from home.plateplan import spec_dict
        from home.plate_sim import measured_specs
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
        plate.Clock = auto.Clock = mockarm.FakeClock
        import home.preview                                     # the arm "ghost" in the preview needs OpenGL; made
        home.preview.Ghost = _no_ghost                         # again and again in one headless process it aborts
        self.port = os.path.join(tmp, 'tty.usbmodemFAKE')
        open(self.port, 'w').close()

        rng = np.random.default_rng(SEED)
        s = simrack.sample_scene(rng)
        self.ps, self.rs, _ = measured_specs(s, rng)
        self.plate_xy = np.asarray(s.plate_xy, float)
        if side:          # the owner's 2026-12-13 layout: the rack's dividers pointing at the base (the side pinch)
            from home.plateplan import PlateSpec, RackSpec
            self.ps = PlateSpec(**SIDE_PLATE)
            self.rs = RackSpec(**{**SIDE_RACK, 'colour': self.rs.colour})
            self.plate_xy = np.array(SIDE_PLATE_XY)
        json.dump(spec_dict(self.ps), open(os.path.join(self.calib, 'plate.json'), 'w'), indent=1)
        json.dump(spec_dict(self.rs), open(os.path.join(self.calib, 'rack.json'), 'w'), indent=1)

        jm = JointMap.load(os.path.join(self.calib, 'joint_map.json'))
        cam = CamModel.load(os.path.join(self.calib, 'camera.json'))
        kin = Kin()
        q_rest = np.array(SIDE_REST if side else json.load(open(os.path.join(OWNER, 'calib', 'rest_pose.json')))['q'])
        if not start_at_rest:
            q_rest = q_rest + np.radians([0, 40, -40, 0, 0, 0])
        self.bus = mockarm.FakeBus({})
        mockarm.install(self.bus)
        conv = rawarm.RawArm(self.port, 'my_follower')
        act = jm.to_action(q_rest)
        self.bus.__init__({conv.ids[m]: conv.to_ticks(m, act[m + '.pos']) for m in rawarm.MOTORS})
        brim_pct = (SIDE_SHEET_PCT if side else
                    jm.to_action(np.r_[q_rest[:5], kin.q_for_gap(self.ps.brim)])['gripper.pos'])
        self.brim_tick = conv.to_ticks('gripper', brim_pct)
        self.bus.jaw_stop_tick = self.brim_tick if plate_in_reach else None
        self.state = 'table'
        self.bus.on_grip = lambda: setattr(self, 'state', 'held')
        self.bus.on_release = lambda: setattr(self, 'state', 'rack')

        # the webcam's pictures: the rack (teal box up to its walls) and the plate (magenta), drawn through the
        # owner's camera model
        W, H = cam.size
        teal, magenta = mockarm.hsv_bgr(90, 200, 160), mockarm.hsv_bgr(155, 210, 200)
        base = np.full((H, W, 3), TABLE_BGR, np.uint8)
        base[:] += np.random.default_rng(0).integers(0, 12, (H, W, 1)).astype(np.uint8)   # a little texture
        cv2.fillConvexPoly(base, np.round(plate.rack_outline_px(cam, self.rs, 0.0, self.rs.wall_top))
                           .astype(np.int32), teal)
        from home.finder import bowl_outline
        on_table = base.copy()
        cv2.fillConvexPoly(on_table, np.round(bowl_outline(cam, self.ps.bowl(), self.plate_xy, 0.0))
                           .astype(np.int32), magenta)
        in_slot = base.copy()
        cv2.fillConvexPoly(in_slot, np.round(plate.slot_region_px(cam, self.rs, self.ps)).astype(np.int32), magenta)
        self.images = dict(table=on_table, held=base, rack=in_slot)
        self.cam_port = mockarm.free_port()
        self.tab = mockarm.FakeBrowserTab(self.cam_port, lambda: self.images[self.state])

    def args(self, *extra):
        return ['plate', '--calib-dir', self.calib, '--port', self.port, '--camera', f'browser:{self.cam_port}',
                *extra]

    def run(self, argv, answers=(), on_prompt=None):
        """plate.main() with argv and scripted answers. Returns (exit code or SystemExit message, printed text,
        the run log or None, the Script)."""
        from home import plate
        for f in glob.glob(os.path.join(self.calib, 'runs', '*_plate.json')):
            os.remove(f)
        script = mockarm.Script(answers, on_prompt)
        old_input, old_argv = builtins.input, sys.argv
        builtins.input, sys.argv = script, argv
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                try:
                    code = plate.main()
                except SystemExit as e:
                    code = e.code
        finally:
            builtins.input, sys.argv = old_input, old_argv
        logs = sorted(glob.glob(os.path.join(self.calib, 'runs', '*_plate.json')))
        log = json.load(open(logs[-1])) if logs else None
        return code, out.getvalue(), log, script

    def torque(self):
        return [self.bus.torque_on(i) for i in range(1, 7)]

    def close(self):
        self.tab.stop()


# ------------------------------------------------------------------------------------------------ scenarios
def expect(cond, what):
    if not cond:
        raise AssertionError(what)


def sc_check(w):
    """./plate --check: all [ok], nothing switched on."""
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 0, f'--check returned {code}:\n{out}')
    expect('[!!]' not in out and 'all good' in out, out)
    moving = [x for x in w.bus.writes if x[1] in (40, 42) or w.bus.reg[x[0]][x[1]] != x[2]]
    expect(not any(w.torque()) and not moving and w.bus.n_goal_writes == 0, f'--check changed the servos: {moving[:5]}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, w.bus.gripper_regs())
    return out.strip().splitlines()[-1]


def sc_dry(w):
    """./plate --dry: looks, plans, writes the preview; no torque, no goal written."""
    code, out, log, _ = w.run(w.args())
    expect(log and log['result'] == 'dry_run', f'result {log and log.get("result")}:\n{out}')
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, 'the dry run moved or switched on a servo')
    expect(os.path.exists(os.path.join(w.calib, 'plate_preview.jpg')), 'no preview picture')
    expect(log['plan']['ok'], log['plan'])
    return f'plan ok, insert lean {log["plan"]["insert_tilt_deg"]} deg, rack fit {log.get("rack_fit")}'


def sc_slot_cm(w):
    """./plate --slot-cm x,y: saved in rack.json, then a dry run; a bad value is refused with a message."""
    x, y = w.rs.slot_x * 100, w.rs.slot_y * 100
    code, out, log, _ = w.run(w.args('--slot-cm', f'{x:.2f},{y:.2f}'))
    expect(log and log['result'] == 'dry_run', out)
    r = json.load(open(os.path.join(w.calib, 'rack.json')))
    expect(abs(r['slot_x'] * 100 - x) < 0.01 and abs(r['slot_y'] * 100 - y) < 0.01, r)
    code, out, _, _ = w.run(w.args('--slot-cm', '27;5'))
    expect(isinstance(code, str) and 'x,y in cm' in code, code)
    code, out, _, _ = w.run(w.args('--slot-cm', '270,5'))        # mm typed as cm
    expect(isinstance(code, str) and 'out of the arm' in code, code)
    r2 = json.load(open(os.path.join(w.calib, 'rack.json')))
    expect(r2 == r, 'a refused --slot-cm changed rack.json')
    return f'saved {x:.1f},{y:.1f} cm; "27;5" and "270,5" refused'


def sc_cancel(w):
    """Anything but yes at the prompt, or Ctrl-C there: nothing moves."""
    for ans in ('no', KeyboardInterrupt, EOFError):
        code, out, log, _ = w.run(w.args('--execute'), [ans])
        expect(log['result'] == 'cancelled', f'{ans}: {log["result"]}\n{out}')
        expect('Traceback' not in out, out)
        expect(not any(w.torque()) and 'motors off' in out, f'{ans}: motors left on after a cancel: {w.torque()}')
    expect(w.bus.n_goal_writes == 0, 'the arm moved after a cancel')
    return 'no / Ctrl-C / Ctrl-D: cancelled, no goal sent, motors off'


def sc_full(w):
    """The whole run: yes, then at the pause a bad answer, a too-big one, -5,0, then Enter. Done, back at rest,
    motors off, gripper registers back to LeRobot's."""
    seen = {}

    def at_prompt(p):
        if 'above the slot' in p and 'pause' not in seen:
            seen['pause'] = dict(grip=w.bus.gripper_regs(), state=w.state, torque=w.torque())
    code, out, log, script = w.run(w.args('--execute'), ['yes', 'abc', '40,0', '-5,0', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(ex.get('shift_mm') == [-5.0, 0.0], ex.get('shift_mm'))
    p = seen.get('pause')
    expect(p and p['state'] == 'held' and all(p['torque']), f'at the pause: {p}')
    expect(p['grip'][48] == 850 and p['grip'][21] == 64, f'firm grip not on while carrying: {p["grip"]}')
    expect(w.state == 'rack', f'the plate ended up {w.state}')
    expect(not any(w.torque()), f'motors still on at the end: {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect('type two numbers' in out and 'more than 30 mm' in out, out)
    expect(log['after']['still_on_table'] is False and log['after']['slot_plate_colour'] > 0.25, log['after'])
    expect('Traceback' not in out, out)
    return (f'done; grip {ex["grip_after_close"]["gap_mm"]} mm (brim {ex["grip_after_close"]["brim_mm"]}), shift '
            f'{ex["shift_mm"]}, {w.bus.n_goal_writes} goal writes, motors off')


def sc_ctrlc_pause(w):
    """Ctrl-C at the pause: stops holding the plate (jaw still squeezing); --rest refuses while the jaws hold it;
    once it is taken out by hand, --rest brings the arm back and switches it off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes', KeyboardInterrupt])
    expect(log['result'] == 'stopped' and 'Traceback' not in out, f'{log["result"]}:\n{out}')
    expect(all(w.torque()), 'torque dropped after a stop mid-air')
    g = w.bus.reg[6]
    expect(g[42] < g[56] - 5, f'the jaw no longer squeezes the brim (goal {g[42]}, at {g[56]})')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, 'gripper registers not restored on exit')
    expect('./plate --rest' in out, out)
    code, out2, _, _ = w.run(w.args('--rest', '--execute'))
    expect(isinstance(code, str) and 'hold something' in code, f'--rest with the plate in the jaws: {code}\n{out2}')
    expect(all(w.torque()), '--rest refused but switched the motors off')
    w.bus.jaw_stop_tick, w.bus.blocked = None, False          # the person pulls the plate out
    w.state = 'table'
    w.bus.write_goals({})                                      # the jaw closes to its goal meanwhile
    for _ in range(10):
        w.bus.write_goals({})
    w.bus.interrupt_after = 20                                # Ctrl-C on the way back
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code == 1 and 'STOPPED' in out3 and 'Traceback' not in out3 and all(w.torque()), f'{code}\n{out3}')
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code in (None, 0) and 'motors off' in out3, f'{code}\n{out3}')
    expect(not any(w.torque()), 'motors on after --rest')
    return 'stopped holding the plate; --rest refused with it in the jaws; Ctrl-C in --rest held; then home'


def sc_ctrlc_carry(w):
    """Ctrl-C in the middle of the carry (inside the executor's loop)."""
    def arm_interrupt():
        w.state = 'held'
        w.bus.interrupt_after = 60                              # 2 s into the turn-up/carry
    w.bus.on_grip = arm_interrupt
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(log['result'] == 'stopped' and 'Ctrl-C' in log['execution']['reason'], f'{log["result"]}\n{out}')
    expect('Traceback' not in out, out)
    g = w.bus.reg[6]
    expect(all(w.torque()) and g[42] < g[56] - 5, f'torque {w.torque()}, jaw goal {g[42]} at {g[56]}')
    return f'stopped in {log["executor"][-1]["seg"]}, holding, jaw still squeezing'


def sc_miss(w):
    """Nothing between the jaws (the plate is seen but the jaws close on air): opens, backs off, rest, motors off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(log['result'] == 'grasp_miss' and 'nothing' in log['execution']['grip_after_close']['why'], f'{log["result"]}\n{out}')
    expect(not any(w.torque()), 'motors on after a missed grasp')
    return f'grasp_miss ({log["execution"]["grip_after_close"]["why"]}), back at rest, motors off'


def sc_side(w):
    """The side pinch (rack dividers pointing at the base): slides a jaw under the rim, closes to 0 % and stops on
    the 2 mm sheet; protection raised but P left at 32 while carrying; Enter at the pause; done, registers back."""
    seen = {}

    def at_prompt(p):
        if 'above the slot' in p and 'pause' not in seen:
            seen['pause'] = dict(grip=w.bus.gripper_regs(), state=w.state, torque=w.torque(), prompt=p)
    code, out, log, script = w.run(w.args('--execute'), ['yes', '2,-1', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['plan']['grip'] == 'side', f'planned grip {log["plan"].get("grip")}:\n{out}')
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(ex.get('shift_mm') == [2.0, -1.0], ex.get('shift_mm'))
    p = seen.get('pause')
    expect(p and p['state'] == 'held' and all(p['torque']), f'at the pause: {p}')
    expect('along the slot' in p['prompt'], p['prompt'])
    expect(p['grip'][48] == 850 and p['grip'][21] == 32 and p['grip'][36] == 95, f'grip registers carrying: {p["grip"]}')
    expect(w.state == 'rack', f'the plate ended up {w.state}')
    expect(not any(w.torque()), f'motors still on at the end: {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect('Traceback' not in out, out)
    g = ex['grip_after_close']
    return (f'done; gripper stopped at {g["pct"]} % (load {g.get("load")}), roll {log["plan"]["roll_deg"]} deg, '
            f'skew {log["plan"]["skew_deg"]} deg, shift {ex["shift_mm"]}, motors off')


def sc_side_miss(w):
    """Side pinch closing on air: grasp_miss, opens and backs out, gripper registers back, rest, motors off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(log['result'] == 'grasp_miss' and 'nothing' in log['execution']['grip_after_close']['why'],
           f'{log["result"]}\n{out}')
    expect(not any(w.torque()), 'motors on after a missed grasp')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    return f'grasp_miss ({log["execution"]["grip_after_close"]["why"]}), registers back, rest, motors off'


def sc_not_at_rest(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(isinstance(code, str) and './plate --rest' in code, code)
    expect(w.bus.n_goal_writes == 0, 'moved although not at rest')
    return code


def sc_missing(w):
    """Missing calibration files, servo calibration and USB port: one clear message, nothing opened."""
    from home import kitrun
    os.remove(os.path.join(w.calib, 'joint_map.json'))
    code, out, _, _ = w.run(w.args('--execute'))
    expect(isinstance(code, str) and 'joint_map.json' in code and 'step1_joints' in code, code)
    shutil.copy(os.path.join(OWNER, 'calib', 'joint_map.json'), w.calib)
    code, out, _, _ = w.run(['plate', '--calib-dir', w.calib, '--port', '/dev/tty.usbmodemNOPE', '--execute'])
    expect('joint_map' not in code, code)
    expect('/dev/tty.usbmodemNOPE' in code and '--port' in code, code)
    kitrun.LEROBOT_CAL = os.path.join(w.tmp, 'nowhere', '{}.json')
    code, out, _, _ = w.run(w.args('--execute'))
    expect('lerobot-calibrate' in code, code)
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 1 and '[!!]' in out, out)
    expect(not w.bus.writes and w.bus.n_goal_writes == 0, 'the servos were written to')
    return 'missing joint_map.json, port and servo calibration: clear messages'


SCENARIOS = dict(check=(sc_check, {}), dry=(sc_dry, {}), slot=(sc_slot_cm, {}), cancel=(sc_cancel, {}),
                 full=(sc_full, {}), ctrlc=(sc_ctrlc_pause, {}), carry=(sc_ctrlc_carry, {}),
                 miss=(sc_miss, dict(plate_in_reach=False)), notrest=(sc_not_at_rest, dict(start_at_rest=False)),
                 missing=(sc_missing, {}), side=(sc_side, dict(side=True)),
                 sidemiss=(sc_side_miss, dict(side=True, plate_in_reach=False)))


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    fails = 0
    for name in names:
        fn, kw = SCENARIOS[name]
        tmp = tempfile.mkdtemp(prefix=f'plate_{name}_')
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
