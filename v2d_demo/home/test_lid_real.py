"""The lid program's real-arm path, end to end, with no hardware: `./lid --check`, `--dry`, `--colour`, the full
`--execute` run (the "yes" prompt and the pause above the pot answered by a script), Ctrl-C at the pause and in the
middle of a move, `--rest` afterwards, a missed grasp, `--off` then `--on` (with the record --off leaves, and from
the camera alone, and with the lid still on), and the set-up errors a first run on a Mac can hit.

    python -m home.test_lid_real              # all scenarios (about a minute)
    python -m home.test_lid_real full ctrlc   # some of them

The real code runs from lid.main() down: argument parsing, the file checks, the arm lock, rawarm.RawArm (its units,
its 8-degree clip, its torque and gripper-register handling) over a fake Feetech bus, browsercam.BrowserCam fed JPEG
frames over HTTP the way the Chrome tab sends them, the colour fits on a synthetic webcam picture, the planner with
the joint ranges from the servo calibration, the executor, the grip checks, firm_grip, the correction re-plan, the
look between the two parts, lid_state.json, the after-look and the run log. Fake (home/mockarm.py, unchanged): the
servos (they follow their goals, no gravity, no physics of the lid), the picture (the pot and the lid drawn in their
colour through the camera model, where this test's world has them) and the clock (no waiting). The knob stops the
gripper (bus.jaw_stop_tick at the knob's diameter) only while it is between the jaws: the test works out where the
hand is from the servo positions it was sent, and where the lid is from where the jaws last let go of it.

The calibration is the owner's from 2026-12-08 (results/owner_arm_2026-12-08: joint_map.json, camera.json, the
rest pose and the LeRobot servo calibration my_follower.json); the pot and lid are the home simulation's scene for
seed 9002 (pot 9.9 cm across at x 18.1, y -7.6 cm: the first from 9000 on that is clear of the owner's folded arm
and in full view of the owner's webcam, which sits behind the robot), as the owner would measure them.

What it cannot tell: anything about the real servos' following, sag and the 5 Hz pan buzz, the real grip on a real
knob, the lid sliding when let go, the real webcam's colours and shadows, or whether the lid seats on a real pot.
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
SEED = 9002
TABLE_BGR = (150, 150, 150)
YELLOW = mockarm.hsv_bgr(28, 220, 220)
BLUE = mockarm.hsv_bgr(110, 200, 160)


def _no_ghost(cam):
    raise RuntimeError('no OpenGL in this test')


class World:
    """The fake arm, webcam and calibration folder for one scenario, and where the lid is."""

    def __init__(self, tmp, knob_in_reach=True, start_at_rest=True, pot_colour=None):
        from sim import lid as simlid
        from home import auto, kitrun, lid, rawarm, rimgrasp
        from home.lidplan import spec_dict
        from home.lid_sim import measured_specs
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
        lid.Clock = auto.Clock = mockarm.FakeClock
        import home.preview                                     # the arm "ghost" in the preview needs OpenGL; made
        home.preview.Ghost = _no_ghost                         # again and again in one headless process it aborts
        self.port = os.path.join(tmp, 'tty.usbmodemFAKE')
        open(self.port, 'w').close()

        rng = np.random.default_rng(SEED)
        s = simlid.sample_scene(rng)
        self.lid, self.pot = measured_specs(s, rng)
        if pot_colour:
            self.pot.colour = pot_colour
        self.pot_bgr = BLUE if self.pot.colour == 'blue' else YELLOW
        self.pot_xy = np.asarray(s.pot_xy, float)
        json.dump(spec_dict(self.lid), open(os.path.join(self.calib, 'lid.json'), 'w'), indent=1)
        json.dump(spec_dict(self.pot), open(os.path.join(self.calib, 'pot.json'), 'w'), indent=1)

        self.jm = JointMap.load(os.path.join(self.calib, 'joint_map.json'))
        self.cam = CamModel.load(os.path.join(self.calib, 'camera.json'))
        self.kin = Kin()
        q_rest = np.array(json.load(open(os.path.join(OWNER, 'calib', 'rest_pose.json')))['q'])
        if not start_at_rest:
            q_rest = q_rest + np.radians([0, 40, -40, 0, 0, 0])
        self.bus = mockarm.FakeBus({})
        mockarm.install(self.bus)
        self.conv = conv = rawarm.RawArm(self.port, 'my_follower')
        self.motors = rawarm.MOTORS
        act = self.jm.to_action(q_rest)
        self.bus.__init__({conv.ids[m]: conv.to_ticks(m, act[m + '.pos']) for m in rawarm.MOTORS})
        knob_pct = self.jm.to_action(np.r_[q_rest[:5], self.kin.q_for_gap(self.lid.knob_diameter)])['gripper.pos']
        self.knob_tick = conv.to_ticks('gripper', knob_pct)
        self.knob_in_reach = knob_in_reach
        self.where, self.lid_xy = 'pot', self.pot_xy.copy()      # the lid: 'pot', 'held', 'table' or 'gone'
        self.grips = self.releases = 0
        self.bus.on_grip = self.on_grip
        self.bus.on_release = self.on_release
        write = self.bus.write_goals

        def write_goals(goals):                                # the knob blocks the jaws only when between them
            try:
                write(goals)
            finally:
                self.knob_between()
        self.bus.write_goals = write_goals

        W, H = self.cam.size
        base = np.full((H, W, 3), TABLE_BGR, np.uint8)
        base[:] += np.random.default_rng(0).integers(0, 12, (H, W, 1)).astype(np.uint8)   # a little texture
        self.base = base
        self.images = {}
        self.cam_port = mockarm.free_port()
        self.tab = mockarm.FakeBrowserTab(self.cam_port, self.frame)

    # ---------- where the hand and the lid are ----------
    def q_now(self):
        b = self.bus
        act = {f'{m}.pos': self.conv.to_units(m, b.reg[self.conv.ids[m]][56]) for m in self.motors}
        return self.jm.to_q(act)

    def knob_between(self):
        from sim.scene import PAD_HALF_H
        if self.bus.blocked:
            return
        armed = False
        if self.knob_in_reach and self.where in ('pot', 'table'):
            q = self.q_now()
            p, R = self.kin.tcp(q)
            zu = self.pot.height if self.where == 'pot' else self.lid.zu_table()
            d = self.lid_xy - p[:2]
            along, across = float(d @ R[:2, 0]), float(d @ R[:2, 1])
            low = p[2] - PAD_HALF_H
            armed = (0 < along < self.kin.gap(q[5]) + 0.002 and abs(across) < 0.008
                     and self.lid.top(zu) - 0.005 < low < self.lid.knob_top(zu) - 0.003)
        self.bus.jaw_stop_tick = self.knob_tick if armed else None

    def on_grip(self):
        self.where = 'held'
        self.grips += 1

    def on_release(self):
        p, R = self.kin.tcp(self.q_now())
        self.lid_xy = p[:2] + R[:2, 0] * self.lid.knob_r            # the knob against the fixed jaw
        self.where = 'pot' if np.hypot(*(self.lid_xy - self.pot_xy)) < 0.02 else 'table'
        self.releases += 1

    # ---------- the webcam's picture ----------
    def frame(self):
        from home.lid import outline_px
        from home.lidplan import lid_on_pot_rings, lid_on_table_rings, open_pot_rings
        key = (self.where, tuple(np.round(self.lid_xy, 4)))
        if key not in self.images:
            img = self.base.copy()
            polys = [(outline_px(self.cam, self.pot_xy, open_pot_rings(self.pot)), self.pot_bgr)]
            if self.where == 'pot':
                polys.append((outline_px(self.cam, self.lid_xy, lid_on_pot_rings(self.lid, self.pot)), YELLOW))
            elif self.where == 'table':
                polys.append((outline_px(self.cam, self.lid_xy, lid_on_table_rings(self.lid)), YELLOW))
            for p, col in polys:
                cv2.fillConvexPoly(img, np.round(p).astype(np.int32), col)
            self.images = {key: img}
        return self.images[key]

    def args(self, *extra):
        return ['lid', '--calib-dir', self.calib, '--port', self.port, '--camera', f'browser:{self.cam_port}',
                *extra]

    def run(self, argv, answers=(), on_prompt=None):
        """lid.main() with argv and scripted answers. Returns (exit code or SystemExit message, printed text, the
        run log or None, the Script)."""
        from home import lid
        for f in glob.glob(os.path.join(self.calib, 'runs', '*_lid.json')):
            os.remove(f)
        script = mockarm.Script(answers, on_prompt)
        old_input, old_argv = builtins.input, sys.argv
        builtins.input, sys.argv = script, argv
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                try:
                    code = lid.main()
                except SystemExit as e:
                    code = e.code
        finally:
            builtins.input, sys.argv = old_input, old_argv
        logs = sorted(glob.glob(os.path.join(self.calib, 'runs', '*_lid.json')))
        log = json.load(open(logs[-1])) if logs else None
        return code, out.getvalue(), log, script

    def torque(self):
        return [self.bus.torque_on(i) for i in range(1, 7)]

    def state(self):
        p = os.path.join(self.calib, 'lid_state.json')
        return json.load(open(p)) if os.path.exists(p) else None

    def close(self):
        self.tab.stop()


# ------------------------------------------------------------------------------------------------ scenarios
def expect(cond, what):
    if not cond:
        raise AssertionError(what)


def sc_check(w):
    """./lid --check: all [ok], nothing switched on."""
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 0, f'--check returned {code}:\n{out}')
    expect('[!!]' not in out and 'all good' in out and 'yellow pixels' in out, out)
    moving = [x for x in w.bus.writes if x[1] in (40, 42) or w.bus.reg[x[0]][x[1]] != x[2]]
    expect(not any(w.torque()) and not moving and w.bus.n_goal_writes == 0, f'--check changed the servos: {moving[:5]}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, w.bus.gripper_regs())
    return out.strip().splitlines()[-1]


def sc_dry(w):
    """./lid --dry: looks, plans both parts, writes the preview; no torque, no goal written."""
    code, out, log, _ = w.run(w.args())
    expect(log and log['result'] == 'dry_run', f'result {log and log.get("result")}:\n{out}')
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, 'the dry run moved or switched on a servo')
    expect(os.path.exists(os.path.join(w.calib, 'lid_preview.jpg')), 'no preview picture')
    pl = log['plan']
    expect(pl['ok'] and pl['off']['ok'] and pl['on']['ok'], pl)
    err = np.hypot(*(np.array(log['found']['center']) - w.pot_xy)) * 1000
    expect(err < 3, f'the pot was found {err:.1f} mm from where it is drawn')
    return f'plan ok, lid set down {pl["side"]} of the pot, found {err:.1f} mm off'


def sc_colour(w):
    """./lid --colour: saved in lid.json and pot.json, then a dry run (no red in view: no lid found); a name that is
    not a preset is refused and changes nothing."""
    code, out, log, _ = w.run(w.args('--colour', 'red'))
    expect(log and log['result'] == 'no_lid' and 'no red pot' in out, out)
    j = [json.load(open(os.path.join(w.calib, f)))['colour'] for f in ('lid.json', 'pot.json')]
    expect(j == ['red', 'red'], j)
    code, out, log, _ = w.run(w.args('--colour', 'purple,blue'))
    j = [json.load(open(os.path.join(w.calib, f)))['colour'] for f in ('lid.json', 'pot.json')]
    expect(j == ['purple', 'blue'], j)
    code, out, _, _ = w.run(w.args('--colour', 'pink'))
    expect(isinstance(code, str) and 'preset' in code, code)
    j2 = [json.load(open(os.path.join(w.calib, f)))['colour'] for f in ('lid.json', 'pot.json')]
    expect(j2 == j, 'a refused --colour changed the files')
    code, out, log, _ = w.run(w.args('--colour', 'yellow'))
    expect(log and log['result'] == 'dry_run', out)
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, '--colour moved the arm')
    return 'red: saved, no lid seen; purple,blue saved; "pink" refused; yellow: plan ok; nothing moved'


def sc_cancel(w):
    """Anything but yes at the prompt, or Ctrl-C / Ctrl-D there: nothing moves."""
    for ans in ('no', KeyboardInterrupt, EOFError):
        code, out, log, _ = w.run(w.args('--execute'), [ans])
        expect(log['result'] == 'cancelled', f'{ans}: {log["result"]}\n{out}')
        expect('Traceback' not in out, out)
    expect(w.bus.n_goal_writes == 0, 'the arm moved after a cancel')
    expect(not any(w.torque()), 'motors left on after a cancel')
    return 'no / Ctrl-C / Ctrl-D: cancelled, no goal sent, motors off again'


def sc_full(w):
    """The whole run: yes, then at the pause a bad answer, a too-big one, 2,0, then Enter. Done, the lid back on the
    pot, back at rest, motors off, gripper registers back to LeRobot's, lid_state.json says the lid is on."""
    seen = {}

    def at_prompt(p):
        if 'above the pot' in p and 'pause' not in seen:
            seen['pause'] = dict(grip=w.bus.gripper_regs(), where=w.where, torque=w.torque())
    code, out, log, script = w.run(w.args('--execute'), ['yes', 'abc', '30,0', '2,0', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(ex.get('shift_mm') == [2.0, 0.0], ex.get('shift_mm'))
    p = seen.get('pause')
    expect(p and p['where'] == 'held' and all(p['torque']), f'at the pause: {p}')
    expect(p['grip'][48] == 850 and p['grip'][21] == 64, f'firm grip not on while carrying: {p["grip"]}')
    expect(w.grips == 2 and w.releases == 2, f'{w.grips} grips, {w.releases} releases')
    off = np.hypot(*(w.lid_xy - w.pot_xy)) * 1000
    expect(w.where == 'pot' and off < 4, f'the lid ended up {w.where}, {off:.1f} mm from the pot')
    expect(not any(w.torque()), f'motors still on at the end: {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect('type two numbers' in out and 'more than 20 mm' in out, out)
    expect(log['after']['lid_on_pot'] is True, log['after'])
    expect((w.state() or {}).get('state') == 'on', w.state())
    expect('Traceback' not in out, out)
    return (f'done; grips {ex["off_grip_after_close"]["gap_mm"]} / {ex["on_grip_after_close"]["gap_mm"]} mm (knob '
            f'{ex["off_grip_after_close"]["knob_mm"]}), shift {ex["shift_mm"]}, lid {off:.1f} mm from the pot\'s '
            f'centre, {w.bus.n_goal_writes} goal writes, motors off')


def sc_ctrlc_pause(w):
    """Ctrl-C at the pause: stops holding the lid (jaw still squeezing); --rest refuses while the jaws hold it;
    once it is taken out by hand, --rest brings the arm back and switches it off (a Ctrl-C on the way back held)."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes', KeyboardInterrupt])
    expect(log['result'] == 'stopped' and 'Traceback' not in out, f'{log["result"]}:\n{out}')
    expect(all(w.torque()), 'torque dropped after a stop mid-air')
    g = w.bus.reg[6]
    expect(g[42] < g[56] - 5, f'the jaw no longer squeezes the knob (goal {g[42]}, at {g[56]})')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, 'gripper registers not restored on exit')
    expect('./lid --rest' in out, out)
    code, out2, _, _ = w.run(w.args('--rest', '--execute'))
    expect(isinstance(code, str) and 'hold something' in code, f'--rest with the lid in the jaws: {code}\n{out2}')
    expect(all(w.torque()), '--rest refused but switched the motors off')
    w.bus.jaw_stop_tick, w.bus.blocked = None, False          # the person pulls the lid out
    w.where = 'gone'
    for _ in range(11):
        w.bus.write_goals({})                                  # the jaw closes to its goal meanwhile
    w.bus.interrupt_after = 20                                # Ctrl-C on the way back
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code == 1 and 'STOPPED' in out3 and 'Traceback' not in out3 and all(w.torque()), f'{code}\n{out3}')
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code in (None, 0) and 'motors off' in out3, f'{code}\n{out3}')
    expect(not any(w.torque()), 'motors on after --rest')
    return 'stopped holding the lid; --rest refused with it in the jaws; Ctrl-C in --rest held; then home'


def sc_ctrlc_move(w):
    """Ctrl-C in the middle of lifting the lid off (inside the executor's loop)."""
    grip = w.on_grip

    def arm_interrupt():
        grip()
        w.bus.interrupt_after = 120                             # ~2 s into the lift and the removal path
    w.bus.on_grip = arm_interrupt
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(log['result'] == 'stopped' and 'Ctrl-C' in log['execution']['reason'], f'{log["result"]}\n{out}')
    expect('Traceback' not in out and './lid --rest' in out, out)
    g = w.bus.reg[6]
    expect(all(w.torque()) and g[42] < g[56] - 5, f'torque {w.torque()}, jaw goal {g[42]} at {g[56]}')
    return f'stopped in {log["executor"][-1]["seg"]}, holding, jaw still squeezing'


def sc_miss(w):
    """Nothing between the jaws (the lid is seen but the jaws close on air): opens, backs off, rest, motors off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    g = log['execution'].get('off_grip_after_close') or {}
    expect(log['result'] == 'grasp_miss' and 'nothing' in g.get('why', ''), f'{log["result"]}\n{out}')
    expect(not any(w.torque()), 'motors on after a missed grasp')
    expect(w.state() is None, 'a missed grasp wrote lid_state.json')
    return f'grasp_miss ({g["why"]}), back at rest, motors off'


def sc_off_on(w):
    """--off: the lid set down beside the pot, back at rest, motors off, lid_state.json written; then --on puts it
    back by the arm's own angles (the camera sees nothing moved)."""
    code, out, log, _ = w.run(w.args('--execute', '--off'), ['yes'])
    expect(log['result'] == 'off_done' and w.where == 'table', f'{log["result"]}, lid {w.where}\n{out}')
    expect(not any(w.torque()), 'motors on after --off')
    st = w.state()
    expect(st and st['state'] == 'off', st)
    lid_at = w.lid_xy.copy()
    code, out, log, _ = w.run(w.args('--execute', '--on'), ['yes', ''])
    expect(log['result'] == 'done' and log.get('state_used'), f'{log["result"]}\n{out}')
    expect('as the arm left it' in log['put_back']['how'], log['put_back'])
    off = np.hypot(*(w.lid_xy - w.pot_xy)) * 1000
    expect(w.where == 'pot' and off < 2, f'the lid ended up {w.where}, {off:.1f} mm from the pot')
    expect(not any(w.torque()) and (w.state() or {}).get('state') == 'on', 'motors on or state not updated')
    expect('Traceback' not in out, out)
    return (f'--off: lid set down at x {lid_at[0] * 100:.1f}, y {lid_at[1] * 100:.1f} cm; --on: {log["put_back"]["how"]},'
            f' {off:.1f} mm from the pot\'s centre')


def sc_on_camera(w):
    """--off, then lid_state.json deleted: --on finds the open pot and the lid by the camera alone."""
    code, out, log, _ = w.run(w.args('--execute', '--off'), ['yes'])
    expect(log['result'] == 'off_done', f'{log["result"]}\n{out}')
    os.remove(os.path.join(w.calib, 'lid_state.json'))
    code, out, log, _ = w.run(w.args('--execute', '--on'), ['yes', ''])
    expect(log['result'] == 'done' and not log.get('state_used'), f'{log["result"]}\n{out}')
    expect('camera only' in log['put_back']['how'], log['put_back'])
    off = np.hypot(*(w.lid_xy - w.pot_xy)) * 1000
    expect(w.where == 'pot' and off < 4, f'the lid ended up {w.where}, {off:.1f} mm from the pot')
    return f'--on by the camera alone: lid {off:.1f} mm from the pot\'s centre'


def sc_two_colours(w):
    """A blue pot with a yellow lid: the lid's outline alone on the pot, then each fitted on its own colour; the
    whole run."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes', ''])
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    off = np.hypot(*(w.lid_xy - w.pot_xy)) * 1000
    expect(w.where == 'pot' and off < 2 and not any(w.torque()), f'the lid ended up {w.where}, {off:.1f} mm off')
    expect(log['after']['lid_on_pot'] is True, log['after'])
    return f'done; lid {off:.1f} mm from the pot\'s centre'


def sc_on_but_on(w):
    """--on with the lid still on the pot (no record): it finds no lid beside the pot and nothing moves."""
    code, out, log, _ = w.run(w.args('--execute', '--on'), ['yes'])
    expect(log['result'] == 'not_found' and 'no open yellow pot' in out, f'{log["result"]}\n{out}')
    expect(w.bus.n_goal_writes == 0 and not any(w.torque()), 'moved')
    return [x for x in out.splitlines() if x.startswith('no open')][0][:120]


def sc_not_at_rest(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(isinstance(code, str) and './lid --rest' in code, code)
    expect(w.bus.n_goal_writes == 0, 'moved although not at rest')
    return code


def sc_missing(w):
    """Missing calibration files, servo calibration and USB port: one clear message, nothing opened."""
    from home import kitrun
    os.remove(os.path.join(w.calib, 'joint_map.json'))
    code, out, _, _ = w.run(w.args('--execute'))
    expect(isinstance(code, str) and 'joint_map.json' in code and 'step1_joints' in code, code)
    shutil.copy(os.path.join(OWNER, 'calib', 'joint_map.json'), w.calib)
    code, out, _, _ = w.run(['lid', '--calib-dir', w.calib, '--port', '/dev/tty.usbmodemNOPE', '--execute'])
    expect('joint_map' not in code, code)
    expect('/dev/tty.usbmodemNOPE' in code and '--port' in code, code)
    kitrun.LEROBOT_CAL = os.path.join(w.tmp, 'nowhere', '{}.json')
    code, out, _, _ = w.run(w.args('--execute'))
    expect('lerobot-calibrate' in code, code)
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 1 and '[!!]' in out, out)
    expect(not w.bus.writes and w.bus.n_goal_writes == 0, 'the servos were written to')
    return 'missing joint_map.json, port and servo calibration: clear messages'


SCENARIOS = dict(check=(sc_check, {}), dry=(sc_dry, {}), colour=(sc_colour, {}), cancel=(sc_cancel, {}),
                 full=(sc_full, {}), ctrlc=(sc_ctrlc_pause, {}), move=(sc_ctrlc_move, {}),
                 miss=(sc_miss, dict(knob_in_reach=False)), offon=(sc_off_on, {}), oncam=(sc_on_camera, {}),
                 onon=(sc_on_but_on, {}), twocol=(sc_two_colours, dict(pot_colour='blue')),
                 notrest=(sc_not_at_rest, dict(start_at_rest=False)), missing=(sc_missing, {}))


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    fails = 0
    for name in names:
        fn, kw = SCENARIOS[name]
        tmp = tempfile.mkdtemp(prefix=f'lid_{name}_')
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
