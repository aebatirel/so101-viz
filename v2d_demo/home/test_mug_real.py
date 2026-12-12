"""The mug program's real-arm path, end to end, with no hardware: `./mug --check`, `--dry`, the colour settings, the
full `--execute` run (the "yes" prompt and the pause above the basket answered by a script, a shift and a turn typed
in), Ctrl-C at the pause and in mid-carry, `--rest` afterwards (and that it does not take the arm stopped low over
the tray for "at rest"), a missed grasp, a handle hidden behind the mug, and the set-up errors a first run on a Mac
can hit.

    python -m home.test_mug_real              # all scenarios (about a minute)
    python -m home.test_mug_real full ctrlc   # some of them

The real code runs from mug.main() down: argument parsing, the file checks, the arm lock, rawarm.RawArm (its units,
its 8-degree clip, its torque and gripper-register handling) over a fake Feetech bus, browsercam.BrowserCam fed JPEG
frames over HTTP the way the Chrome tab sends them, the mug, handle and basket finders on a synthetic webcam
picture, the planner with the joint ranges from the servo calibration, the executor, the grip checks, firm_grip, the
look in the air, the correction re-plan at the pause, the after-look and the run log. Fake: the servos
(home/mockarm.py, unchanged: they follow their goals, no gravity, no physics of the mug), the picture and the clock
(no waiting).

The calibration is the owner's from 2026-12-08 (results/owner_arm_2026-12-08: joint_map.json, camera.json, the rest
pose and the LeRobot servo calibration my_follower.json). The basket is the owner's green tray: its outline as the
webcam saw it in bowl run 20261208_230745 (rec.json), drawn up to its 12 mm rim. The mug is mug.json's default size,
yellow, standing at (8, -17) cm (19 cm from the base, 6 cm from the tray), its handle side-on to the webcam (or, in 'hidden', pointing away from it).

What it cannot tell: anything about the real servos' following and sag, the real grip on a real mug, the real
webcam's colours and shading, or whether the handle shows on the real webcam.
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

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from home import mockarm  # noqa: E402

OWNER = os.path.join(ROOT, 'results', 'owner_arm_2026-12-08')
TRAY_RUN = os.path.join(OWNER, 'runs', '20261208_230745')
MUG_XY = np.array([0.08, -0.17])
HANDLE_SIDE_ON = np.radians(-122)       # across the webcam's line of sight
HANDLE_AWAY = np.radians(-30)           # away from the webcam: behind the mug (the owner's webcam is high and steep:
                                        # this is about the only direction where the handle does not show)
TABLE_BGR = (150, 150, 150)


def _no_ghost(cam):
    raise RuntimeError('no OpenGL in this test')


class World:
    """The fake arm, webcam and calibration folder for one scenario."""

    def __init__(self, tmp, mug_in_reach=True, start_at_rest=True, handle=HANDLE_SIDE_ON):
        from home import auto, kitrun, mug, rawarm, rimgrasp
        from home.finder import bowl_outline
        from home.mugplan import BasketSpec, MugSpec, spec_dict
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
        mug.Clock = auto.Clock = mockarm.FakeClock
        import home.preview                                     # the arm "ghost" in the preview needs OpenGL; made
        home.preview.Ghost = _no_ghost                         # again and again in one headless process it aborts
        self.port = os.path.join(tmp, 'tty.usbmodemFAKE')
        open(self.port, 'w').close()

        self.ms, self.bs = MugSpec(), BasketSpec()              # the defaults: a yellow mug, the green tray
        json.dump(spec_dict(self.ms), open(os.path.join(self.calib, 'mug.json'), 'w'), indent=1)
        json.dump(spec_dict(self.bs), open(os.path.join(self.calib, 'basket.json'), 'w'), indent=1)

        self.jm = jm = JointMap.load(os.path.join(self.calib, 'joint_map.json'))
        self.cam = cam = CamModel.load(os.path.join(self.calib, 'camera.json'))
        self.kin = kin = Kin()
        q_rest = np.array(json.load(open(os.path.join(OWNER, 'calib', 'rest_pose.json')))['q'])
        if not start_at_rest:
            q_rest = q_rest + np.radians([0, 40, -40, 0, 0, 0])
        self.bus = mockarm.FakeBus({})
        mockarm.install(self.bus)
        self.conv = conv = rawarm.RawArm(self.port, 'my_follower')
        act = jm.to_action(q_rest)
        self.bus.__init__({conv.ids[m]: conv.to_ticks(m, act[m + '.pos']) for m in rawarm.MOTORS})
        mug_pct = jm.to_action(np.r_[q_rest[:5], kin.q_for_gap(self.ms.diameter)])['gripper.pos']
        self.mug_tick = conv.to_ticks('gripper', mug_pct)
        self.bus.jaw_stop_tick = self.mug_tick if mug_in_reach else None
        self.state = 'table'
        self.mug_xy, self.handle = MUG_XY.copy(), handle
        self.bus.on_grip = lambda: setattr(self, 'state', 'held')
        self.bus.on_release = self._released

        # the webcam's pictures: the tray (green, its outline at the floor and at the rim) and the mug (yellow), drawn
        # through the owner's camera model
        W, H = cam.size
        self.yellow, green = mockarm.hsv_bgr(28, 220, 220), mockarm.hsv_bgr(60, 150, 170)
        base = np.full((H, W, 3), TABLE_BGR, np.uint8)
        base[:] += np.random.default_rng(0).integers(0, 12, (H, W, 1)).astype(np.uint8)   # a little texture
        rec = json.load(open(os.path.join(TRAY_RUN, 'rec.json')))
        tray = CamModel.load(os.path.join(TRAY_RUN, 'camera.json')).on_plane(np.array(rec['target_px'], float),
                                                                              self.bs.rim_height)[:, :2]
        self.tray = tray
        for z in (0.0, self.bs.rim_height):
            cv2.fillPoly(base, [np.round(cam.project(np.c_[tray, np.full(len(tray), z)])).astype(np.int32)], green)
        self.base = base
        self.bowl_outline = bowl_outline
        self.images = dict(table=self.draw_mug(base, self.mug_xy, 0.0, handle), held=base)
        self.cam_port = mockarm.free_port()
        self.tab = mockarm.FakeBrowserTab(self.cam_port, self.frame)

    def draw_mug(self, img, c, z0, phi):
        from home.mug import handle_line
        out = img.copy()
        cv2.fillConvexPoly(out, np.round(np.asarray(self.bowl_outline(self.cam, self.ms.bowl(), c, z0))).astype(np.int32),
                           self.yellow)
        s = self.cam.K[0, 0] / np.linalg.norm(np.r_[c, z0 + self.ms.height / 2] - self.cam.center)
        uv = self.cam.project(handle_line(self.ms, c, z0, phi))
        cv2.polylines(out, [np.round(uv).astype(np.int32)], False, self.yellow, max(2, int(round(self.ms.handle_thick
                                                                                                 * s))))
        return out

    def q_now(self):
        from home import rawarm
        regs = {m: self.bus.reg[self.conv.ids[m]][56] for m in rawarm.MOTORS}
        return self.jm.to_q({f'{m}.pos': self.conv.to_units(m, t) for m, t in regs.items()})

    def _released(self):
        """The jaws opened off the mug: it stands where the hand let go of it (the fixed jaw's face R from its centre
        along the closing direction), in the tray, its handle where the jaws turned it."""
        tcp, R = self.kin.tcp(self.q_now())
        c = tcp[:2] + R[:2, 0] / np.linalg.norm(R[:2, 0]) * self.ms.R
        self.mug_xy = c
        self.images['basket'] = self.draw_mug(self.base, c, self.bs.floor, 0.0)
        self.state = 'basket'

    def frame(self):
        return self.images[self.state]

    def args(self, *extra):
        return ['mug', '--calib-dir', self.calib, '--port', self.port, '--camera', f'browser:{self.cam_port}', *extra]

    def run(self, argv, answers=(), on_prompt=None):
        """mug.main() with argv and scripted answers. Returns (exit code or SystemExit message, printed text, the run
        log or None, the Script)."""
        from home import mug
        for f in glob.glob(os.path.join(self.calib, 'runs', '*_mug.json')):
            os.remove(f)
        script = mockarm.Script(answers, on_prompt)
        old_input, old_argv = builtins.input, sys.argv
        builtins.input, sys.argv = script, argv
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                try:
                    code = mug.main()
                except SystemExit as e:
                    code = e.code
        finally:
            builtins.input, sys.argv = old_input, old_argv
        logs = sorted(glob.glob(os.path.join(self.calib, 'runs', '*_mug.json')))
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
    """./mug --check: all [ok], nothing switched on."""
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 0, f'--check returned {code}:\n{out}')
    expect('[!!]' not in out and 'all good' in out and 'yellow pixels' in out and 'green pixels' in out, out)
    moving = [x for x in w.bus.writes if x[1] in (40, 42) or w.bus.reg[x[0]][x[1]] != x[2]]
    expect(not any(w.torque()) and not moving and w.bus.n_goal_writes == 0, f'--check changed the servos: {moving[:5]}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, w.bus.gripper_regs())
    return out.strip().splitlines()[-1]


def sc_dry(w):
    """./mug --dry: looks, plans, writes the preview; no torque, no goal written."""
    code, out, log, _ = w.run(w.args())
    expect(log and log['result'] == 'dry_run', f'result {log and log.get("result")}:\n{out}')
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, 'the dry run moved or switched on a servo')
    expect(os.path.exists(os.path.join(w.calib, 'mug_preview.jpg')), 'no preview picture')
    err = float(np.hypot(*(np.asarray(log['mug']['center']) - MUG_XY))) * 1000
    h_err = abs(np.degrees(np.angle(np.exp(1j * (np.radians(log['handle']['hyps_deg'][0]) - HANDLE_SIDE_ON)))))
    expect(err < 3 and h_err < 6 and len(log['handle']['hyps_deg']) == 1, f'mug {err:.1f} mm off, handle {log["handle"]}')
    pl = np.asarray(log['plan']['place'])
    tray = w.tray.astype(np.float32).reshape(-1, 1, 2)
    d_body = cv2.pointPolygonTest(tray, tuple(map(float, pl)), True) - w.ms.R
    d_tip = cv2.pointPolygonTest(tray, (float(pl[0] + w.ms.R + w.ms.handle_out), float(pl[1])), True)
    expect(d_body > 0.008 and d_tip > 0.008, f'place {pl}: the mug {d_body * 1000:.0f} mm, its handle (forward) '
                                             f'{d_tip * 1000:.0f} mm inside the tray\'s outline')
    return (f'mug found {err:.1f} mm off, handle {log["handle"]["hyps_deg"][0]:.0f} deg ({h_err:.0f} off); place '
            f'{np.round(pl * 100, 1).tolist()} cm: the mug {d_body * 1000:.0f} mm and its handle {d_tip * 1000:.0f} mm '
            f'inside the tray\'s outline (found by colour: {log["basket"]["how"]})')


def sc_colour(w):
    """--mug-colour / --basket-colour: saved, then a dry run (no torque); an unknown name is refused, nothing saved."""
    code, out, log, _ = w.run(w.args('--mug-colour', 'red'))
    m = json.load(open(os.path.join(w.calib, 'mug.json')))
    expect(m['colour'] == 'red' and 'saved in' in out, out)
    expect(log and log['result'] == 'no_mug', f'a red mug was found in a yellow picture: {log and log["result"]}')
    code, out, _, _ = w.run(w.args('--mug-colour', 'pink'))
    expect(isinstance(code, str) and 'unknown colour' in code, code)
    expect(json.load(open(os.path.join(w.calib, 'mug.json')))['colour'] == 'red', 'a refused colour changed mug.json')
    code, out, log, _ = w.run(w.args('--mug-colour', 'yellow', '--basket-colour', 'green'))
    expect(log and log['result'] == 'dry_run', out)
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, 'saving a setting moved the arm')
    return 'red saved (no mug found then), "pink" refused, yellow and green saved again: dry run'


def sc_cancel(w):
    """Anything but yes at the prompt, or Ctrl-C / Ctrl-D there: nothing moves."""
    for ans in ('no', KeyboardInterrupt, EOFError):
        code, out, log, _ = w.run(w.args('--execute'), [ans])
        expect(log['result'] == 'cancelled', f'{ans}: {log["result"]}\n{out}')
        expect('Traceback' not in out, out)
    expect(w.bus.n_goal_writes == 0, 'the arm moved after a cancel')
    return 'no / Ctrl-C / Ctrl-D: cancelled, no goal sent'


def sc_full(w):
    """The whole run: yes, then at the pause a bad answer, a too-big one, 5,0, then 0,0,-10, then Enter. Done, back
    at rest, motors off, gripper registers back to LeRobot's, the mug seen in the tray."""
    seen = {}

    def at_prompt(p):
        if 'above the basket' in p and 'pause' not in seen:
            seen['pause'] = dict(grip=w.bus.gripper_regs(), state=w.state, torque=w.torque())
    code, out, log, script = w.run(w.args('--execute'), ['yes', 'abc', '40,0', '5,0', '0,0,-10', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(ex.get('correction') == [5.0, 0.0, -10.0], ex.get('correction'))
    p = seen.get('pause')
    expect(p and p['state'] == 'held' and all(p['torque']), f'at the pause: {p}')
    expect(p['grip'][48] == 850 and p['grip'][21] == 64, f'firm grip not on while carrying: {p["grip"]}')
    expect(w.state == 'basket', f'the mug ended up {w.state}')
    expect(not any(w.torque()), f'motors still on at the end: {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect('type two numbers' in out and 'more than 30 mm' in out, out)
    a = log['after']
    expect(a['found'] and a['in_basket'] and a['off_mm'] < 15, a)
    expect('Traceback' not in out, out)
    return (f'done; grip {ex["grip_after_close"]["gap_mm"]} mm (mug {ex["grip_after_close"]["mug_mm"]}), correction '
            f'{ex["correction"]}, {w.bus.n_goal_writes} goal writes, motors off; seen in the tray {a["off_mm"]} mm '
            f'from the spot')


def sc_hidden(w):
    """The handle points away from the webcam, behind the mug: the program sees that it does not show and takes the
    middle of the directions where it would not (with this high webcam, one narrow sector), and the run goes on to
    the end with the mug in the tray."""
    code, out, log, _ = w.run(w.args('--execute', '--no-pause'), ['yes'])
    h = log['handle']
    err = abs(np.degrees(np.angle(np.exp(1j * (np.radians(h['hyps_deg'][0]) - HANDLE_AWAY)))))
    expect(err < 12, f'handle {h}')
    expect(log['result'] == 'done' and w.state == 'basket', f'{log["result"]}\n{out}')
    expect('Traceback' not in out and not any(w.torque()), out)
    return (f'{"not seen" if h["hidden"] else "barely seen"}: taken at {h["hyps_deg"][0]:.0f} deg ({err:.0f} off, '
            f'sectors {h["sectors_deg"]}); done')


def sc_ctrlc_pause(w):
    """Ctrl-C at the pause: stops holding the mug (jaw still squeezing); --rest refuses while the jaws hold it; once
    it is taken out by hand, --rest brings the arm back and switches it off (a Ctrl-C on the way holds it)."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes', KeyboardInterrupt])
    expect(log['result'] == 'stopped' and 'Traceback' not in out, f'{log["result"]}:\n{out}')
    expect(all(w.torque()), 'torque dropped after a stop mid-air')
    g = w.bus.reg[6]
    expect(g[42] < g[56] - 5, f'the jaw no longer squeezes the mug (goal {g[42]}, at {g[56]})')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, 'gripper registers not restored on exit')
    expect('./mug --rest' in out, out)
    code, out2, _, _ = w.run(w.args('--rest', '--execute'))
    expect(isinstance(code, str) and 'hold something' in code, f'--rest with the mug in the jaws: {code}\n{out2}')
    expect(all(w.torque()), '--rest refused but switched the motors off')
    w.bus.jaw_stop_tick, w.bus.blocked = None, False          # the person pulls the mug out
    w.state = 'table'
    for _ in range(11):                                        # the jaw closes to its goal meanwhile
        w.bus.write_goals({})
    w.bus.interrupt_after = 20                                # Ctrl-C on the way back
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code == 1 and 'STOPPED' in out3 and 'Traceback' not in out3 and all(w.torque()), f'{code}\n{out3}')
    code, out3, _, _ = w.run(w.args('--rest', '--execute'))
    expect(code in (None, 0) and 'motors off' in out3, f'{code}\n{out3}')
    expect(not any(w.torque()), 'motors on after --rest')
    return 'stopped holding the mug; --rest refused with it in the jaws; Ctrl-C in --rest held; then home'


def sc_ctrlc_carry(w):
    """Ctrl-C in the middle of the move (inside the executor's loop), after the grasp."""
    def arm_interrupt():
        w.state = 'held'
        w.bus.interrupt_after = 120                             # 4 s after the jaws close: lifting or carrying
    w.bus.on_grip = arm_interrupt
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(log['result'] == 'stopped' and 'Ctrl-C' in log['execution']['reason'], f'{log["result"]}\n{out}')
    expect('Traceback' not in out and './mug --rest' in out, out)
    g = w.bus.reg[6]
    expect(all(w.torque()) and g[42] < g[56] - 5, f'torque {w.torque()}, jaw goal {g[42]} at {g[56]}')
    return f'stopped in {log["executor"][-1]["seg"]}, holding, jaw still squeezing'


def sc_miss(w):
    """Nothing between the jaws (the mug is seen but the jaws close on air): opens, backs off, rest, motors off."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(log['result'] == 'grasp_miss' and 'nothing' in log['execution']['grip_after_close']['why'],
           f'{log["result"]}\n{out}')
    expect(not any(w.torque()), 'motors on after a missed grasp')
    return f'grasp_miss ({log["execution"]["grip_after_close"]["why"]}), back at rest, motors off'


def sc_not_at_rest(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(isinstance(code, str) and './mug --rest' in code, code)
    expect(w.bus.n_goal_writes == 0, 'moved although not at rest')
    return code


def sc_missing(w):
    """Missing calibration files, servo calibration and USB port: one clear message, nothing opened."""
    from home import kitrun
    os.remove(os.path.join(w.calib, 'joint_map.json'))
    code, out, _, _ = w.run(w.args('--execute'))
    expect(isinstance(code, str) and 'joint_map.json' in code and 'step1_joints' in code, code)
    shutil.copy(os.path.join(OWNER, 'calib', 'joint_map.json'), w.calib)
    code, out, _, _ = w.run(['mug', '--calib-dir', w.calib, '--port', '/dev/tty.usbmodemNOPE', '--execute'])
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
                 full=(sc_full, {}), hidden=(sc_hidden, dict(handle=HANDLE_AWAY)), ctrlc=(sc_ctrlc_pause, {}),
                 carry=(sc_ctrlc_carry, {}), miss=(sc_miss, dict(mug_in_reach=False)),
                 notrest=(sc_not_at_rest, dict(start_at_rest=False)), missing=(sc_missing, {}))


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    fails = 0
    for name in names:
        fn, kw = SCENARIOS[name]
        tmp = tempfile.mkdtemp(prefix=f'mug_{name}_')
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
