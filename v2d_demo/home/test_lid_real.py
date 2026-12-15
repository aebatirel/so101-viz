"""The lid program's real-arm path, end to end, with no hardware (like test_pour_real.py for the pour): `./lid
--check`, `--dry`, the full `--execute --record` run (the "yes" prompt and the pause above the pot answered by a
script, with a correction), cancelling, a missed grasp, Ctrl-D at the pause, a pot out of reach, starting away from
rest, the touches (a lid lower than lid.json says, a rim higher than planned: the arm stops on them).

    python -m home.test_lid_real              # all scenarios
    python -m home.test_lid_real full miss    # some of them

The real code runs from lid.main() down: argument parsing, the file checks, the arm lock, rawarm.RawArm over a fake
Feetech bus, browsercam.BrowserCam fed frames over HTTP the way the Chrome tab sends them, the pot and lid finders on
a synthetic webcam picture, the planner with the joint ranges from the servo calibration, the executor, the grip
checks, firm_grip, the correction re-plan, the after-look, the film and the run log. Fake (home/mockarm.py): the
servos (they follow their goals; no gravity, no physics of the lid), the picture (the pot, pale green, and the white
lid drawn through the camera model; the lid is not drawn while it is in the air, and drawn on the pot once let go)
and the clock.

The calibration is the owner's as it stands in home_calib (joint_map.json, camera.json, rest_pose.json) and the
LeRobot servo calibration my_follower.json; the pot and lid are the owner's (lidplan defaults, measured 2026-12-13)
where the webcam saw them that day.

What it cannot tell: the real grip on a small rounded knob, the real webcam's colours and glare, whether the lid
settles on the rim.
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

CALIB = os.path.join(ROOT, 'home_calib')
LEROBOT_CAL = os.path.expanduser('~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json')
TABLE_BGR = (28, 28, 30)                       # the black cloth
POT_BGR = (200, 238, 196)                      # pale mint: reads both white and green, as the real pot does
LID_BGR = (250, 250, 250)
POT_XY, LID_XY = (0.210, -0.004), (0.191, -0.162)


def _no_ghost(cam):
    raise RuntimeError('no OpenGL in this test')


class World:
    """The fake arm, webcam and calibration folder for one scenario."""

    def __init__(self, tmp, knob_in_reach=True, start_at_rest=True, pot_xy=POT_XY, lid_xy=LID_XY, lid_dz=None,
                 rim_dz=None):
        from home import auto, kitrun, lid, rawarm, rimgrasp
        from home.lidplan import LidSpec, PotSpec, spec_dict
        from home.lidsee import lid_polys, pot_polys
        from home.rig import JointMap, Kin
        from home.vision import CamModel
        self.tmp = tmp
        self.calib = os.path.join(tmp, 'home_calib')
        os.makedirs(self.calib)
        for f in ('joint_map.json', 'camera.json'):
            shutil.copy(os.path.join(CALIB, f), self.calib)
        caldir = os.path.join(tmp, 'lerobot_cal')
        os.makedirs(caldir)
        shutil.copy(LEROBOT_CAL, caldir)
        cal_fmt = os.path.join(caldir, '{}.json')
        rawarm.CAL = rimgrasp.LEROBOT_CAL = kitrun.LEROBOT_CAL = cal_fmt
        lid.Clock = auto.Clock = mockarm.FakeClock
        import home.preview
        home.preview.Ghost = _no_ghost
        self.port = os.path.join(tmp, 'tty.usbmodemFAKE')
        open(self.port, 'w').close()

        self.lid, self.pot = LidSpec(), PotSpec()
        self.pot_xy, self.lid_xy = np.asarray(pot_xy, float), np.asarray(lid_xy, float)
        json.dump(spec_dict(self.lid), open(os.path.join(self.calib, 'lid.json'), 'w'), indent=1)
        json.dump(spec_dict(self.pot), open(os.path.join(self.calib, 'pot.json'), 'w'), indent=1)
        jm = JointMap.load(os.path.join(self.calib, 'joint_map.json'))
        cam = CamModel.load(os.path.join(self.calib, 'camera.json'))
        self.kin = kin = Kin()
        self.jm = jm
        q_rest = np.array(json.load(open(os.path.join(CALIB, 'rest_pose.json')))['q'])
        if not start_at_rest:
            q_rest = q_rest + np.radians([0, 40, -40, 0, 0, 0])
        self.bus = mockarm.FakeBus({})
        mockarm.install(self.bus)
        conv = self.conv = rawarm.RawArm(self.port, 'my_follower')
        act = jm.to_action(q_rest)
        self.bus.__init__({conv.ids[m]: conv.to_ticks(m, act[m + '.pos']) for m in rawarm.MOTORS})
        knob_pct = jm.to_action(np.r_[q_rest[:5], kin.q_for_gap(self.lid.knob_diameter)])['gripper.pos']
        self.knob_tick = conv.to_ticks('gripper', knob_pct)
        self.bus.jaw_stop_tick = self.knob_tick if knob_in_reach else None
        self.state = 'table'
        self.bus.on_grip = lambda: setattr(self, 'state', 'held')
        self.bus.on_release = lambda: setattr(self, 'state', 'on' if self.state == 'held' else self.state)
        if lid_dz is not None:                       # the hand stops where the pads reach the lid / the lid the rim
            from home.lidplan import PAD_OVER_LID
            from sim.scene import PAD_HALF_H
            L = self.lid
            z_g = max(L.top + PAD_OVER_LID + PAD_HALF_H, L.top + L.knob_height - PAD_HALF_H + 0.003)
            z_lid = z_g - PAD_OVER_LID + lid_dz                     # the TCP's lowest, over the lid
            z_rim = z_g + lid_dz + self.pot.height + L.top_on_pot - L.top + rim_dz     # ... carrying it, over the pot

            def floor(pos):
                act = {f'{m}.pos': conv.to_units(m, pos[conv.ids[m]]) for m in rawarm.MOTORS}
                tcp = kin.tcp(jm.to_q(act))[0]
                if self.state == 'table' and np.hypot(*(tcp[:2] - self.lid_xy)) < L.R:
                    return tcp[2] < z_lid
                if self.state == 'held' and np.hypot(*(tcp[:2] - self.pot_xy)) < self.pot.R_out + L.R:
                    return tcp[2] < z_rim
                return False
            self.bus.floor = floor

        W, H = cam.size
        base = np.full((H, W, 3), TABLE_BGR, np.uint8)
        base[:] += np.random.default_rng(0).integers(0, 10, (H, W, 1)).astype(np.uint8)
        phi = np.pi / 2 + np.arctan2(self.pot_xy[1], self.pot_xy[0])
        fill = lambda img, polys, col: [cv2.fillConvexPoly(img, np.round(np.asarray(p)).astype(np.int32), col)
                                        for p in polys]
        held = base.copy()
        fill(held, pot_polys(cam, self.pot, self.pot_xy, phi), POT_BGR)
        table = held.copy()
        fill(table, lid_polys(cam, self.lid, self.lid_xy), LID_BGR)
        on = held.copy()
        fill(on, lid_polys(cam, self.lid, self.pot_xy, self.pot.height), LID_BGR)
        self.images = dict(table=table, held=held, on=on)
        self.cam_port = mockarm.free_port()
        self.tab = mockarm.FakeBrowserTab(self.cam_port, lambda: self.images[self.state])

    def args(self, *extra):
        return ['lid', '--calib-dir', self.calib, '--port', self.port, '--camera', f'browser:{self.cam_port}', *extra]

    def run(self, argv, answers=(), on_prompt=None):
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

    def q_now(self):
        from home import rawarm
        act = {f'{m}.pos': self.conv.to_units(m, self.bus.reg[self.conv.ids[m]][56]) for m in rawarm.MOTORS}
        return self.jm.to_q(act)

    def close(self):
        self.tab.stop()


def expect(cond, what):
    if not cond:
        raise AssertionError(what)


def sc_check(w):
    code, out, _, _ = w.run(w.args('--check'))
    expect(code == 0 and '[!!]' not in out and 'all good' in out, f'--check returned {code}:\n{out}')
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, '--check moved the arm')
    return out.strip().splitlines()[-1]


def sc_dry(w):
    code, out, log, _ = w.run(w.args())
    expect(log and log['result'] == 'dry_run', f'result {log and log.get("result")}:\n{out}')
    expect(not any(w.torque()) and w.bus.n_goal_writes == 0, 'the dry run moved or switched on a servo')
    expect(os.path.exists(os.path.join(w.calib, 'lid_preview.jpg')), 'no preview picture')
    err = [np.hypot(*(np.asarray(log[k]['center']) - xy)) * 1000 for k, xy in (('pot', w.pot_xy), ('lid', w.lid_xy))]
    expect(max(err) < 3, f'pot / lid found {err} mm off')
    return f'plan ok; pot found {err[0]:.1f} mm off, lid {err[1]:.1f} mm off ({log["pot_fit"]}, {log["lid_fit"]})'


def sc_cancel(w):
    for ans in ('no', KeyboardInterrupt, EOFError):
        code, out, log, _ = w.run(w.args('--execute'), [ans])
        expect(log['result'] == 'cancelled' and 'Traceback' not in out, f'{ans}: {log["result"]}\n{out}')
    expect(w.bus.n_goal_writes == 0 and not any(w.torque()), 'moved or left motors on after a cancel')
    return 'no / Ctrl-C / Ctrl-D: cancelled, no goal sent, motors off'


def sc_full(w):
    """The whole run, filmed: yes, then at the pause a bad answer, a too-big one, -4,2, then Enter. Done, the lid on
    the pot, back at rest, motors off, gripper registers back to LeRobot's."""
    seen = {}

    def at_prompt(p):
        if 'hovering over the pot' in p and 'pause' not in seen:
            seen['pause'] = dict(grip=w.bus.gripper_regs(), state=w.state, torque=w.torque(), q=w.q_now())
    code, out, log, _ = w.run(w.args('--execute', '--record'), ['yes', 'abc', '40,0', '-4,2', ''], at_prompt)
    ex = log.get('execution', {})
    expect(log['result'] == 'done', f'result {log["result"]}:\n{out}')
    expect(ex.get('shift_mm') == [-4.0, 2.0], ex.get('shift_mm'))
    p = seen.get('pause')
    expect(p and p['state'] == 'held' and all(p['torque']), f'at the pause: {p}')
    expect(p['grip'][48] == 850, f'firm grip not on while carrying: {p["grip"]}')
    tilt = np.degrees(np.arccos(np.clip(w.kin.tcp(p['q'])[1][2, 2], -1, 1)))
    expect(tilt < 15, f'at the pause the lid is tilted {tilt:.0f} deg')
    segs = [e['seg'] for e in log['executor']]
    order = [s for i, s in enumerate(segs) if i == 0 or segs[i - 1] != s]
    expect(order == ['approach', 'probe', 'grasp', 'carry', 'shift', 'lower', 'probe_seat', 'release', 'return'],
           order)                                   # (nothing to touch here: both creeps run to their ends)
    expect(w.state == 'on', f'the lid ended up {w.state}')
    expect(not any(w.torque()), f'motors still on at the end: {w.torque()}')
    expect(w.bus.gripper_regs() == mockarm.LEROBOT_GRIP, f'gripper registers left as {w.bus.gripper_regs()}')
    expect('type two numbers' in out and 'more than 30 mm' in out, out)
    expect(not log['after']['lid_still_on_table'] and 'covers the pot' in out, f'{log["after"]}\n{out}')
    expect(glob.glob(os.path.join(w.calib, 'runs', '*_lid', 'webcam.mp4')), 'no film saved')
    expect(w.bus.n_sync_reads > 100 and w.bus.n_single_reads < 200,
           f'positions read one servo at a time ({w.bus.n_sync_reads} sync reads, {w.bus.n_single_reads} single)')
    expect('Traceback' not in out, out)
    return (f'done; grip {ex["grip_after_close"]["gap_mm"]} mm (knob {ex["grip_after_close"]["knob_mm"]}), paused '
            f'tilted {tilt:.1f} deg, shift {ex["shift_mm"]}, after-look {log["after"]}, filmed, motors off')


def sc_pause(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes', EOFError])
    ex = log.get('execution', {})
    expect(log['result'] == 'stopped' and ex.get('stopped_in') == 'carry' and 'Traceback' not in out, out)
    expect(all(w.torque()) and './lid --rest' in out, out)
    g = w.bus.reg[6]
    expect(g[42] < g[56] - 5, f'the jaw no longer squeezes the knob (goal {g[42]}, at {g[56]})')
    return 'stopped at the pause (Ctrl-D), holding the lid, jaw squeezing'


def sc_miss(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    g = (log.get('execution') or {}).get('grip_after_close', {})
    expect(log['result'] == 'grasp_miss' and 'nothing' in g.get('why', ''), f'{log["result"]}\n{out}')
    expect(not any(w.torque()) and [e['seg'] for e in log['executor']][-1] == 'abort', 'not back at rest, off')
    return f'grasp_miss ({g["why"]}), back at rest, motors off'


def sc_touch(w):
    """The lid 6 mm lower than lid.json says, the rim 3 mm higher than the plan (after that): the arm creeps on past
    where the lid should be (the probe) and stops on it, grasps 6 mm lower, stops on the rim before the lowering ends
    and lets go there."""
    code, out, log, _ = w.run(w.args('--execute'), ['yes', ''])
    ex = log.get('execution', {})
    expect(log['result'] == 'done' and 'Traceback' not in out, f'{log["result"]}\n{out}')
    expect(ex.get('touched') and abs(ex['touch_mm'] + 6) < 1.5, f'lid touch {ex.get("touch_mm")} mm (-6 expected)')
    expect(ex.get('seat_touched') and abs(ex['seat_touch_mm'] - 3) < 1.5,
           f'rim touch {ex.get("seat_touch_mm")} mm (+3 expected)')
    segs = [e['seg'] for e in log['executor']]
    expect('probe' in segs and 'probe_seat' not in segs, f'the creeps: {sorted(set(segs))}')
    expect(w.state == 'on' and not any(w.torque()), f'lid {w.state}, motors {w.torque()}')
    return f'touched the lid {ex["touch_mm"]} mm, the rim {ex["seat_touch_mm"]} mm from plan; done, motors off'


def sc_nosync(w):
    """A bus where the sync read of the six positions fails: read one servo at a time (as before 2026-12-13)."""
    w.bus.sync_read_ok = False
    code, out, log, _ = w.run(w.args('--execute'), ['yes', ''])
    expect(log['result'] == 'done' and 'Traceback' not in out, f'{log["result"]}\n{out}')
    expect(w.bus.n_sync_reads == 0 and w.bus.n_single_reads > 500, (w.bus.n_sync_reads, w.bus.n_single_reads))
    return f'done reading one servo at a time ({w.bus.n_single_reads} single reads)'


def sc_reach(w):
    code, out, log, _ = w.run(w.args('--execute'), [])
    expect(log['result'] == 'no_plan' and '16-21 cm' in out, f'{log["result"]}\n{out}')
    expect(w.bus.n_goal_writes == 0 and not any(w.torque()), 'moved without a plan')
    return log['plan']['reason'][:100] + '...'


def sc_not_at_rest(w):
    code, out, log, _ = w.run(w.args('--execute'), ['yes'])
    expect(isinstance(code, str) and './lid --rest' in code and w.bus.n_goal_writes == 0, code)
    return code


SCENARIOS = dict(check=(sc_check, {}), dry=(sc_dry, {}), cancel=(sc_cancel, {}), full=(sc_full, {}),
                 pause=(sc_pause, {}), miss=(sc_miss, dict(knob_in_reach=False)),
                 touch=(sc_touch, dict(lid_dz=-0.006, rim_dz=0.003)), nosync=(sc_nosync, {}),
                 reach=(sc_reach, dict(pot_xy=(0.245, 0.0))), notrest=(sc_not_at_rest, dict(start_at_rest=False)))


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
