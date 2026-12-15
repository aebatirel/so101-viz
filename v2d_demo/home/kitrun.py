"""The parts every home-kit program needs on the real arm, whatever the task (plate.py first; a lid, a mug, a pour
next): a stop that keeps what the jaws hold, the set-up check (--check), clear messages for missing files and the
USB port, the shared command-line options, and reading a correction typed at a pause.

A program built on these (see plate.py) also: opens the arm and the webcam with home.auto.open_arm / open_camera
(raw servo backend, the Chrome webcam tab), refuses to start unless the arm is at rest (home.auto.at_rest_pose),
saves home_calib/rest_pose.json for --rest (home.auto.go_rest), holds home.auto.lock_arm while it runs, asks
"yes" before moving, catches Ctrl-C and Ctrl-D at every prompt and in the run (stops with HoldingExecutor.stop_here),
and logs every run to home_calib/runs/. home/mockarm.py tests such a program end to end without hardware.
"""
import os

import numpy as np

from home.executor import Executor
from home.finder import colour_mask
from home.rig import JointMap, Kin
from home.planner import shift_z
from home.vision import CamModel

DEFAULT_PORT = '/dev/tty.usbmodem5B3E0890521'     # the owner's follower arm (the bowl runs, 2026-12-08)


def add_kit_args(ap, speed=0.5):
    """The options every program takes (the same names and defaults as home.auto)."""
    ap.add_argument('--port', default=DEFAULT_PORT)
    ap.add_argument('--robot-id', default='my_follower')
    ap.add_argument('--backend', default='raw', choices=['raw', 'lerobot'])
    ap.add_argument('--camera', default='browser', help='"browser" (macOS without camera permission), or an index')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--calib-dir', default='home_calib')
    ap.add_argument('--speed', type=float, default=speed, help='fraction of the planned speed')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--yes', action='store_true', help='do not ask before moving')
    ap.add_argument('--rest', action='store_true', help='only bring the arm back to rest and switch it off')
    ap.add_argument('--arm-p', type=int, default=None, help='P gain for the five arm joints while the program runs '
                                                             '(the servos have 32; LeRobot uses 16 "to avoid shakiness"; '
                                                             'see home/shake_test.py); back to as it was at the end')
    ap.add_argument('--check', action='store_true', help='check the set-up (packages, files, port, servos, webcam) '
                                                          'without moving the arm')
    return ap


class HoldingExecutor(Executor):
    """The kit's executor, except that a stop (Ctrl-C, a stall) keeps the jaw's last target. Executor.stop_here sends
    the measured position of every joint, the gripper's too: with the jaws resting on the brim that is a target with
    no squeeze left, and a plate hanging from its brim would slide out."""

    def stop_here(self):
        try:
            q = self.read_q()
            if self.log:
                q[5] = self.log[-1]['q_des'][5]
            self.send_q(q)
        except Exception:
            pass


def parse_shift(ans):
    """A correction typed at the pause: "along,across" in mm -> (along, across) in metres, or None."""
    ans = ans.replace(' ', '').replace('\u2212', '-')
    parts = ans.split(',')
    if len(parts) != 2:
        return None
    try:
        a_, b_ = (float(x) / 1000 for x in parts)
    except ValueError:
        return None
    return (a_, b_) if np.isfinite(a_) and np.isfinite(b_) else None


LEROBOT_CAL = os.path.expanduser('~/.cache/huggingface/lerobot/calibration/robots/so_follower/{}.json')
def after_stop(thing, cmd, module):
    """What to do after a stop mid-air, for a program that holds `thing` ("the plate") and is started with `cmd`."""
    return (f'The arm holds where it is (motors on). If {thing} is still in the jaws, hold it and pull it out (the '
            f'gripper softens a few seconds after a stop); then {cmd} --rest (python -m {module} --rest --execute)')


def missing_setup(a):
    """What the run needs before it opens anything: [(what, how to fix)], empty when all is there."""
    d, out = a.calib_dir, []
    if not os.path.isdir(d):
        out.append((f'{os.path.abspath(d)} (the calibration folder)', 'run from v2d_demo/, or pass --calib-dir'))
    for f, how in (('joint_map.json', 'kit step 1 (python -m home.step1_joints), or calib_from_poses.py'),
                   ('camera.json', 'kit step 3 (python -m home.step3_camera), or calib_from_poses.py')):
        if os.path.isdir(d) and not os.path.exists(os.path.join(d, f)):
            out.append((os.path.join(d, f), how))
    cal = LEROBOT_CAL.format(a.robot_id)
    if not os.path.exists(cal):
        out.append((cal, f'lerobot-calibrate --robot.type=so101_follower --robot.id={a.robot_id} (or --robot-id)'))
    if not os.path.exists(a.port):
        import glob
        cands = sorted(glob.glob('/dev/tty.usbmodem*') + glob.glob('/dev/ttyACM*'))
        out.append((f'{a.port} (the arm\'s USB port)', 'is the arm plugged in and powered? ' + (
            f'ports there now: {", ".join(cands)}' if cands else 'no USB serial port found at all (ls /dev/tty.usbmodem*)')
            + '; pass the follower\'s port with --port'))
    return out


def check(a, files=(), in_view=(), cmd='./plate'):
    """--check: everything a run needs, without moving the arm (it only reads the servos; torque is not touched).
    files: the program's own json files in the calibration folder (written with defaults on the first run);
    in_view: [(what, colour name)] that should show in the webcam's picture; cmd: the program's command."""
    ok = True

    def line(good, what, note=''):
        nonlocal ok
        ok &= bool(good)
        print(f'  [{"ok" if good else "!!"}] {what}' + (f': {note}' if note else ''))
    print('python packages:')
    for mod in ('numpy', 'cv2', 'scipy', 'mujoco', 'trimesh', 'robot_descriptions', 'scservo_sdk'):
        try:
            __import__(mod)
            line(True, mod)
        except Exception as e:
            line(False, mod, f'{type(e).__name__}: {e}' + (' (pip install feetech-servo-sdk)'
                                                             if mod == 'scservo_sdk' else ''))
    print('files:')
    miss = missing_setup(a)
    for what, how in miss:
        line(False, what, how)
    d = a.calib_dir
    for f in files:
        p = os.path.join(d, f)
        line(True, p, 'there' if os.path.exists(p) else 'missing: written with defaults on the first run; measure '
                                                         'and edit it')
    if miss:
        print('fix the files above first')
        return 1
    try:
        jm = JointMap.load(os.path.join(d, 'joint_map.json'))
        cam = CamModel.load(os.path.join(d, 'camera.json'))
        kin = Kin()
        line(True, 'calibration files load')
    except Exception as e:
        line(False, 'calibration files load', f'{type(e).__name__}: {e}')
        return 1
    print('arm (read only):')
    from home.auto import at_rest_pose, open_arm, open_camera
    arm = camera = None
    try:
        a.execute = False                                   # connect without switching torque on
        try:
            arm = open_arm(a)
            q = jm.to_q(arm.read())
            line(True, f'all 6 servos answer on {a.port}')
            line(at_rest_pose(kin, q), 'the arm is at rest', '' if at_rest_pose(kin, q) else
                 f'fold it onto its rest stops by hand (or {cmd} --rest)')
            if hasattr(arm, 'gripper'):
                g = arm.gripper()
                line(g['temp_c'] < 50, f'gripper at {g["pct"]:.1f} %, {g["temp_c"]} C')
        except Exception as e:
            line(False, f'servos on {a.port}', f'{type(e).__name__}: {e}')
        print('webcam:')
        try:
            camera = open_camera(a)
            img = camera.read()
            line(True, f'frames arrive ({img.shape[1]}x{img.shape[0]})')
            if tuple(cam.size) != (img.shape[1], img.shape[0]):
                line(False, 'frame size', f'camera.json was calibrated at {cam.size[0]}x{cam.size[1]}')
            for what, colour in in_view:
                n = int((colour_mask(img, colour) > 0).sum())
                line(n > 500, f'{colour} pixels in view: {n}', '' if n > 500 else f'is {what} there?')
        except Exception as e:
            line(False, 'webcam', f'{type(e).__name__}: {e} (open the "robot webcam" tab in Chrome)')
    finally:
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()
    print(f'all good: next {cmd} --dry' if ok else 'not ready: see the [!!] lines')
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ touches
TOUCH_MM = 3.0           # a touch: the hand this much further behind its target (up) than it has been since the watch
                         # began (2 until 2026-12-13) ...
STALL_MM = 0.6           # ... and it has moved less than this ...
STALL_S = 0.2            # ... over this long. In the simulation with the servo model fitted to the owner's arm, the
                         # lag alone gave false touches 4-5 mm over the table: the arm droops under gravity, by more
                         # as it moves down faster, so as the descent slows to the creep the hand rises towards its
                         # target by 2-3 mm; and at the creep the joints stick for a moment. A real touch stops the
                         # hand for good.


def feel(ex, kin, runs, z_expect, thresh=TOUCH_MM / 1000, stall=STALL_MM / 1000, stall_s=STALL_S, info=None):
    """Run the plan pieces runs [(name, Q, watch_from)] one after the other, stopping where the hand touches
    something on the way down: it stops following its target down, so it falls further behind it (higher) than it
    has been since the watch began, and it stays where it is. Returns (dz, touched): the hand's height where it
    stopped minus z_expect (no touch: at the end of the last). info (a dict): given the piece's name and the plan
    index where it stopped (name, i)."""
    st = dict(lo=None, hist=[])

    def until(q, q_des, i):
        z, now = float(kin.tcp(q)[0][2]), ex.clock.now()
        d = z - float(kin.tcp(q_des)[0][2])
        st['lo'] = d if st['lo'] is None else min(st['lo'], d)
        h = st['hist']
        h.append((now, z))
        while len(h) > 2 and h[1][0] <= now - stall_s:
            h.pop(0)
        still = h[0][0] <= now - stall_s and max(abs(zz - z) for _, zz in h) < stall
        return d - st['lo'] > thresh and still
    touched = False
    for name, Q, w0 in runs:
        i = ex.run(Q, name, until=until, watch_from=w0)
        if i is not None:
            touched = True
            if info is not None:
                info.update(name=name, i=float(i))
            break
    return float(kin.tcp(ex.read_q())[0][2] - z_expect), touched


def retimed(Q, T, hz=100):
    """The path through the samples Q (n x 6) again, from rest to rest over T seconds (min-jerk along it)."""
    Q = np.asarray(Q, float)
    if len(Q) < 2:
        return Q.copy()
    u = np.linspace(0, 1, max(2, int(round(T * hz)) + 1))
    s = (len(Q) - 1) * u ** 3 * (10 - 15 * u + 6 * u * u)
    return np.array([np.interp(s, np.arange(len(Q)), Q[:, j]) for j in range(Q.shape[1])]).T


def back_up(kin, Q, i, q_now, v=0.03):
    """From q_now (the arm where a feel stopped it, at plan index i of Q) back along Q to its start, from rest to
    rest, at about v m/s (the hand's path length)."""
    k = int(np.clip(round(i), 0, len(Q) - 1))
    R = np.asarray(Q, float)[:k + 1][::-1].copy()
    R[:, :5] += (np.asarray(q_now, float)[:5] - R[0, :5]) * fade(len(R))[:, None]
    P = np.array([kin.tcp(q)[0] for q in R[::5]])
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
    return retimed(R, max(0.8, 1.875 * L / v))


def fade(n, start=0.0):
    """Weights 1 -> 0 (min-jerk) over the last 1 - start of n samples."""
    u = np.clip((np.linspace(0, 1, n) - start) / max(1e-9, 1 - start), 0, 1)
    return 1 - u ** 3 * (10 - 15 * u + 6 * u * u)


def shifted(kin, segs, dz, fade_out=('return', 'abort', 'back_off')):
    """The segments [(name, Q)] with the hand dz higher all along (fading back to the plan in fade_out: those end at
    the rest pose)."""
    return [(name, shift_z(kin.rb, Q, dz, w=fade(len(Q)) if name in fade_out else None)) for name, Q in segs]


# ------------------------------------------------------------------------------------------------ the printed marker
def start_camera(cam, img, d, kin, q0, log, say=print):
    """The camera model for this run, with the arm at rest in img: from the printed marker page when it is registered
    (<d>/marker.json, home/marker.py: instant, whatever the light), confirmed by the arm at rest; else (or when the
    page is not seen) the check against camera_ref.jpg (lid.camera_check)."""
    from home.lid import camera_check
    fallback = lambda: camera_check(cam, kin, q0, img, d, log)
    if d is None or not os.path.exists(os.path.join(d, 'marker.json')):
        return fallback()
    from home.marker import camera_at_start
    return camera_at_start(cam, img, d, kin, q0, log, fallback=fallback, say=say)


def paper_white(img, cam, d, log=None, key='paper'):
    """With the marker page registered: the page's white and black as seen in img, given to the finders for this
    picture (home.lightnorm.set_reference), so that colours are judged against the paper whatever the light. Returns
    the reference (or None: no page registered or not seen; the finders then estimate the light themselves)."""
    if d is None or not os.path.exists(os.path.join(d, 'marker.json')):
        return None
    from home import lightnorm
    from home.marker import paper_reference
    try:
        ref = paper_reference(img, cam, d)
    except Exception as e:                                  # a reference is a help, never a reason to stop
        ref = dict(error=f'{type(e).__name__}: {e}')
    if ref and ref.get('white_bgr') is not None and not ref.get('white_clipped'):
        lightnorm.set_reference(img, ref['white_bgr'], ref.get('black_bgr'))
    if log is not None and ref is not None:
        log[key] = {k: (np.round(v, 1).tolist() if isinstance(v, np.ndarray) else v) for k, v in ref.items()
                    if k in ('white_bgr', 'black_bgr', 'white_clipped', 'clipped_frac', 'contrast', 'error')}
    return ref
