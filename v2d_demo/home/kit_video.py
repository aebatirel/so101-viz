"""Videos of the home-kit programs (plate, pour, lid, mug) in the home kit's simulation: the scored trials, filmed.

Each clip runs a trial exactly as the task's scorer runs it (home/<task>_sim.py's trial(): the kit's calibration by a
scripted person, not filmed; then the program with the simulated webcam; the fitted model of the owner's servos, half
speed). Rendering only reads the simulation, so the trial's outcome is the scored one; the clip prints the outcome
and the batch log says whether it matches the scored run's trials.json.

The main view is a free camera beside the work area. Lower left is the simulated webcam (what the program sees; drawn
here without shadows to save rendering time). The caption is what the program prints. The last 2.5 s show the
scorer's verdict. Real time at FPS frames per second (20 by default, to keep CPU rendering affordable).

    MUJOCO_GL=egl LP_NUM_THREADS=1 python -m home.kit_video --task pour --seed 31000 --out pour_31000.mp4

home/plate_video.py is the plate-only version with the 1280x720 view used for plate_sim_home_kit.mp4.
"""
import argparse
import importlib
import json
import os
import sys
import time

import cv2
import imageio.v2 as iio
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.simrig import SimClock  # noqa: E402

W, H = 960, 544
IW, IH = 320, 180                  # webcam inset
FPS = 20
WHITE, YELLOW, GREEN, RED, GREY = (255, 255, 255), (255, 235, 120), (90, 235, 90), (255, 90, 90), (200, 200, 200)

TASKS = {   # program module, scorer module, title, fresh-run trials.json (for the match check)
    'plate': ('home.plate', 'home.plate_sim', './plate: plate into a dish rack', 'results/plate_home/fresh_23000/trials.json'),
    'pour': ('home.pour', 'home.pour_sim', './pour: pour beads into another cup', 'results/pour_home/fresh_31000/trials.json'),
    'lid': ('home.lid', 'home.lid_sim', './lid: lid off the pot, then back on', 'results/lid_home/fresh_29000/trials.json'),
    'mug': ('home.mug', 'home.mug_sim', './mug: mug into the basket, handle out', 'results/mug_home/fresh_30000/trials.json'),
}
REC = dict(on=False, rig=None, next=0.0, sink=None, last=None, n=0, caption='', title='')


def text(img, s, org, colour=WHITE, scale=0.6, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, th, cv2.LINE_AA)


def wrap(s, n=70):
    """At most two lines of about n characters."""
    out, line = [], ''
    for w in s.split():
        if line and len(line) + 1 + len(w) > n:
            out.append(line)
            line = w
        else:
            line = f'{line} {w}'.strip()
    out.append(line)
    return [x for x in out if x][:2]


def view_camera(task, rig):
    """A free camera on the far side of the work area, off to one side, looking back at the arm and the objects."""
    m, d = rig.m, rig.d
    if task == 'plate':
        s = rig.scene_info['rack_scene']
        o, u, v = s.row()
        cs = s.slot_centres()
        mid = (cs[0] + cs[-1]) / 2
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [0.5 * mid[0], 0.5 * mid[1], 0.12]
        c.distance = 0.88
        c.azimuth = float(np.degrees(np.arctan2(-v[1], -v[0])))      # along the slots (as home/plate_video.py)
        c.elevation = -18.0
        return c
    names = {'pour': ('object', 'target'), 'lid': ('pot',), 'mug': ('object', 'basket')}[task]
    pts = [d.xpos[m.body(n).id][:2] for n in names]
    w = np.mean(pts, axis=0)
    a = np.arctan2(w[1], w[0])
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = [0.6 * w[0], 0.6 * w[1], 0.10]                     # between the base and the objects
    c.distance = 0.85
    c.azimuth = float(np.degrees(a + np.radians(180 - 55)))          # looking back towards the base, from the side
    c.elevation = -24.0
    return c


def grab(rig):
    if REC['rig'] is not rig:
        r_cam = mujoco.Renderer(rig.m, IH, IW)
        REC.update(rig=rig, r_main=mujoco.Renderer(rig.m, H, W), r_cam=r_cam, cam=view_camera(REC['task'], rig))
    REC['r_main'].update_scene(rig.d, camera=REC['cam'])
    f = REC['r_main'].render().copy()
    REC['r_cam'].update_scene(rig.d, camera='webcam')
    REC['r_cam'].scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    REC['r_cam'].scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    f[H - IH - 8:H - 8, 8:8 + IW] = REC['r_cam'].render()
    cv2.rectangle(f, (7, H - IH - 9), (8 + IW, H - 8), WHITE, 1)
    text(f, 'webcam (what the program sees)', (12, H - IH - 16), WHITE, 0.45, 1)
    text(f, REC['title'], (12, 26), WHITE, 0.62, 1)
    text(f, 'SIMULATION - not the real arm', (12, 48), GREY, 0.48, 1)
    for i, line in enumerate(wrap(REC['caption'])):
        text(f, line, (12, 108 + 24 * i), YELLOW, 0.62, 1)
    text(f, f't = {rig.d.time - REC["t0"]:4.1f} s', (W - 110, H - 14), WHITE, 0.5, 1)
    REC['sink'](f)
    REC['last'], REC['n'] = f, REC['n'] + 1


_sleep = SimClock.sleep_until


def sleep_until(self, t):
    if not REC['on']:
        return _sleep(self, t)
    d = self.rig.d
    while d.time < t - 1e-9:
        _sleep(self, min(t, REC['next']))
        if d.time >= REC['next'] - 1e-9:
            grab(self.rig)
            REC['next'] += 1.0 / FPS


SimClock.sleep_until = sleep_until


def patch_program(prog):
    """prog.run with the camera rolling; its messages become the caption."""
    _run = prog.run

    def run(arm, camera, clock, *a, **kw):
        def say(msg=''):
            msg = ' '.join(str(msg).split())
            if msg:
                REC['caption'] = msg[:140]
        kw['say'] = say
        REC.update(on=True, next=clock.now(), t0=clock.now(), caption='looking with the webcam, planning')
        return _run(arm, camera, clock, *a, **kw)

    prog.run = run


def verdict(task, r):
    if r['success']:
        s = {'plate': lambda: f'PLACED: standing in its slot, leaning {r.get("lean_deg", 0):.0f} deg',
             'pour': lambda: f'POURED: {100 * r.get("poured_frac", 0):.0f}% in the target, '
                             f'{100 * r.get("spilled_frac", 0):.0f}% spilled',
             'lid': lambda: f'LID BACK ON: {r.get("seat_offset_mm", 0):.1f} mm off centre',
             'mug': lambda: f'IN THE BASKET: handle {r.get("handle_err_deg", 0):.0f} deg off'}[task]()
        return s, GREEN
    f = r.get('failure')
    pr = r.get('program') or {}
    pl = pr.get('plan') if isinstance(pr.get('plan'), dict) else {}
    extra = {'not_poured': lambda: f'{100 * r.get("poured_frac", 0):.0f}% poured (needs 90%)',
             'not_seated': lambda: f'lid on the rim, tilted {r.get("seat_tilt_deg", 0):.1f} deg',
             'handle': lambda: f'placed, handle {r.get("handle_err_deg", 0):.0f} deg off',
             'tilted': lambda: f'in the slot but leaning {r.get("lean_deg", 0):.0f} deg (limit 30)',
             'grasp_miss': lambda: 'the plate was not in the jaws',
             'not_in_slot': lambda: 'caught on a divider',
             'unreachable': lambda: 'no safe plan, refused before moving',
             'perception': lambda: 'object not recognised, refused before moving'}.get(
        f, lambda: (pl.get('reason') or r.get('error') or ''))()
    return f'FAILED ({f}): {extra}'[:80], RED


def film(task, seed, sink):
    prog_mod, sim_mod, title, _ = TASKS[task]
    sim = importlib.import_module(sim_mod)
    REC.update(on=False, rig=None, sink=sink, last=None, n=0, caption='', task=task,
               title=f'{title} - simulated scene {seed}')
    r = sim.trial(seed, 'fitted', 0.5, None)
    REC['on'] = False
    if REC['last'] is None:
        return r
    last = REC['last'].copy()
    s, col = verdict(task, r)
    text(last, s, (12, 80), col, 0.66, 2)
    for _ in range(int((2.5 if REC['n'] > 3 * FPS else 4.0) * FPS)):
        sink(last)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', choices=tuple(TASKS), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    patch_program(importlib.import_module(TASKS[a.task][0]))
    t0 = time.time()
    w = iio.get_writer(a.out, fps=FPS, quality=7, macro_block_size=8)
    r = film(a.task, a.seed, w.append_data)
    w.close()
    scored = None
    try:
        d = json.load(open(TASKS[a.task][3]))
        d = d['trials'] if isinstance(d, dict) else d
        scored = next((x for x in d if x['seed'] == a.seed), None)
    except OSError:
        pass
    match = None if scored is None else (scored['success'] == r['success'] and scored.get('failure') == r.get('failure'))
    out = dict(task=a.task, seed=a.seed, success=r['success'], failure=r.get('failure'), frames=REC['n'],
               scored_success=None if scored is None else scored['success'],
               scored_failure=None if scored is None else scored.get('failure'), matches_scored_run=match,
               wall_s=round(time.time() - t0, 1), out=a.out)
    print(json.dumps(out), flush=True)
    with open(os.path.splitext(a.out)[0] + '.json', 'w') as f:
        json.dump(dict(out, result={k: v for k, v in r.items() if k not in ('trace',)}), f, default=str, indent=1)


if __name__ == '__main__':
    main()
