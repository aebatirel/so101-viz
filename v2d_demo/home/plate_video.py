"""Video of home/plate.py in the home kit's simulation (home/plate_sim.py): the same trials, filmed.

Each trial runs exactly as plate_sim scores it:
- the kit's calibration with a scripted person (not filmed);
- then plate.run() with the simulated webcam;
- the fitted servo model, at half speed.

The film starts when the program starts. The main view is a camera beside the rack, looking along the slots. Lower
left is the simulated webcam, which is all the program sees. The caption is what the program prints. At the end the
rack task's scorer gives its verdict. Real time.

    MUJOCO_GL=egl python -m home.plate_video --seeds 23001,23002,23004,23016 --out plate_sim.mp4
"""
import argparse
import os
import sys

import cv2
import imageio.v2 as iio
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home import plate as plate_prog  # noqa: E402
from home import plate_sim  # noqa: E402
from home.simrig import SimClock  # noqa: E402

W, H = 1280, 720
IW, IH = 448, 252                  # webcam inset
FPS = 30
WHITE, YELLOW, GREEN, RED = (255, 255, 255), (255, 235, 120), (90, 235, 90), (255, 90, 90)   # RGB

REC = dict(on=False, rig=None, next=0.0, sink=None, last=None, n=0, caption='', title='')


def text(img, s, org, colour=WHITE, scale=0.75, th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, th, cv2.LINE_AA)


def side_camera(rig):
    """A free camera beside the rack, looking across the row: the plate is seen edge-on going into its slot."""
    s = rig.scene_info['rack_scene']
    o, u, v = s.row()
    cs = s.slot_centres()
    mid = (cs[0] + cs[-1]) / 2
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = [0.5 * mid[0], 0.5 * mid[1], 0.12]
    c.distance = 0.88
    c.azimuth = float(np.degrees(np.arctan2(-v[1], -v[0])))   # looking along -v: from the side away from the plate
    c.elevation = -18.0
    return c


def grab(rig):
    if REC['rig'] is not rig:
        REC.update(rig=rig, r_main=mujoco.Renderer(rig.m, H, W), r_cam=mujoco.Renderer(rig.m, IH, IW),
                   cam=side_camera(rig))
    REC['r_main'].update_scene(rig.d, camera=REC['cam'])
    f = REC['r_main'].render().copy()
    REC['r_cam'].update_scene(rig.d, camera='webcam')
    inset = REC['r_cam'].render()
    f[H - IH - 10:H - 10, 10:10 + IW] = inset              # lower left: the table in front of the camera
    cv2.rectangle(f, (9, H - IH - 11), (10 + IW, H - 10), WHITE, 1)
    text(f, 'webcam (what the program sees)', (16, H - IH - 20), WHITE, 0.55, 1)
    text(f, REC['title'], (16, 34), WHITE, 0.75)
    text(f, 'SIMULATION - not the real arm', (16, 62), (200, 200, 200), 0.6, 1)
    if REC['caption']:
        text(f, REC['caption'], (16, 136), YELLOW, 0.9)
    text(f, f't = {rig.d.time - REC["t0"]:4.1f} s', (W - 130, H - 18), WHITE, 0.6, 1)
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
_run = plate_prog.run
CAPTIONS = {'approach': 'approach the plate', 'into the slot': 'lower it into the slot', 'let go': 'let go, back out',
            'back to rest': 'back to rest'}


def run(arm, camera, clock, *a, **kw):
    """plate.run with the camera rolling; its messages become the caption."""
    def say(msg=''):
        msg = str(msg).strip()
        if msg and not msg.startswith('\n'):
            REC['caption'] = CAPTIONS.get(msg, msg)[:70]
    kw['say'] = say
    REC.update(on=True, next=clock.now(), t0=clock.now(), caption='looking with the webcam, planning')
    return _run(arm, camera, clock, *a, **kw)


plate_prog.run = run


def film(seed, sink):
    """Runs the trial, passing each frame (RGB) to sink; ends with the scorer's verdict held for 2 s."""
    REC.update(on=False, rig=None, sink=sink, last=None, n=0, caption='',
               title=f'./plate (home/plate.py), simulated scene {seed}')
    r = plate_sim.trial(seed, 'fitted', 0.5, None)
    REC['on'] = False
    if REC['last'] is None:
        return r
    last = REC['last'].copy()
    if r['success']:
        verdict = f'PLACED: standing in its slot, leaning {r["lean_deg"]:.0f} deg'
        col = GREEN
    else:
        verdict = f'FAILED ({r["failure"]}): ' + ('caught on a divider' if r['failure'] == 'not_in_slot' else
                                                  r.get('error', '')[:40])
        col = RED
    text(last, verdict, (16, 100), col, 0.9)
    for _ in range(2 * FPS):
        sink(last)
    return r


def title_card(lines, n=FPS * 3):
    f = np.full((H, W, 3), 24, np.uint8)
    for i, (s, sc, col) in enumerate(lines):
        text(f, s, (60, 200 + 60 * i), col, sc, 2)
    return [f] * n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', default='23001,23002,23004,23016')
    ap.add_argument('--out', default='plate_sim.mp4')
    ap.add_argument('--no-title', dest='title', action='store_false', help='no title card (one clip of several)')
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',')]
    w = iio.get_writer(a.out, fps=FPS, quality=7, macro_block_size=8)
    for f in [] if not a.title else title_card([('Plate into a dish rack: the home kit program in simulation', 1.0, WHITE),
                         ('The motion comes from the V2D videos (episodes 27, 12, 13).', 0.75, (210, 210, 210)),
                         ('Simulated SO-101 with the fitted model of the owner\'s servos, half speed, real time.', 0.75,
                          (210, 210, 210)),
                         ('Simulated webcam with calibration errors. Not the real arm.', 0.75, (210, 210, 210))]):
        w.append_data(f)
    for sd in seeds:
        r = film(sd, w.append_data)
        print(sd, 'OK' if r['success'] else r['failure'], r.get('lean_deg'), REC['n'], 'frames', flush=True)
    w.close()
    print('wrote', a.out)


if __name__ == '__main__':
    main()
