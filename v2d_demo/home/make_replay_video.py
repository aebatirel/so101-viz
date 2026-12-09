"""Side-by-side video of a real run and its simulated replay: the owner's phone video, the simulated arm with the
fitted servo model (results/servo_fit, fit v2), the simulated arm with the official MJCF servos, and below them the
gripper's height wiggle (height minus its 1 s smooth fit) from the real encoders and from both replays, with a time
cursor.

The replays are home/replay_real.py's: the run's recorded 30 Hz commands through the executor's chain. The phone video
is aligned to the recording by cross-correlating motion in the video with the encoders' joint speed (--offset, in s:
video time = recording time - first command time + offset). The replay has no bowl (it is a servo replay).

    MUJOCO_GL=egl python -m home.make_replay_video --video IMG_4224.mov \
        --run results/owner_arm_2026-12-08/runs/20261208_224859 --offset 1.6 --out replay_224859.mp4
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import mujoco
import numpy as np
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.replay_real import DEFAULT, replay  # noqa: E402
from home.rig import Kin, arm_spec  # noqa: E402

PW, PH = 640, 360            # one panel
PLOT_H = 330
INK, BLUE, GREY, RED = (30, 30, 30), (200, 110, 30), (150, 150, 150), (40, 40, 220)     # BGR


def tcp_heights(kin, Q):
    return np.array([kin.tcp(q)[0][2] for q in Q])


def wiggle(t, z):
    """Height minus its 1 s smooth fit (Savitzky-Golay, 31 samples at 30 Hz), in mm, on a 30 Hz grid."""
    tg = np.arange(t[0], t[-1], 1 / 30)
    zg = np.interp(tg, t, z)
    return tg, (zg - savgol_filter(zg, 31, 2)) * 1000


def plot_background(width, series, t_span, phases):
    """The static plot: axes, phases, the three wiggle curves. Returns (image, x_of_t)."""
    img = np.full((PLOT_H, width, 3), 255, np.uint8)
    x0, x1, y0, y1 = 70, width - 20, 40, PLOT_H - 45
    lim = 2.0                                                    # mm
    x_of_t = lambda t: (x0 + (np.asarray(t) - t_span[0]) / (t_span[1] - t_span[0]) * (x1 - x0)).astype(int)
    y_of = lambda v: (y0 + (lim - np.clip(v, -lim, lim)) / (2 * lim) * (y1 - y0)).astype(int)
    for v in (-2, -1, 0, 1, 2):
        y = int(y_of(np.array(v)))
        cv2.line(img, (x0, y), (x1, y), (225, 225, 225) if v else (190, 190, 190), 1)
        cv2.putText(img, f'{v:+d}' if v else '0', (x0 - 40, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
    for tp, name in phases:
        if t_span[0] <= tp <= t_span[1] and name not in ('done', 'motors off', 'start'):
            x = int(x_of_t(tp))
            cv2.line(img, (x, y0), (x, y1), (215, 215, 215), 1)
            cv2.putText(img, name, (x + 3, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 110, 110), 1, cv2.LINE_AA)
    for (tg, w), col, th in series:
        pts = np.stack([x_of_t(tg), y_of(w)], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, col, th, cv2.LINE_AA)
    cv2.putText(img, 'gripper height minus its 1 s smooth curve (mm), while the arm runs', (x0, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)
    lx = x1 - 620
    for i, (name, col) in enumerate((('real arm (encoders)', INK), ('sim, fitted servos', BLUE),
                                      ('sim, official servos', GREY))):
        cv2.line(img, (lx + i * 210, 20), (lx + i * 210 + 24, 20), col, 3)
        cv2.putText(img, name, (lx + i * 210 + 30, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
    cv2.putText(img, 'run time (s)', (x1 - 100, PLOT_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 110, 110), 1,
                cv2.LINE_AA)
    return img, x_of_t


def label(img, text, sub=None):
    cv2.rectangle(img, (0, 0), (img.shape[1], 46 if sub else 28), (255, 255, 255), -1)
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, INK, 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--offset', type=float, required=True)
    ap.add_argument('--params', default='results/servo_fit/fit_v2_stickslip.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cam', type=float, nargs=6, default=[0.16, -0.12, 0.08, 0.75, 60, -15],
                    help='lookat x y z, distance, azimuth, elevation')
    a = ap.parse_args()

    d = json.load(open(os.path.join(a.run, 'rec.json')))
    t0 = d['cmd'][0][0]
    phases = [(tp - t0, n) for tp, n in d['phases']]
    fit = replay(a.run, dict(DEFAULT, **json.load(open(a.params))['params']))
    off = replay(a.run, dict(DEFAULT))
    kin = Kin()
    t = fit['t']
    series = [(wiggle(t, tcp_heights(kin, fit['real'])), INK, 2), (wiggle(off['t'], tcp_heights(kin, off['sim'])), GREY, 1),
              (wiggle(t, tcp_heights(kin, fit['sim'])), BLUE, 2)]
    for (tg, w), _, _ in series:
        print('wiggle RMS while running (mm):', round(float(np.sqrt((w[30:-30] ** 2).mean())), 3))
    span = (t[0], t[-1])
    width = 3 * PW
    bg, x_of_t = plot_background(width, [series[0], series[2], series[1]], span, phases)

    spec = arm_spec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = PW * 2, PH * 2
    m = spec.compile()
    ren = mujoco.Renderer(m, PH * 2, PW * 2)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = a.cam[:3], a.cam[3], a.cam[4], a.cam[5]
    datas = [mujoco.MjData(m), mujoco.MjData(m)]

    def sim_panel(r, dat, tr, title, sub):
        q = np.array([np.interp(tr, r['t'], r['sim'][:, j]) for j in range(6)])
        dat.qpos[:6] = q
        mujoco.mj_forward(m, dat)
        ren.update_scene(dat, cam)
        img = cv2.resize(ren.render()[:, :, ::-1], (PW, PH), interpolation=cv2.INTER_AREA)
        return label(np.ascontiguousarray(img), title, sub)

    src = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', a.video, '-vf', f'scale={PW}:{PH}', '-pix_fmt', 'bgr24',
                            '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    H = PH + PLOT_H
    dst = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{H}',
                            '-r', '30', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', a.out],
                           stdin=subprocess.PIPE)
    k = 0
    t_end = span[1] + a.offset + 1.5
    while True:
        buf = src.stdout.read(PW * PH * 3)
        if len(buf) < PW * PH * 3:
            break
        tv = k / 30.0
        k += 1
        if tv < a.offset - 0.5:
            continue
        if tv > t_end:
            break
        tr = tv - a.offset                                       # run time
        real = label(np.frombuffer(buf, np.uint8).reshape(PH, PW, 3).copy(), 'Real arm: your phone video',
                     'run 2026-12-08 22:48:59')
        ph = [n for tp, n in phases if tp <= tr]
        p1 = sim_panel(fit, datas[0], tr, 'Simulation: fitted servo model (fit v2)',
                       'same recorded commands; no bowl in the replay')
        p2 = sim_panel(off, datas[1], tr, 'Simulation: official servo model', 'same recorded commands')
        plot = bg.copy()
        x = int(x_of_t(np.clip(tr, *span)))
        cv2.line(plot, (x, 40), (x, PLOT_H - 45), RED, 2)
        cv2.putText(plot, f't = {tr:5.1f} s   {ph[-1] if ph else ""}', (70, PLOT_H - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, RED, 1, cv2.LINE_AA)
        frame = np.vstack([np.hstack([real, p1, p2]), plot])
        dst.stdin.write(frame.tobytes())
    src.stdout.close()
    src.wait()
    dst.stdin.close()
    dst.wait()
    print('wrote', a.out, k, 'frames read')


if __name__ == '__main__':
    main()
