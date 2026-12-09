"""Turn a recorded run (python -m home.auto --execute --record) into three videos, all on the same clock:

    python -m home.video_overlay home_calib/runs/<time>

  webcam.mp4    the webcam as it was
  sim.mp4       the simulation: the arm model posed at the angles the plan commanded at each moment, rendered
                through the calibrated camera (same view as the webcam), with the planned hand path and the spot
  overlay.mp4   the two together: the model drawn over the webcam. Where the blue model and the real arm part,
                the real arm lags, sags under load or was stopped by something

--measured adds the angles the servos reported (orange) to the overlay: if that ghost sits on the real arm, the
camera calibration is right, and any gap to the blue one is the arm not following the plan.
"""
import argparse
import json
import os
import shutil
import subprocess

import cv2
import numpy as np

from .preview import Ghost
from .vision import CamModel

FFMPEG = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
BLUE, ORANGE, CYAN, MAGENTA = (255, 120, 60), (40, 150, 255), (255, 255, 0), (255, 80, 255)


def q_at(rows, t):
    """Joint angles at time t from rows [t, q1..q6] (linear in between, held before the first and after the last)."""
    T = rows[:, 0]
    return np.array([np.interp(t, T, rows[:, k]) for k in range(1, rows.shape[1])])


def encoder(path, size, fps):
    w, h = size
    return subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                             '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                             '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path],
                            stdin=subprocess.PIPE)


def text(img, s, org, scale=0.7, col=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1 if scale < 0.6 else 2, cv2.LINE_AA)


def render(run_dir, fps=10, latency=0.10, measured=False):
    """Writes webcam.mp4, sim.mp4 and overlay.mp4 in run_dir; returns their paths.
    latency: how much older a frame's picture is than the moment the program received it (s)."""
    rec = json.load(open(os.path.join(run_dir, 'rec.json')))
    cam = CamModel.load(os.path.join(run_dir, 'camera.json'))
    ft = np.array(rec['frames_t'])
    if len(ft) < 2:
        raise RuntimeError('no webcam frames in this recording')
    cmd = np.array(rec['cmd'])
    meas = np.array(rec['meas']) if rec['meas'] else None
    phases = rec['phases']
    t0 = ft[0]
    W, H = cam.size
    ghost = Ghost(cam)

    # what is the same in every frame: the planned hand path and the spot
    path_px = cam.project(np.array(rec['tcp_path'])).astype(np.int32)
    ring_px = None
    if rec.get('place') is not None:
        a = np.linspace(0, 2 * np.pi, 64)
        p, r = rec['place'], rec['place_radius']
        ring_px = cam.project(np.c_[p[0] + r * np.cos(a), p[1] + r * np.sin(a),
                                    np.full_like(a, rec.get('z_place') or 0.0)]).astype(np.int32)

    def guides(img):
        cv2.polylines(img, [path_px], False, CYAN, 2, cv2.LINE_AA)
        if ring_px is not None:
            cv2.polylines(img, [ring_px], True, MAGENTA, 2, cv2.LINE_AA)

    def phase_at(t):
        name = ''
        for tp, n in phases:
            if tp <= t:
                name = n
        return name

    outs = {k: os.path.join(run_dir, f'{k}.mp4') for k in ('webcam', 'sim', 'overlay')}
    enc = {k: encoder(p, (W, H), fps) for k, p in outs.items()}
    out_t = np.arange(ft[0], ft[-1] + 1e-6, 1.0 / fps)
    idx = np.searchsorted(ft, out_t, side='right') - 1
    last_i, img = -1, None
    try:
        for t, i in zip(out_t, idx):
            if i != last_i:
                img = cv2.imread(os.path.join(run_dir, 'frames', f'{i:05d}.jpg'))
                if img.shape[1] != W or img.shape[0] != H:
                    img = cv2.resize(img, (W, H))
                last_i = i
            ts = ft[i] - latency                                 # the moment this picture shows
            q = q_at(cmd, ts)
            label = f'{ts - t0:5.1f} s   {phase_at(ts)}'

            cam_img = img.copy()
            text(cam_img, 'webcam   ' + label, (12, 32))

            mask, shade = ghost.mask_and_shade(q)
            sim = np.full((H, W, 3), 38, np.float32)
            sim = sim * (1 - mask[..., None]) + (np.array(BLUE, np.float32) * (0.35 + 0.65 * shade[..., None])) \
                * mask[..., None]
            sim = np.clip(sim, 0, 255).astype(np.uint8)
            guides(sim)
            text(sim, 'simulation (commanded angles)   ' + label, (12, 32))

            poses, cols = [q], [BLUE]
            if measured and meas is not None:
                poses, cols = [q_at(meas, ts), q], [ORANGE, BLUE]
            ov = ghost.overlay(img, poses, cols)
            guides(ov)
            text(ov, label, (12, 32))
            key = 'blue: simulation at the commanded angles   video: the real arm'
            if measured:
                key = 'blue: commanded   orange: measured   video: the real arm'
            text(ov, key + '   cyan: planned hand path   magenta: spot', (12, H - 16), 0.55)

            for k, frame in (('webcam', cam_img), ('sim', sim), ('overlay', ov)):
                enc[k].stdin.write(np.ascontiguousarray(frame).tobytes())
    finally:
        for e in enc.values():
            e.stdin.close()
            e.wait()
        ghost.r.close()
    return list(outs.values())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir')
    ap.add_argument('--fps', type=float, default=10)
    ap.add_argument('--latency', type=float, default=0.10, help='webcam delay, s')
    ap.add_argument('--measured', action='store_true', help='also draw the measured angles (orange)')
    a = ap.parse_args()
    for p in render(a.run_dir, a.fps, a.latency, a.measured):
        print(p)
