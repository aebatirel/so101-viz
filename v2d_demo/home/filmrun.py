"""Film a home-kit run with the webcam: every frame the webcam tab sends while the run goes on, captioned with the
program's own messages (what stage it is in), saved as runs/<time>_<task>/webcam.mp4 (+ frames/ and captions.json).

    film = Film(camera)          # camera: a BrowserCam (has record()); anything else films nothing
    film.start(); say = film.say(print)   # pass `say` to the program's run(): it prints and notes each message
    ...
    film.save(run_dir)           # after the run, whatever happened; returns the video's path or None
"""
import json
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

FFMPEG = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'


class Film:
    def __init__(self, camera):
        self.camera, self.notes, self.on = camera, [], False

    def start(self):
        if hasattr(self.camera, 'record'):
            self.camera.record(True)
            self.on = True
            self.notes.append((time.monotonic(), 'start'))

    def say(self, out=print):
        def f(msg, *a, **k):
            out(msg, *a, **k)
            line = str(msg).strip().splitlines()
            if line:
                self.notes.append((time.monotonic(), line[0][:90]))
        return f

    def save(self, run_dir, fps=10):
        if not self.on:
            return None
        self.on = False
        frames = self.camera.record(False)
        if len(frames) < 2:
            return None
        fd = os.path.join(run_dir, 'frames')
        os.makedirs(fd, exist_ok=True)
        t0 = frames[0][0]
        k = 0
        for i, (t, jpg) in enumerate(frames):
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            said = [m for tm, m in self.notes if tm <= t]
            cap = said[-1] if said else ''
            cv2.rectangle(img, (0, img.shape[0] - 34), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
            cv2.putText(img, f'{t - t0:5.1f} s  {cap}', (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(fd, f'{k:05d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            k += 1
        json.dump(dict(frames_t=[t - t0 for t, _ in frames], captions=[(tm - t0, m) for tm, m in self.notes]),
                  open(os.path.join(run_dir, 'captions.json'), 'w'), indent=1)
        rate = (k - 1) / max(frames[-1][0] - t0, 1e-3)          # the rate the frames really came at
        out = os.path.join(run_dir, 'webcam.mp4')
        subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-framerate', f'{rate:.3f}', '-i',
                        os.path.join(fd, '%05d.jpg'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-r', str(fps), out],
                       check=True)
        return out
