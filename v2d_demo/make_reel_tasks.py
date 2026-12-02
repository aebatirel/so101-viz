#!/usr/bin/env python3
"""Reel of the section-5 tasks (pour, lid, slot, and the slot failure) with title cards. Kept out of git.
Render the clips first, e.g.
  MUJOCO_GL=egl python -m sim.run_trials --task pour --n 1 --seed0 16000 --videos 16000 --workers 1 --out <V>/pour
  (lid 15100 -> <V>/lid, slot 17000 -> <V>/slot, slot 17046 -> <V>/slot_fail)
then: python make_reel_tasks.py <V> three_tasks_reel.mp4"""
import sys
import cv2
import imageio.v2 as iio
import numpy as np

V = sys.argv[1]
out = sys.argv[2]
FPS = 30
clips = [
    (f'{V}/pour/trial_16000.mp4', 'Pouring', 'learned from V2D episode 21 (Water_Can_Blue_Cup)',
     'fresh test: 100/100 trials, nothing spilled'),
    (f'{V}/lid/trial_15100.mp4', 'Lid off, lid on', 'learned from V2D episode 2 (Pot_with_lid)',
     'fresh test: 98/100 trials'),
    (f'{V}/slot/trial_17000.mp4', 'Slot assembly', 'learned from V2D episode 24 (Planter_Stand)',
     'fresh test: 99/100 trials, crossing error max 2.3 deg'),
    (f'{V}/slot_fail/trial_17046.mp4', 'The one slot failure (trial 17046)',
     'camera calibration error put board B 10.5 mm off;', 'the pad lands on B and knocks it over'),
]


def card(lines, size=(960, 720)):
    img = np.full((size[1], size[0], 3), 24, np.uint8)
    y = 300
    for i, t in enumerate(lines):
        scale, th = (1.4, 3) if i == 0 else (0.8, 2)
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        if w > size[0] - 60:                                   # shrink to fit the card
            scale *= (size[0] - 60) / w
            (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        cv2.putText(img, t, ((size[0] - w) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)
        y += 70 if i == 0 else 45
    return img


w = iio.get_writer(out, fps=FPS, codec='libx264', quality=7, pixelformat='yuv420p', macro_block_size=8)
intro = card(['SO-101 in simulation: three skills from three videos',
              'each skill taken from one human video; 100 fresh randomised trials each',
              'SO-101 arm (MuJoCo), fixed depth camera only'])
for _ in range(int(3.0 * FPS)):
    w.append_data(intro)
for path, title, l1, l2 in clips:
    c = card([title, l1, l2])
    for _ in range(int(2.5 * FPS)):
        w.append_data(c)
    for fr in iio.get_reader(path):
        w.append_data(fr)
w.close()
print(out)
