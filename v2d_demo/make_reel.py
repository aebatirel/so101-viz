"""Highlights reel: human video -> extracted rules -> robot clips -> results. Writes <clips dir>/roman_highlights.mp4.
Videos stay out of git."""
import os
import sys

import imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# usage: python make_reel.py <clips dir> <V2D track_3 public dir>
# <clips dir> must hold static5000/trial_5000.mp4, static5066/trial_5066.mp4 and conv7000/trial_7000.mp4, made with
#   MUJOCO_GL=egl python -m sim.run_trials [--task conveyor] --n 1 --seed0 S --videos S --workers 1 --out <clips dir>/<name>
V, PUB = sys.argv[1], sys.argv[2]
EP11 = os.path.join(PUB, 'videos/chunk-000/observation.images.ego_cam_a/episode_000011.mp4')
DEMO_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo_ep11.png')
W, H, FPS = 960, 720, 30
FD = os.path.join(matplotlib.get_data_path(), 'fonts/ttf')
F = lambda size, bold=False: ImageFont.truetype(os.path.join(FD, 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
BG, FG, MUTED, ACC = (17, 18, 20), (240, 240, 240), (170, 172, 178), (110, 170, 255)


def card(lines, img=None, img_box=None):
    """lines: list of (text, size, bold, colour, y)."""
    im = Image.new('RGB', (W, H), BG)
    if img is not None:
        x0, y0, w = img_box
        h = int(img.height * w / img.width)
        im.paste(img.resize((w, h), Image.LANCZOS), (x0, y0))
    d = ImageDraw.Draw(im)
    for text, size, bold, col, y in lines:
        f = F(size, bold)
        tw = d.textlength(text, font=f)
        d.text(((W - tw) / 2, y), text, font=f, fill=col)
    return np.asarray(im)


def band(frame, text, sub=None):
    """Caption band at the bottom of a frame."""
    im = Image.fromarray(frame).convert('RGB')
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    hgt = 74 if sub else 46
    d.rectangle([0, H - hgt, W, H], fill=(12, 12, 14, 245))
    d.text((18, H - hgt + 8), text, font=F(24, True), fill=FG)
    if sub:
        d.text((18, H - hgt + 42), sub, font=F(18), fill=MUTED)
    return np.asarray(Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB'))


def hold(w, fr, secs):
    for _ in range(int(secs * FPS)):
        w.append_data(fr)


def clip(w, path, text, sub=None, speed=1.0):
    r = imageio.get_reader(path)
    src_fps = r.get_meta_data()['fps']
    frames = [f for f in r]
    n_out = int(len(frames) / src_fps / speed * FPS)
    for k in range(n_out):
        i = min(int(k * speed * src_fps / FPS), len(frames) - 1)
        w.append_data(band(frames[i], text, sub))


out = os.path.join(V, 'roman_highlights.mp4')
w = imageio.get_writer(out, fps=FPS, codec='libx264', quality=7, pixelformat='yuv420p', macro_block_size=8)

hold(w, card([('From one human video', 44, True, FG, 230),
              ('to a robot arm that repeats the task', 34, False, FG, 292),
              ('human video  →  task rules  →  SO-101 arm', 24, False, ACC, 390),
              ('simulation (MuJoCo) · SO-101 12 V model · December 2026', 18, False, MUTED, 440)]), 3.5)

clip(w, EP11, '1  One human demonstration',
     'NVIDIA V2D Challenge dataset (CC-BY-4.0), episode 11: beige cup into the blue cup')

demo = Image.open(DEMO_PNG).convert('RGB')
hold(w, card([('2  What our pipeline read from the video', 28, True, FG, 30),
              ('cup and hand 3-D tracks from the video alone (no motion capture)', 18, False, MUTED, 74),
              ('grasp near the rim  ·  lift until the cup clears the container rim by 0.23 × its height', 19, False, FG, 470),
              ('set down centred  ·  wait 0.45 s, then let go', 19, False, FG, 502),
              ('These rules are relative to the cup, so they fit any cup the robot measures.', 19, False, ACC, 560),
              ('Checked against motion capture afterwards: lift height exact, positions within 3 mm', 17, False, MUTED, 610)],
             img=demo, img_box=(20, 115, 920)), 8.0)

hold(w, card([('3  The robot repeats it on a cup it has never seen', 30, True, FG, 280),
              ('random size, position, rotation, weight and friction', 20, False, MUTED, 340),
              ('a fixed depth camera finds the cup and its handle (inset, top right)', 20, False, MUTED, 372)]), 3.0)
clip(w, os.path.join(V, 'static5000/trial_5000.mp4'), '3  New random cup, found by the camera',
     'grasp clear of the handle · carry path from Roman\'s planner · set down with the handle facing one way')

hold(w, card([('4  If a grasp fails, it notices and tries again', 30, True, FG, 280),
              ('gripper and camera checks after every grasp', 20, False, MUTED, 340),
              ('this cup needed 3 attempts · shown at 2× speed', 20, False, MUTED, 372)]), 3.0)
clip(w, os.path.join(V, 'static5066/trial_5066.mp4'), '4  Check and retry (2× speed)',
     'the camera saw the cup still on the table twice; the 3rd grasp (lower, other side) worked', speed=2.0)

hold(w, card([('5  Cups on a moving belt', 30, True, FG, 280),
              ('the robot is not told the belt speed: the camera tracks the cup and estimates it', 20, False, MUTED, 340),
              ('the arm meets the cup and moves with it while grasping', 20, False, MUTED, 372)]), 3.0)
clip(w, os.path.join(V, 'conv7000/trial_7000.mp4'), '5  Moving belt, speed estimated by the camera',
     'belt 2–5 cm/s · speed estimate off by under 2 mm/s')

hold(w, card([('Results on new random cups (simulation)', 32, True, FG, 170),
              ('Cup standing still:   299 of 300 placed  (99.7 %)', 26, False, FG, 260),
              ('Cup on a moving belt:   99 of 100 placed', 26, False, FG, 305),
              ('placement error: median 4 mm  ·  handle direction: median 1°', 20, False, MUTED, 370),
              ('Biggest risk: camera calibration. Doubling its error drops success to 90 %.', 20, False, ACC, 440),
              ('Simulation only. Not yet measured on the real arm.', 20, False, MUTED, 485)]), 7.0)
w.close()
print(out)
