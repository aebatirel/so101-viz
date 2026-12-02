"""Step-by-step explainer video: human video -> 3-D reconstruction -> check against motion capture -> what the robot
takes from the video -> the robot in simulation (new cup, planner vs learned, copying the hand, edited
demonstrations, check and retry, conveyor) -> results and limits. Output stays out of git.

Usage: python make_explainer.py --clips <dir with the rendered trial clips> --v2d <V2D track_3/public>
                                --run <pipeline run folder with perc2m/ep11 and refs/perc2m/ep11> --out explainer.mp4
Clips it needs (python -m sim.run_trials ... --videos <seed>, see README section 5), as <clips>/<name>/trial_<seed>.mp4:
  ex_learned_8000, ex_planner_8000, ex_copy_8004, ex_learned_8000_demo_edit_straight,
  ex_learned_8000_demo_edit_fast_lower, static5066, conv7000
"""
import argparse
import json
import os

import imageio.v2 as iio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from explainer_parts import Recon, fig_mocap_check, fig_motion_model, fig_to_img

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1280, 720, 30
FD = os.path.join(matplotlib.get_data_path(), 'fonts/ttf')
_fonts = {}


def F(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(os.path.join(FD, 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
    return _fonts[k]


BG, FG, MUTED, ACC, ORANGE = (17, 18, 20), (240, 240, 240), (165, 168, 176), (110, 170, 255), (240, 120, 50)
TOP, BOT = 64, 96                      # title band and caption band heights


class Out:
    def __init__(self, path):
        self.w = iio.get_writer(path, fps=FPS, codec='libx264', quality=7, pixelformat='yuv420p', macro_block_size=8)
        self.n = 0

    def put(self, fr, times=1):
        for _ in range(times):
            self.w.append_data(fr)
            self.n += 1

    def hold(self, fr, secs):
        self.put(fr, int(round(secs * FPS)))


def fit(img, w, h):
    """Resize an image (array) to fit inside w x h, keeping its aspect ratio."""
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def text_c(d, x, y, text, f, col):
    d.text((x - d.textlength(text, font=f) / 2, y), text, font=f, fill=col)


def frame(content=None, title=None, sub=None, sub2=None, step=None):
    """A 1280x720 frame: title band, content area, caption band."""
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    if content is not None:
        c = content if isinstance(content, Image.Image) else Image.fromarray(content)
        im.paste(c, ((W - c.width) // 2, TOP + (H - TOP - BOT - c.height) // 2))
    if title:
        if step is not None:
            d.rounded_rectangle([18, 14, 58, 50], 8, fill=ACC)
            text_c(d, 38, 17, str(step), F(24, True), BG)
            d.text((72, 16), title, font=F(26, True), fill=FG)
        else:
            d.text((22, 16), title, font=F(26, True), fill=FG)
    if sub:
        d.text((22, H - BOT + 14), sub, font=F(19), fill=FG)
    if sub2:
        d.text((22, H - BOT + 50), sub2, font=F(17), fill=MUTED)
    return im


def card(lines, y0=None, gap=14):
    """Text card: lines = [(text, size, bold, colour)], centred vertically unless y0 is given."""
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    hs = [l[1] + gap for l in lines]
    y = y0 if y0 is not None else (H - sum(hs)) / 2
    for (text, size, bold, col), h in zip(lines, hs):
        text_c(d, W / 2, y, text, F(size, bold), col)
        y += h
    return np.asarray(im)


def bullet_card(title, groups, step=None, sub=None):
    """groups: [(heading, colour, [lines])]"""
    im = frame(title=title, step=step, sub=sub)
    d = ImageDraw.Draw(im)
    y = TOP + 44
    for head, col, lines in groups:
        d.text((70, y), head, font=F(29, True), fill=col)
        y += 50
        for ln in lines:
            d.ellipse([86, y + 11, 96, y + 21], fill=MUTED)
            d.text((110, y), ln, font=F(25), fill=FG)
            y += 42
        y += 28
    return np.asarray(im)


# ------------------------------------------------------------------------------------------------------------
class Clip:
    """Streams a clip's frames at a playback speed; after the end it keeps returning the last frame."""
    def __init__(self, path, speed=1.0):
        self.r = iio.get_reader(path)
        self.src_fps = self.r.get_meta_data()['fps']
        self.speed, self.k, self.last, self.done = speed, 0, None, False
        self.it = iter(self.r)
        self.pos = -1
        self.n_src = None

    def get(self, i):
        """Frame for output index i."""
        want = int(i * self.speed * self.src_fps / FPS)
        while self.pos < want and not self.done:
            try:
                self.last = next(self.it)
                self.pos += 1
            except (StopIteration, IndexError, RuntimeError):
                self.done = True
        return self.last

    def duration(self):
        n = self.r.count_frames()
        return n / self.src_fps / self.speed


def play(out, path, title, sub, sub2=None, step=None, speed=1.0, max_h=H - TOP - BOT, tail=0.8):
    c = Clip(path, speed)
    n = int(c.duration() * FPS)
    for i in range(n + int(tail * FPS)):
        fr = c.get(i)
        out.put(np.asarray(frame(fit(fr, W, max_h), title, sub, sub2, step)))


def mini_plot(series, size=(420, 140)):
    """Small side view: [(x, z, style)] with style 'demo' or 'robot'."""
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), facecolor='#111214')
    ax = fig.add_axes([0.05, 0.27, 0.92, 0.6], facecolor='#111214')
    for x, z, st in series:
        if st == 'demo':
            ax.plot(x, z, color='#efefef', lw=1.8, ls=(0, (4, 2)))
        else:
            ax.plot(x, z, color='#e76624', lw=2.2)
    ax.set_xlim(-5, 105)
    ax.set_ylim(-0.08, 1.35)
    ax.legend(handles=[plt.Line2D([], [], color='#efefef', lw=1.6, ls=(0, (4, 2))),
                       plt.Line2D([], [], color='#e76624', lw=2)], labels=['human (shape)', 'this robot run'],
              loc='upper center', ncol=2, frameon=False, fontsize=8, labelcolor='#c8c8c8', borderaxespad=0.1)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#3a3c42')
    ax.set_yticks([])
    ax.tick_params(colors='#9c9c9c', labelsize=8)
    ax.set_xlabel('% of the way to the container', color='#9c9c9c', fontsize=8, labelpad=1)
    return fig_to_img(fig)


def paths_for(seed_cfg, demo_name):
    """Normalised side views (progress %, height/peak) of a demonstration and the robot's traced path."""
    from compare_carry import demo_path, features, load_traces, normalised, trace_path
    td, Xd, gd = demo_path(demo_name)
    fd = features(td, Xd, gd)
    pd_, zd, _ = normalised(td, Xd, gd, fd)
    out = [(100 * pd_, zd, 'demo')]
    cfg, seed = seed_cfg
    r = next(r for r in load_traces(cfg) if r['seed'] == seed)
    t, X, g = trace_path(r)
    f = features(t, X, g)
    p, z, _ = normalised(t, X, g, f)
    out.append((100 * p, z, 'robot'))
    return out


def side_by_side(out, items, title, sub, sub2=None, step=None, speed=1.0, tail=1.5, plot_h=150):
    """items: [(clip path, label, optional series for a mini plot of the cup path)] played together."""
    n_it = len(items)
    gap = 14
    col_w = (W - (n_it + 1) * gap) // n_it
    y_clip = TOP + 38
    has_plot = any(pl is not None for _, _, pl in items)
    ch = min(int(col_w * 0.75), H - BOT - y_clip - (plot_h + 8 if has_plot else 6))
    cw = int(ch / 0.75)
    clips = [Clip(p, speed) for p, _, _ in items]
    n = int(max(c.duration() for c in clips) * FPS)
    ph = H - BOT - y_clip - ch - 10
    plots = [None if pl is None else Image.fromarray(mini_plot(pl, (min(col_w, 560), ph))) for _, _, pl in items]
    for i in range(n + int(tail * FPS)):
        im = frame(title=title, sub=sub, sub2=sub2, step=step)
        d = ImageDraw.Draw(im)
        for k, (c, (_, label, _), pl) in enumerate(zip(clips, items, plots)):
            x = gap + k * (col_w + gap)
            text_c(d, x + col_w / 2, TOP + 6, label, F(19, True), FG)
            im.paste(fit(c.get(i), cw, ch), (x + (col_w - cw) // 2, y_clip))
            if pl is not None:
                im.paste(pl, (x + (col_w - pl.width) // 2, y_clip + ch + 6))
        out.put(np.asarray(im))


# ------------------------------------------------------------------------------------------------------------
def overview():
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    text_c(d, W / 2, 40, 'What we do, in six steps', F(32, True), FG)
    steps = [('1', 'Human video', 'one demonstration, filmed\nfrom a head camera'),
             ('2', '3-D reconstruction', 'cups and hands in 3-D,\nfrom the video only'),
             ('3', 'Check', 'against motion capture\n(only to measure accuracy)'),
             ('4', 'What we keep', 'rules relative to the cups\n+ the motion, as a model'),
             ('5', "Robot's camera", 'finds a cup it has\nnever seen'),
             ('6', 'Robot moves the cup', 'like the video, adapted\nto its own arm')]
    bw, bh = 340, 170
    xs = [80, 470, 860]
    ys = [140, 400]
    for k, (n, head, body) in enumerate(steps):
        x, y = xs[k % 3], ys[k // 3]
        col = ORANGE if k < 4 else ACC
        d.rounded_rectangle([x, y, x + bw, y + bh], 14, outline=col, width=3)
        d.rounded_rectangle([x + 14, y + 14, x + 50, y + 50], 8, fill=col)
        text_c(d, x + 32, y + 17, n, F(22, True), BG)
        d.text((x + 62, y + 18), head, font=F(22, True), fill=FG)
        d.multiline_text((x + 20, y + 72), body, font=F(19), fill=MUTED, spacing=8)
        if k % 3 < 2:
            ax_ = x + bw + 8
            d.line([ax_, y + bh / 2, ax_ + 34, y + bh / 2], fill=MUTED, width=3)
            d.polygon([(ax_ + 42, y + bh / 2), (ax_ + 30, y + bh / 2 - 8), (ax_ + 30, y + bh / 2 + 8)], fill=MUTED)
    d.line([xs[2] + bw / 2, ys[0] + bh + 6, xs[2] + bw / 2, ys[0] + bh + 30], fill=MUTED, width=3)
    d.line([xs[2] + bw / 2, ys[0] + bh + 30, xs[0] + bw / 2, ys[0] + bh + 30], fill=MUTED, width=3)
    d.line([xs[0] + bw / 2, ys[0] + bh + 30, xs[0] + bw / 2, ys[1] - 10], fill=MUTED, width=3)
    d.polygon([(xs[0] + bw / 2, ys[1] - 2), (xs[0] + bw / 2 - 8, ys[1] - 14), (xs[0] + bw / 2 + 8, ys[1] - 14)],
              fill=MUTED)
    d.text((80, 610), 'orange: once, from the video (offline)', font=F(18), fill=ORANGE)
    d.text((80, 640), 'blue: every new cup, on the robot (simulation: MuJoCo, SO-101 arm, 12 V servo model)',
           font=F(18), fill=ACC)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True)
    ap.add_argument('--v2d', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    C = lambda name, seed: os.path.join(a.clips, name, 'trial_%d.mp4' % seed)
    ep11 = os.path.join(a.v2d, 'videos/chunk-000/observation.images.ego_cam_a/episode_000011.mp4')
    o = Out(a.out)

    # ---- title and overview
    o.hold(card([('From one human video to a robot arm', 44, True, FG),
                 ('step by step: what we take from the video, and how the robot uses it', 24, False, FG),
                 ('', 10, False, FG),
                 ('SO-101 arm  ·  MuJoCo simulation  ·  December 2026', 19, False, MUTED)]), 4.0)
    o.hold(overview(), 9.0)

    # ---- 1 human video
    play(o, ep11, 'One human demonstration', 'Put the beige cup into the blue cup. Filmed by a head camera.',
         'NVIDIA V2D Challenge dataset (CC-BY-4.0), public episode 11  ·  6.9 s', step=1, tail=0.5)

    # ---- 2 reconstruction
    rc = Recon(a.run)
    src = iter(iio.get_reader(ep11))
    for _ in range(rc.a_off):                             # camera-a frame f + a_offset matches pose frame f
        img = next(src)
    rep = 2                                               # 20 fps source shown at 15 fps: 0.75x speed
    for f in range(rc.n):
        img = next(src, img)
        vid = rc.overlay(img.copy(), f, trail_from=24)
        v3 = rc.render3d(f, size=(620, 465), trail_from=24)
        im = frame(title='3-D reconstruction, from the video only', step=2,
                   sub='Our challenge pipeline finds both cups (6-D pose) and 21 joints of each hand, in 3-D.',
                   sub2='orange: beige cup  ·  blue: blue cup  ·  pink: hands  ·  white: the path of the cup  '
                        '·  shown at 0.75x speed')
        d = ImageDraw.Draw(im)
        text_c(d, 14 + 310, TOP + 6, 'head camera, reconstruction drawn on top', F(17), MUTED)
        text_c(d, W - 14 - 310, TOP + 6, 'the same reconstruction in 3-D', F(17), MUTED)
        im.paste(fit(vid, 620, 465), (14, TOP + 34))
        im.paste(Image.fromarray(v3), (W - 14 - 620, TOP + 34))
        fr = np.asarray(im)
        o.put(fr, rep if f < rc.n - 1 else int(1.5 * FPS))

    # ---- 3 check against motion capture
    g = fig_mocap_check(os.path.join(a.v2d, 'data/chunk-000/episode_000011.parquet'))
    o.hold(np.asarray(frame(fit(g, W - 40, H - TOP - BOT - 10), 'Checked against motion capture', step=3,
                            sub='Lift height exact (20.6 cm), heights and distances within 3 mm, set-down 0.45 s late.',
                            sub2='Motion capture is used only here, to measure accuracy; the robot never sees it.  '
                                 '·  Challenge score of this run: 1.6 cm mean position error')), 10.0)

    # ---- 4 what the robot keeps: rules + motion model
    o.hold(bullet_card('What the robot takes from the video (1): rules relative to the cups', [
        ('From the video', ORANGE, [
            'where to grip: at the rim (1.07 x the cup height)',
            "how high to lift: clear the container rim by 0.23 x the cup height",
            'where to set it down: centred (0.6 mm off in the video)',
            'how long to wait before letting go (0.45 s), how slowly to lower',
        ]),
        ('Why relative to the cups', ACC, [
            'the rules fit any cup the robot measures: a taller cup goes higher',
            "nothing is in metres of the human's table, so the robot's can differ",
        ])], step=4), 9.0)
    o.hold(np.asarray(frame(fit(fig_motion_model(), W - 40, H - TOP - BOT - 10),
                            'What the robot takes from the video (2): the motion', step=4,
                            sub="The cup's path becomes a motion model: how it rises, travels and comes down, and when.",
                            sub2="Kept: the shape and timing, scaled to the arm's reach (the human lifted 21 cm; "
                                 'the arm clears the rim by 0.23 cup heights).')), 9.0)

    # ---- 5 robot: a new cup
    o.hold(card([('The robot side', 40, True, FG),
                 ('everything from here on happens for every new cup', 22, False, MUTED)]), 2.5)
    play(o, C('ex_learned_8000', 8000), 'A cup it has never seen, moved like the video', step=5,
         sub='The fixed camera (inset) measures the cup: position, size, handle. The arm grips from above, clear of',
         sub2='the handle, then lifts, carries and lowers along the learned motion, and turns the handle to one direction.')

    # ---- 6 planner vs learned
    side_by_side(o, [(C('ex_planner_8000', 8000), "Roman's planner",
                      paths_for(('planner', 8000), 'original')),
                     (C('ex_learned_8000', 8000), 'motion learned from the video',
                      paths_for(('learned', 8000), 'original'))],
                 'Same cup: Roman\'s planner vs the motion learned from the video', step=6,
                 sub='Both placed 98 of 100 new cups. The learned one follows the human\'s shape and timing;',
                 sub2='the planner lifts straight up first and is 3.5 s faster per cup. Plots: side view of the cup path.')

    # ---- 7 copying the hand
    play(o, C('ex_copy_8004', 8004), "Why not just copy the human's hand?", step=7,
         sub="Copying the human's path in metres placed only 21 of 100 cups. The 21 cm lift is out of reach, so the arm",
         sub2="tilts the gripper and the cup swings; and the path ends where the human's container was, not at the basket.")

    # ---- 8 edited demonstrations
    o.hold(card([('Does the robot really follow the video?', 34, True, FG),
                 ('We edit the demonstration and change nothing else: same robot code, same cup.', 22, False, FG),
                 ('edit 1: straight up, across at the top, straight down', 21, False, ORANGE),
                 ('edit 2: the same path, but set down 3x faster', 21, False, ORANGE),
                 ('(the edits are synthetic: we changed the extracted path, not filmed new videos)', 18, False, MUTED)]),
           5.0)
    side_by_side(o, [(C('ex_learned_8000', 8000), 'the real video',
                      paths_for(('learned', 8000), 'original')),
                     (C('ex_learned_8000_demo_edit_straight', 8000), 'edit: straight up, across, down',
                      paths_for(('learned_edit_straight', 8000), 'straight')),
                     (C('ex_learned_8000_demo_edit_fast_lower', 8000), 'edit: set down 3x faster',
                      paths_for(('learned_edit_fast_lower', 8000), 'fast_lower'))],
                 'Change the demonstration, and the robot changes how it moves', step=8,
                 sub='Same cup, same code; only the demonstration differs. All 30 test cups placed with each edit.',
                 sub2='Plots: side view of the cup path in this run (orange) and in the demonstration it learned from.')
    import tempfile
    import compare_carry
    compare_carry.dark_theme()
    tmp = os.path.join(tempfile.mkdtemp(), 'edits_dark.png')
    compare_carry.fig_edits(tmp)
    fig = Image.open(tmp).convert('RGB')
    o.hold(np.asarray(frame(fit(fig, W - 40, H - TOP - BOT - 10), 'Over 20 cups each: the robot follows each '
                            'demonstration', step=8, sub='Top: path shape. Bottom: timing. Dashed: the demonstration; '
                            'orange: the robot on 20 new cups.',
                            sub2='Straight edit: the robot lifts before moving across. Fast set-down: its set-down '
                                 'drops from 65 % to 41 % of the carry.')), 8.0)

    # ---- 9 check and retry
    play(o, C('static5066', 5066), 'If a grasp fails, it notices and tries again', step=9, speed=2.0,
         sub='After every grasp the gripper angle and the camera check that the cup is held and off the table.',
         sub2='This cup needed 3 attempts (shown at 2x speed). Roman\'s planner carries the cup in this clip.')

    # ---- 10 conveyor
    play(o, C('conv7000', 7000), 'Cups on a moving belt', step=10, speed=1.5,
         sub='The robot is not told the belt speed: the camera tracks the cup and estimates it (off by under 2 mm/s).',
         sub2='The arm meets the cup, moves with it while gripping, then places it. Shown at 1.5x speed.')

    # ---- results and limits
    o.hold(bullet_card('Results on new random cups (simulation)', [
        ('Reliability', ACC, [
            'cup standing still: 299 of 300 placed (median error 4 mm, handle 1 deg)',
            'cup on a moving belt, speed unknown: 99 of 100 placed',
            'biggest risk: camera calibration; doubling its error gives 90 %',
        ]),
        ('Learning the motion from the video (same 100 cups)', ORANGE, [
            "learned from the video: 98 of 100, same as Roman's planner (98),",
            '    but 3.5 s slower per cup',
            "copying the human's hand directly: 21 of 100",
            "edited demonstrations: 30 of 30 each; the motion follows the edit",
        ])]), 11.0)
    o.hold(bullet_card('Honest summary', [
        ('From the video', ORANGE, [
            'where to grip, how high to lift, where and how to set down, the waits',
            "the shape and timing of the cup's motion",
        ]),
        ('From our engineering', ACC, [
            "the grasp from above: this 5-joint arm can't copy the human's side grasp",
            'the camera, the checks and the retries',
            "the route around obstacles (Roman's planner) and the handle direction",
        ]),
        ('Not done yet', (230, 110, 110), [
            'the real arm: everything here is simulation',
            'a second real demonstration, and tasks other than cups',
        ])]), 12.0)
    o.hold(card([('Thank you', 40, True, FG),
                 ('code, results and every number: so101-viz repository, folder v2d_demo', 20, False, MUTED)]), 3.0)
    o.w.close()
    print(a.out, o.n / FPS, 's')


if __name__ == '__main__':
    main()
