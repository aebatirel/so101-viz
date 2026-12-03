#!/usr/bin/env python3
"""Short narrated video (about 2.5 min, 1080p): one human video -> 3-D reconstruction -> learned skill -> SO-101 arm in
simulation, then the three new skills (pouring, lid, slot assembly) next to the head-camera video each one was
learned from, the test results and the CPU timing. Output stays out of git.

Narration: promo_narration.json (subtitles) voiced by make_narration.py into --narr (one WAV per line).

Usage:
  python make_narration.py --model <kokoro dir> --out <narr>
  MUJOCO_GL=egl python make_promo.py --clips <old clips> --tasks <task clips> --v2d <V2D track_3/public>
      --run <ep11 pipeline run> --run2 <pipeline run with perc2m/ep{2,21,24}> --ego <dir with episode_0000NN.mp4>
      --meshes <v2d-track3 meshes/library_v2> --narr <narr> --look <capture_look.py output> --out promo.mp4
Clips: <clips>/<name>/trial_<seed>.mp4 for ex_learned_8000, ex_learned_8000_demo_edit_straight and
ex_learned_8000_demo_edit_fast_lower (seed 8000); <tasks>/{pour/trial_16000, lid/trial_15100, slot/trial_17000}.mp4.
"""
import argparse
import json
import os
import subprocess
import tempfile

import imageio.v2 as iio
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from explainer_parts import Recon
from explainer_parts import fig_to_img
from make_explainer import Clip, paths_for
from promo_parts import EgoClip, EgoRecon, MotionAnim

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1920, 1080, 30
BG, FG, MUTED, DIM = (14, 15, 17), (242, 242, 242), (160, 164, 172), (95, 98, 106)
ORANGE, BLUE, GREEN = (245, 130, 58), (100, 165, 255), (95, 205, 140)
INTER = '/usr/share/fonts/opentype/inter'
_fonts = {}


def F(size, w='Regular'):
    k = (size, w)
    if k not in _fonts:
        p = os.path.join(INTER, 'Inter-%s.otf' % w)
        if not os.path.exists(p):                           # fallback: DejaVu from matplotlib
            import matplotlib
            fd = os.path.join(matplotlib.get_data_path(), 'fonts/ttf')
            p = os.path.join(fd, 'DejaVuSans-Bold.ttf' if w in ('Bold', 'SemiBold') else 'DejaVuSans.ttf')
        _fonts[k] = ImageFont.truetype(p, size)
    return _fonts[k]


def text_c(d, x, y, text, f, col):
    d.text((x - d.textlength(text, font=f) / 2, y), text, font=f, fill=col)


def kicker(d, text, x=64, y=42, col=ORANGE):
    """Small spaced capitals: the section label."""
    f = F(25, 'SemiBold')
    for ch in text.upper():
        d.text((x, y), ch, font=f, fill=col)
        x += d.textlength(ch, font=f) + 2.5


def fit(im, w, h):
    im = Image.fromarray(im) if isinstance(im, np.ndarray) else im
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def blank():
    return Image.new('RGB', (W, H), BG)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def paste_alpha(base, im, xy, a):
    """Paste im onto base at xy with opacity a (0-1)."""
    if a <= 0:
        return
    if a >= 1:
        base.paste(im, xy)
        return
    region = base.crop((xy[0], xy[1], xy[0] + im.width, xy[1] + im.height))
    base.paste(Image.blend(region, im.convert('RGB'), a), xy)


def badge(big, small, col=ORANGE, w=None):
    """Result badge: a big number and a label, on a dark rounded card."""
    fb, fs = F(66, 'Bold'), F(25, 'Medium')
    d0 = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    lines = small.split('\n')
    w = w or int(max(d0.textlength(big, font=fb), max(d0.textlength(l, font=fs) for l in lines)) + 64)
    h = 40 + 70 + 34 * len(lines) + 22
    im = Image.new('RGB', (w, h), (24, 25, 29))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], 18, outline=col, width=3)
    text_c(d, w / 2, 26, big, fb, col)
    for k, l in enumerate(lines):
        text_c(d, w / 2, 112 + 34 * k, l, fs, FG)
    return im


def mask_label(fr):
    """Hide the 'trial <seed>' label burned into the top-left corner of the sim clips (sky is black there)."""
    fr = np.array(fr)
    fr[:46, :215] = 0
    return fr


# ------------------------------------------------------------------------------------------------------------
class Promo:
    """Writes the video frame by frame and keeps the narration timeline. Each segment's length is the longer of its
    visuals and its narration; subtitles are drawn on every frame; segments cross-fade."""
    def __init__(self, path, narr_dir, nar):
        self.w = iio.get_writer(path, fps=FPS, codec='libx264', quality=None, pixelformat='yuv420p',
                                ffmpeg_params=['-crf', '19', '-preset', 'medium'], macro_block_size=8)
        self.narr_dir, self.n, self.audio, self.prev, self.subs = narr_dir, 0, [], None, []
        self.lines = {s['id']: s['lines'] for s in nar['segments']}
        self.dur = json.load(open(os.path.join(narr_dir, 'durations.json')))['durations']
        self._subcache = {}
        self.only = None

    def schedule(self, sid, starts=None, t0=0.45, gap=0.4):
        out, t = [], t0
        for k, ln in enumerate(self.lines[sid]):
            name = '%s_%d.wav' % (sid, k)
            if starts is not None and k < len(starts) and starts[k] is not None:
                t = max(t, starts[k])
            out.append((t, t + self.dur[name], ln['text'], name))
            t += self.dur[name] + gap
        return out

    def subtitle(self, text):
        if text in self._subcache:
            return self._subcache[text]
        f = F(38, 'Medium')
        d0 = ImageDraw.Draw(Image.new('RGB', (1, 1)))
        words, rows, cur = text.split(), [], ''
        for wd in words:
            t = (cur + ' ' + wd).strip()
            if d0.textlength(t, font=f) > 1560 and cur:
                rows.append(cur)
                cur = wd
            else:
                cur = t
        rows.append(cur)
        bw = int(max(d0.textlength(r, font=f) for r in rows)) + 56
        bh = 52 * len(rows) + 30
        im = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, bw - 1, bh - 1], 14, fill=(0, 0, 0, 165))
        for k, r in enumerate(rows):
            text_c(d, bw / 2, 13 + 52 * k, r, f, (250, 250, 250, 255))
        self._subcache[text] = im
        return im

    def segment(self, sid, n_visual, render, starts=None, pad=0.8, xfade=0.3):
        """render(i, t) -> PIL image W x H for segment frame i (t = i / FPS); must hold its last frame past n_visual."""
        if self.only and sid not in self.only:
            return
        sch = self.schedule(sid, starts)
        n = max(n_visual, int(np.ceil((sch[-1][1] + pad) * FPS)) if sch else 0)
        t_start = self.n / FPS
        for t0, t1, text, name in sch:
            self.audio.append((t_start + t0, name))
            self.subs.append((t_start + t0, t_start + t1, text))
        nx = int(xfade * FPS)
        for i in range(n):
            t = i / FPS
            im = render(i, t).convert('RGB')
            cur = [s for s in sch if s[0] - 0.05 <= t <= s[1] + 0.25]
            if cur:
                sub = self.subtitle(cur[-1][2])
                im.paste(sub, ((W - sub.width) // 2, H - 48 - sub.height), sub)
            if self.prev is not None and i < nx:
                im = Image.blend(self.prev, im, ease((i + 1) / (nx + 1)))
            self.w.append_data(np.asarray(im))
            self.n += 1
            last = im
        self.prev = last
        print('%-9s %5.1f s  (total %.1f s)' % (sid, n / FPS, self.n / FPS), flush=True)

    def finish(self, out_path, video_path):
        self.w.close()
        sr = 24000
        track = np.zeros(int((self.n / FPS + 1) * sr), np.float32)
        for t, name in self.audio:
            x, sr_ = sf.read(os.path.join(self.narr_dir, name), dtype='float32')
            assert sr_ == sr
            k = int(t * sr)
            track[k:k + len(x)] += x[:len(track) - k]
        track = track[:int(self.n / FPS * sr)]
        track *= 0.89 / max(1e-6, np.abs(track).max())
        wav = os.path.splitext(out_path)[0] + '_narration.wav'
        sf.write(wav, track, sr)
        srt = os.path.splitext(out_path)[0] + '.srt'
        with open(srt, 'w') as fh:
            ts = lambda s: '%02d:%02d:%02d,%03d' % (s // 3600, s % 3600 // 60, s % 60, round(1000 * (s % 1)) % 1000)
            for k, (a, b, text) in enumerate(self.subs):
                fh.write('%d\n%s --> %s\n%s\n\n' % (k + 1, ts(a), ts(b), text))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video_path, '-i', wav, '-c:v', 'copy',
                        '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-ar', '48000', '-c:a', 'aac', '-b:a', '160k',
                        '-shortest', '-movflags', '+faststart', out_path], check=True)
        print(out_path, round(self.n / FPS, 1), 's; narration', wav, '; subtitles', srt)


# ------------------------------------------------------------------------------------------------------------
def mosaic(clips, i, dim=0.35):
    """2 x 2 grid of sim clips (cropped to 16:9 quadrants), darkened."""
    im = blank()
    for k, c in enumerate(clips):
        fr = Image.fromarray(mask_label(c.get(i)))
        fr = fr.crop((0, 90, 960, 630))                     # 960 x 540
        im.paste(fr, ((k % 2) * 960, (k // 2) * 540))
    return Image.blend(Image.new('RGB', (W, H), (0, 0, 0)), im, dim)


def pipeline_strip(thumbs, t, reveal):
    """Four steps with thumbnails, revealed one by one; brackets under them."""
    im = blank()
    d = ImageDraw.Draw(im)
    kicker(d, 'How it works')
    steps = [('1', 'Watch', 'one human video,', 'filmed by a head camera'),
             ('2', 'Rebuild in 3-D', 'objects and hands,', 'from the video only'),
             ('3', 'Learn the skill', 'the motion, stored', 'relative to the objects'),
             ('4', 'Act', 'robot arm guided by', 'one external camera')]
    cw, gap, x0, y0 = 400, 60, 110, 230
    for k, (n, head, l1, l2) in enumerate(steps):
        a = ease((t - reveal[k]) / 0.5)
        if a <= 0:
            continue
        x = x0 + k * (cw + gap)
        card = Image.new('RGB', (cw, 470), BG)
        cd = ImageDraw.Draw(card)
        col = ORANGE if k < 2 else BLUE
        cd.rounded_rectangle([0, 0, cw - 1, 469], 16, fill=(24, 25, 29), outline=col, width=3)
        th = fit(thumbs[k], cw - 28, 280)
        card.paste(th, ((cw - th.width) // 2, 14 + (280 - th.height) // 2))
        cd.rounded_rectangle([18, 312, 58, 352], 9, fill=col)
        text_c(cd, 38, 316, n, F(27, 'Bold'), BG)
        cd.text((72, 314), head, font=F(31, 'Bold'), fill=FG)
        cd.text((20, 372), l1, font=F(25), fill=MUTED)
        cd.text((20, 406), l2, font=F(25), fill=MUTED)
        paste_alpha(im, card, (x, y0 + int(20 * (1 - a))), a)
        if k < 3 and t > reveal[k + 1]:
            ax = x + cw + 10
            d.line([ax, y0 + 235, ax + 36, y0 + 235], fill=MUTED, width=4)
            d.polygon([(ax + 44, y0 + 235), (ax + 30, y0 + 226), (ax + 30, y0 + 244)], fill=MUTED)
    a = ease((t - reveal[4]) / 0.5)
    if a > 0:
        lay = blank()
        ld = ImageDraw.Draw(lay)
        yb = y0 + 500
        for (k0, k1, col, text) in ((0, 1, ORANGE, 'once per video, offline'),
                                    (2, 3, BLUE, 'on the robot: an ordinary CPU')):
            xa, xb = x0 + k0 * (cw + gap), x0 + k1 * (cw + gap) + cw
            ld.line([xa, yb, xa, yb + 18, xb, yb + 18, xb, yb], fill=col, width=3)
            text_c(ld, (xa + xb) / 2, yb + 34, text, F(30, 'SemiBold'), col)
        box = (0, yb - 2, W, yb + 80)
        paste_alpha(im, lay.crop(box), box[:2], a)
    return im


def tiles(t, items, reveal, y0=250, h=300, title=None):
    """Row of stat tiles: items = [(big, label lines, colour)], each fading in at its reveal time."""
    im = blank()
    d = ImageDraw.Draw(im)
    if title:
        kicker(d, title)
    n = len(items)
    gap = 36
    tw = (W - 2 * 100 - (n - 1) * gap) // n
    for k, (big, label, col) in enumerate(items):
        a = ease((t - reveal[k]) / 0.5)
        if a <= 0:
            continue
        card = Image.new('RGB', (tw, h), BG)
        cd = ImageDraw.Draw(card)
        cd.rounded_rectangle([0, 0, tw - 1, h - 1], 18, fill=(24, 25, 29), outline=col, width=3)
        text_c(cd, tw / 2, 40, big, F(72, 'Bold'), col)
        for j, l in enumerate(label.split('\n')):
            text_c(cd, tw / 2, 158 + 38 * j, l, F(28 if j == 0 else 25, 'Medium' if j == 0 else 'Regular'),
                   FG if j == 0 else MUTED)
        paste_alpha(im, card, (100 + k * (tw + gap), y0 + int(16 * (1 - a))), a)
    return im


def roadmap(t, reveal):
    im = blank()
    d = ImageDraw.Draw(im)
    kicker(d, 'Where this goes')
    nodes = [('Human video', True), ('3-D reconstruction', True), ('Skills on SO-101\nin simulation', True),
             ('Numerical\nexperiments', True), ('More arms\nand grippers', False),
             ('Real SO-101\nreal-sim-real', False), ('Contact sensing\nin the gripper', False)]
    n = len(nodes)
    xs = np.linspace(170, W - 170, n)
    y = 430
    for k, (label, done) in enumerate(nodes):
        a = ease((t - reveal[k]) / 0.4)
        if a <= 0:
            continue
        col = GREEN if done else BLUE
        if k > 0:
            d.line([xs[k - 1] + 34, y, xs[k] - 34, y], fill=DIM if not done else (70, 120, 90), width=5)
        r = 28
        if done:
            d.ellipse([xs[k] - r, y - r, xs[k] + r, y + r], fill=col)
            d.line([xs[k] - 12, y + 1, xs[k] - 3, y + 11, xs[k] + 13, y - 10], fill=BG, width=6)
        else:
            d.ellipse([xs[k] - r, y - r, xs[k] + r, y + r], outline=col, width=5)
        for j, l in enumerate(label.split('\n')):
            text_c(d, xs[k], y + 56 + 38 * j, l, F(28, 'SemiBold' if j == 0 else 'Regular'), FG)
    if t > reveal[0]:
        text_c(d, (xs[0] + xs[3]) / 2, y - 110, 'done', F(30, 'SemiBold'), GREEN)
        d.line([xs[0], y - 62, xs[0], y - 72, xs[3], y - 72, xs[3], y - 62], fill=GREEN, width=3)
    if t > reveal[4]:
        text_c(d, (xs[4] + xs[6]) / 2, y - 110, 'next', F(30, 'SemiBold'), BLUE)
        d.line([xs[4], y - 62, xs[4], y - 72, xs[6], y - 72, xs[6], y - 62], fill=BLUE, width=3)
    return im


def mini_plot(series, size=(580, 200)):
    """Side view of the cup path: [(progress %, height / peak, 'demo' or 'robot')]."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), facecolor='#0e0f11')
    ax = fig.add_axes([0.04, 0.3, 0.93, 0.5], facecolor='#0e0f11')
    for x, z, st in series:
        if st == 'demo':
            ax.plot(x, z, color='#efefef', lw=2.2, ls=(0, (4, 2)))
        else:
            ax.plot(x, z, color='#f5823a', lw=3)
    ax.set_xlim(-5, 105)
    ax.set_ylim(-0.08, 1.35)
    ax.legend(handles=[plt.Line2D([], [], color='#efefef', lw=2, ls=(0, (4, 2))),
                       plt.Line2D([], [], color='#f5823a', lw=3)], labels=['demonstration', 'robot'],
              loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=13,
              labelcolor='#d0d0d0', borderaxespad=0.1)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#3a3c42')
    ax.set_yticks([])
    ax.tick_params(colors='#a0a4ac', labelsize=11)
    ax.set_xlabel('cup path, side view: % of the way to the basket', color='#a0a4ac', fontsize=12, labelpad=2)
    return fig_to_img(fig)


def label_above(d, x, w, y, text, col=MUTED, size=25):
    text_c(d, x + w / 2, y, text, F(size, 'Medium'), col)


def speed_tag(im, x, y, s):
    if abs(s - 1) < 1e-6:
        return
    d = ImageDraw.Draw(im)
    txt = ('%gx' % s)
    f = F(24, 'SemiBold')
    tw = d.textlength(txt, font=f)
    d.rounded_rectangle([x, y, x + tw + 22, y + 36], 8, fill=(0, 0, 0))
    d.text((x + 11, y + 4), txt, font=f, fill=FG)


def quarter(x):
    return max(0.75, round(4 * x) / 4)


# ---- "under the hood": six live panels -----------------------------------------------------------------------
TW, TV, TH = 580, 260, 375                  # panel width, visual height, panel height


def crop_fit(im, box, size=(TW, TV)):
    im = Image.fromarray(im) if isinstance(im, np.ndarray) else im
    return im.crop(box).resize(size, Image.LANCZOS)


class LoopFrames:
    """Frames t0..t1 of a clip at a playback speed, cropped and resized once, then looped."""
    def __init__(self, path, t0, t1, speed, box, mask=True):
        r = iio.get_reader(path)
        fps = r.get_meta_data()['fps']
        src = [fr for k, fr in enumerate(r) if t0 * fps <= k < t1 * fps]
        n = int(len(src) / fps / speed * FPS)
        self.frames = [crop_fit(mask_label(src[min(len(src) - 1, int(i * speed * fps / FPS))]) if mask else
                                src[min(len(src) - 1, int(i * speed * fps / FPS))], box) for i in range(n)]

    def get(self, i):
        return self.frames[i % len(self.frames)]


class Static:
    def __init__(self, im):
        self.im = im

    def get(self, i):
        return self.im


def _dark_fig(size):
    import matplotlib.pyplot as plt
    return plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor='#18191d')


def vis_motion(demo_json):
    """The learned motion model as a small figure: the cup in the video (dots) and the model (line)."""
    from sim.demo_motion import DemoMotion
    dm = DemoMotion(json.load(open(demo_json)))
    sv, prof = dm.demo_profile
    sg = np.linspace(0, 1, 300)
    fit_ = dm.profile(sg)[0]
    fig = _dark_fig((TW, TV))
    for j, (k, lab) in enumerate(((2, 'height'), (0, 'progress'))):
        ax = fig.add_axes([0.05 + 0.49 * j, 0.1, 0.42, 0.72], facecolor='#18191d')
        ax.scatter(sv, prof[:, k], s=9, color='#efefef', zorder=3)
        ax.plot(sg, fit_[:, k], color='#f5823a', lw=2.6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#3a3c42')
        ax.set_title(lab, color='#a0a4ac', fontsize=12, loc='left')
    return Image.fromarray(fig_to_img(fig))


def vis_depth(look_npz):
    """One camera look: the depth image (left) and the two boards segmented from its point cloud (right)."""
    import matplotlib.pyplot as plt
    from sim.tasks_common import clusters
    z = np.load(look_npz)
    d = z['depth'][40:360, 60:460].astype(float)
    d[d == 0] = np.nan
    fig = _dark_fig((TW, TV))
    ax = fig.add_axes([0.0, 0.0, 0.5, 1.0])
    ax.imshow(d, cmap='turbo', vmin=np.nanpercentile(d, 1), vmax=np.nanpercentile(d, 99), aspect='auto')
    ax.set_axis_off()
    ax3 = fig.add_axes([0.5, -0.05, 0.5, 1.1], projection='3d', facecolor='#18191d')
    cl = clusters(z['P'])                                   # largest: the arm's lower part; then the two boards
    B = cl[1:3]
    for k, c in enumerate(B):
        ax3.scatter(c[:, 0], c[:, 1], c[:, 2], s=1.6, color=('#f5823a', '#3cc8ff')[k], depthshade=False)
    V = np.vstack(B)
    lo, hi = V.min(0), V.max(0)
    c3, r3 = (lo + hi) / 2, max(hi[0] - lo[0], hi[1] - lo[1]) / 2 + 0.005
    ax3.set_xlim(c3[0] - r3, c3[0] + r3)
    ax3.set_ylim(c3[1] - r3, c3[1] + r3)
    ax3.set_zlim(0, 1.2 * r3)
    ax3.set_box_aspect((1, 1, 0.6), zoom=1.45)
    ax3.view_init(elev=40, azim=-80)
    ax3.set_axis_off()
    return Image.fromarray(fig_to_img(fig))


def vis_latency(lat):
    """Control-step time against the 10 ms tick: typical, 99th percentile (worst task) and worst step."""
    import matplotlib.pyplot as plt
    med = np.median([v['control_step']['median_ms'] for v in lat.values()])
    p99 = max(v['control_step']['p99_ms'] for v in lat.values())
    mx = max(v['control_step']['max_ms'] for v in lat.values())
    n = sum(v['control_step']['n'] for v in lat.values())
    fig = _dark_fig((TW, TV))
    ax = fig.add_axes([0.30, 0.2, 0.62, 0.62], facecolor='#18191d')
    labels = ['typical step', '99 % of steps', 'worst of %s' % format(n, ',')]
    vals = [med, p99, mx]
    ax.barh([2, 1, 0], vals, height=0.5, color='#64a5ff')
    for y, v in zip([2, 1, 0], vals):
        txt = '%.1f ms' % v if v >= 1 else '%.2f ms' % v
        if v > 8:                                           # label inside the bar, clear of the tick line
            ax.text(v - 0.2, y, txt, va='center', ha='right', color='#0e0f11', fontsize=13, fontweight='bold')
        else:
            ax.text(v + 0.15, y, txt, va='center', color='#efefef', fontsize=13)
    ax.axvline(10, color='#f5823a', lw=2, ls=(0, (4, 3)))
    ax.text(10, 2.75, '10 ms tick (100 Hz)', color='#f5823a', fontsize=12, ha='right')
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(labels, color='#d0d0d0', fontsize=13)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(-0.5, 3.0)
    ax.tick_params(axis='x', colors='#a0a4ac', labelsize=11)
    ax.tick_params(axis='y', length=0)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#3a3c42')
    ax.set_xlabel('compute per control step (ms)', color='#a0a4ac', fontsize=11)
    return Image.fromarray(fig_to_img(fig))


def panel_base(title, l1, l2):
    im = Image.new('RGB', (TW, TH), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, TW - 1, TH - 1], 16, fill=(24, 25, 29))
    d.text((20, TV + 14), title, font=F(29, 'Bold'), fill=FG)
    for y, l, col in ((TV + 54, l1, (205, 208, 214)), (TV + 82, l2, MUTED)):
        size = 22
        while d.textlength(l, font=F(size)) > TW - 40 and size > 16:
            size -= 1
        d.text((20, y), l, font=F(size), fill=col)
    return im


def under_the_hood(panels, i, t, reveal, active):
    """panels: [(source with get(i), base image)]; reveal[k]: when panel k appears; active: index lit, or -1 = all."""
    im = blank()
    d = ImageDraw.Draw(im)
    kicker(d, 'Under the hood')
    for k, (src, base) in enumerate(panels):
        a = ease((t - reveal[k]) / 0.45)
        if a <= 0:
            continue
        x, y = 60 + (k % 3) * (TW + 30), 100 + (k // 3) * (TH + 25)
        p = base.copy()
        v = src.get(i)
        p.paste(v, (0, 0))
        pd = ImageDraw.Draw(p)
        lit = active < 0 or k == active
        pd.rounded_rectangle([0, 0, TW - 1, TH - 1], 16, outline=ORANGE if k == active else (60, 62, 70),
                             width=4 if k == active else 2)
        if not lit:
            p = Image.blend(Image.new('RGB', p.size, BG), p, 0.5)
        paste_alpha(im, p, (x, y + int(14 * (1 - a))), a)
    return im


# ------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    for k in ('clips', 'tasks', 'v2d', 'run', 'run2', 'ego', 'meshes', 'narr', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--look', required=True, help='npz of one camera look (depth, points), see capture_look.py')
    ap.add_argument('--only', nargs='*', help='render only these segments (preview)')
    a = ap.parse_args()
    nar = json.load(open(os.path.join(HERE, 'promo_narration.json')))
    C = lambda name, seed: os.path.join(a.clips, name, 'trial_%d.mp4' % seed)
    TASK = {'pour': os.path.join(a.tasks, 'pour', 'trial_16000.mp4'),
            'lid': os.path.join(a.tasks, 'lid', 'trial_15100.mp4'),
            'slot': os.path.join(a.tasks, 'slot', 'trial_17000.mp4')}
    EGO = {'pour': ('ep21', ('water_pitcher', 'blue_cup')), 'lid': ('ep2', ('white_pot_lid', 'white_pot')),
           'slot': ('ep24', ('wooden_piece_2', 'wooden_piece_1'))}
    ego_video = lambda ep: os.path.join(a.ego, 'episode_%06d.mp4' % int(ep[2:]))
    ep11 = os.path.join(a.v2d, 'videos/chunk-000/observation.images.ego_cam_a/episode_000011.mp4')
    tmp = tempfile.mkdtemp()
    vid_only = os.path.join(tmp, 'video.mp4')
    P = Promo(vid_only, a.narr, nar)
    P.only = a.only
    recs = {k: EgoRecon(a.run2, ep, objs, a.meshes) for k, (ep, objs) in EGO.items()}
    rc = Recon(a.run)

    # ---- intro: title over the four robot skills
    cl = [Clip(C('ex_learned_8000', 8000), 1.5)] + [Clip(TASK[k], 2.0) for k in ('pour', 'lid', 'slot')]

    def r_intro(i, t):
        im = mosaic(cl, i, 0.3)
        d = ImageDraw.Draw(im)
        a1, a2 = ease((t - 0.3) / 0.6), ease((t - 1.2) / 0.6)
        col = tuple(int(c * a1) for c in FG)
        text_c(d, W / 2, 350, 'One video. One skill.', F(110, 'Bold'), col)
        text_c(d, W / 2, 500, 'Robot skills learned from a single human demonstration',
               F(42), tuple(int(c * a2) for c in (210, 212, 218)))
        return im
    P.segment('intro', int(6.0 * FPS), r_intro, starts=[0.6])

    # ---- pipeline strip
    src = iio.get_reader(ep11)
    raw = src.get_data(rc.a_off + 70)
    thumbs = [raw, rc.render3d(70, size=(560, 400), trail_from=24),
              MotionAnim(os.path.join(HERE, 'demo_ep11.json'), size=(900, 560)).frame(1, 1),
              mask_label(iio.get_reader(C('ex_learned_8000', 8000)).get_data(200))]
    P.segment('pipeline', int(11 * FPS), lambda i, t: pipeline_strip(thumbs, t, [0.4, 2.6, 4.9, 7.0, 9.0]),
              starts=[0.4])

    # ---- the human demonstration: raw, then with the reconstruction
    frames = [f for f in iio.get_reader(ep11)]
    nA = len(frames)
    rep = 2                                                 # 20 fps shown at 15 fps: 0.75x
    nB = rc.n * rep + int(1.5 * FPS)
    cache = {}

    def r_human(i, t):
        im = blank()
        d = ImageDraw.Draw(im)
        if i < nA * 1.5:                                    # part A: 20 fps video at 1x
            k = min(nA - 1, int(i * 20 / FPS))
            kicker(d, 'One human demonstration')
            fr = fit(frames[k], 1180, 885)
            im.paste(fr, ((W - fr.width) // 2, 100))
            return im
        j = i - int(nA * 1.5)
        f = min(rc.n - 1, j // rep)
        if f not in cache:
            cache.clear()
            img = frames[min(nA - 1, f + rc.a_off)].copy()
            cache[f] = (fit(rc.overlay(img, f, trail_from=24, scale=2.0), 900, 675),
                        Image.fromarray(rc.render3d(f, size=(900, 675), trail_from=24)))
        v, v3 = cache[f]
        kicker(d, 'Rebuilt in 3-D, from the video only')
        label_above(d, 40, 900, 112, 'head camera, with our reconstruction drawn on top')
        label_above(d, W - 40 - 900, 900, 112, 'the same reconstruction in 3-D')
        im.paste(v, (40, 152))
        im.paste(v3, (W - 40 - 900, 152))
        speed_tag(im, 52, 164, 0.75)
        d.text((40, 840), 'orange / blue: the two cups (6-D pose)    pink: hands (21 joints each)    '
               'white: path of the cup', font=F(24), fill=MUTED)
        return im
    nAo = int(nA * 1.5)
    P.segment('human', nAo + nB, r_human, starts=[0.5, nAo / FPS + 0.3])

    # ---- the learned motion
    ma = MotionAnim(os.path.join(HERE, 'demo_ep11.json'), size=(1760, 700))
    mcache = {}

    def r_learned(i, t):
        key = (round(min(1, t / 5.0), 3), round(ease((t - 5.2) / 2.5), 3))
        if key not in mcache:
            mcache.clear()
            mcache[key] = Image.fromarray(ma.frame(*key))
        im = blank()
        d = ImageDraw.Draw(im)
        kicker(d, 'What the robot learns')
        im.paste(mcache[key], ((W - 1760) // 2, 130))
        return im
    P.segment('learned', int(12 * FPS), r_learned, starts=[0.4])

    # ---- robot, new cup, learned motion
    c = Clip(C('ex_learned_8000', 8000), 1.0)
    n_rob = int(c.duration() * FPS)
    bd = badge('98 / 100', 'random new cups placed')
    sch = P.schedule('robot', [0.4])
    t_badge = sch[2][0]

    def r_robot(i, t):
        im = blank()
        d = ImageDraw.Draw(im)
        kicker(d, 'The robot: SO-101 arm, in simulation')
        fr = fit(mask_label(c.get(i)), 1040, 780)
        x0, y0 = 120, 108
        im.paste(fr, (x0, y0))
        # call out the camera inset (top right of the clip), outside the clip
        s = fr.width / 960
        xi, yi = x0 + int(952 * s), y0 + int(128 * s)
        d.line([xi + 8, yi, xi + 56, yi], fill=BLUE, width=3)
        d.ellipse([xi - 5, yi - 5, xi + 5, yi + 5], fill=BLUE)
        d.text((xi + 70, yi - 34), "the robot's only sensor:", font=F(28, 'SemiBold'), fill=BLUE)
        d.text((xi + 70, yi + 2), 'one fixed depth camera', font=F(28, 'SemiBold'), fill=BLUE)
        paste_alpha(im, bd, (1320, 470), ease((t - t_badge) / 0.5))
        return im
    P.segment('robot', n_rob + int(0.5 * FPS), r_robot, starts=[0.4])

    # ---- edited demonstrations
    items = [(C('ex_learned_8000', 8000), 'the real video', paths_for(('learned', 8000), 'original')),
             (C('ex_learned_8000_demo_edit_straight', 8000), 'edited: straight up, across, down',
              paths_for(('learned_edit_straight', 8000), 'straight')),
             (C('ex_learned_8000_demo_edit_fast_lower', 8000), 'edited: set down 3x faster',
              paths_for(('learned_edit_fast_lower', 8000), 'fast_lower'))]
    sp = 2.0
    ecl = [Clip(p, sp) for p, _, _ in items]
    n_ed = int(max(cc.duration() for cc in ecl) * FPS) + FPS
    gap = 40
    cw = (W - 4 * gap) // 3
    ch = int(cw * 0.75)
    plots = [fit(mini_plot(pl, (580, 200)), cw, 210) for _, _, pl in items]

    def r_edits(i, t):
        im = blank()
        d = ImageDraw.Draw(im)
        kicker(d, 'Change the demonstration, and the robot changes')
        for k, (cc, (_, lab, _), pl) in enumerate(zip(ecl, items, plots)):
            x = gap + k * (cw + gap)
            label_above(d, x, cw, 104, lab, FG if k == 0 else ORANGE, 27)
            fr = fit(mask_label(cc.get(i)), cw, ch)
            im.paste(fr, (x, 148))
            speed_tag(im, x + 10, 158, sp)
            im.paste(pl, (x + (cw - pl.width) // 2, 148 + ch + 6))
        d.text((gap, 148 + ch + 222), 'Same cup, same robot code; only the demonstration differs (the edits are made '
               'on the path extracted from the video).', font=F(22), fill=MUTED)
        return im
    P.segment('edits', n_ed, r_edits, starts=[0.4])

    # ---- three new skills: card with the three head-camera videos
    ego_thumb = {}
    for k, (ep, _) in EGO.items():
        r = iio.get_reader(ego_video(ep))
        f = {'pour': 110, 'lid': 120, 'slot': 150}[k]
        ego_thumb[k] = fit(recs[k].overlay(np.ascontiguousarray(r.get_data(f + recs[k].a_off)).copy(), f), 560, 420)
    NAMES = {'pour': ('Pouring', 'V2D episode 21'), 'lid': ('Lid off, lid on', 'V2D episode 2'),
             'slot': ('Slot assembly', 'V2D episode 24')}

    def r_three(i, t):
        im = blank()
        d = ImageDraw.Draw(im)
        text_c(d, W / 2, 110, 'Same recipe. Three new skills. One video each.', F(56, 'Bold'),
               tuple(int(c_ * ease(t / 0.5)) for c_ in FG))
        for k, key in enumerate(('pour', 'lid', 'slot')):
            x = 60 + k * (560 + 60)
            a_ = ease((t - 0.4 - 0.35 * k) / 0.5)
            card = Image.new('RGB', (560, 520), BG)
            cd = ImageDraw.Draw(card)
            card.paste(ego_thumb[key], (0, 0))
            text_c(cd, 280, 440, NAMES[key][0], F(34, 'Bold'), FG)
            text_c(cd, 280, 484, NAMES[key][1], F(24), MUTED)
            paste_alpha(im, card, (x, 260), a_)
        return im
    P.segment('three', int(4.8 * FPS), r_three, starts=[0.5])

    # ---- the three skills: head-camera video with reconstruction | robot
    RESULT = {'pour': ('100 / 100', 'scenes poured, nothing spilled'), 'lid': ('98 / 100', 'lids off and back on'),
              'slot': ('99 / 100', 'boards assembled')}
    KICK = {'pour': 'Pouring', 'lid': 'Lid off, lid on', 'slot': 'Slot assembly'}
    for key in ('pour', 'lid', 'slot'):
        ep, _ = EGO[key]
        rec = recs[key]
        target = 12.5
        rc_ = Clip(TASK[key], 1.0)
        s_rob = quarter(rc_.duration() / target)
        s_ego = quarter(rec.n / 20 / target)
        rob = Clip(TASK[key], s_rob)
        ego = EgoClip(ego_video(ep), rec, (930, 698), speed=s_ego)
        n_seg = max(int(rob.duration() * FPS), ego.n_frames()) + int(0.8 * FPS)
        bd = badge(*RESULT[key])
        sch = P.schedule(key, [0.4])
        t_b = sch[-1][0]

        def r_task(i, t, rob=rob, ego=ego, bd=bd, t_b=t_b, key=key, s_rob=s_rob, s_ego=s_ego, ep=ep):
            im = blank()
            d = ImageDraw.Draw(im)
            kicker(d, KICK[key])
            label_above(d, 20, 930, 104, 'learned from: one human video (V2D episode %s)' % ep[2:], MUTED)
            label_above(d, W - 20 - 930, 930, 104, 'the robot, on a new random scene', MUTED)
            e = ego.get(i)
            im.paste(e, (20, 146))
            speed_tag(im, 32, 156, s_ego)
            fr = fit(mask_label(rob.get(i)), 930, 698)
            xr = W - 20 - 930
            im.paste(fr, (xr, 146))
            speed_tag(im, xr + 12, 156, s_rob)
            paste_alpha(im, bd, (xr + 930 - bd.width - 16, 146 + 698 - bd.height - 16), ease((t - t_b) / 0.5))
            return im
        P.segment(key, n_seg, r_task, starts=[0.4])

    # ---- numbers
    def r_numbers(i, t):
        im = tiles(t, [('98/100', 'cup into basket\nlearned motion', ORANGE),
                       ('100/100', 'pouring\nnothing spilled', ORANGE),
                       ('98/100', 'lid off, lid on\n', ORANGE),
                       ('99/100', 'slot assembly\n', ORANGE)],
                   [0.5, 1.2, 1.9, 2.6], y0=200, h=290, title='Tested in numerical experiments')
        d = ImageDraw.Draw(im)
        a_ = ease((t - 3.4) / 0.6)
        if a_ > 0:
            col = tuple(int(BG[j] + (FG[j] - BG[j]) * a_) for j in range(3))
            mut = tuple(int(BG[j] + (MUTED[j] - BG[j]) * a_) for j in range(3))
            text_c(d, W / 2, 560, 'Every trial is random:', F(34, 'SemiBold'), col)
            chips = ['objects and their sizes', 'positions', 'mass', 'friction', 'camera calibration errors']
            f = F(29, 'Medium')
            ws = [d.textlength(cx, font=f) + 44 for cx in chips]
            x = (W - sum(ws) - 20 * (len(chips) - 1)) / 2
            for cx, w_ in zip(chips, ws):
                d.rounded_rectangle([x, 625, x + w_, 681], 28, outline=col, width=2)
                d.text((x + 22, 636), cx, font=f, fill=col)
                x += w_ + 20
            text_c(d, W / 2, 730, '100 trials per skill, in simulation (MuJoCo). The three new skills were scored '
                   'on fresh scenes never used in development.', F(26), mut)
        return im
    P.segment('numbers', int(10 * FPS), r_numbers, starts=[0.4])

    # ---- CPU and timing
    lat = json.load(open(os.path.join(HERE, 'results', 'latency.json')))['tasks']
    worst = max(v['control_step']['max_ms'] for v in lat.values())
    looks = [v['camera_look']['median_ms'] for v in lat.values()]
    plan = max(v['planning_pause']['max_ms'] for v in lat.values())
    share = [v['compute_over_sim_time'] for v in lat.values()]
    sch = P.schedule('cpu', [0.4])
    t2 = sch[1][0]

    def r_cpu(i, t):
        im = tiles(t, [('0.1 ms', 'typical control step\nworst %.1f ms of a 10 ms tick' % worst, BLUE),
                       ('~0.2 s', 'to look at the scene\nrange %.2f-%.2f s' % (min(looks) / 1000, max(looks) / 1000),
                        BLUE),
                       ('< %.0f s' % np.ceil(plan / 1000), 'to plan a move\nlongest %.2f s' % (plan / 1000), BLUE),
                       ('%d-%d %%' % (round(100 * min(share)), round(100 * max(share))),
                        'of the task time\nspent computing', BLUE)],
                   [t2 + 0.2, t2 + 4.2, t2 + 6.4, t2 + 7.8], y0=200, h=290, title='Robot side: an ordinary CPU')
        d = ImageDraw.Draw(im)
        a1 = ease((t - 0.6) / 0.5)
        if a1 > 0:
            text_c(d, W / 2, 560, 'No GPU on the robot side: perception, planning and control in one process.',
                   F(34, 'SemiBold'), tuple(int(BG[j] + (FG[j] - BG[j]) * a1) for j in range(3)))
        mut = tuple(int(BG[j] + (MUTED[j] - BG[j]) * a1) for j in range(3))
        for j, l in enumerate(['Measured in simulation on a 4-core 2.1 GHz cloud CPU (physics and image rendering '
                               'excluded), 100 Hz control loop.',
                               'Not yet measured: camera capture and servo-bus delays on the real arm.  The 3-D '
                               'reconstruction of the human video runs once, offline, on a GPU.']):
            text_c(d, W / 2, 640 + 40 * j, l, F(25), mut)
        return im
    P.segment('cpu', int(15 * FPS), r_cpu, starts=[0.4])

    # ---- roadmap
    P.segment('next', int(10 * FPS), lambda i, t: roadmap(t, [0.3, 0.6, 0.9, 1.2, 2.2, 4.2, 6.6]), starts=[0.4])

    # ---- under the hood: six live panels, each lit while its line is spoken
    ego11 = [crop_fit(rc.overlay(frames[min(nA - 1, f + rc.a_off)].copy(), f, trail_from=24, scale=2.0),
                      (0, 520, 2028, 520 + 909)) for f in range(rc.n)]

    class Ego11:
        def get(self, i):
            return ego11[int(i * 20 / FPS) % len(ego11)]
    conv = os.path.join(a.clips, 'conv7000', 'trial_7000.mp4')
    panels = [
        (Ego11(), panel_base('Video to 3-D', 'stereo depth, segmentation, 6-D pose, 42 hand joints',
                             'cup motion within 3 mm of motion capture')),
        (Static(vis_motion(os.path.join(HERE, 'demo_ep11.json'))),
         panel_base('A skill, not a recording', 'dynamical system, 25 basis functions',
                    "in the objects' frame: rescales to each scene")),
        (Static(vis_depth(a.look)), panel_base('Depth-only perception', 'point-cloud segmentation, geometric fits',
                                               'no markers, no training data')),
        (LoopFrames(TASK['slot'], 9.0, 18.5, 1.5, (0, 130, 960, 560)),
         panel_base('Millimetre assembly', 'a second look cancels calibration error',
                    'slot offset at most 1.1 mm in 99 / 100 fresh trials')),
        (LoopFrames(conv, 1.0, 12.5, 1.5, (0, 150, 960, 580)),
         panel_base('Moving targets', 'belt speed never given: measured within 2 mm/s',
                    '99 / 100 cups taken off the moving belt')),
        (Static(vis_latency(lat)), panel_base('100 Hz control on a CPU', 'encoder grasp checks, retries, compliance',
                                              '0.1 ms typical control step')),
    ]
    sch = P.schedule('tech', [0.3])
    rv = [sch[k + 1][0] - 0.1 for k in range(6)]

    def r_tech(i, t):
        act = max([k for k in range(6) if t >= rv[k]], default=-1)
        if t > sch[-1][1] + 0.4:
            act = -1
        return under_the_hood(panels, i, t, rv, act)
    P.segment('tech', 0, r_tech, starts=[0.3], pad=2.2)

    # ---- scale: counters
    import glob
    n_trials = sum(sum(1 for _ in open(f)) for f in glob.glob(os.path.join(HERE, 'results', '**', 'trials.jsonl'),
                                                             recursive=True))

    def r_scale(i, t):
        c = ease((t - 0.3) / 1.6)
        im = tiles(t, [(format(int(round(n_trials * c)), ','), 'randomised trials\nin simulation', ORANGE),
                       ('4', 'skills\n', ORANGE), ('1', 'video per skill\n', ORANGE),
                       ('0', 'GPUs on the robot\n', BLUE)],
                   [0.3, 2.3, 3.2, 4.4], y0=290, h=290, title='At scale')
        return im
    P.segment('scale', int(8.5 * FPS), r_scale, starts=[0.3])

    # ---- end card
    def r_end(i, t):
        im = blank()
        d = ImageDraw.Draw(im)
        a1, a2, a3 = ease((t - 0.2) / 0.6), ease((t - 1.0) / 0.6), ease((t - 1.8) / 0.6)
        text_c(d, W / 2, 330, 'One video. One skill.', F(104, 'Bold'), tuple(int(c_ * a1) for c_ in FG))
        text_c(d, W / 2, 470, 'Learned, not programmed.', F(56, 'SemiBold'), tuple(int(c_ * a2) for c_ in ORANGE))
        for j, l in enumerate(['Human demonstrations: NVIDIA V2D Challenge dataset (CC-BY-4.0)',
                               'Robot: SO-101 arm in MuJoCo simulation    Narration: synthetic voice (Kokoro-82M)']):
            text_c(d, W / 2, 700 + 40 * j, l, F(25), tuple(int(c_ * a3) for c_ in MUTED))
        return im
    P.segment('end', int(6 * FPS), r_end, starts=[0.5])

    P.finish(a.out, vid_only)


if __name__ == '__main__':
    main()
