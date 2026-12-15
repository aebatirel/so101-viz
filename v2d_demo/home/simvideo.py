"""MP4 video of a simulated run (lid_sim, plate_side_sim, pour_sim, cup_sim with --video DIR), for watching what a
skill does.

The recorder only looks: after every physics step (SimRig.on_step) it keeps a copy of the true state (qpos) every
1/FPS s of simulated time, with the program's current segment (the executor's run name), its last message and a few
true numbers (live). Nothing is rendered while the program runs, and the program never sees the recorder, so the
physics and the timing are those of a run without --video (the same seed gives the same result). When the trial is
scored, finish(r) renders the kept states into DIR/<name>_<seed>_<outcome>.mp4:
  - the main view: a free camera at a fixed 3/4 view of the arm and the table (VIEW, or VIEWS[skill]); the cup's
    destination drawn on the table as a green disc 15 mm across its radius (the success tolerance);
  - the simulated owner's webcam (rendered without its sensor noise) as an inset, top right;
  - captions: skill, seed, options, the current segment and program message, a line of true numbers (live), sim
    time, a segment timeline;
  - real time at FPS frames a second, then a verdict card for 2 s (SUCCESS, or FAIL with its label and numbers).
The kept states, the compiled model (.mjb) and the trial's result go to DIR/data/, so a video can be made again with
another view or layout without running the trial again:

    python -m home.simvideo DIR/data/cup_owner_pot_17100_success [--out x.mp4] [--default-view] [--azimuth 120 ...]

The MP4 is written by piping raw frames to ffmpeg (libx264, yuv420p, crf 23: QuickTime plays it).
"""
import argparse
import json
import os
import subprocess

import cv2
import mujoco
import numpy as np

FPS = 25
W, H = 1280, 720
IW, IH = 400, 225                     # the webcam inset (the webcam is 16:9 too)
FFMPEG = '/opt/homebrew/bin/ffmpeg' if os.path.exists('/opt/homebrew/bin/ffmpeg') else 'ffmpeg'
VERDICT_S = 2.0
WHITE, GREY, YELLOW, CYAN = (255, 255, 255), (200, 200, 200), (255, 230, 110), (140, 225, 255)       # RGB
GREEN, RED = (90, 235, 110), (255, 90, 90)
# the main view (MuJoCo free camera): from the front right, looking back at the base over the workspace; the plate's
# scene reaches further out (the plate 30-35 cm out to the right, the rack to 50 cm): from the front left, along the
# slots; the pour from the right, across the cup's tilt
VIEW = dict(lookat=(0.15, 0.0, 0.15), distance=0.70, azimuth=160.0, elevation=-35.0)
VIEWS = dict(plate=dict(lookat=(0.25, -0.08, 0.10), distance=0.75, azimuth=200.0, elevation=-30.0),   # along the slots
             pour=dict(azimuth=115.0))                                                       # across the tilt

TITLES = dict(cup='CUP: pick the cup up and put it down elsewhere', pour='POUR: from the small cup into another cup',
              pour_pot='POUR: rice from the small cup into the pot', plate='PLATE: stand the plate in the dish rack',
              lid='LID: put the lid on the pot')
# the verdict's numbers: (key in the trial's result, label, format)
NUMBERS = dict(
    cup=[('off_dest_mm', 'off target', '{:.1f} mm'), ('cup_tilt_deg', 'cup tilt', '{:.1f} deg'),
         ('pot_moved_mm', 'pot moved', '{:.1f} mm'), ('spilled_frac', 'grains out', '{:.0%}'),
         ('cup_err_mm', 'webcam error on the cup', '{:.1f} mm')],
    pour=[('poured_frac', 'poured', '{:.0%}'), ('spilled_frac', 'spilled', '{:.0%}'),
          ('left_frac', 'left in the cup', '{:.0%}'), ('target_shift_mm', 'target moved', '{:.1f} mm'),
          ('target_tilt_deg', 'target tilt', '{:.1f} deg'), ('cup_back_err_mm', 'cup back, off where it stood',
                                                             '{:.1f} mm'),
          ('cup_tilt_deg', 'cup tilt', '{:.1f} deg'), ('cup_err_mm', 'webcam error on the cup', '{:.1f} mm')],
    plate=[('plate_tilt_from_vertical_deg', 'tilt from vertical', '{:.1f} deg'),
           ('plate_low_over_floor_mm', 'lowest point over the rack floor', '{:.1f} mm'),
           ('across_mm', 'across the slot, off its line', '{:+.1f} mm'),
           ('along_from_near_mm', 'along the slot, from its near end', '{:.1f} mm'),
           ('plate_err_mm', 'webcam error on the plate', '{:.1f} mm')],
    lid=[('seat_offset_mm', 'off centre', '{:.1f} mm'), ('seat_tilt_deg', 'lid tilt', '{:.1f} deg'),
         ('seat_dz_mm', 'height over the rim', '{:+.1f} mm'), ('pot_moved_mm', 'pot moved', '{:.1f} mm'),
         ('pot_err_mm', 'webcam error on the pot', '{:.1f} mm')])


class Recorder:
    def __init__(self, rig, out_dir, name, skill, seed, options='', seg=None, live=None, view=None, title=None):
        """name: the file name's start (e.g. cup_owner_pot); skill: a NUMBERS key; options: a caption line;
        seg(): the program's current segment; live(rig): a short line of true numbers (read only)."""
        self.rig, self.m = rig, rig.m
        self.out_dir, self.name, self.skill, self.seed = out_dir, name, skill, seed
        self.title = title or TITLES.get(skill, skill)
        self.options, self.seg, self.live = options, seg or (lambda: ''), live
        self.view = dict(VIEW, **VIEWS.get(skill, {}), **(view or {}))
        self.T, self.Q, self.S, self.M, self.L = [], [], [], [], []
        self.msg = ''
        self.t0 = self.next = rig.d.time
        self._sample(rig)
        rig.on_step.append(self._sample)

    def _sample(self, rg):
        if rg.d.time >= self.next - 1e-9:
            self.next += 1.0 / FPS
            self.T.append(rg.d.time - self.t0)
            self.Q.append(rg.d.qpos.copy())
            self.S.append(self.seg() or '')
            self.M.append(self.msg)
            self.L.append(self.live(rg) if self.live else '')

    def say(self, *a):
        """The program's say(): its last message becomes a caption (the program prints nothing else here)."""
        s = ' '.join(str(x) for x in a).strip()
        if s:
            self.msg = s.splitlines()[0][:110]

    def finish(self, r):
        """Render the video (after the trial is scored: r is its result). Never raises: a failed video is reported,
        not a failed trial."""
        try:
            if self._sample in self.rig.on_step:
                self.rig.on_step.remove(self._sample)
            outcome = 'success' if r.get('success') else str(r.get('failure') or 'fail')
            base = f'{self.name}_{self.seed}_{outcome}'
            data = os.path.join(self.out_dir, 'data')
            os.makedirs(data, exist_ok=True)
            stem = os.path.join(data, base)
            meta = dict(skill=self.skill, seed=self.seed, title=self.title, options=self.options, view=self.view,
                        name=self.name)
            np.savez_compressed(stem + '.npz', T=np.array(self.T), Q=np.array(self.Q), S=np.array(self.S),
                                M=np.array(self.M), L=np.array(self.L))
            mujoco.mj_saveModel(self.m, stem + '.mjb', None)
            json.dump(dict(meta=meta, result=r), open(stem + '.json', 'w'), indent=1,
                      default=lambda o: np.asarray(o).tolist())
            path = os.path.join(self.out_dir, base + '.mp4')
            render(self.m, np.array(self.T), np.array(self.Q), self.S, self.M, self.L, meta, r, path)
            r['video'] = path
            print('video:', path, flush=True)
        except Exception as e:                       # the trial's result stands without its video
            import traceback
            traceback.print_exc()
            r['video_error'] = f'{type(e).__name__}: {e}'


# ------------------------------------------------------------------------------------------------ drawing
def text(img, s, org, colour=WHITE, scale=0.6, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, th, cv2.LINE_AA)


def text_w(s, scale, th=1):
    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0][0]


def free_camera(view):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = view['lookat']
    c.distance, c.azimuth, c.elevation = view['distance'], view['azimuth'], view['elevation']
    return c


def segment_spans(T, S):
    """[(name, t_start, t_end)] for each stretch of one segment name."""
    spans = []
    for t, s in zip(T, S):
        if spans and spans[-1][0] == s:
            spans[-1][2] = t
        else:
            spans.append([s, t, t])
    for i in range(len(spans) - 1):
        spans[i][2] = spans[i + 1][1]
    return spans


SEG_COLOURS = [(70, 110, 160), (150, 100, 60), (70, 140, 90), (140, 80, 140), (150, 140, 60), (60, 130, 140)]


def timeline(f, T, spans, t):
    """A bar along the bottom: the segments in turn, the current time marked."""
    x0, x1, y0, y1 = 16, W - 16, H - 40, H - 26
    t_end = max(T[-1], 1e-6)
    X = lambda tt: int(x0 + (x1 - x0) * tt / t_end)
    for k, (name, a, b) in enumerate(spans):
        col = (60, 60, 60) if not name else SEG_COLOURS[k % len(SEG_COLOURS)]
        cv2.rectangle(f, (X(a), y0), (max(X(b) - 1, X(a)), y1), col, -1)
        if a <= t < b or (k == len(spans) - 1 and t >= a):
            cv2.rectangle(f, (X(a), y0), (max(X(b) - 1, X(a)), y1), WHITE, 1)
        if X(b) - X(a) > text_w(name, 0.4) + 6:
            text(f, name, (X(a) + 3, y1 - 3), WHITE, 0.4, 1)
    cv2.line(f, (X(t), y0 - 4), (X(t), y1 + 4), WHITE, 2)


def shade(f, x0, y0, x1, y1, a=0.5):
    f[y0:y1, x0:x1] = (f[y0:y1, x0:x1] * (1 - a)).astype(np.uint8)


def fit(s, scale, width, th=1):
    """s cut to fit width pixels."""
    while s and text_w(s, scale, th) > width:
        s = s[:-4] + '...'
    return s


def caption(f, meta, seg, msg, live, t):
    """Top left: the skill, seed and options, the segment, the program's message, the true numbers; bottom left: the
    sim time."""
    room = W - IW - 60
    msg = fit(f'program: {msg}', 0.5, room) if msg else ''
    live = fit(live, 0.5, room)
    sub = fit(f'seed {meta["seed"]}   {meta["options"]}   (MuJoCo simulation, not the real arm)', 0.5, room)
    w = max(text_w(meta['title'], 0.75, 2), text_w(sub, 0.5), text_w(msg, 0.5), text_w(live, 0.5), 400)
    shade(f, 0, 0, min(w + 28, W - IW - 24), 146, 0.45)
    text(f, meta['title'], (14, 28), WHITE, 0.75, 2)
    text(f, sub, (14, 52), GREY, 0.5, 1)
    text(f, f'segment: {seg or "look and plan"}', (14, 88), YELLOW, 0.85, 2)
    if msg:
        text(f, msg, (14, 114), WHITE, 0.5, 1)
    if live:
        text(f, live, (14, 137), CYAN, 0.5, 1)
    text(f, f'sim time {t:5.2f} s', (14, H - 52), WHITE, 0.6, 1)


INSET_XY = (W - IW - 12, 12)                       # top right (the arm rises in the middle)


def marks_for(meta, r):
    """Marks on the table in the main view only (the webcam inset never shows them): [(xy, radius m, rgba, legend)].
    The cup's destination, as wide as the success tolerance (15 mm)."""
    if meta['skill'] == 'cup' and r.get('dest') is not None:
        return [(r['dest'], 0.015, (0.2, 0.9, 0.3, 0.45), 'green disc: where the cup is to go (15 mm: success)')]
    return []


def scene(r_main, r_cam, d, cam, marks=()):
    """The main view with the webcam inset (no captions)."""
    r_main.update_scene(d, camera=cam)
    scn = r_main.scene
    for xy, rad, rgba, _ in marks:
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([rad, 0.0004, 0]),
                                np.array([xy[0], xy[1], 0.0006]), np.eye(3).ravel(), np.asarray(rgba, np.float32))
            scn.ngeom += 1
    f = np.ascontiguousarray(r_main.render())
    r_cam.update_scene(d, camera='webcam')
    x0, y0 = INSET_XY
    f[y0:y0 + IH, x0:x0 + IW] = r_cam.render()
    cv2.rectangle(f, (x0 - 1, y0 - 1), (x0 + IW, y0 + IH), WHITE, 1)
    return f


def captions(f, meta, T, spans, i, S, M, L, marks=()):
    x0, y0 = INSET_XY
    text(f, "owner's webcam (simulated): what the program sees", (x0, y0 + IH + 16), WHITE, 0.45, 1)
    for k, mk in enumerate(marks):
        text(f, mk[3], (14, H - 78 - 22 * k), (150, 240, 160), 0.5, 1)
    caption(f, meta, str(S[i]), str(M[i]), str(L[i]), float(T[i]))
    timeline(f, T, spans, float(T[i]))
    return f


def verdict_lines(meta, r):
    """The verdict card's headline, its colour, its sub-line and its numbers."""
    skill = meta['skill']
    if r.get('success'):
        head, col, sub = 'SUCCESS', GREEN, ''
    else:
        head, col, sub = 'FAIL', RED, str(r.get('failure'))
    prog = r.get('program') or {}
    ex = prog.get('execution') or {}
    nums = []
    for key, label, fmt in NUMBERS.get(skill, []):
        v = r.get(key)
        if v is None or (key == 'pot_moved_mm' and skill == 'cup' and not r.get('with_pot')) or \
                (key == 'spilled_frac' and skill == 'cup' and not r.get('rice')):
            continue
        if key.startswith('target_') and r.get('into') == 'pot':
            label = label.replace('target', 'pot')
        nums.append(f'{label}: {fmt.format(v)}')
    if ex.get('reason'):
        nums.append(f'the program stopped: {ex["reason"]}')
    if (prog.get('plan') or {}).get('reason') and not r.get('success'):
        nums.append(f'plan: {prog["plan"]["reason"]}')
    if r.get('error'):
        nums.append(str(r['error']))
    return head, col, sub, nums


def wrap(s, scale, width, th=1):
    """s in lines of at most width pixels (at word breaks)."""
    lines, cur = [], ''
    for w in s.split():
        if cur and text_w(cur + ' ' + w, scale, th) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + ' ' + w).strip()
    return lines + ([cur] if cur else [])


def verdict_card(last, meta, r):
    """last: the last frame of the scene (without its captions), dimmed under the verdict."""
    f = (last.astype(np.float32) * 0.25).astype(np.uint8)
    head, col, sub, nums = verdict_lines(meta, r)
    text(f, f'{meta["title"]}   seed {meta["seed"]}', (60, 90), WHITE, 0.75, 2)
    text(f, meta['options'], (60, 122), GREY, 0.55, 1)
    text(f, head, (60, 240), col, 3.0, 6)
    y = 240
    if sub:
        text(f, sub, (60 + text_w(head, 3.0, 6) + 40, 240), col, 1.4, 3)
    y += 70
    for s in nums:
        for k, ln in enumerate(wrap(s, 0.75, W - 120, 2)[:3]):
            text(f, ln if k == 0 else '    ' + ln, (60, y), WHITE, 0.75, 2)
            y += 36
        y += 4
    return f


def render(m, T, Q, S, M, L, meta, r, path, view=None, fps=FPS):
    """The video, from the kept states (see the module docstring)."""
    view = dict(VIEW, **(view or meta.get('view') or {}))
    d = mujoco.MjData(m)
    r_main, r_cam = mujoco.Renderer(m, H, W), mujoco.Renderer(m, IH, IW)
    cam = free_camera(view)
    spans = segment_spans(T, S)
    marks = marks_for(meta, r)
    proc = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                             f'{W}x{H}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                             '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path],
                            stdin=subprocess.PIPE)
    last = None
    try:
        for i in range(len(T)):
            d.qpos[:] = Q[i]
            mujoco.mj_forward(m, d)
            f = scene(r_main, r_cam, d, cam, marks)
            last = f.copy()
            proc.stdin.write(captions(f, meta, T, spans, i, S, M, L, marks).tobytes())
        if last is not None:
            card = verdict_card(last, meta, r).tobytes()
            for _ in range(int(round(VERDICT_S * fps))):
                proc.stdin.write(card)
    finally:
        proc.stdin.close()
        proc.wait()
        r_main.close()
        r_cam.close()
    if proc.returncode:
        raise RuntimeError(f'ffmpeg failed ({proc.returncode}) on {path}')
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stem', help='DIR/data/<name>_<seed>_<outcome> (its .npz, .mjb and .json)')
    ap.add_argument('--out', default=None, help='the MP4 (default: DIR/<name>_<seed>_<outcome>.mp4)')
    for k in ('azimuth', 'elevation', 'distance'):
        ap.add_argument(f'--{k}', type=float, default=None)
    ap.add_argument('--lookat', default=None, help='x,y,z (m)')
    ap.add_argument('--default-view', action='store_true', help="this module's view for the skill, not the one kept")
    a = ap.parse_args()
    stem = a.stem[:-4] if a.stem.endswith(('.npz', '.mjb')) else a.stem[:-5] if a.stem.endswith('.json') else a.stem
    m = mujoco.MjModel.from_binary_path(stem + '.mjb')
    z = np.load(stem + '.npz')
    j = json.load(open(stem + '.json'))
    view = dict(VIEW, **VIEWS.get(j['meta']['skill'], {})) if a.default_view else dict(VIEW, **j['meta'].get('view', {}))
    for k in ('azimuth', 'elevation', 'distance'):
        if getattr(a, k) is not None:
            view[k] = getattr(a, k)
    if a.lookat:
        view['lookat'] = [float(x) for x in a.lookat.split(',')]
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(stem)), os.path.basename(stem) + '.mp4')
    j['meta']['view'] = view
    render(m, z['T'], z['Q'], z['S'], z['M'], z['L'], j['meta'], j['result'], out, view)
    print('wrote', out)


if __name__ == '__main__':
    main()
