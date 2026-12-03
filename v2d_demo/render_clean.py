#!/usr/bin/env python3
"""Clean source clips for re-editing the short video (make_promo.py) in another style.

Re-runs the same seeded trials as the clips in the video. The trials are deterministic: each re-run gives the same
result and metrics as its batch run. For each trial it writes, with no labels, timer or inset burned in:
  <name>/view.mp4       the scene camera, 1920 x 1080, 30 fps
  <name>/cam_rgb.mp4    the robot's fixed camera ('cam'), live, 1280 x 960
  <name>/cam_depth.mp4  the same camera's depth, live, 640 x 480, colourised (turbo, near = blue, 0.35-0.85 m)
  <name>/looks/look_NN_t<time>.png  each camera look the robot took, with its detections drawn (no text)
  <name>/looks.json     time and the text lines the inset showed for each look (to re-typeset)
  <name>/result.json    the trial result (success, metrics)
The robot's own perception still uses its noisy 640 x 480 camera model; the live feeds here are clean renders of the
same camera, for display only.

Usage: MUJOCO_GL=egl python render_clean.py --out <dir> [--only cup_learned_8000 pour_16000 ...]
"""
import argparse
import json
import os

import cv2
import imageio.v2 as iio
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = {
    'cup_learned_8000': dict(task='static', seed=8000, kw=dict(carry='learned')),
    'cup_edit_straight_8000': dict(task='static', seed=8000, kw=dict(carry='learned'),
                                   demo='demos_edited/demo_edit_straight.json'),
    'cup_edit_fast_lower_8000': dict(task='static', seed=8000, kw=dict(carry='learned'),
                                     demo='demos_edited/demo_edit_fast_lower.json'),
    'conveyor_7000': dict(task='conveyor', seed=7000, kw={}),
    'pour_16000': dict(task='pour', seed=16000, kw={}),
    'lid_15100': dict(task='lid', seed=15100, kw={}),
    'slot_17000': dict(task='slot', seed=17000, kw={}),
}
D_NEAR, D_FAR = 0.35, 0.85


def _turbo():
    import matplotlib
    return (matplotlib.colormaps['turbo'](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def writer(path, fps):
    return iio.get_writer(path, fps=fps, codec='libx264', quality=None, pixelformat='yuv420p', macro_block_size=8,
                          ffmpeg_params=['-crf', '18', '-preset', 'medium'])


class CleanRecorder:
    def __init__(self, out_dir, fps=30):
        self.dir, self.fps = out_dir, fps
        self.size = (960, 720)              # read by the tasks' inset code (not used here)
        self.inset, self.caption, self.looks = None, '', []
        os.makedirs(os.path.join(out_dir, 'looks'), exist_ok=True)
        self.lut = _turbo()

    def begin(self, m, d, rb):
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, 1920)
        m.vis.global_.offheight = max(m.vis.global_.offheight, 1080)
        self.m, self.d, self.rb = m, d, rb
        self.rv = mujoco.Renderer(m, 1080, 1920)
        self.rc = mujoco.Renderer(m, 960, 1280)
        self.rd = mujoco.Renderer(m, 480, 640)
        self.rd.enable_depth_rendering()
        self.w = {k: writer(os.path.join(self.dir, k + '.mp4'), self.fps) for k in ('view', 'cam_rgb', 'cam_depth')}
        self.next_t, self.last = 0.0, None

    def _frames(self):
        self.rv.update_scene(self.d, camera='view')
        self.rc.update_scene(self.d, camera='cam')
        self.rd.update_scene(self.d, camera='cam')
        dep = self.rd.render()
        k = (np.clip((dep - D_NEAR) / (D_FAR - D_NEAR), 0, 1) * 255).astype(np.uint8)
        return dict(view=self.rv.render().copy(), cam_rgb=self.rc.render().copy(), cam_depth=self.lut[k])

    def hook(self, rb):
        if rb.t + 1e-9 < self.next_t:
            return
        self.next_t += 1.0 / self.fps
        self.last = self._frames()
        for k, fr in self.last.items():
            self.w[k].append_data(fr)

    def save_look(self, img, texts=()):
        k = len(self.looks)
        t = float(self.rb.t)
        iio.imwrite(os.path.join(self.dir, 'looks', 'look_%02d_t%05.2f.png' % (k, t)), img)
        self.looks.append(dict(index=k, t=round(t, 3), texts=list(texts)))

    def camera_frame(self, rgb, det, cam, cam_pos, cam_R):
        """pick_place / conveyor: the cup detection (rim ring and handle direction), without text."""
        img = np.ascontiguousarray(rgb).copy()
        texts = ['no cup found']
        if det is not None:
            c, r, h = det['center'], det['radius'], det['height']
            ring = np.array([[c[0] + r * np.cos(a), c[1] + r * np.sin(a), h] for a in np.linspace(0, 2 * np.pi, 60)])
            cv2.polylines(img, [cam.project(ring, cam_pos, cam_R).astype(np.int32)], True, (0, 255, 0), 2,
                          cv2.LINE_AA)
            if det['handle_az'] is not None:
                a = det['handle_az']
                p = cam.project(np.array([[c[0], c[1], h / 2], [c[0] + (r + 0.03) * np.cos(a),
                                                                c[1] + (r + 0.03) * np.sin(a), h / 2]]),
                                cam_pos, cam_R).astype(int)
                cv2.arrowedLine(img, tuple(p[0]), tuple(p[1]), (255, 60, 60), 2, cv2.LINE_AA, tipLength=0.3)
            texts = ['cup d=%.1f cm h=%.1f cm' % (2 * r * 100, h * 100)]
        self.save_look(img, texts)

    def end(self, result):
        if self.last is not None:
            for _ in range(self.fps):
                for k, fr in self.last.items():
                    self.w[k].append_data(fr)
        for w in self.w.values():
            w.close()
        json.dump(self.looks, open(os.path.join(self.dir, 'looks.json'), 'w'), indent=1)
        keep = {k: v for k, v in result.items() if isinstance(v, (bool, int, float, str, type(None)))}
        json.dump(keep, open(os.path.join(self.dir, 'result.json'), 'w'), indent=1)


def clean_draw_inset(recorder, cam, rgb, polys=(), texts=()):
    """Replacement for tasks_common.draw_inset: the detections drawn on the camera image, no text."""
    if recorder is None:
        return
    from sim.tasks_common import CAM_NOMINAL, RCAL
    img = np.ascontiguousarray(rgb).copy()
    for pts, col, closed in polys:
        uv = cam.project(np.asarray(pts), CAM_NOMINAL['pos'], RCAL).astype(np.int32)
        cv2.polylines(img, [uv], closed, col, 2, cv2.LINE_AA)
    recorder.save_look(img, texts)


def run(name, out):
    from sim import lid, pour, slot, tasks_common
    from sim.pick_place import load_demo, run_trial
    for mod in (tasks_common, pour, lid, slot):
        mod.draw_inset = clean_draw_inset
    job = JOBS[name]
    rec = CleanRecorder(os.path.join(out, name))
    kw = dict(job['kw'])
    if job.get('demo'):
        kw['demo'] = load_demo(os.path.join(HERE, job['demo']))
    if job['task'] == 'static':
        r = run_trial(job['seed'], recorder=rec, **kw)
    elif job['task'] == 'conveyor':
        from sim.conveyor import run_conveyor_trial
        r = run_conveyor_trial(job['seed'], recorder=rec, **kw)
    else:
        mod = dict(pour=pour, lid=lid, slot=slot)[job['task']]
        r = getattr(mod, 'run_%s_trial' % job['task'])(job['seed'], recorder=rec, **kw)
    print(name, 'success' if r['success'] else 'FAIL %s' % r.get('failure'), len(rec.looks), 'looks', flush=True)
    return name, bool(r['success'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    names = a.only or list(JOBS)
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            p.starmap(run, [(n, a.out) for n in names])
    else:
        for n in names:
            run(n, a.out)


if __name__ == '__main__':
    main()
