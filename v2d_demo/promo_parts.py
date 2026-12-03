"""Pieces of the short narrated video (make_promo.py): our challenge pipeline's 3-D reconstruction drawn over a
public V2D head-camera video, for any episode the pipeline ran on.

Inputs, all produced from the episode's videos only (no motion capture):
  <run>/perc2m/ep<N>/poses.npz              world_T_cam and cam_T_<object> per frame (object 6-D poses)
  <run>/refs/perc2m/ep<N>/hands_refined.npz camera-a calibration (Ka, Da, T_rect_a), frame offset, 3-D hand joints
  <meshes>/<object>.glb                     our reconstructed object meshes (v2d-track3 meshes/library_v2)
"""
import os

import cv2
import numpy as np

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
HAND_COL = {'right': (255, 70, 200), 'left': (170, 120, 255)}
OBJ_COLS = [(255, 170, 40), (60, 200, 255)]           # moved object first, then the other one (RGB)


class EgoRecon:
    def __init__(self, run_dir, ep, objects, mesh_dir, n_pts=1500):
        """objects: names in draw order, the moved object first (it gets the orange colour and the path)."""
        p = np.load(os.path.join(run_dir, 'perc2m', ep, 'poses.npz'))
        h = np.load(os.path.join(run_dir, 'refs', 'perc2m', ep, 'hands_refined.npz'))
        self.WTC = p['world_T_cam']
        self.CTO = {o: p['cam_T_' + o] for o in objects}
        self.objects = list(objects)
        self.Ka, self.Da, self.M = h['Ka'], h['Da'], np.linalg.inv(h['T_rect_a'])
        self.a_off = int(h['a_offset'])
        self.J = {s: (h['joints_' + s], h['valid_' + s]) for s in ('right', 'left')}
        self.n = len(self.WTC)
        import trimesh
        rng = np.random.default_rng(0)
        self.V = {}
        for o in objects:
            v = np.asarray(trimesh.load(os.path.join(mesh_dir, o + '.glb'), force='mesh').vertices)
            self.V[o] = v[rng.choice(len(v), min(n_pts, len(v)), replace=False)]

    def _proj_cam(self, Xc):
        Xa = (self.M @ np.c_[Xc, np.ones(len(Xc))].T).T[:, :3]
        ok = Xa[:, 2] > 0.05
        uv, _ = cv2.projectPoints(Xa[ok], np.zeros(3), np.zeros(3), self.Ka, self.Da)
        return uv[:, 0]

    def project_world(self, X, f):
        Xc = (np.linalg.inv(self.WTC[f]) @ np.c_[X, np.ones(len(X))].T).T[:, :3]
        return self._proj_cam(Xc)

    def obj_cam(self, o, f, X=None):
        T = self.CTO[o][f]
        X = self.V[o] if X is None else X
        return (T[:3, :3] @ X.T).T + T[:3, 3]

    def overlay(self, img, f, trail_from=0, alpha=0.35):
        """Draw on a camera-a frame (img, RGB, full resolution): translucent object silhouettes with outlines, the
        moved object's path since trail_from, and both hands."""
        th = max(2, int(round(img.shape[1] / 500)))
        layer = img.copy()
        outlines = []
        for k, o in enumerate(self.objects):
            uv = self._proj_cam(self.obj_cam(o, f))
            if len(uv) < 3:
                continue
            hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(layer, hull, OBJ_COLS[k % 2], cv2.LINE_AA)
            outlines.append((hull, OBJ_COLS[k % 2]))
        img[:] = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)
        for hull, col in outlines:
            cv2.polylines(img, [hull], True, col, th, cv2.LINE_AA)
        if f > trail_from:
            o = self.objects[0]
            c = np.array([(self.WTC[k] @ np.r_[self.CTO[o][k][:3, 3], 1])[:3] for k in range(trail_from, f + 1)])
            uv = self.project_world(c, f).astype(np.int32)
            if len(uv) > 1:
                cv2.polylines(img, [uv], False, (255, 255, 255), th + 1, cv2.LINE_AA)
        for side, (J, ok) in self.J.items():
            if not ok[f]:
                continue
            uv = self.project_world(J[f], f).astype(int)
            if len(uv) < 21:
                continue
            for i, j in HAND:
                cv2.line(img, tuple(uv[i]), tuple(uv[j]), HAND_COL[side], th, cv2.LINE_AA)
            for q in uv:
                cv2.circle(img, tuple(q), th + 2, (255, 255, 255), -1, cv2.LINE_AA)
        return img


def ego_frames(video, rec, trail_from=0, every=1):
    """Yield (pose frame index, overlaid RGB frame) for a head-camera video: camera-a frame f + a_offset matches pose
    frame f."""
    import imageio.v2 as iio
    r = iio.get_reader(video)
    for k, img in enumerate(r):
        f = k - rec.a_off
        if f < 0:
            continue
        if f >= rec.n:
            break
        if f % every:
            continue
        yield f, rec.overlay(np.ascontiguousarray(img), f, trail_from)


class EgoClip:
    """Streams a head-camera video with the reconstruction drawn on it, at a playback speed, for output frames
    i = 0, 1, ... at out_fps; past the end it keeps returning the last frame. Frames come back resized to `size`."""
    def __init__(self, video, rec, size, speed=1.0, out_fps=30, src_fps=20, trail_from=0):
        import imageio.v2 as iio
        self.it = iter(iio.get_reader(video))
        self.rec, self.size, self.speed, self.ratio = rec, size, speed, src_fps / out_fps
        self.trail_from, self.k, self.img, self.f, self.cached = trail_from, -1, None, None, None

    def n_frames(self, out_fps=30, src_fps=20):
        return int(np.ceil(self.rec.n / (self.speed * self.ratio)))

    def get(self, i):
        from PIL import Image
        f = min(int(i * self.speed * self.ratio), self.rec.n - 1)
        if f == self.f:
            return self.cached
        want = f + self.rec.a_off
        while self.k < want:
            nxt = next(self.it, None)
            if nxt is None:
                break
            self.img, self.k = nxt, self.k + 1
        ov = self.rec.overlay(np.ascontiguousarray(self.img).copy(), f, self.trail_from)
        im = Image.fromarray(ov)
        s = min(self.size[0] / im.width, self.size[1] / im.height)
        self.cached = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        self.f = f
        return self.cached


class MotionAnim:
    """The learned motion model, drawn progressively: the cup's path in the video (dots, appearing in time order),
    then the fitted model (line). Dark theme, sized for a 1080p frame."""
    def __init__(self, demo_json, size=(1700, 640)):
        import json
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sim.demo_motion import DemoMotion
        dm = DemoMotion(json.load(open(demo_json)))
        s, prof = dm.demo_profile
        sg = np.linspace(0, 1, 400)
        fit = dm.profile(sg)[0]
        self.t, self.tg = s * dm.T, sg * dm.T
        INK, INK2, GRID, SURF = '#efefef', '#a0a4ac', '#33353b', '#0e0f11'
        self.fig, axs = plt.subplots(1, 2, figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=SURF)
        self.sc, self.ln = [], []
        for ax, k, lab in ((axs[0], 2, 'height of the cup (cm)'), (axs[1], 0, 'progress towards the container (%)')):
            y = 100 * prof[:, k]
            ax.set_facecolor(SURF)
            self.sc.append((ax.scatter([], [], color=INK, s=34, zorder=3, label='the cup in the video, frame by frame'),
                            np.c_[self.t, y]))
            l, = ax.plot([], [], color='#f5823a', lw=4, label='learned motion model')
            self.ln.append((l, self.tg, 100 * fit[:, k]))
            ax.set_xlim(-0.05 * dm.T, 1.05 * dm.T)
            lo, hi = min(y.min(), 100 * fit[:, k].min()), max(y.max(), 100 * fit[:, k].max())
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            for sp in ('left', 'bottom'):
                ax.spines[sp].set_color(GRID)
            ax.grid(True, color=GRID, lw=1)
            ax.tick_params(colors=INK2, labelsize=16)
            ax.set_xlabel('time from pick-up (s)', color=INK2, fontsize=18)
            ax.set_title(lab, color=INK, fontsize=22, loc='left', pad=14)
        h, l = axs[0].get_legend_handles_labels()
        self.fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=19, labelcolor=INK)
        self.fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=4)

    def frame(self, a_dots, a_line):
        """a_dots, a_line in [0, 1]: fraction of the video time shown as dots / of the model line drawn."""
        T = self.t[-1]
        for sc, P in self.sc:
            sc.set_offsets(P[P[:, 0] <= a_dots * T + 1e-9] if a_dots > 0 else np.zeros((0, 2)))
        for l, x, y in self.ln:
            k = x <= a_line * x[-1] + 1e-9
            l.set_data(x[k], y[k])
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
