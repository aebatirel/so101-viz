"""Pieces of the step-by-step explainer video (make_explainer.py): the 3-D reconstruction of the human video,
the check against motion capture, and the learned motion model. Output stays out of git.

The reconstruction is our challenge pipeline's output for public episode 11 (data/ep11_video_outputs.npz: cup 6-D
poses and 3-D hand joints, from the videos only). Drawing it over the video needs the head camera's motion and the
camera-a calibration, which come from the same pipeline run (poses.npz: world_T_cam; hands_refined.npz: Ka, Da,
T_rect_a, a_offset); pass that run's folder as `run_dir`.
"""
import io
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
# cup dimensions (m): rim radius, base radius, height (beige from demo_ep11.json; base radius approximate)
CUPS = {'beige_cup': (0.0495, 0.036, 0.174, (255, 190, 40)), 'blue_cup': (0.048, 0.036, 0.167, (40, 190, 255))}
HAND_COL = {'right': (255, 70, 200), 'left': (170, 120, 255)}


def fig_to_img(fig, dpi=100):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.read(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Recon:
    def __init__(self, run_dir, npz=os.path.join(HERE, 'data', 'ep11_video_outputs.npz')):
        z = np.load(npz)
        self.fps = float(z['fps'])
        self.T = {k: z[k] for k in CUPS}
        self.J = {'right': (z['right_joints'], z['right_valid']), 'left': (z['left_joints'], z['left_valid'])}
        h = np.load(os.path.join(run_dir, 'refs/perc2m/ep11/hands_refined.npz'))
        self.Ka, self.Da, self.M = h['Ka'], h['Da'], np.linalg.inv(h['T_rect_a'])
        self.a_off = int(h['a_offset'])
        self.WTC = np.load(os.path.join(run_dir, 'perc2m/ep11/poses.npz'))['world_T_cam']
        self.n = len(self.WTC)
        # gravity-aligned view frame: up = blue cup axis (pointing towards the camera), x = beige -> blue
        b0, c0 = self.T['blue_cup'][:5].mean(0), self.T['beige_cup'][:5].mean(0)
        up = b0[:3, 2] / np.linalg.norm(b0[:3, 2])
        up = up if (-b0[:3, 3]) @ up > 0 else -up
        x = (b0[:3, 3] - c0[:3, 3]) - ((b0[:3, 3] - c0[:3, 3]) @ up) * up
        x /= np.linalg.norm(x)
        self.R = np.stack([x, np.cross(up, x), up])                 # rows: view axes in world coordinates
        self.o = c0[:3, 3] - up * CUPS['beige_cup'][2] / 2          # beige cup base at rest = origin
        self.up = up

    # ---- drawing on the video ----
    def project(self, X, f):
        Xc = (np.linalg.inv(self.WTC[f]) @ np.c_[X, np.ones(len(X))].T).T[:, :3]
        Xa = (self.M @ np.c_[Xc, np.ones(len(Xc))].T).T[:, :3]
        uv, _ = cv2.projectPoints(Xa, np.zeros(3), np.zeros(3), self.Ka, self.Da)
        return uv[:, 0]

    def cup_rings(self, name, f, n=48):
        r_top, r_bot, h, _ = CUPS[name]
        T = self.T[name][f]
        ax = T[:3, 2] if T[:3, 2] @ self.up > 0 else -T[:3, 2]
        a = np.linspace(0, 2 * np.pi, n)
        u = T[:3, 0]
        v = np.cross(ax, u)
        rings = []
        for r, s in ((r_top, 0.5), (r_bot, -0.5)):
            rings.append(T[:3, 3] + s * h * ax + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v))
        return rings

    def overlay(self, img, f, trail_from=None, scale=1.0):
        th = max(2, int(round(4 * scale)))
        if trail_from is not None and f > trail_from:
            c = np.array([self.T['beige_cup'][k][:3, 3] for k in range(trail_from, f + 1)])
            uv = self.project(c, f).astype(np.int32)
            cv2.polylines(img, [uv], False, (255, 255, 255), th, cv2.LINE_AA)
        for name in CUPS:
            for ring in self.cup_rings(name, f):
                cv2.polylines(img, [self.project(ring, f).astype(np.int32)], True, CUPS[name][3], th, cv2.LINE_AA)
        for side, (J, ok) in self.J.items():
            if not ok[f]:
                continue
            uv = self.project(J[f], f).astype(int)
            for i, j in HAND:
                cv2.line(img, tuple(uv[i]), tuple(uv[j]), HAND_COL[side], th, cv2.LINE_AA)
            for p in uv:
                cv2.circle(img, tuple(p), th + 2, (255, 255, 255), -1, cv2.LINE_AA)
        return img

    # ---- 3-D view ----
    def view(self, X):
        return (np.asarray(X) - self.o) @ self.R.T

    def render3d(self, f, size=(640, 480), trail_from=None, elev=22, azim=-62):
        fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), facecolor='#111214')
        ax = fig.add_axes([0, 0, 1, 1], projection='3d', facecolor='#111214')
        ax.set_axis_off()
        # table disc
        a = np.linspace(0, 2 * np.pi, 60)
        mid = self.view(self.T['blue_cup'][0][:3, 3])[:2] / 2
        for rr in (0.12, 0.24):
            ax.plot(mid[0] + rr * np.cos(a), mid[1] + rr * np.sin(a), 0 * a, color='#4a4d55', lw=1)
        for name in CUPS:
            r_top, r_bot, h, col = CUPS[name]
            top, bot = self.cup_rings(name, f, 40)
            top, bot = self.view(top), self.view(bot)
            colf = np.array(col) / 255
            for k in range(0, 40, 2):
                ax.plot([top[k, 0], bot[k, 0]], [top[k, 1], bot[k, 1]], [top[k, 2], bot[k, 2]], color=colf, lw=0.8,
                        alpha=0.55)
            for ring in (top, bot):
                ax.plot(*np.r_[ring, ring[:1]].T, color=colf, lw=2)
        if trail_from is not None and f > trail_from:
            c = self.view(np.array([self.T['beige_cup'][k][:3, 3] for k in range(trail_from, f + 1)]))
            ax.plot(*c.T, color='white', lw=1.8)
        for side, (J, ok) in self.J.items():
            if not ok[f]:
                continue
            P = self.view(J[f])
            for i, j in HAND:
                ax.plot(*P[[i, j]].T, color=np.array(HAND_COL[side]) / 255, lw=2)
            ax.scatter(*P.T, color='white', s=6, depthshade=False)
        ax.set_xlim(-0.09, 0.27)
        ax.set_ylim(-0.18, 0.18)
        ax.set_zlim(0.0, 0.36)
        ax.set_box_aspect((1, 1, 1), zoom=1.25)
        ax.view_init(elev=elev, azim=azim)
        return fig_to_img(fig)


def fig_mocap_check(parquet, size=(1180, 470)):
    """Diagnostic only: the beige cup's height and its distance travelled, from the video vs motion capture."""
    import pandas as pd
    demo = json.load(open(os.path.join(HERE, 'demo_ep11.json')))
    H = demo['cup_height_m']
    P = np.array(demo['path_task_frame_over_H']['cup']) * H
    vid_h = P[:, 2] - P[:10, 2].mean()
    vid_d = np.linalg.norm(P[:, :2] - P[:10, :2].mean(0), axis=1)
    df = pd.read_parquet(parquet)
    m = np.stack([[o['pose'][:3] for o in objs if o['name'] == demo['pick_object']][0]
                  for objs in df['observation.objects']])
    mo_h = m[:, 2] - m[:10, 2].mean()
    mo_d = np.linalg.norm(m[:, :2] - m[:10, :2].mean(0), axis=1)
    t = np.arange(len(vid_h)) / demo['fps']
    tm = np.arange(len(mo_h)) / demo['fps']
    INK, INK2, GRID = '#efefef', '#9c9c9c', '#3a3c42'
    fig, axs = plt.subplots(1, 2, figsize=(size[0] / 100, size[1] / 100), facecolor='#111214')
    for ax, (yv, ym, lab) in zip(axs, ((vid_h, mo_h, 'height of the beige cup (cm)'),
                                       (vid_d, mo_d, 'horizontal distance from its start (cm)'))):
        ax.set_facecolor('#111214')
        ax.plot(tm, 100 * ym, color='#338ced', lw=2.4, label='motion capture (ground truth)')
        ax.plot(t, 100 * yv, color='#e76624', lw=2.4, ls=(0, (5, 2)), label='our pipeline, from the video only')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(GRID)
        ax.grid(True, color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=11)
        ax.set_xlabel('time (s)', color=INK2, fontsize=12)
        ax.set_title(lab, color=INK, fontsize=14, loc='left')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=13, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig_to_img(fig)


def fig_motion_model(size=(1180, 470)):
    """The learned motion model: the cup's path in the video (dots) and the fitted model (line)."""
    from sim.demo_motion import DemoMotion
    dm = DemoMotion(json.load(open(os.path.join(HERE, 'demo_ep11.json'))))
    s, prof = dm.demo_profile
    sg = np.linspace(0, 1, 300)
    fit = dm.profile(sg)[0]
    t, tg = s * dm.T, sg * dm.T
    INK, INK2, GRID = '#efefef', '#9c9c9c', '#3a3c42'
    fig, axs = plt.subplots(1, 2, figsize=(size[0] / 100, size[1] / 100), facecolor='#111214')
    for ax, k, sc, lab in ((axs[0], 2, 100, 'height of the cup (cm)'),
                           (axs[1], 0, 100, 'progress towards the container (%)')):
        ax.set_facecolor('#111214')
        ax.scatter(t, sc * prof[:, k], color='#efefef', s=18, zorder=3, label='cup in the video, frame by frame')
        ax.plot(tg, sc * fit[:, k], color='#e76624', lw=2.6, label='learned motion model (25 basis functions)')
        for s_ in ('top', 'right'):
            ax.spines[s_].set_visible(False)
        for s_ in ('left', 'bottom'):
            ax.spines[s_].set_color(GRID)
        ax.grid(True, color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=11)
        ax.set_xlabel('time from pick-up (s)', color=INK2, fontsize=12)
        ax.set_title(lab, color=INK, fontsize=14, loc='left')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=13, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig_to_img(fig)
