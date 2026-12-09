"""Calibrate the webcam from the arm itself: no clicks, no markers.

A recording (python -m home.auto --execute --record) knows, for every webcam frame, the angles the servos reported.
This fits the camera (where it is, where it looks, its focal length) and small zero errors of the shoulder, elbow
and wrist, so that the arm model drawn through the camera at those angles covers the real arm in the frames.
The arm is told apart from the scene by comparing each frame with the scene behind it (per pixel, the median of the
frames in which the arm is elsewhere); the blue bowl is left out of the comparison.

    python -m home.selfcal home_calib/runs/<time>            # fit and report; writes only selfcal_check.jpg there
    python -m home.selfcal home_calib/runs/<time> --save     # also update camera.json, joint_map.json, camera_ref.jpg

Caution, learnt the hard way: with one webcam looking forward and down at the arm, "the hand is higher" and "the
hand is further out" look almost the same in the image, so the shoulder/elbow/wrist zeros can come out wrong in a
way the outline match does not show (a fit that matched better raised the real grasp by 8 mm onto the rim's edge).
Save joint zeros only with an independent height check (the fingertip touching the table, say).

The table's scale is pinned by the 2 cm dashes drawn along the edges of the sheet of paper on the table (if they
are in view): measured through the fitted camera, they must come out 2 cm long. The check that the fit does not
use: how well the outlines match on frames left out of the fit.
"""
import argparse
import json
import os
import shutil
import time

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize

from .finder import bowl_colours_mask
from .rig import N_ARM, JointMap, arm_spec
from .vision import CamModel

FIT_JOINTS = (1, 2, 3)              # shoulder lift, elbow, wrist flex: their zeros are fitted (pan is the camera's)
DASH_CM = 2.0


def _rot(r):
    return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]


class Silhouette:
    """The arm model's outline through a camera given as (R, C, f), rendered at `scale` of the webcam size."""

    def __init__(self, size, scale=0.5):
        W, H = size
        self.W, self.H, self.s = int(W * scale), int(H * scale), scale
        self.full_h = H
        spec = arm_spec()
        spec.worldbody.add_camera(name='fit', pos=[0, 0, 1], xyaxes=[1, 0, 0, 0, 1, 0], fovy=45)
        spec.visual.global_.offwidth = max(W, 1280)
        spec.visual.global_.offheight = max(H, 960)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, self.H, self.W)
        self.cam_id = self.m.camera('fit').id
        table = self.m.geom('table').id
        self.arm_geoms = np.array([g for g in range(self.m.ngeom) if g != table and self.m.geom_group[g] < 3])

    def set_camera(self, R, C, f):
        Rm = np.c_[R[0], -R[1], -R[2]]                    # OpenCV camera axes -> MuJoCo camera axes (columns)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, Rm.flatten())
        self.m.cam_pos[self.cam_id] = C
        self.m.cam_quat[self.cam_id] = quat
        self.m.cam_fovy[self.cam_id] = np.degrees(2 * np.arctan(0.5 * self.full_h / f))

    def mask(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, camera='fit')
        self.r.enable_segmentation_rendering()
        seg = self.r.render()[..., 0]
        self.r.disable_segmentation_rendering()
        return np.isin(seg, self.arm_geoms).astype(np.float32)

    def close(self):
        self.r.close()


def q_at(rows, t):
    T = rows[:, 0]
    return np.array([np.interp(t, T, rows[:, k]) for k in range(1, rows.shape[1])])


def cam_params(cam):
    return cam.R.copy(), cam.center.copy(), float(cam.K[0, 0])


def apply(x, R0, C0, f0):
    R = _rot(x[:3]) @ R0
    return R, C0 + x[3:6], f0 * np.exp(x[6]), x[7:]


def make_cam(cam0, R, C, f, info=None):
    K = cam0.K.copy()
    K[0, 0] = K[1, 1] = f
    return CamModel(K=K, dist=np.zeros(5), R=R, t=-R @ C, size=tuple(cam0.size), info=info or {})


def with_offsets(q, dq):
    q = np.array(q, float)
    for k, j in enumerate(FIT_JOINTS):
        q[j] += dq[k]
    return q


# ------------------------------------------------------------------------------------------------ the scene
def load_frames(run_dir, idx, scale):
    out = []
    for i in idx:
        img = cv2.imread(os.path.join(run_dir, 'frames', f'{i:05d}.jpg'))
        out.append(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    return out


def background(run_dir, ft, meas, sil, latency, every=4, grow_px=40):
    """Per pixel, the median of the frames in which the arm (as the current calibration puts it, widened by
    grow_px) is not there. Returns the image and the count of frames that went into each pixel."""
    idx = np.arange(0, len(ft), every)
    imgs = load_frames(run_dir, idx, sil.s)
    k = np.ones((2 * int(grow_px * sil.s) + 1,) * 2, np.uint8)
    stack = np.full((len(idx), sil.H, sil.W, 3), np.nan, np.float32)
    for n, (i, img) in enumerate(zip(idx, imgs)):
        m = cv2.dilate(sil.mask(q_at(meas, ft[i] - latency)).astype(np.uint8), k) > 0
        s = img.astype(np.float32)
        s[m] = np.nan
        stack[n] = s
    bg = np.nan_to_num(np.nanmedian(stack, axis=0)).astype(np.uint8)
    # second pass: also leave out what differs from that first guess (the arm where the calibration misplaces
    # it, its shadow), so that they do not leak into the scene behind
    for n, img in enumerate(imgs):
        a = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
        b = cv2.cvtColor(cv2.GaussianBlur(bg, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
        changed = cv2.dilate((np.sqrt(((a - b) ** 2).sum(2)) > 12).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        stack[n][changed] = np.nan
    count = np.isfinite(stack[..., 0]).sum(0)
    bg2 = np.nanmedian(stack, axis=0)
    bg = np.where(np.isfinite(bg2), bg2, bg).astype(np.uint8)
    return bg, count


def foreground(img, bg, thresh=22.0, shadow=(0.3, 0.93), shadow_chroma=0.025):
    """Pixels that differ from the scene behind them (in Lab, after a light blur), minus the blue bowl and minus
    shadows: a shadow makes the table darker but keeps its colour (r:g:b), while the white arm and the black
    servos change the colour as well."""
    im = cv2.GaussianBlur(img, (0, 0), 1.0)
    bk = cv2.GaussianBlur(bg, (0, 0), 1.0)
    a = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(bk, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.sqrt(((a - b) ** 2).sum(2))
    fi, fb = im.astype(np.float32) + 1, bk.astype(np.float32) + 1
    si, sb = fi.sum(2), fb.sum(2)
    ratio = si / sb
    chroma = np.abs(fi / si[..., None] - fb / sb[..., None]).max(2)
    is_shadow = (ratio > shadow[0]) & (ratio < shadow[1]) & (chroma < shadow_chroma)
    f = ((d > thresh) & ~is_shadow).astype(np.uint8)
    f = cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    f = cv2.morphologyEx(f, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    blue = cv2.dilate(bowl_colours_mask(img).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # any bowl
    return f.astype(np.float32), blue


def pick_frames(ft, meas, latency, n=18, max_speed_deg=12.0, skip_s=0.0):
    """Frames where the arm is nearly still, spread over as many different poses as possible."""
    cand = []
    for i, t in enumerate(ft):
        ts = t - latency
        if ts < ft[0] + skip_s:
            continue
        v = np.abs(q_at(meas, ts + 0.05) - q_at(meas, ts - 0.05))[:N_ARM].max() / 0.1
        if np.degrees(v) < max_speed_deg:
            cand.append((i, np.degrees(q_at(meas, ts)[:N_ARM])))
    if not cand:
        return []
    chosen = [cand[0]]
    while len(chosen) < min(n, len(cand)):
        d = [min(np.abs(c[1] - h[1]).max() for h in chosen) for c in cand]
        k = int(np.argmax(d))
        if d[k] < 3.0:                                 # nothing new left
            break
        chosen.append(cand[k])
    return sorted(c[0] for c in chosen)


# ------------------------------------------------------------------------------------------------- the fit
class Problem:
    def __init__(self, run_dir, rec, cam, scale, latency, frames, bg, count, dashes=()):
        self.cam0, self.dashes = cam, list(dashes)
        self.sil = Silhouette(cam.size, scale)
        self.R0, self.C0, self.f0 = cam_params(cam)
        self.q, self.F, self.V = [], [], []
        ft, meas = np.array(rec['frames_t']), np.array(rec['meas'])
        bg_s = cv2.resize(bg, (self.sil.W, self.sil.H), interpolation=cv2.INTER_AREA)
        cnt_s = cv2.resize(count.astype(np.float32), (self.sil.W, self.sil.H), interpolation=cv2.INTER_NEAREST)
        self.sil.set_camera(self.R0, self.C0, self.f0)
        grow = np.ones((2 * int(60 * scale) + 1,) * 2, np.uint8)
        for img, i in zip(load_frames(run_dir, frames, scale), frames):
            q = q_at(meas, ft[i] - latency)
            f, blue = foreground(img, bg_s)
            roi = cv2.dilate(self.sil.mask(q).astype(np.uint8), grow) > 0
            self.q.append(q)
            self.F.append(cv2.GaussianBlur(f, (0, 0), 1.0))
            self.V.append((roi & (cnt_s >= 6) & ~blue).astype(np.float32))

    def ious(self, x, which=None):
        R, C, f, dq = apply(x, self.R0, self.C0, self.f0)
        self.sil.set_camera(R, C, f)
        out = []
        for k in (range(len(self.q)) if which is None else which):
            M = cv2.GaussianBlur(self.sil.mask(with_offsets(self.q[k], dq)), (0, 0), 1.0)
            V = self.V[k]
            out.append(float((np.minimum(M, self.F[k]) * V).sum() / max((np.maximum(M, self.F[k]) * V).sum(), 1.0)))
        return np.array(out)

    def dash_cm(self, x):
        R, C, f, _ = apply(x, self.R0, self.C0, self.f0)
        return float(np.median(dash_lengths_cm(make_cam(self.cam0, R, C, f), self.dashes)))

    def cost(self, x, which):
        prior = (x[7:] / np.radians(6)) ** 2                # joint zeros: a few degrees at most
        c = 1.0 - self.ious(x, which).mean() + 0.002 * prior.sum()
        if len(self.dashes) >= 3:                           # the table's scale: dashes 2 cm, to about 1 %
            c += 0.003 * ((self.dash_cm(x) / DASH_CM - 1) / 0.01) ** 2
        return c

    def fit(self, which, x0=None, iters=1500):
        x0 = np.zeros(7 + len(FIT_JOINTS)) if x0 is None else x0
        step = np.r_[[0.006] * 3, [0.008] * 3, 0.02, [np.radians(1.5)] * len(FIT_JOINTS)]
        sim = np.vstack([x0] + [x0 + np.eye(len(x0))[k] * step[k] for k in range(len(x0))])
        res = minimize(self.cost, x0, args=(which,), method='Nelder-Mead',
                       options=dict(initial_simplex=sim, maxiter=iters, maxfev=iters, xatol=1e-5, fatol=1e-5))
        return res.x


# ------------------------------------------------------------------------------------------------- checks
def find_dashes(img, arm_mask=None):
    """Dark short strokes on a bright background (the dashes along the paper's edges): their ends in pixels,
    placed where the brightness crosses half way between ink and paper."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = (g < 90).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    out = []
    for i in range(1, n):
        if not 60 < st[i, cv2.CC_STAT_AREA] < 1500:
            continue
        pts = np.argwhere(lab == i)[:, ::-1].astype(np.float32)
        c = pts.mean(0)
        if arm_mask is not None and arm_mask[int(c[1]), int(c[0])]:
            continue
        _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
        if s[0] < 2.2 * s[1]:
            continue
        ax = vt[0]
        pr = (pts - c) @ ax
        L = pr.max() - pr.min()
        ring = cv2.dilate((lab == i).astype(np.uint8), np.ones((15, 15), np.uint8)) - \
            cv2.dilate((lab == i).astype(np.uint8), np.ones((7, 7), np.uint8))
        paper = float(g[ring > 0].mean())
        if paper < 170:
            continue
        ink = float(np.percentile(g[lab == i], 20))
        half = (ink + paper) / 2
        ts = np.linspace(-L / 2 - 8, L / 2 + 8, 400)
        line = np.c_[c[0] + ts * ax[0], c[1] + ts * ax[1]].astype(np.float32)
        prof = cv2.remap(g, line[:, 0][None], line[:, 1][None], cv2.INTER_LINEAR)[0]
        inside = np.where(prof < half)[0]
        if len(inside) < 2:
            continue
        a, b = inside[0], inside[-1]
        out.append(np.array([line[a], line[b]]))
    return out


def dash_lengths_cm(cam, dashes):
    return np.array([np.linalg.norm(np.diff(cam.on_plane(e, 0.0), axis=0)) * 100 for e in dashes])


def check_image(run_dir, rec, frames, cams, offsets, latency, cols):
    ft, meas = np.array(rec['frames_t']), np.array(rec['meas'])
    tiles = []
    for i in frames[:: max(1, len(frames) // 6)][:6]:
        img = cv2.imread(os.path.join(run_dir, 'frames', f'{i:05d}.jpg'))
        q = q_at(meas, ft[i] - latency)
        box = []
        for cam, dq, col in zip(cams, offsets, cols):
            s = Silhouette(cam.size, 1.0)
            s.set_camera(*cam_params(cam))
            m = s.mask(with_offsets(q, dq))
            s.close()
            cnt, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cnt, -1, col, 2, cv2.LINE_AA)
            box.append(cv2.boundingRect(np.vstack(cnt)))
        x0 = max(0, min(b[0] for b in box) - 30)
        y0 = max(0, min(b[1] for b in box) - 30)
        x1 = max(b[0] + b[2] for b in box) + 30
        y1 = max(b[1] + b[3] for b in box) + 30
        crop = img[y0:y1, x0:x1]
        tiles.append(cv2.resize(crop, (400, int(400 * crop.shape[0] / crop.shape[1]))))
    H = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 2, cv2.BORDER_CONSTANT) for t in tiles]
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 2, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    return np.vstack(rows)


# ------------------------------------------------------------------------------------------------- driver
def calibrate(run_dir, latency=0.10, n_frames=18, verbose=print):
    """Fit and check. Returns a dict with the new camera, the joint offsets (deg) and the checks."""
    t_start = time.time()
    rec = json.load(open(os.path.join(run_dir, 'rec.json')))
    cam = CamModel.load(os.path.join(run_dir, 'camera.json'))
    ft, meas = np.array(rec['frames_t']), np.array(rec['meas'])
    sil = Silhouette(cam.size, 0.5)
    sil.set_camera(*cam_params(cam))
    bg, count = background(run_dir, ft, meas, sil, latency)
    sil.close()
    frames = pick_frames(ft, meas, latency, n=n_frames)
    if len(frames) < 6:
        raise RuntimeError(f'only {len(frames)} distinct still poses in this recording: too few to calibrate from')
    test = frames[1::3]
    train = [f for f in frames if f not in test]
    verbose(f'{len(frames)} still poses: fitting on {len(train)}, checking on {len(test)}')

    img0 = cv2.imread(os.path.join(run_dir, 'frames', '00000.jpg'))
    s = Silhouette(cam.size, 1.0)
    s.set_camera(*cam_params(cam))
    arm0 = cv2.dilate(s.mask(q_at(meas, ft[0] - latency)).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    s.close()
    dashes = find_dashes(img0, arm0)
    verbose(f'{len(dashes)} dashes of {DASH_CM:g} cm found on the paper' if len(dashes) >= 3 else
            'no dashes found: the table scale rests on the arm alone')

    x = None
    for scale in (0.25, 0.5):
        P = Problem(run_dir, rec, cam, scale, latency, frames, bg, count, dashes)
        tr = [frames.index(f) for f in train]
        te = [frames.index(f) for f in test]
        if x is None:
            before = (P.ious(np.zeros(7 + len(FIT_JOINTS)), tr).mean(), P.ious(np.zeros(7 + len(FIT_JOINTS)), te).mean())
        x = P.fit(tr, x0=x, iters=1200 if scale < 0.5 else 800)
        if scale == 0.5:
            before = (P.ious(np.zeros(7 + len(FIT_JOINTS)), tr).mean(), P.ious(np.zeros(7 + len(FIT_JOINTS)), te).mean())
            after = (P.ious(x, tr).mean(), P.ious(x, te).mean())
        P.sil.close()
    R, C, f, dq = apply(x, *cam_params(cam))
    new = make_cam(cam, R, C, f)

    L_old, L_new = dash_lengths_cm(cam, dashes), dash_lengths_cm(new, dashes)
    rep = dict(
        frames=dict(fit=len(train), check=len(test)),
        outline_match_fit=[round(before[0], 3), round(after[0], 3)],
        outline_match_check=[round(before[1], 3), round(after[1], 3)],
        joint_zero_deg={['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll'][j]:
                        round(float(np.degrees(d)), 2) for j, d in zip(FIT_JOINTS, dq)},
        camera_moved_cm=np.round((new.center - cam.center) * 100, 2).tolist(),
        camera_turned_deg=round(float(np.degrees(np.linalg.norm(x[:3]))), 2),
        focal_px=[round(cam.K[0, 0], 1), round(f, 1)],
        dashes=len(dashes),
        dash_cm_old=[round(float(np.median(L_old)), 3), round(float(L_old.std()), 3)] if len(dashes) else None,
        dash_cm_new=[round(float(np.median(L_new)), 3), round(float(L_new.std()), 3)] if len(dashes) else None,
        seconds=round(time.time() - t_start, 1))
    new.info = {'source': f'arm outline fit on {run_dir}', **rep}
    img = check_image(run_dir, rec, test, [cam, new], [np.zeros(len(FIT_JOINTS)), dq], latency,
                      [(0, 0, 255), (0, 220, 0)])
    cv2.putText(img, 'frames not used in the fit   red: before   green: after', (8, img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(run_dir, 'selfcal_check.jpg'), img)
    return dict(camera=new, joint_offsets_rad=dq, report=rep, ref_frame=img0, run_dir=run_dir)


def worth_saving(rep, min_gain=0.02):
    """Keep a fit only if it matches the arm better on the frames it did not see, and keeps the dashes 2 cm."""
    gain = rep['outline_match_check'][1] - rep['outline_match_check'][0]
    dash_ok = rep['dash_cm_new'] is None or abs(rep['dash_cm_new'][0] / DASH_CM - 1) < 0.03
    return gain >= min_gain and dash_ok, gain


def save(result, calib_dir):
    stamp = time.strftime('%Y%m%d_%H%M%S')
    for name in ('camera.json', 'joint_map.json', 'camera_ref.jpg'):
        p = os.path.join(calib_dir, name)
        if os.path.exists(p):
            os.makedirs(os.path.join(calib_dir, 'old'), exist_ok=True)
            shutil.copy(p, os.path.join(calib_dir, 'old', f'{stamp}_{name}'))
    result['camera'].save(os.path.join(calib_dir, 'camera.json'))
    cv2.imwrite(os.path.join(calib_dir, 'camera_ref.jpg'), result['ref_frame'])
    run_jm = os.path.join(result['run_dir'], 'joint_map.json')        # the map the angles were recorded with
    jm = JointMap.load(run_jm if os.path.exists(run_jm) else os.path.join(calib_dir, 'joint_map.json'))
    for k, j in enumerate(FIT_JOINTS):         # q_model = q_measured + d  <=>  zero_deg -= sign * d
        jm.zero_deg[j] = float(jm.zero_deg[j] - jm.sign[j] * np.degrees(result['joint_offsets_rad'][k]))
    jm.notes = {**jm.notes, 'zeros': f'shoulder/elbow/wrist zeros from the arm outline fit ({stamp})'}
    jm.save(os.path.join(calib_dir, 'joint_map.json'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir')
    ap.add_argument('--calib-dir', default='home_calib')
    ap.add_argument('--latency', type=float, default=0.10)
    ap.add_argument('--save', action='store_true')
    a = ap.parse_args()
    res = calibrate(a.run_dir, a.latency)
    print(json.dumps(res['report'], indent=1))
    print(f'check image: {os.path.join(a.run_dir, "selfcal_check.jpg")}')
    if a.save:
        save(res, a.calib_dir)
        print(f'saved to {a.calib_dir} (previous files in {a.calib_dir}/old)')
