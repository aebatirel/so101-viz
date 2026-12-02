"""Shared pieces of the three manipulation tasks added in December 2026 (pouring, lid off / lid on, slot assembly):
depth segmentation into objects, simple shape fits, the trial set-up and the camera inset for the videos.

Everything here works on the rendered depth image and the calibrated camera pose only; no simulator object state.
"""
import json
import os

import cv2
import mujoco
import numpy as np
from scipy import ndimage

from .control import Robot
from .perception import Camera, fit_circle, table_heights
from .pick_place import CAM_NOMINAL, CAL_ERR, HOME, cam_R

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RCAL = cam_R(CAM_NOMINAL['pos'], CAM_NOMINAL['target'])


def load_skill(name):
    return json.load(open(os.path.join(HERE, f'skill_{name}.json')))


def true_camera(rng, cal_err=None):
    """The camera's true pose differs from the calibrated one by the residual calibration error."""
    cal_err = cal_err or CAL_ERR
    return (tuple(CAM_NOMINAL['pos'] + rng.normal(0, cal_err['pos_mm'] / 1000, 3)),
            tuple(CAM_NOMINAL['target'] + rng.normal(0, cal_err['target_mm'] / 1000, 3)))


def start_sim(model, recorder=None):
    d = mujoco.MjData(model)
    d.qpos[:6] = HOME
    d.ctrl[:6] = HOME
    mujoco.mj_forward(model, d)
    rb = Robot(model, d)
    if recorder:
        rb.hooks.append(recorder.hook)
        recorder.begin(model, d, rb)
    return d, rb, Camera(model, 'cam')


def look(cam, d, rng, roi, min_h=0.006):
    """Render, back-project with the calibrated pose, crop to roi = (x0, x1, y0, y1) and return the points above
    the observed table plane (z replaced by the height above the table), plus the RGB image."""
    rgb, depth = cam.render(d, rng=rng)
    P = cam.backproject(depth, CAM_NOMINAL['pos'], RCAL)
    x0, x1, y0, y1 = roi
    P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)].copy()
    P[:, 2] = table_heights(P, rng)
    return rgb, P[(P[:, 2] > min_h) & (P[:, 2] < 0.3)]


def clusters(P, cell=0.004, min_pts=80, gap_cells=1):
    """Split points into objects: connected occupied cells of an xy grid (8-connected, small gaps closed).
    Returns a list of point arrays, largest first."""
    if len(P) == 0:
        return []
    ij = np.floor(P[:, :2] / cell).astype(int)
    lo = ij.min(0)
    ij -= lo
    occ = np.zeros(ij.max(0) + 1, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    if gap_cells:
        occ = ndimage.binary_closing(occ, np.ones((2 * gap_cells + 1,) * 2), border_value=0) | occ
    lab, n = ndimage.label(occ, np.ones((3, 3)))
    k = lab[ij[:, 0], ij[:, 1]]
    out = [P[k == i] for i in range(1, n + 1)]
    out = [c for c in out if len(c) >= min_pts]
    return sorted(out, key=len, reverse=True)


def ransac_circle(xy, rng, r_range, n_iter=300, tol=0.002):
    best, best_in = None, None
    if len(xy) < 3:
        return None
    for _ in range(n_iter):
        s = xy[rng.choice(len(xy), 3, replace=False)]
        try:
            c, r = fit_circle(s)
        except np.linalg.LinAlgError:
            continue
        if not r_range[0] < r < r_range[1]:
            continue
        inl = np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (c, r), inl
    if best is None or best_in.sum() < 12:
        return None
    c, r = fit_circle(xy[best_in])
    return c, r, best_in


def rim(P, rng, r_range, band=0.006):
    """Open container seen from above: circle through the top band of its points (the rim)."""
    top = np.percentile(P[:, 2], 98)
    B = P[P[:, 2] > top - band]
    fit = ransac_circle(B[:, :2], rng, r_range)
    if fit is None:
        return None
    c, r, inl = fit
    # the fitted circle runs along the middle of the wall; the outer radius is the edge of the top band
    outer = float(np.percentile(np.linalg.norm(B[:, :2] - c, axis=1), 95))
    return dict(center=c, radius=float(r), outer=outer, height=float(top), n=int(inl.sum()))


def top_disc(P, band=0.004):
    """A flat top face (knob, board edge...): its points, centroid and height."""
    top = np.percentile(P[:, 2], 98)
    F = P[P[:, 2] > top - band]
    return F, F[:, :2].mean(0), float(top)


def principal_axis(xy):
    """Unit direction of the largest spread of 2-D points, and the spread along / across it (5-95 %)."""
    c = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - c, full_matrices=False)
    a = vt[0]
    u, v = (xy - c) @ a, (xy - c) @ vt[1]
    return a, c, (np.percentile(u, 2), np.percentile(u, 98)), (np.percentile(v, 5), np.percentile(v, 95))


def draw_inset(recorder, cam, rgb, polys=(), texts=()):
    """Camera image for the video inset: polylines (k x 3 world points, BGR colour, closed) and text lines."""
    if recorder is None:
        return
    img = np.ascontiguousarray(rgb)
    for pts, col, closed in polys:
        uv = cam.project(np.asarray(pts), CAM_NOMINAL['pos'], RCAL).astype(np.int32)
        cv2.polylines(img, [uv], closed, col, 2)
    cv2.putText(img, 'fixed RGB-D camera', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for i, t in enumerate(texts):
        cv2.putText(img, t, (10, 52 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    recorder.inset = cv2.resize(img, (recorder.size[0] // 3, recorder.size[1] // 3))


def circle_pts(c, r, z, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)]


def wilson(k, n, z=1.96):
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(centre - half, 4), round(centre + half, 4)]
