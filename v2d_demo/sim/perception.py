"""Cup detection from one fixed RGB-D camera at a known (calibrated) pose.

The detector uses only the rendered depth image, the camera intrinsics and the calibrated camera pose. It never reads
the simulator's object state. Calibration error and depth noise are injected by the caller.
"""
import mujoco
import numpy as np


class Camera:
    def __init__(self, model, name, width=640, height=480):
        self.m, self.name, self.W, self.H = model, name, width, height
        self.cid = model.camera(name).id
        self.f = 0.5 * height / np.tan(np.radians(model.cam_fovy[self.cid]) / 2)
        self.r = mujoco.Renderer(model, height, width)

    def render(self, data, depth_sigma=0.0015, dropout=0.02, rng=None):
        """RGB image and a noisy metric depth image (0 = no return)."""
        self.r.disable_depth_rendering()
        self.r.update_scene(data, camera=self.name)
        rgb = self.r.render().copy()
        self.r.enable_depth_rendering()
        self.r.update_scene(data, camera=self.name)
        depth = self.r.render().copy()
        self.r.disable_depth_rendering()
        if rng is not None:
            depth = depth + rng.normal(0, depth_sigma, depth.shape) * (depth / 0.5) ** 2
            depth[rng.random(depth.shape) < dropout] = 0.0
        return rgb, depth

    def backproject(self, depth, cam_pos, cam_R, stride=1):
        """Depth image -> world points, using the CALIBRATED camera pose (cam_R columns = camera axes in world;
        MuJoCo camera: x right, y up, looking along -z)."""
        v, u = np.mgrid[0:self.H:stride, 0:self.W:stride]
        z = depth[::stride, ::stride]
        ok = z > 0.05
        u, v, z = u[ok] + 0.5, v[ok] + 0.5, z[ok]
        pc = np.stack([(u - self.W / 2) * z / self.f, -(v - self.H / 2) * z / self.f, -z], 1)
        return pc @ np.asarray(cam_R).T + np.asarray(cam_pos)

    def project(self, P, cam_pos, cam_R):
        pc = (np.atleast_2d(P) - cam_pos) @ np.asarray(cam_R)
        z = -pc[:, 2]
        return np.stack([self.W / 2 + self.f * pc[:, 0] / z, self.H / 2 - self.f * pc[:, 1] / z], 1)


def fit_circle(xy):
    """Algebraic (Kasa) circle fit."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c[:2], np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0))


def ransac_circle(xy, rng, n_iter=200, tol=0.002, r_range=(0.012, 0.04)):
    best, best_in = None, None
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
    if best is None:
        return None
    c, r = fit_circle(xy[best_in])
    return c, r, best_in


def table_heights(points, rng, n_iter=100, tol=0.002):
    """Fit the table plane (RANSAC) and return each point's height above it. Heights measured against the
    observed table do not depend on a small error in the camera's calibrated pose."""
    T = points[np.abs(points[:, 2]) < 0.012]
    if len(T) < 100:
        return points[:, 2].copy()
    best, best_n = None, -1
    for _ in range(n_iter):
        a, b, c = T[rng.choice(len(T), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        k = (np.abs((T - a) @ n) < tol).sum()
        if k > best_n:
            best, best_n = (a, n), k
    a, n = best
    inl = T[np.abs((T - a) @ n) < tol]
    c0 = inl.mean(0)
    n = np.linalg.svd(inl - c0, full_matrices=False)[2][2]
    n = n if n[2] > 0 else -n
    return (points - c0) @ n


def detect_cup(points, roi, rng, min_h=0.008):
    """Find one upright cup on the table in `roi` = (x0, x1, y0, y1).

    Returns centre (x, y), outer radius, rim height above the observed table, handle azimuth (rad, or None if no
    handle points are visible) and the number of points used; None if nothing is found.
    """
    x0, x1, y0, y1 = roi
    P = points[(points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1)].copy()
    P[:, 2] = table_heights(P, rng)
    table_z = 0.0
    P = P[(P[:, 2] > table_z + min_h) & (P[:, 2] < table_z + 0.25)]
    if len(P) < 80:
        return None
    med = np.median(P[:, :2], 0)                              # one object: keep points near the median
    P = P[np.linalg.norm(P[:, :2] - med, axis=1) < 0.07]
    top = np.percentile(P[:, 2], 97)
    band = P[P[:, 2] > top - 0.010]
    if len(band) < 20:
        return None
    fit = ransac_circle(band[:, :2], rng)
    if fit is None:
        return None
    c, r, _ = fit
    h = top - table_z
    rad = np.linalg.norm(P[:, :2] - c, axis=1)
    mid = (P[:, 2] > table_z + 0.15 * h) & (P[:, 2] < table_z + 0.9 * h)
    hp = P[mid & (rad > r + 0.005) & (rad < r + 0.04)]
    handle = None
    if len(hp) >= 15:
        d = (hp[:, :2] - c).mean(0)
        handle = float(np.arctan2(d[1], d[0]))
    return dict(center=c, radius=float(r), height=float(h), handle_az=handle, n_points=int(len(P)),
                n_handle_points=int(len(hp)))
