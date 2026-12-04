"""Seeing the object with a plain webcam (no depth).

The webcam is calibrated to the robot (step 3), so every pixel is a known ray in the robot frame. An object of a
known height standing on the table is found by colour, and its position is fitted so that the outline of an
upright cylinder or box of that height, drawn through the calibrated camera, matches the coloured blob.
"""
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize


@dataclass
class CamModel:
    K: np.ndarray            # 3x3 intrinsics
    dist: np.ndarray         # OpenCV distortion (k1, k2, p1, p2, k3)
    R: np.ndarray            # robot -> camera rotation: x_cam = R x_robot + t (OpenCV camera: x right, y down, z ahead)
    t: np.ndarray
    size: tuple              # (width, height) in pixels
    info: dict = None

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        uv, _ = cv2.projectPoints(P, cv2.Rodrigues(self.R)[0], self.t, self.K, self.dist)
        return uv.reshape(-1, 2)

    def rays(self, uv):
        und = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        d = np.c_[und, np.ones(len(und))] @ self.R            # rows: R^T [x, y, 1]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def on_plane(self, uv, z):
        """Points where the pixels' rays meet the horizontal plane at height z."""
        d = self.rays(uv)
        C = self.center
        s = (z - C[2]) / d[:, 2]
        return C + s[:, None] * d

    def save(self, path):
        json.dump(dict(K=self.K.tolist(), dist=np.ravel(self.dist).tolist(), R=self.R.tolist(), t=self.t.tolist(),
                       size=list(self.size), info=self.info or {}), open(path, 'w'), indent=1)

    @classmethod
    def load(cls, path):
        j = json.load(open(path))
        return cls(np.array(j['K']), np.array(j['dist']), np.array(j['R']), np.array(j['t']), tuple(j['size']),
                   j.get('info', {}))


def load_lens(path):
    """Intrinsics from step 2 (or None)."""
    if path and os.path.exists(path):
        j = json.load(open(path))
        return np.array(j['K']), np.array(j['dist']), tuple(j['size'])
    return None


# ------------------------------------------------------------------------------------------------------- colour
@dataclass
class Colour:
    hue: float               # OpenCV hue, 0..180
    hue_tol: float
    s_min: float
    v_min: float

    @classmethod
    def from_patch(cls, bgr, uv, r=5):
        """Colour model from the pixels around a click on the object."""
        x, y = int(round(uv[0])), int(round(uv[1]))
        hsv = cv2.cvtColor(bgr[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
        hsv = hsv.astype(float)
        a = hsv[:, 0] * np.pi / 90                              # circular mean of the hue
        hue = (np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180
        s, v = np.median(hsv[:, 1]), np.median(hsv[:, 2])
        # the shaded sides of the object are darker but keep their hue and saturation: a low value floor
        return cls(hue=float(hue), hue_tol=12.0, s_min=float(max(60, 0.45 * s)), v_min=float(max(25, 0.15 * v)))

    def mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        dh = np.abs(hsv[..., 0].astype(np.int16) - int(round(self.hue)))
        dh = np.minimum(dh, 180 - dh)
        m = (dh <= self.hue_tol) & (hsv[..., 1] >= self.s_min) & (hsv[..., 2] >= self.v_min)
        m = m.astype(np.uint8) * 255
        k = np.ones((3, 3), np.uint8)
        return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


# --------------------------------------------------------------------------------------------------- the object
@dataclass
class ObjectSpec:
    shape: str               # 'cylinder' (cups, cans, jars) or 'box' (blocks)
    height: float            # metres, measured by you
    width: float = None      # diameter or the narrow side, metres (None: fitted from the image)
    length: float = None     # box only: the long side
    colour: Colour = None
    name: str = 'object'

    def save(self, path):
        d = dict(self.__dict__)
        d['colour'] = self.colour.__dict__ if self.colour else None
        json.dump(d, open(path, 'w'), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        d['colour'] = Colour(**d['colour']) if d.get('colour') else None
        return cls(**d)


def footprint(shape, p):
    """Footprint polygon on the table. cylinder p = (x, y, r); box p = (x, y, yaw, a, b) with a, b half sides."""
    if shape == 'cylinder':
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        return np.c_[p[0] + p[2] * np.cos(a), p[1] + p[2] * np.sin(a)]
    c, s = np.cos(p[2]), np.sin(p[2])
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [p[3], p[4]]
    return corners @ np.array([[c, s], [-s, c]]) + p[:2]


def outline(cam, shape, p, h, z0):
    """Image outline (convex hull) of the upright prism with footprint p, from z0 to z0 + h."""
    F = footprint(shape, p)
    P = np.vstack([np.c_[F, np.full(len(F), z0)], np.c_[F, np.full(len(F), z0 + h)]])
    return cv2.convexHull(cam.project(P).astype(np.float32)).reshape(-1, 2)


def detect(bgr, cam, obj, table_z=0.0, reach=(0.09, 0.33), min_area=150):
    """Find the object: largest blob of its colour whose ray at half height lands inside the arm's reach, then fit
    the prism's outline to it. Returns None or a dict with the centre (robot frame), size and fit quality."""
    m = obj.colour.mask(bgr)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        p = cam.on_plane(cent[i][None], table_z + obj.height / 2)[0]
        r = np.hypot(p[0], p[1])
        if not (reach[0] <= r <= reach[1] + 0.05 and p[0] > -0.05):
            continue
        if best is None or stats[i, cv2.CC_STAT_AREA] > stats[best, cv2.CC_STAT_AREA]:
            best = i
    if best is None:
        return None
    blob = (lab == best).astype(np.float32)
    x0, y0, w, h = stats[best, :4]
    pad = 40
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(m.shape[1], x0 + w + pad), min(m.shape[0], y0 + h + pad)
    crop = blob[Y0:Y1, X0:X1]
    c0 = cam.on_plane(cent[best][None], table_z + obj.height / 2)[0][:2]

    def render(p):
        poly = outline(cam, obj.shape, p, obj.height, table_z) - [X0, Y0]
        img = np.zeros_like(crop)
        cv2.fillConvexPoly(img, np.round(poly * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
        return img

    def unpack(x):
        if obj.shape == 'cylinder':
            r = obj.width / 2 if obj.width else x[2]
            return np.r_[x[:2], r]
        a = obj.length / 2 if obj.length else x[3]
        b = obj.width / 2 if obj.width else x[4]
        return np.r_[x[:3], a, b]

    def cost(x):
        p = unpack(x)
        if np.any(p[2 if obj.shape == 'cylinder' else 3:] < 0.005) or np.any(p[2 if obj.shape == 'cylinder' else 3:] > 0.06):
            return 2.0
        r = render(p)
        return 1.0 - np.minimum(r, crop).sum() / max(np.maximum(r, crop).sum(), 1e-6)

    starts = ([np.r_[c0, 0.02]] if obj.shape == 'cylinder'
              else [np.r_[c0, y, 0.02, 0.02] for y in (0.0, np.pi / 6, np.pi / 3)])
    res = None
    for x0_ in starts:
        step = np.r_[0.006, 0.006, 0.006] if obj.shape == 'cylinder' else np.r_[0.006, 0.006, 0.3, 0.006, 0.006]
        sim = np.vstack([x0_] + [x0_ + np.eye(len(x0_))[k] * step[k] for k in range(len(x0_))])
        r_ = minimize(cost, x0_, method='Nelder-Mead',
                      options=dict(initial_simplex=sim, xatol=2e-4, fatol=1e-4, maxiter=600))
        if res is None or r_.fun < res.fun:
            res = r_
    p = unpack(res.x)
    out = dict(center=p[:2].copy(), iou=float(1 - res.fun), area_px=int(stats[best, cv2.CC_STAT_AREA]),
               blob_center_px=cent[best].tolist(), params=p.tolist(), shape=obj.shape, height=obj.height,
               table_z=table_z)
    if obj.shape == 'cylinder':
        out.update(width=2 * p[2], yaw=0.0, length=2 * p[2])
    else:
        a, b, yaw = p[3], p[4], p[2]
        if a < b:                                             # yaw = direction of the long side
            a, b, yaw = b, a, yaw + np.pi / 2
        out.update(width=2 * b, length=2 * a, yaw=float((yaw + np.pi / 2) % np.pi - np.pi / 2))
    out['outline_px'] = outline(cam, obj.shape, p, obj.height, table_z).tolist()
    return out


def draw_detection(img, det, cam, colour=(0, 255, 0)):
    vis = img.copy()
    if det is None:
        cv2.putText(vis, 'object not found', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return vis
    cv2.polylines(vis, [np.round(np.array(det['outline_px'])).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
    c = cam.project(np.r_[det['center'], det['table_z']])[0]
    cv2.drawMarker(vis, (int(c[0]), int(c[1])), colour, cv2.MARKER_CROSS, 16, 2)
    txt = (f"x {det['center'][0] * 100:.1f} cm  y {det['center'][1] * 100:.1f} cm  width {det['width'] * 100:.1f} cm"
           f"  fit {det['iou']:.2f}")
    cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    return vis


def draw_axes(img, cam, length=0.1):
    """The robot frame drawn on the table: x red (forward), y green (left), and 5 cm rings around the base."""
    vis = img.copy()
    o = cam.project([[0, 0, 0], [length, 0, 0], [0, length, 0]]).astype(int)
    cv2.arrowedLine(vis, tuple(o[0]), tuple(o[1]), (0, 0, 255), 2)
    cv2.arrowedLine(vis, tuple(o[0]), tuple(o[2]), (0, 255, 0), 2)
    a = np.linspace(-np.pi / 2, np.pi / 2, 60)
    for r in (0.1, 0.15, 0.2, 0.25, 0.3):
        uv = cam.project(np.c_[r * np.cos(a), r * np.sin(a), np.zeros_like(a)]).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
