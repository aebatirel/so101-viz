"""Seeing the pot and the lid with the calibrated webcam (lid.py).

The pot: a pale coloured pot reads mostly white to the webcam (its lit inside is white too), so the pot is the bright
blob (white or its own colour) that holds most of its colour. A model of it is fitted to that blob: the body (a
cylinder, the rim's circle at its measured height over the foot's on the table) and its two handles (discs flush with
the rim, opposite each other, at a fitted angle). The lid: the other bright blob, with a dome fitted (a flange of the
lid's diameter, a dome rising to its measured height, the knob on top). Until 2026-12-13 the lid was a flat-topped
disc of its full height: in the simulation, with the true camera, that put the lid's centre 10-14 mm towards the webcam
on 5 domed lids of 8 (the cylinder's top edge has nothing to match on a dome, so the fit slides it down the picture).
The arm at rest is left out of both (its silhouette from the joint angles and the camera model).

Two webcam regimes: on automatic exposure over a dark cloth the picture is lifted to mid-grey and pale things clip to
white; on the fixed exposure of home_calib/uvc.json the cloth is near black and the white lid reads pale lavender, the
pot green. "Pale" (well above the table's own brightness, weakly coloured) covers both. Colours and "pale" are tested
on the picture with the light taken out (finder.normalised, lightnorm.py: the lid's lavender cast removed, white at
about 230 of 255), so that a dimmer or warmer room or a drifting white balance does not change what is found
(home/test_lighting.py). Every function takes an optional white_bgr (a known white's colour in this picture).
"""
import cv2
import numpy as np
from scipy.optimize import minimize

from .finder import colour_mask, normalised

MIN_PX = 1500
DOME_P = 3.0             # the lid's dome: (r/a)^p + (z/h)^p = 1 (2: an ellipse; 3: steep at the flange, flat on top)
DOME_INSET = 0.004       # the dome's base this much inside the flange's edge
FLANGE_T = 0.002         # the flange's thickness


def pale(img, margin=35.0, max_s=75, white_bgr=None):
    """Light, weakly coloured pixels well above the table's own level (the median brightness: the table fills most of
    the picture): a white thing however the exposure and white balance render it (tested on the normalised
    picture)."""
    _, hsv, lev = normalised(img, white_bgr)
    floor = max(50.0, lev['v'] + margin)
    return (hsv[..., 2] > floor) & (hsv[..., 1] < max_s)


def white_mask(img, white_bgr=None):
    return (colour_mask(img, 'white', white_bgr) > 0) | pale(img, white_bgr=white_bgr)


def bright_mask(img, colour, white_bgr=None):
    """White or pale, or the given colour (a pale object reads white where lit)."""
    return white_mask(img, white_bgr) | (colour_mask(img, colour, white_bgr) > 0)


def blobs(mask, min_px=MIN_PX):
    """Connected blobs (holes filled), largest first: [(mask uint8, area)]."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_px:
            continue
        m = (lab == i).astype(np.uint8)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        f = np.zeros_like(m)
        cv2.drawContours(f, cnt, -1, 1, -1)
        out.append((f, int(f.sum())))
    out.sort(key=lambda x: -x[1])
    return out


def circle_px(cam, c, r, z, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return cam.project(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)])


def pot_polys(cam, pot, c, phi):
    """Image polygons of the pot model: the body's outline and the two handles."""
    body = cv2.convexHull(np.vstack([circle_px(cam, c, pot.R, pot.height),
                                     circle_px(cam, c, pot.R * 0.92, 0.0)]).astype(np.float32)).reshape(-1, 2)
    out = [body]
    reach = (pot.handle_span or 0.0) / 2 - pot.R
    if reach > 0.003:
        rh = reach / 2 + 0.004
        for s in (1, -1):
            hc = np.asarray(c) + s * (pot.R + reach / 2) * np.array([np.cos(phi), np.sin(phi)])
            out.append(circle_px(cam, hc, rh, pot.height - 0.004, 24).astype(np.float32))
    return out


def render(shape, polys, off=(0, 0)):
    m = np.zeros(shape, np.float32)
    for p in polys:
        cv2.fillConvexPoly(m, np.round((np.asarray(p) - off) * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
    return m


def fit_model(blob, keep, polys_fn, x0, step):
    """Nelder-Mead fit of a model's image (polys_fn(x)) to a blob (IoU over the pixels in keep)."""
    ys, xs = np.nonzero(blob)
    pad = 60
    X0, Y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    X1, Y1 = min(blob.shape[1], xs.max() + pad), min(blob.shape[0], ys.max() + pad)
    b = blob[Y0:Y1, X0:X1].astype(np.float32)
    kp = keep[Y0:Y1, X0:X1].astype(np.float32)
    b *= kp

    def cost(x):
        r = render(b.shape, polys_fn(x), (X0, Y0)) * kp
        return 1.0 - np.minimum(r, b).sum() / max(np.maximum(r, b).sum(), 1e-6)
    x0 = np.asarray(x0, float)
    sim = np.vstack([x0] + [x0 + np.eye(len(x0))[k] * step[k] for k in range(len(x0))])
    res = minimize(cost, x0, method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=2e-4, fatol=1e-4,
                                                                maxiter=900))
    r = render(b.shape, polys_fn(res.x), (X0, Y0))
    visible = float((r * kp).sum() / max(r.sum(), 1e-6))
    return res.x, float(1 - res.fun), visible


def find_pot(img, cam, pot, ignore=None, reach=0.40, white_bgr=None):
    """The pot: the bright blob with the most of the pot's colour, within reach. Returns None or dict(center, phi
    (the handles' direction, rad), iou, visible, outline_px (list of polygons), mask (uint8, the fitted model))."""
    keep = np.ones(img.shape[:2], bool) if ignore is None else ignore == 0
    col = colour_mask(img, pot.colour, white_bgr) > 0
    best = None
    for m, area in blobs(bright_mask(img, pot.colour, white_bgr) & keep):
        green = int((col & cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(bool)).sum())
        ys, xs = np.nonzero(m)
        p = cam.on_plane(np.array([[xs.mean(), ys.mean()]]), pot.height / 2)[0]
        if np.hypot(p[0], p[1]) > reach or green < 300:
            continue
        if best is None or green > best[0]:
            best = (green, m, p)
    if best is None:
        return None
    _, m, p = best
    phi0 = np.pi / 2 + np.arctan2(p[1], p[0])                # the handles to the left and right, seen from the robot
    x, iou, vis = fit_model(m, keep, lambda x: pot_polys(cam, pot, x[:2], x[2]), np.r_[p[:2], phi0],
                            (0.008, 0.008, 0.3))
    polys = pot_polys(cam, pot, x[:2], x[2])
    mask = (render(img.shape[:2], polys) > 0.5).astype(np.uint8)
    return dict(center=x[:2].copy(), phi=float(x[2]), iou=iou, visible=vis, outline_px=[q.tolist() for q in polys],
                mask=mask, name=pot.name)


def lid_polys(cam, lid, c, z0=0.0):
    """The lid's outline in the picture: the flange's circle at the table and at its thickness, the dome's circles up
    to the lid's top, and the knob's top."""
    a, h = lid.R - DOME_INSET, max(lid.top - FLANGE_T, 1e-3)
    rings = [circle_px(cam, c, lid.R, z0), circle_px(cam, c, lid.R, z0 + FLANGE_T)]
    for f in (0.2, 0.4, 0.6, 0.75, 0.87, 0.95, 1.0):
        rings.append(circle_px(cam, c, max(a * (1 - f ** DOME_P) ** (1 / DOME_P), 1e-3), z0 + FLANGE_T + f * h, n=32))
    kn = getattr(lid, 'knob_diameter', 0.0) / 2
    if kn:
        rings.append(circle_px(cam, c, kn, z0 + lid.top + getattr(lid, 'knob_height', 0.0), n=16))
    return [cv2.convexHull(np.vstack(rings).astype(np.float32)).reshape(-1, 2)]


def find_lid(img, cam, lid, pot_mask=None, ignore=None, reach=0.40, z0=0.0, near=None, near_r=None, white_bgr=None):
    """The lid lying at z0 (the table): the largest bright blob outside the pot (pot_mask, dilated) within reach (and
    within near_r of `near`, if given), with a disc fitted. Returns None or dict(center, iou, visible, outline_px)."""
    keep = np.ones(img.shape[:2], bool) if ignore is None else ignore == 0
    m_all = ((white_mask(img, white_bgr) if lid.colour == 'white' else colour_mask(img, lid.colour, white_bgr) > 0)) \
        & keep
    if pot_mask is not None:
        m_all &= ~cv2.dilate(pot_mask, np.ones((15, 15), np.uint8)).astype(bool)
    for m, area in blobs(m_all):
        ys, xs = np.nonzero(m)
        p = cam.on_plane(np.array([[xs.mean(), ys.mean()]]), z0 + lid.top)[0]
        if np.hypot(p[0], p[1]) > reach or p[0] < 0.05:
            continue
        if near is not None and np.hypot(*(p[:2] - np.asarray(near))) > near_r:
            continue
        x, iou, vis = fit_model(m, keep, lambda x: lid_polys(cam, lid, x[:2], z0), p[:2], (0.008, 0.008))
        return dict(center=x[:2].copy(), iou=iou, visible=vis, outline_px=[q.tolist() for q in lid_polys(cam, lid, x[:2], z0)],
                    name=lid.name, z0=z0)
    return None


def opening_colour(img, cam, pot, c, white_bgr=None):
    """Share of the pot's opening (inside the rim, seen at the rim's height) that shows the pot's own colour: its
    inner wall shows through an open pot; a lid on it covers that (the after-look compares before and after)."""
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(circle_px(cam, c, pot.R_in, pot.height)).astype(np.int32), 1)
    n = int(m.sum())
    return float(((colour_mask(img, pot.colour, white_bgr) > 0) & (m > 0)).sum() / max(n, 1))
