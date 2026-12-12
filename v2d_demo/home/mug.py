"""Put a mug into a basket, standing, with its handle turned to +x (forward, away from the robot), the way the
person in the V2D video puts a cup into another cup (episode 11; skill_mug.json): take it high, across the rim,
lift it just over the container's rim, carry it over, lower it slowly and let go. The full simulation's program for
the same task is programs/v2/mug.py (depth camera); this one has the webcam and the arm, like plate.py.

    python -m home.mug                          # dry run: look, plan, save home_calib/mug_preview.jpg; no motion
    python -m home.mug --execute                # do it: asks to confirm, pauses above the basket (see below)
    python -m home.mug --execute --no-pause     # no pause above the basket
    python -m home.mug --mug-colour red         # the mug's colour (a finder.COLOURS name; saved), then a dry run
    python -m home.mug --basket-colour green    # the basket's colour (saved), then a dry run
    python -m home.mug --rest --execute         # after a stop partway: back to rest, motors off

Set-up (README, "Mug into a basket"):
  - mug.json: the mug's size and its handle (ruler); basket.json: the basket's colour, rim and floor heights (both
    written with defaults on the first run: edit them). The default basket is the green tray of the bowl runs.
  - the mug standing on the table, 12-22 cm from the base, fully in the webcam's view; the basket within reach
  - home_calib/joint_map.json and camera.json from the kit's calibration (step 1 + 3, or calib_from_poses.py)

What it does:
  1. finds the mug by colour and fits its body's outline at the measured height (the arm's silhouette and the
     handle left out); then fits where the handle points: the handle drawn through the camera at each direction
     against the mug-coloured pixels outside the body. A handle right in front of the mug or right behind it does
     not show (the same colour as the body, or hidden by it): then both are kept, and the program looks again later
  2. finds the basket by colour (any shape: its outline at the floor and at the rim must both be coloured; a 'box'
     is fitted as a rectangle of the measured size) and picks a spot inside where the mug and its handle fit
  3. plans the whole move (mugplan.py) and checks it: reach, servo ranges, joint speeds, the hand clear of the
     table, the mug and the basket, the carried mug over the basket's walls; saves a preview picture
  4. with --execute: runs it at half speed. After closing it checks the jaw gap: on nothing, or not on the mug's
     width, it opens and backs off. It lifts the mug and looks at it again in the air (turned a quarter turn first
     when the handle did not show), measures where the handle points now, and plans the carry from that
  5. above the basket it stops and asks: Enter puts the mug down; or type a correction "x,y" in mm (x forward, y to
     the robot's left), or "x,y,deg" with a turn (counter-clockwise seen from above +), and it moves there and asks
     again. Look from above: the mug should be over a free part of the basket, its handle pointing forward
  6. lets go, comes back to rest and goes limp; looks again and reports where the mug is and where its handle points
Every run is logged to home_calib/runs/<time>_mug.json. Ctrl-C stops the arm where it is.
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.executor import Abort  # noqa: E402
from home.finder import COLOURS, bowl_outline, colour_mask, place_candidates  # noqa: E402
from home.kitrun import HoldingExecutor, add_kit_args, after_stop, check, missing_setup  # noqa: E402
from home.mugplan import (SQUEEZE, BasketSpec, MugSpec, inside_poly, load_skill, plan_mug,  # noqa: E402
                          plan_tail, spec_dict, wrap)
from home.rig import N_ARM, Clock, JointMap, Kin  # noqa: E402
from home.vision import CamModel  # noqa: E402

MIN_FIT = 0.6            # outline match below which a coloured patch is not taken for the mug
MIN_VISIBLE = 0.5        # share of the mug's outline that must be outside the arm's silhouette
BASKET_MIN_FIT = 0.6     # a 'box' basket: outline match below which it is not taken for the basket
GRASP_MARGIN = 0.0015    # the jaw stopped at least this far short of its target (SQUEEZE inside the mug's width):
                         # it closed on the mug (the full simulation's test); on the real arm the gripper's load
GAP_ABOVE = 0.015        # jaw gap at most this much over the mug's width (the model's gap reads ~5 mm over it)
GRIP_SQUEEZE = 0.008     # once the mug is found in the jaws, the jaw is held this far inside the gap it closed to
                         # (plate.py's choice; SQUEEZE alone let the mug slide down and drop in the carry, dev seeds
                         # 10001-10003); on the real arm firm_grip also raises the torque cap and P gain
HOLD_SEGMENTS = ('lift', 'turn', 'carry', 'shift', 'lower')
MAX_SHIFT = 0.03         # a correction typed in at the pause, at most (more: look at the set-up again)
MAX_TURN = np.radians(45)
HANDLE_STEP = np.radians(4)
HIDDEN_FRAC = 0.15       # mug-coloured pixels outside the body under this share of a side-on handle's: not seen
SCORE_BAND = 0.15        # handle directions scoring within this of the best are all kept
AIR_AGREE = np.radians(50)   # the look in the air must agree this well with a direction the first look kept
PLACE_TRIES = 6
EASY_REACH = 0.20        # place spots further from the base than this cost a cm of room from the walls per cm: the
                         # carry height over the tray is at the edge of the arm's reach from about 23 cm out (there a
                         # correction typed at the pause outwards could not be planned in the fake-arm test)


# ------------------------------------------------------------------------------------------------ the mug
def thin_colour_mask(bgr, name, v_scale=0.8):
    """finder.colour_mask's thresholds (a little darker allowed: v_scale of its brightness floor) without its 5 x 5
    opening, which wipes out a handle a few pixels thick; specks of under 6 pixels are dropped instead."""
    lo, hi, s_min, v_min, extra = COLOURS[name]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    hue_ok = (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)
    if extra == 'dark':
        m = (hue_ok & (s >= s_min) & (v <= v_min)) | (v <= 35)
    else:
        m = hue_ok & (s >= s_min) & (v >= v_scale * v_min)
    if extra == 'g_dominant':
        b, g, r = (bgr[..., k].astype(int) for k in range(3))
        m &= (g > r + 4) & (g > b - 3)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 6])


def _scale(cam, P):
    """Pixels per metre at the point P."""
    return float(cam.K[0, 0] / np.linalg.norm(np.asarray(P, float) - cam.center))


def handle_line(ms, c, z0, phi, n=25):
    """The handle's centre line (n x 3): a half ellipse from the wall at its low end to the wall at its high end,
    reaching out handle_out (less half its thickness), in the vertical plane through the mug's axis at azimuth phi."""
    t = np.linspace(0, np.pi, n)
    b = max((ms.handle_high - ms.handle_low - ms.handle_thick) / 2, 0.003)
    zc = (ms.handle_low + ms.handle_high) / 2
    z = zc - b * np.cos(t)
    rr = np.array([ms.bowl().radius_at(zz) for zz in z]) + (ms.handle_out - ms.handle_thick / 2) * np.sin(t)
    return np.c_[c[0] + rr * np.cos(phi), c[1] + rr * np.sin(phi), z0 + z]


def _roi(cam, ms, c, z0, shape, extra=0.012):
    """Image box around the mug with its handle in any direction."""
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    r = ms.R + ms.handle_out + extra
    P = np.vstack([np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(24, z)] for z in (z0, z0 + ms.height)])
    uv = cam.project(P)
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int) - 4, 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 4, [shape[1], shape[0]])
    return x0, y0, x1, y1


def fit_body(cam, ms, z0, blob, keep, c0, offset):
    """The mug's centre (x, y) on a surface at z0 whose outline (an upright cylinder, or a cone for a tapered mug, of
    the measured size) best matches `blob` (float image, 1 = mug) where `keep` is 1, from the start c0; `offset`: the
    crop's corner in the full image. Returns (centre, overlap over union, share of the outline kept). As
    finder.find_bowl's fit, which does not take bowls of 4 cm and less across (mugs can be 3.8 cm)."""
    spec = ms.bowl()

    def render(c):
        img = np.zeros_like(blob)
        poly = bowl_outline(cam, spec, c, z0) - offset
        cv2.fillConvexPoly(img, np.round(poly * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
        return img

    def cost(x):
        r = render(x) * keep
        return 1.0 - np.minimum(r, blob).sum() / max(np.maximum(r, blob).sum(), 1e-6)
    sim = np.vstack([c0, c0 + [0.008, 0], c0 + [0, 0.008]])
    res = minimize(cost, c0, method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=2e-4, fatol=1e-4,
                                                                 maxiter=600))
    r = render(res.x)
    return res.x.copy(), float(1 - res.fun), float((r * keep).sum() / max(r.sum(), 1e-6))


def find_mug(img, cam, ms, ignore=None, z0=0.0, near=None, reach=0.45):
    """The mug standing on a surface at height z0: its body's outline fitted to the largest blob of its colour (or
    the one nearest `near`), the handle cut off first (an opening wider than the handle is thick) and left out of the
    fit with the pixels in `ignore` (where the arm covers the image). Returns dict(center, iou, visible, outline_px,
    z0, handle_px, ...) or None."""
    m = colour_mask(img, ms.colour) > 0
    if ignore is not None:
        m &= ignore == 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    best, key = None, None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 150:
            continue
        p = cam.on_plane(cent[i][None], z0 + ms.height / 2)[0]
        if np.hypot(p[0], p[1]) > reach or p[0] < -0.05:
            continue
        if near is not None and np.hypot(*(p[:2] - near)) > 0.08:
            continue
        k = (-np.hypot(*(p[:2] - near)) if near is not None else 0.0, stats[i, cv2.CC_STAT_AREA])
        if best is None or k > key:
            best, key = i, k
    if best is None:
        return None
    comp = (lab == best).astype(np.uint8)
    p = cam.on_plane(cent[best][None], z0 + ms.height / 2)[0]
    s = _scale(cam, p)
    k = int(np.clip(round(2.2 * ms.handle_thick * s), 3, max(3, 0.7 * ms.diameter * s))) | 1
    body = cv2.morphologyEx(comp, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    nb, lb, sb, _ = cv2.connectedComponentsWithStats(body)
    if nb < 2:
        return None
    body = (lb == 1 + int(np.argmax(sb[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    handle_px = cv2.dilate(comp & (1 - body), np.ones((3, 3), np.uint8))
    # the body's blob as a convex hull (the inside of an open mug can be darker), in a crop around it
    cnt, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnt, key=cv2.contourArea))
    x0, y0, w, h = cv2.boundingRect(hull)
    pad = 30
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    W, H = min(m.shape[1], x0 + w + pad) - X0, min(m.shape[0], y0 + h + pad) - Y0
    blob = np.zeros((H, W), np.float32)
    cv2.fillConvexPoly(blob, (hull.reshape(-1, 2) - [X0, Y0]).astype(np.int32), 1.0)
    unknown = handle_px[Y0:Y0 + H, X0:X0 + W] > 0
    if ignore is not None:
        unknown |= ignore[Y0:Y0 + H, X0:X0 + W] > 0
    keep = (~unknown).astype(np.float32)
    blob *= keep
    c0 = cam.on_plane(cent[best][None], z0 + ms.height)[0][:2]
    c, iou, visible = fit_body(cam, ms, z0, blob, keep, c0, np.array([X0, Y0]))
    return dict(center=c, R=ms.R, iou=iou, visible=visible, z0=z0, area_px=int(stats[best, cv2.CC_STAT_AREA]),
                outline_px=bowl_outline(cam, ms.bowl(), c, z0).tolist(), name=ms.name,
                handle_px=int(handle_px.sum()), scale_px_m=round(s, 1))


def fit_handle(img, cam, ms, c, z0, ignore=None, offsets=None):
    """Where the handle points, for the mug's body at c on a surface at z0: for each direction the handle is drawn
    through the camera and compared with the mug-coloured pixels outside the body (overlap over union); the body
    hides a handle behind it, and one in front of it does not show either (the same colour). Directions that score
    within SCORE_BAND of the best form one or more sectors; each gives a direction (its best, or for a handle that
    does not show at all, its middle). offsets: [(dx, dy, dz)] (m) also tried for the body's place (the mug held in
    the jaws: known from the arm to a few mm); the best is kept. Returns dict(hyps (rad, best first), hidden,
    n_seen, n_side_on, center, z0, offset_mm, ...) or None."""
    offsets = [(0.0, 0.0, 0.0)] if offsets is None else offsets
    x0, y0, x1, y1 = _roi(cam, ms, c, z0, img.shape, extra=0.012 + max(max(abs(v) for v in o) for o in offsets))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = img[y0:y1, x0:x1]
    s = _scale(cam, np.r_[c, z0 + ms.height / 2])
    colour = thin_colour_mask(crop, ms.colour)
    unk = np.zeros(crop.shape[:2], bool) if ignore is None else ignore[y0:y1, x0:x1] > 0
    th = max(2, int(round(ms.handle_thick * s)))

    def setup(o):
        cc, zz = np.asarray(c, float) + o[:2], z0 + o[2]
        body = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillConvexPoly(body, np.round(np.asarray(bowl_outline(cam, ms.bowl(), cc, zz)) - [x0, y0]).astype(np.int32),
                           1)
        body = cv2.dilate(body, np.ones((5, 5), np.uint8))
        known = (body == 0) & ~unk
        return cc, zz, known, colour & known

    def drawn(cc, zz, known, phi):
        m = np.zeros(crop.shape[:2], np.uint8)
        uv = cam.project(handle_line(ms, cc, zz, phi)) - [x0, y0]
        cv2.polylines(m, [np.round(uv * 16).astype(np.int32)], False, 1, th, cv2.LINE_8, 4)
        return (m > 0) & known

    def score(st, phi):
        d = drawn(st[0], st[1], st[2], phi)
        u = (d | st[3]).sum()
        return (float((d & st[3]).sum() / u) if u else 1.0), int(d.sum())
    phis = np.arange(0, 2 * np.pi, HANDLE_STEP)
    if len(offsets) > 1:                         # the body's place: the best handle match over a coarse sweep
        best = None
        for o in offsets:
            st = setup(np.asarray(o, float))
            if st[3].sum() < 10:
                continue
            f = max(score(st, p)[0] for p in phis[::2])
            if best is None or f > best[0]:
                best = (f, o)
        o_best = np.asarray(best[1] if best is not None else offsets[0], float)
    else:
        o_best = np.asarray(offsets[0], float)
    st = setup(o_best)
    res = [score(st, p) for p in phis]
    sc = np.array([r[0] for r in res])
    vis = np.array([r[1] for r in res])
    side_on = int(vis.max())
    n_seen = int(st[3].sum())
    hidden = n_seen < HIDDEN_FRAC * side_on
    good = sc >= sc.max() - SCORE_BAND
    if hidden:
        good = vis < HIDDEN_FRAC * side_on
        if not good.any():
            good = vis <= vis.min()
    # sectors of good directions (going round)
    idx = np.nonzero(good)[0]
    if len(idx) == len(phis):
        sectors = [list(idx)]
    else:
        start = int(np.nonzero(~good)[0][0])
        order = [(start + k) % len(phis) for k in range(len(phis))]
        sectors, cur = [], []
        for i in order:
            if good[i]:
                cur.append(i)
            elif cur:
                sectors.append(cur)
                cur = []
        if cur:
            sectors.append(cur)
    hyps = []
    for sec in sectors:
        if hidden:                                    # the middle of a sector where the handle would not show
            a = phis[sec]
            phi = float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))
            peak = 1.0
        else:                                         # the best direction, refined to a degree
            i = max(sec, key=lambda j: sc[j])
            phi = phis[i]
            for stp in np.radians([2, 1]):
                phi = max((phi - stp, phi, phi + stp), key=lambda p: score(st, p)[0])
            peak = score(st, phi)[0]
        a = phis[sec]
        lo, hi = (float(wrap(phi - HANDLE_STEP / 2)), float(wrap(phi + HANDLE_STEP / 2))) if not hidden else \
            (float(wrap(phis[sec[0]] - HANDLE_STEP / 2)), float(wrap(phis[sec[-1]] + HANDLE_STEP / 2)))
        hyps.append((peak, len(sec), float(wrap(phi)), (lo, hi)))
    hyps.sort(key=lambda h: (-h[0], -h[1]))
    return dict(hyps=[h[2] for h in hyps[:2]], sectors=[h[3] for h in hyps[:2]],
                sectors_deg=[[round(float(np.degrees(v)), 1) for v in h[3]] for h in hyps[:2]],
                hidden=bool(hidden), n_seen=n_seen, n_side_on=side_on,
                peak=round(float(sc.max()), 3), n_sectors=len(hyps), center=np.round(st[0], 4).tolist(),
                z0=round(float(st[1]), 4), offset_mm=np.round(o_best * 1000, 1).tolist(),
                hyps_deg=[round(float(np.degrees(h[2])), 1) for h in hyps[:2]])


# ------------------------------------------------------------------------------------------------ the basket
def _basket_blob(img, cam, bs, ignore=None, min_area=1500):
    """The basket's pixels: the largest blob of its colour and the pieces near it (the arm may cut it in two)."""
    m = colour_mask(img, bs.colour) > 0
    if ignore is not None:
        m &= ignore == 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < min_area:
        return None
    P = cam.on_plane(cent[1:], bs.rim_height)[:, :2]
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 100 and np.hypot(*(P[i - 1] - P[big - 1])) < 0.2]
    return np.isin(lab, keep)


def box_corners(c, yaw, lx, ly):
    u, v = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    return np.array([c + u * a * lx / 2 + v * b * ly / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def find_basket(img, cam, bs, ignore=None):
    """The basket in the image: dict(outer, inner (polygons on the table, m), center, fit, how, contour_px) or None.
    'box': a rectangle of the measured size fitted to the coloured pixels (its pose: centre and turn), comparing its
    top outline with them where the arm does not hide them; its outer faces below the rim are left out of the
    comparison (they show or not with the light). 'any': every point of the table whose vertical, from the table up
    to the rim, is coloured from end to end in the image (the far walls show their top edge, the near ones their
    foot); the inside is that, less the wall's thickness."""
    blob = _basket_blob(img, cam, bs, ignore)
    if blob is None:
        return None
    if bs.shape == 'box':
        return _fit_box(img, cam, bs, blob, ignore)
    return _fit_any(img, cam, bs, blob, ignore)


def _fit_box(img, cam, bs, blob, ignore):
    lx, ly = bs.inside_x + 2 * bs.wall, bs.inside_y + 2 * bs.wall
    ys, xs = np.nonzero(blob)
    H, W = blob.shape
    x0, y0 = max(0, xs.min() - 60), max(0, ys.min() - 60)
    x1, y1 = min(W, xs.max() + 60), min(H, ys.max() + 60)
    hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32))
    seen = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(seen, hull.reshape(-1, 2) - [x0, y0], 1)
    unknown = np.zeros_like(seen) if ignore is None else (ignore[y0:y1, x0:x1] > 0).astype(np.uint8)

    def polys(x):
        F = box_corners(x[:2], x[2], lx, ly)
        top = cam.project(np.c_[F, np.full(4, bs.rim_height)]) - [x0, y0]
        full = cv2.convexHull(np.vstack([top, cam.project(np.c_[F, np.zeros(4)]) - [x0, y0]]).astype(np.float32))
        return top, full.reshape(-1, 2)

    def cost(x):
        top, full = polys(x)
        mt, mf = np.zeros_like(seen), np.zeros_like(seen)
        cv2.fillConvexPoly(mt, np.round(cv2.convexHull(top.astype(np.float32)).reshape(-1, 2) * 16).astype(np.int32),
                           1, cv2.LINE_8, 4)
        cv2.fillConvexPoly(mf, np.round(full * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        care = (unknown == 0) & ~((mf > 0) & (mt == 0))
        a, b = (mt > 0) & care, (seen > 0) & care
        return 1.0 - (a & b).sum() / max((a | b).sum(), 1)
    P = cam.on_plane(np.c_[xs, ys][::7].astype(float), bs.rim_height)[:, :2]
    c0 = P.mean(0)
    (_, _), (_, _), ang = cv2.minAreaRect(P.astype(np.float32) * 1000)
    best = None
    for yaw0 in {round(np.radians(ang) + k * np.pi / 2, 4) for k in (0, 1)} | {0.0, np.pi / 2}:
        x0_ = np.r_[c0, yaw0]
        sim = np.vstack([x0_, x0_ + [0.01, 0, 0], x0_ + [0, 0.01, 0], x0_ + [0, 0, np.radians(6)]])
        r = minimize(cost, x0_, method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=2e-4, fatol=1e-4,
                                                                    maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    c, yaw = best.x[:2], float(wrap(best.x[2]))
    outer = box_corners(c, yaw, lx, ly)
    inner = box_corners(c, yaw, bs.inside_x, bs.inside_y)
    top, full = polys(best.x)
    total = np.zeros_like(seen)
    cv2.fillConvexPoly(total, np.round(full).astype(np.int32), 1)
    visible = float(((total > 0) & (unknown == 0)).sum() / max(total.sum(), 1))
    return dict(outer=outer, inner=inner, center=c, yaw_deg=round(np.degrees(yaw), 1), fit=round(1 - best.fun, 3),
                visible=round(visible, 3), how='box', contour_px=(np.round(full) + [x0, y0]).tolist())


def _fit_any(img, cam, bs, blob, ignore, step=0.003):
    filled = blob.astype(np.uint8)
    cnt, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(filled)
    cv2.drawContours(filled, cnt, -1, 1, -1)                 # holes (shadows inside) filled
    if ignore is not None:
        filled &= (ignore == 0).astype(np.uint8)
    ys, xs = np.nonzero(filled)
    uv = np.c_[xs, ys][::5].astype(float)
    P = np.vstack([cam.on_plane(uv, 0.0)[:, :2], cam.on_plane(uv, bs.rim_height)[:, :2]])
    lo, hi = P.min(0) - 0.01, P.max(0) + 0.01
    gx, gy = np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)
    X, Y = np.meshgrid(gx, gy)
    G = np.c_[X.ravel(), Y.ravel()]
    Hh, Ww = filled.shape
    ok = np.ones(len(G), bool)
    for z in (0.0, bs.rim_height):
        q = np.round(cam.project(np.c_[G, np.full(len(G), z)])).astype(int)
        inimg = (q[:, 0] >= 0) & (q[:, 0] < Ww) & (q[:, 1] >= 0) & (q[:, 1] < Hh)
        v = np.zeros(len(G), bool)
        v[inimg] = filled[q[inimg, 1], q[inimg, 0]] > 0
        ok &= v
    F = ok.reshape(X.shape).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(F)
    if n < 2:
        return None
    F = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    F = cv2.morphologyEx(F, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k = 2 * int(np.ceil(bs.wall / step)) + 1
    Fi = cv2.erode(F, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    def poly(M):
        cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return None
        cc = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
        return np.c_[gx[0] + cc[:, 0] * step, gy[0] + cc[:, 1] * step]
    outer, inner = poly(F), poly(Fi)
    if outer is None or inner is None or len(inner) < 3:
        return None
    ctr = np.c_[gx[0] + np.nonzero(Fi)[1] * step, gy[0] + np.nonzero(Fi)[0] * step].mean(0)
    contour = cam.project(np.c_[outer, np.full(len(outer), bs.rim_height)])
    return dict(outer=outer, inner=inner, center=ctr, fit=None, visible=None, how='any',
                area_cm2=round(float(F.sum()) * step * step * 1e4, 0), contour_px=contour.tolist())


def basket_for_plan(b, bs):
    return dict(outer=np.asarray(b['outer'], float), inner=np.asarray(b['inner'], float), rim=bs.rim_height,
                floor=bs.floor)


def place_spots(b, ms, bs, near):
    """Where the mug's centre may go, best first: spots inside the basket where a circle holding the mug and its
    handle (pointing +x) fits with the margin (finder.place_candidates), shifted half the handle's reach to -x."""
    rad = ms.R + ms.handle_out / 2 + bs.margin
    cands = place_candidates(dict(poly=np.asarray(b['inner'], np.float32)), rad,
                             keep_out=lambda p: np.hypot(*p) < 0.11, near=near, easy_reach=EASY_REACH)
    out = []
    for p, d in cands:
        q = p - np.array([ms.handle_out / 2, 0.0])
        if all(np.hypot(*(q - o)) > 0.012 for o, _ in out):
            out.append((q, d))
        if len(out) >= PLACE_TRIES:
            break
    return out


# ------------------------------------------------------------------------------------------------ pictures
def preview(img, cam, ms, mug, hand, basket, plan, place=None):
    vis = img.copy()
    if basket is not None:
        for poly, col in ((basket['outer'], (255, 255, 0)), (basket['inner'], (0, 200, 255))):
            P = np.asarray(poly, float)
            uv = cam.project(np.c_[P, np.full(len(P), 0.0)])
            cv2.polylines(vis, [np.round(uv).astype(np.int32)], True, col, 2, cv2.LINE_AA)
    if mug is not None:
        cv2.polylines(vis, [np.round(np.asarray(mug['outline_px'])).astype(np.int32)], True, (0, 255, 0), 2,
                      cv2.LINE_AA)
        if hand is not None:
            for k, phi in enumerate(hand['hyps']):
                uv = cam.project(handle_line(ms, mug['center'], mug['z0'], phi))
                cv2.polylines(vis, [np.round(uv).astype(np.int32)], False, (0, 0, 255) if k == 0 else (0, 128, 255),
                              2, cv2.LINE_AA)
    if place is not None:
        a = np.linspace(0, 2 * np.pi, 40)
        P = np.c_[place[0] + ms.R * np.cos(a), place[1] + ms.R * np.sin(a), np.full(40, 0.0)]
        cv2.polylines(vis, [np.round(cam.project(P)).astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
    if plan is not None and 'segments' in plan:
        try:
            from home.preview import Ghost
            segs = dict(plan['segments'])
            g = Ghost(cam)
            vis = g.overlay(vis, [segs['grasp'][-1], segs['carry'][-1], segs['lower'][-1]],
                            [(60, 200, 60), (200, 200, 200), (255, 120, 60)])
            g.r.close()
        except Exception as e:                                  # no OpenGL: the path alone still helps
            cv2.putText(vis, f'(no ghost: {type(e).__name__})', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        uv = cam.project(np.array(plan['tcp_path'])).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, 'green: mug; red: its handle (orange: or there); cyan: basket, blue: its inside; '
                'magenta: where the mug goes, hand path', (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    return vis


# ------------------------------------------------------------------------------------------------ the grip
def grip_state(arm, jm, kin, ms, target=None):
    """Did the jaws close on the mug? The jaw is sent to `target` (a gap; at the grasp SQUEEZE inside the mug's width,
    later GRIP_SQUEEZE inside the gap it closed to): it holds nothing if it got there (with the raw backend: if the
    gripper feels no load), and something else than the mug's body if it stopped much wider (the handle, the rim's
    edge)."""
    target = ms.diameter - SQUEEZE if target is None else target
    q = jm.to_q(arm.read())
    gap = float(kin.gap(q[5]))
    g = dict(gap_mm=round(gap * 1000, 1), mug_mm=round(ms.diameter * 1000, 1), target_mm=round(target * 1000, 1))
    if hasattr(arm, 'gripper'):
        g.update(arm.gripper())
        if g['load'] <= 8 or gap < float(kin.rb.jaw_gap[0]) + 0.001:
            return False, {**g, 'why': 'closed on nothing (no load on the gripper)'}
    elif gap < target + GRASP_MARGIN:
        return False, {**g, 'why': 'closed on nothing (the jaw reached its target)'}
    if gap > ms.diameter + GAP_ABOVE:
        return False, {**g, 'why': 'stopped wider than the mug (on the handle?)'}
    return True, g


def ease_grip(segs, q_hold):
    """The jaw's target in the segments that carry the mug set to q_hold (the release only opens from there)."""
    out = []
    for name, Q in segs:
        Q = np.array(Q, float)
        if name in HOLD_SEGMENTS:
            Q[:, 5] = q_hold
        elif name == 'release':
            Q[:, 5] = np.maximum(Q[:, 5], q_hold)
        out.append((name, Q))
    return out


def parse_correction(ans):
    """A correction typed at the pause: "x,y" in mm, or "x,y,deg" -> (x m, y m, turn rad), or None."""
    parts = ans.replace(' ', '').replace('−', '-').split(',')
    if len(parts) not in (2, 3):
        return None
    try:
        v = [float(x) for x in parts]
    except ValueError:
        return None
    if not np.all(np.isfinite(v)):
        return None
    return v[0] / 1000, v[1] / 1000, np.radians(v[2]) if len(v) == 3 else 0.0


# ------------------------------------------------------------------------------------------------ looking
def look(img, cam, kin, q, ms, bs):
    """Everything the first look needs: the arm's silhouette, the mug, its handle, the basket."""
    arm_px = kin.silhouette_px(cam, q, img.shape)
    mug = find_mug(img, cam, ms, ignore=arm_px)
    hand = None
    if mug is not None:
        hand = fit_handle(img, cam, ms, mug['center'], 0.0, ignore=arm_px)
    basket = find_basket(img, cam, bs, ignore=arm_px)
    return arm_px, mug, hand, basket


AIR_SEARCH = dict(xy=np.arange(-0.008, 0.0081, 0.002), z=np.arange(-0.012, 0.0041, 0.004))


def fit_held_body(img, cam, ms, bottom, ignore):
    """The held mug's bottom (x, y, z): the place near `bottom` (AIR_SEARCH: the arm's calibration, the mug pushed
    across the jaws by up to the detection error, sliding down in them) where its body's outline covers the most
    mug-coloured pixels and the fewest others, where the arm does not hide them (most of the mug may be hidden).
    Pixels of the mug's colour outside the outline (the handle) count against it only a quarter as much."""
    x0, y0, x1, y1 = _roi(cam, ms, bottom[:2], float(bottom[2]), img.shape, extra=0.02)
    crop = img[y0:y1, x0:x1]
    col = colour_mask(crop, ms.colour) > 0
    known = np.ones(col.shape, bool) if ignore is None else ignore[y0:y1, x0:x1] == 0
    col &= known
    spec = ms.bowl()
    best = None
    for dz in AIR_SEARCH['z']:
        for dx in AIR_SEARCH['xy']:
            for dy in AIR_SEARCH['xy']:
                b = np.asarray(bottom, float) + [dx, dy, dz]
                m = np.zeros(col.shape, np.uint8)
                cv2.fillConvexPoly(m, np.round(np.asarray(bowl_outline(cam, spec, b[:2], b[2])) - [x0, y0])
                                   .astype(np.int32), 1)
                m = (m > 0) & known
                f = (m & col).sum() - 0.5 * (m & ~col).sum() - 0.25 * (col & ~m).sum()
                if best is None or f > best[0]:
                    best = (f, b, int((m & col).sum()), int(m.sum()))
    return best[1], best[2] / max(best[3], 1)


def look_in_air(img, cam, kin, q, ms, loc):
    """The mug held in the jaws: where the arm's measured joints and the grasp put it (its bottom at TCP + R loc),
    refined by its body's outline (fit_held_body), and its handle fitted there, the arm's silhouette left out.
    Returns dict(found, bottom, az (the jaws' closing direction, measured), hand)."""
    arm_px = kin.silhouette_px(cam, q, img.shape)
    tcp, Rq = kin.tcp(q)
    pred = tcp + Rq @ np.asarray(loc, float)
    bottom, cover = fit_held_body(img, cam, ms, pred, arm_px)
    h = fit_handle(img, cam, ms, bottom[:2], float(bottom[2]), ignore=arm_px)
    return dict(found=h is not None and cover > 0.5, bottom=np.round(bottom, 4).tolist(),
                moved_mm=np.round((bottom - pred) * 1000, 1).tolist(), cover=round(float(cover), 3),
                az=float(np.arctan2(Rq[1, 0], Rq[0, 0])), hand=h)


# ------------------------------------------------------------------------------------------------ the run
def look_and_plan(img, cam, kin, jm, q0, ms, bs, opts, say, log, known=None):
    """The first look and the plan, written into log. known: the handle's direction (rad) found on an earlier attempt
    (used when this look cannot tell it). Returns (plan, look) or (None, result)."""
    sk = load_skill()
    t0 = time.time()
    arm_px, mug, hand, basket = look(img, cam, kin, q0, ms, bs)
    if mug is not None:
        log['mug_fit'] = dict(iou=round(mug['iou'], 3), visible=round(mug['visible'], 3), handle_px=mug['handle_px'])
    if basket is not None:
        log['basket'] = {k: (np.round(v, 4).tolist() if k in ('outer', 'inner', 'center') else v)
                         for k, v in basket.items() if k != 'contour_px'}
    pv = opts.get('preview')
    if mug is None or mug['iou'] < MIN_FIT or mug['visible'] < MIN_VISIBLE or hand is None:
        if pv:
            cv2.imwrite(pv, preview(img, cam, ms, mug, None, basket, None))
        say(f'no {ms.colour} mug found on the table' + ('' if mug is None else
                                                       f' (the best patch matches its outline {mug["iou"]:.0%}, '
                                                       f'{mug["visible"]:.0%} of it not behind the arm)'))
        return None, 'no_mug'
    c = mug['center']
    log['mug'] = {k: v for k, v in mug.items() if k != 'outline_px'}
    log['handle'] = hand
    if basket is None or (basket['how'] == 'box' and basket['fit'] < BASKET_MIN_FIT):
        if pv:
            cv2.imwrite(pv, preview(img, cam, ms, mug, hand, basket, None))
        say(f'no {bs.colour} {bs.name} found' + ('' if basket is None else
                                                   f' (the best match of its outline is {basket["fit"]:.0%})'))
        return None, 'no_basket'
    hyps = hand['hyps']
    if known is not None and len(hyps) > 1:
        hyps = [float(known)]
        say(f'mug at x {c[0] * 100:.1f}, y {c[1] * 100:.1f} cm; its handle as seen in the air: '
            f'{np.degrees(known):.0f} deg')
    else:
        say(f'mug at x {c[0] * 100:.1f}, y {c[1] * 100:.1f} cm (outline fit {mug["iou"]:.2f}); handle '
            + (f'at {np.degrees(hyps[0]):.0f} deg' if len(hyps) == 1 else
               f'not seen: towards {np.degrees(hyps[0]):.0f} or {np.degrees(hyps[1]):.0f} deg; it will look again '
               f'with the mug in the air'))
    log['hyps_used_deg'] = [round(float(np.degrees(h)), 1) for h in hyps]
    spots = place_spots(basket, ms, bs, c) if opts.get('place') is None else [(np.asarray(opts['place']), None)]
    if not spots:
        if pv:
            cv2.imwrite(pv, preview(img, cam, ms, mug, hand, basket, None))
        say(f'no plan: the mug and its handle do not fit inside the {bs.name} as seen')
        return None, 'no_plan'
    bplan = basket_for_plan(basket, bs)
    plan, reasons = None, []
    for p, _ in spots:
        pl = plan_mug(kin, jm, q0, ms, c, hyps, p, bplan, sk, robot_id=opts.get('robot_id'), limits=opts.get('limits'))
        if pl['ok']:
            plan = pl
            break
        reasons.append(pl['reason'])
        if 'over the mug' in (pl['reason'] or ''):          # the grasp itself is out of reach: no spot helps
            break
    log['plan_s'] = round(time.time() - t0, 1)
    if plan is None:
        if pv:
            cv2.imwrite(pv, preview(img, cam, ms, mug, hand, basket, None, spots[0][0]))
        log['reasons'] = reasons
        say(f'no plan: {reasons[0]}')
        return None, 'no_plan'
    place = np.asarray(plan['place'])
    log['plan'] = {k: plan.get(k) for k in ('ok', 'checks', 'grasp', 'look', 'place', 'hyps', 'expected_gap_mm',
                                            'loc', 'carry_bottom_mm', 'tried')}
    if pv:
        cv2.imwrite(pv, preview(img, cam, ms, mug, hand, basket, plan, place))
    ck = plan['checks']
    say(f'plan ({log["plan_s"]} s): the mug to x {place[0] * 100:.1f}, y {place[1] * 100:.1f} cm in the {bs.name}, '
        f'{ck["duration_s"]:.0f} s at full speed; turned {ck["tails"][0]["turn_deg"]:+.0f} deg on the way; joints at '
        f'most {max(ck["max_joint_speed_deg_s"]):.0f} deg/s')
    plan['bplan'] = bplan
    plan['sectors'] = hand['sectors'] if len(hyps) > 1 else [(hyps[0], hyps[0])]
    return plan, dict(mug=mug, basket=basket)


def run(arm, camera, clock, cam, jm, kin, ms, bs, q0, opts, say=print, ask=None, log=None):
    """Look, plan and (opts['execute']) do it. opts: speed, execute, yes, pause, robot_id, limits, preview (a path),
    executor (an Executor to use instead of a new one). Returns the log dict; log['result'] is one of no_mug,
    no_basket, no_plan, dry_run, cancelled, grasp_miss, dropped, stopped, put_back, done. When the handle turns out
    to need a pose the arm cannot reach with that grasp, the mug is put back and taken again from the other side
    (once); log['first_attempt'] then holds the first attempt's log."""
    log = {} if log is None else log
    ask = ask or (lambda prompt: input(prompt))           # looked up when asked (a test may stand in for input)
    plan, lk = look_and_plan(camera.read(), cam, kin, jm, q0, ms, bs, opts, say, log)
    if plan is None:
        log['result'] = lk
        return log
    if not opts.get('execute'):
        log['result'] = 'dry_run'
        return log
    speed = opts.get('speed', 0.5)
    try:
        go = opts.get('yes') or ask(f'\nRun it at {speed:.0%} speed? The arm will move. [type yes] ').strip() == 'yes'
    except (KeyboardInterrupt, EOFError):
        go = False
    if not go:
        say('cancelled: nothing moved')
        log['result'] = 'cancelled'
        return log
    ex = opts.get('executor') or HoldingExecutor(arm, jm, clock, kin, speed=speed)
    limits = opts.get('limits')
    if limits is None and opts.get('robot_id'):              # the same joint ranges the plan was checked against
        from home.rimgrasp import real_limits
        limits = real_limits(jm, opts['robot_id'])
    try:
        result, known = execute(arm, ex, clock, camera, cam, jm, kin, ms, q0, plan, opts, say, ask, log, limits)
        if result == 'retry':
            first = {k: log.pop(k) for k in list(log) if k not in ('args', 't', 'mug_spec', 'basket_spec')}
            log['first_attempt'] = first
            say('putting it back done; looking again, to take it from the other side')
            clock.sleep_until(clock.now() + 0.5)
            plan, lk = look_and_plan(camera.read(), cam, kin, jm, q0, ms, bs, {**opts, 'preview': None}, say, log,
                                     known=known)
            if plan is None:
                log['result'] = lk
                return log
            result, _ = execute(arm, ex, clock, camera, cam, jm, kin, ms, q0, plan, opts, say, ask, log, limits,
                                retry_ok=False)
        log['result'] = result
    except Abort as e:
        say(f'\nSTOPPED: {e}')
        log['result'] = 'stopped'
        log.setdefault('execution', {})['reason'] = str(e)
        return log
    except (KeyboardInterrupt, EOFError):
        ex.stop_here()
        say('\nSTOPPED: stopped by you (Ctrl-C); the arm holds its position')
        log['result'] = 'stopped'
        log.setdefault('execution', {})['reason'] = 'Ctrl-C'
        return log
    finally:
        log['executor'] = ex.log[::5]
    if log['result'] == 'done':
        after_look(camera, clock, cam, jm, kin, arm, ms, bs, np.asarray(plan['place']), plan['bplan'], opts, say, log)
    return log


def execute(arm, ex, clock, camera, cam, jm, kin, ms, q0, plan, opts, say, ask, log, limits, retry_ok=True):
    """Run the plan: grasp, check, lift, look in the air, carry, pause, put down, let go, return. Returns (result,
    None) or ('retry', the handle's direction in the world when the mug was put back)."""
    sk = load_skill()
    segs = dict(plan['segments'])
    res = log.setdefault('execution', {})
    firm = hasattr(arm, 'firm_grip')
    place, bplan = np.asarray(plan['place']), plan['bplan']
    say('approach')
    ex.run(segs['approach'], 'approach')
    say('grasp the mug')
    ex.run(segs['grasp'], 'grasp')
    ok, g = grip_state(arm, jm, kin, ms)
    res['grip_after_close'] = g
    if not ok:
        say(f'the jaws stopped at a {g["gap_mm"]:.0f} mm gap ({g["why"]}): letting go and backing off')
        ex.run(plan['abort'][0][1], 'abort')
        return 'grasp_miss', None
    if firm:
        res['firm_grip'] = arm.firm_grip(True)
    hold_gap = max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - GRIP_SQUEEZE)
    q_hold = kin.q_for_gap(hold_gap)
    res['hold_gap_mm'] = round(hold_gap * 1000, 1)
    head = dict(ease_grip([s for s in plan['segments'] if s[0] in ('lift', 'turn')], q_hold))
    say(f'holding the mug (gap {g["gap_mm"]:.0f} mm); lifting it')
    ex.run(head['lift'], 'lift')
    ok, g = grip_state(arm, jm, kin, ms, hold_gap)
    res['grip_after_lift'] = g
    if not ok:
        say(f'lost the mug while lifting it ({g["why"]}); stopping here (the arm holds where it is)')
        return 'dropped', None
    if 'turn' in head:
        say('a quarter turn, to see the handle')
        ex.run(head['turn'], 'turn')
    # ---- look at it in the air: where does the handle point now? ----
    clock.sleep_until(clock.now() + 0.3)
    lk = plan['look']
    air = look_in_air(camera.read(), cam, kin, jm.to_q(arm.read()), ms, plan['loc'])
    res['look_in_air'] = air
    rel, why = choose_handle(plan, air)
    res['handle_rel_deg'] = round(float(np.degrees(rel)), 1)
    res['handle_choice'] = why
    say(f'handle: {why}')
    # ---- the rest, planned from what it saw ----
    tail = None
    k_pre = min(plan['tails'], key=lambda k: abs(wrap(rel - wrap(plan['hyps'][k] - plan['a_grasp']))))
    rel_pre = wrap(plan['hyps'][k_pre] - plan['a_grasp'])
    if abs(wrap(rel - rel_pre)) < np.radians(2):
        tail = plan['tails'][k_pre]
    else:
        tp = plan_tail(kin, lk['q'], ms, None, lk['az'], plan['loc'], place, bplan, sk, limits, q0, rel=rel)
        res['tail_replan'] = dict(ok=tp['ok'], reason=tp['reason'])
        if tp['ok']:
            tail = tp['segments']
        elif abs(wrap(rel - rel_pre)) < np.radians(10):
            tail, rel = plan['tails'][k_pre], rel_pre
    if tail is None:
        say('with this grasp the arm cannot turn the mug\'s handle forward over the basket: putting it back'
            + ('' if retry_ok else ''))
        back = [(n, Q[::-1]) for n, Q in ease_grip([s for s in plan['segments'] if s[0] in ('lift', 'turn')],
                                                    q_hold)][::-1]
        for n, Q in back:
            ex.run(Q, f'back_{n}')
        if firm:
            arm.firm_grip(False)
        ex.run(plan['abort'][0][1], 'abort')
        return ('retry' if retry_ok else 'put_back'), float(wrap(rel + plan['a_grasp']))
    tsegs = dict(ease_grip(tail, q_hold))
    say('carry it over the basket, turning it')
    ex.run(tsegs['carry'], 'carry')
    ok, g = grip_state(arm, jm, kin, ms, hold_gap)
    res['grip_after_carry'] = g
    if not ok:
        say(f'lost the mug on the way ({g["why"]}); stopping here (the arm holds where it is)')
        return 'dropped', None
    rest = [('lower', tsegs['lower']), ('release', tsegs['release']), ('return', tsegs['return'])]
    if opts.get('pause', True):
        dx = dy = dt = 0.0
        q_over = np.asarray(tsegs['carry'][-1], float)
        a_over = float(np.arctan2(*kin.tcp(q_over)[1][[1, 0], 0]))
        while True:
            ans = ask('\nThe mug is above the basket. Enter: put it down. Or a correction in mm, "x,y" (x forward '
                      '+, y to the robot\'s left +), or "x,y,deg" with a turn (counter-clockwise seen from above '
                      '+), e.g. 5,0 or 0,0,-10: ').strip()
            if not ans:
                break
            cr = parse_correction(ans)
            if cr is None:
                say('type two numbers in mm, like 5,-3, or three with a turn in degrees, like 0,0,-10 (or just '
                    'Enter)')
                continue
            if max(abs(dx + cr[0]), abs(dy + cr[1])) > MAX_SHIFT or abs(dt + cr[2]) > MAX_TURN:
                say(f'that is more than {MAX_SHIFT * 1000:.0f} mm or {np.degrees(MAX_TURN):.0f} deg from the '
                    f'plan: stop (Ctrl-C) and check the set-up instead')
                continue
            tp = plan_tail(kin, q_over, ms, None, a_over, plan['loc'], place, bplan, sk, limits, q0, rel=rel,
                           shift=(dx + cr[0], dy + cr[1]), turn_extra=dt + cr[2], carry=False)
            if not tp['ok']:
                say(f'cannot go there ({tp["reason"]}); try a smaller correction')
                continue
            dx, dy, dt = dx + cr[0], dy + cr[1], dt + cr[2]
            rsegs = dict(ease_grip(tp['segments'], q_hold))
            ex.run(rsegs['shift'], 'shift')
            rest = [('lower', rsegs['lower']), ('release', rsegs['release']), ('return', rsegs['return'])]
            res['correction'] = [round(dx * 1000, 1), round(dy * 1000, 1), round(float(np.degrees(dt)), 1)]
            say(f'moved: now {dx * 1000:+.0f} mm in x, {dy * 1000:+.0f} mm in y, turned {np.degrees(dt):+.0f} deg')
            q_over = np.asarray(rsegs['shift'][-1], float)
            a_over = float(np.arctan2(*kin.tcp(q_over)[1][[1, 0], 0]))
    for name, Q in rest:
        if name == 'release' and firm:
            arm.firm_grip(False)
        say({'lower': 'down into the basket', 'release': 'let go', 'return': 'back to rest'}[name])
        ex.run(Q, name)
    return 'done', None


def after_look(camera, clock, cam, jm, kin, arm, ms, bs, place, bplan, opts, say, log):
    """Look again: where is the mug, and where does its handle point?"""
    clock.sleep_until(clock.now() + 0.5)
    img2 = camera.read()
    q_end = jm.to_q(arm.read())
    arm2 = kin.silhouette_px(cam, q_end, img2.shape)
    m2 = find_mug(img2, cam, ms, ignore=arm2, z0=bs.floor, near=place)
    after = dict(found=m2 is not None and m2['iou'] >= MIN_FIT)
    if after['found']:
        h2 = fit_handle(img2, cam, ms, m2['center'], bs.floor, ignore=arm2)
        after.update(center=np.round(m2['center'], 4).tolist(),
                     off_mm=round(float(np.hypot(*(m2['center'] - place))) * 1000, 1),
                     in_basket=bool(inside_poly(m2['center'][None], bplan['inner'])[0]),
                     handle_deg=None if h2 is None or h2['hidden'] or len(h2['hyps']) > 1 else
                     round(float(np.degrees(h2['hyps'][0])), 1))
    log['after'] = after
    pv = opts.get('preview')
    if pv:
        cv2.imwrite(pv.replace('.jpg', '_after.jpg'), preview(img2, cam, ms, m2, None, None, None, place))
    if not after['found']:
        say('the camera does not see the mug standing in the basket afterwards: look at it')
    else:
        say(f'the mug is {"in" if after["in_basket"] else "NOT in"} the {bs.name}, {after["off_mm"]:.0f} mm from the '
            f'spot; ' + ('its handle does not show to the camera' if after['handle_deg'] is None else
                         f'its handle points {after["handle_deg"]:+.0f} deg from forward'))


SECTOR_TOL = np.radians(8)


def choose_handle(plan, air):
    """The handle's direction relative to the jaws' closing direction (rad). When the first look saw the handle,
    that (it sees the whole mug; the look in the air is less sure, with the hand over most of it). When it saw only
    where the handle could be hidden (two sectors), the look in the air (the mug turned a quarter turn: the handle to
    one side) picks the sector, and its direction is kept within that sector. Returns (rel, a few words on why)."""
    a_g = plan['a_grasp']
    rels = [wrap(h - a_g) for h in plan['hyps']]
    if len(rels) == 1:
        return rels[0], 'as the first look saw it'
    h = air.get('hand') if air.get('found') else None
    if h is None or h['hidden']:
        return rels[0], 'not seen in the air either: guessing the first of the two directions'
    secs = [tuple(wrap(np.asarray(sec) - a_g)) for sec in plan['sectors']]

    def off(r, sec):                         # how far r is outside the sector (0 inside)
        lo, w = sec[0], wrap(sec[1] - sec[0]) % (2 * np.pi)
        x = wrap(r - lo) % (2 * np.pi)
        return 0.0 if x <= w else min(x - w, 2 * np.pi - x)
    # the direction seen in the air (of up to two it kept) that fits a sector best; the best seen first on a tie
    pairs = [(off(wrap(ph - air['az']), sec), j, k) for j, ph in enumerate(h['hyps']) for k, sec in enumerate(secs)]
    d, j, k = min(pairs)
    rel_air = wrap(h['hyps'][j] - air['az'])
    lo, hi = secs[k]
    if d <= SECTOR_TOL:
        return rel_air, f'seen in the air at {np.degrees(h["hyps"][j]):.0f} deg'
    # outside the sector: the nearer of its edges (the first look would have seen the handle beyond it)
    edge = min((lo, hi), key=lambda e: abs(wrap(rel_air - e)))
    return float(edge), (f'seen in the air at {np.degrees(h["hyps"][j]):.0f} deg, {np.degrees(d):.0f} deg outside where '
                         f'the first look could not see it: taking the edge')


REST_TCP_R = 0.16        # folded at rest, the hand is this close to the pan axis (the owner's rest: 13.5 cm)


def folded(kin, q):
    """At rest for a start: home.auto.at_rest_pose (the arm's lowest point near the table) and the hand close in
    front of the base. at_rest_pose alone also takes the arm stopped low over the tray, holding the mug (its fingers
    5-6 cm up), for rest."""
    from home.auto import at_rest_pose
    return bool(at_rest_pose(kin, q)) and float(np.hypot(*kin.tcp(q)[0][:2])) < REST_TCP_R


def go_rest(a, jm, kin, d):
    """home.auto.go_rest with a stricter test for "already at rest": within 4 deg of rest_pose.json on every joint
    (auto.go_rest also takes at_rest_pose, which a stop low over the tray passes: it would switch the motors off with
    the mug in the jaws). From anywhere else: refuses while the jaws hold something, else a slow joint move back to
    the rest pose a run started from, then motors off."""
    from home.auto import open_arm
    from home.executor import Executor
    from home.planner import KinRobot
    path = os.path.join(d, 'rest_pose.json')
    if not os.path.exists(path):
        raise SystemExit(f'no rest pose saved yet ({path} is written by a run that starts at rest)')
    q_rest = np.array(json.load(open(path))['q'])
    a.execute = True
    arm = open_arm(a)
    try:
        q = jm.to_q(arm.read())
        if np.abs(q[:N_ARM] - q_rest[:N_ARM]).max() < np.radians(4):
            print('the arm is at rest')
        else:
            if hasattr(arm, 'gripper'):
                g = arm.gripper()
                if g['load'] > 8 and g['pct'] > jm.notes.get('gripper_contact_pct', 1.7) + 1.0:
                    raise SystemExit(f'the jaws hold something (at {g["pct"]:.1f} %, load {g["load"]:.0f}): take it '
                                     f'out by hand first; the arm stays where it is')
            T = max(3.0, float(np.abs(q_rest[:N_ARM] - q[:N_ARM]).max()) / 0.5)
            rb = KinRobot(kin.m, q)
            rb.move_joints(q_rest, T, jaw=q_rest[5])
            rb.cut('rest')
            Q = rb.segments()[0][1]
            low = min(kin.cloud_world(Q[0])[:, 2].min(), kin.cloud_world(Q[-1])[:, 2].min())
            if min(kin.cloud_world(p)[:, 2].min() for p in Q[::10]) < low - 0.005:
                raise SystemExit('the straight way back to rest would dip toward the table: move the arm by hand')
            ex = Executor(arm, jm, Clock(), kin, speed=0.5)
            print(f'back to rest ({len(Q) * 0.01 / ex.speed:.0f} s, slowly)')
            ex.run(Q, 'rest')
        arm.release()
        print('at rest: motors off')
    finally:
        arm.disconnect()


def bs_colour(bs):
    return getattr(bs, 'colour', None) or 'green'


# ------------------------------------------------------------------------------------------------ command line
def load_or_default(path, cls, **over):
    if os.path.exists(path):
        obj = cls(**json.load(open(path)))
    else:
        obj = cls(**over)
        json.dump(spec_dict(obj), open(path, 'w'), indent=1)
        print(f'wrote default {path}: measure your {"mug" if cls is MugSpec else "basket"} and edit it')
    return obj


AFTER_STOP = after_stop('the mug', './mug', 'home.mug')


def main():
    try:
        return _main()
    except KeyboardInterrupt:                               # outside the run (opening the arm or the webcam, looking)
        print('\nstopped by you (Ctrl-C) before the arm moved')
        return 1
    except Abort as e:                                      # --rest stopped on the way (Ctrl-C, a stall)
        print(f'\nSTOPPED: {e}\n{AFTER_STOP}')
        return 1


def _main():
    from home.auto import lock_arm, open_arm, open_camera
    from home.camtrack import follow
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap)
    ap.add_argument('--mug-colour', default=None, help=f'the mug\'s colour, saved in mug.json ({", ".join(COLOURS)})')
    ap.add_argument('--basket-colour', default=None, help='the basket\'s colour, saved in basket.json')
    ap.add_argument('--no-pause', dest='pause', action='store_false', help='do not stop above the basket')
    a = ap.parse_args()
    d = a.calib_dir
    for opt in (a.mug_colour, a.basket_colour):
        if opt is not None and opt not in COLOURS:
            raise SystemExit(f'unknown colour {opt!r}: one of {", ".join(COLOURS)} (finder.COLOURS)')
    if a.check:
        names = {}
        for f, cls in (('mug.json', MugSpec), ('basket.json', BasketSpec)):
            p = os.path.join(d, f)
            names[f] = json.load(open(p)).get('colour', cls().colour) if os.path.exists(p) else cls().colour
        return check(a, files=('mug.json', 'basket.json'), in_view=[('the mug', names['mug.json']),
                                                                    ('the basket', names['basket.json'])], cmd='./mug')
    miss = missing_setup(a)
    if miss:
        raise SystemExit('not ready:\n' + '\n'.join(f'  - missing {w}: {h}' for w, h in miss))
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    kin = Kin()
    mug_path, basket_path = os.path.join(d, 'mug.json'), os.path.join(d, 'basket.json')
    ms = load_or_default(mug_path, MugSpec)
    bs = load_or_default(basket_path, BasketSpec)
    if a.mug_colour:
        ms = dataclasses.replace(ms, colour=a.mug_colour)
        json.dump(spec_dict(ms), open(mug_path, 'w'), indent=1)
        print(f'mug colour: {ms.colour} (saved in {mug_path})')
    if a.basket_colour:
        bs = dataclasses.replace(bs, colour=a.basket_colour)
        json.dump(spec_dict(bs), open(basket_path, 'w'), indent=1)
        print(f'basket colour: {bs.colour} (saved in {basket_path})')
    if bs.shape == 'box' and not (bs.inside_x and bs.inside_y):
        raise SystemExit(f'{basket_path}: a "box" basket needs its inside_x and inside_y (m)')
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'), mug_spec=spec_dict(ms), basket_spec=spec_dict(bs))
    arm = camera = None
    try:
        arm = open_arm(a)
        q0 = jm.to_q(arm.read())
        if not folded(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): ./mug --rest '
                             '(python -m home.mug --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        img = camera.read()
        ref_path = os.path.join(d, 'camera_ref.jpg')
        if os.path.exists(ref_path):
            cam2, rep = follow(cam, cv2.imread(ref_path), img)
            log['camera_check'] = rep
            if cam2 is not cam:
                print(f'the webcam view moved {rep["view_shift_px"]:.0f} px since calibration: followed it')
                cam = cam2
                cam.save(os.path.join(d, 'camera.json'))
                cv2.imwrite(ref_path, img)
        opts = dict(speed=a.speed, execute=a.execute, yes=a.yes, pause=a.pause, robot_id=a.robot_id,
                    preview=os.path.join(d, 'mug_preview.jpg'))
        run(arm, camera, Clock(), cam, jm, kin, ms, bs, q0, opts, log=log)
        print(f'preview: {opts["preview"]}')
        if log.get('result') in ('done', 'grasp_miss', 'put_back') and a.backend == 'raw':
            arm.release()
            print('at rest: motors off')
        elif log.get('result') in ('stopped', 'dropped'):
            print(AFTER_STOP)
    finally:
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        p = os.path.join(d, 'runs', f'{stamp}_mug.json')
        json.dump(log, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    sys.exit(main())
