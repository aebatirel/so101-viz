"""The webcam's pose in an instant, from a printed marker page lying flat on the table.

The camera calibration (the arm through ~16 poses, the fingertip found in each frame) is slow, and the check at
every start (camtrack.follow: the table matched with a saved picture) breaks when the table changes, a new cloth
say. A printed board taped flat on the table, out of the objects' way, gives the camera's pose from any frame:

    python -m home.marker --print                 results/marker_page.pdf (and .png): print it at 100 % (actual
                                                  size); the ruler on the page must measure 100 mm
    python -m home.marker --register [--image f]  once, the page in place and the webcam calibrated (camera.json):
                                                  measures the board's printed size and where it lies on the table
                                                  (z = 0) through the camera, saves home_calib/marker.json
    python -m home.marker --check [--image f]     what a program would get from the board now

and in a program, at every start: camera_from_marker(frame, cam, calib_dir) -> (camera model or None, report). The
lens (K, distortion) is kept from camera.json; only the pose is solved. None (with a reason) when the board is not
seen well enough: the program then falls back on camtrack.follow as before.

The board: ChArUco, 5 x 7 squares of 35 mm, ArUco 4x4 markers of 27 mm in the white squares. Why ChArUco and not a
grid of ArUco markers: its corners are where two black squares touch (chessboard saddle points). Those stay put when
light, exposure or blur make the black look fatter or thinner, and are found to a small fraction of a pixel; the
corners of an ArUco grid are the outer corners of black squares, which move with exposure and blur. The markers name
every corner, so any part of the board seen is enough (the arm or an object covering the rest). Why these sizes: at
the far end of the table the owner's webcam sees about 1 pixel per mm along the table's depth, so a marker's bit
(4.5 mm) is ~5 pixels there. In the simulation a 6 x 8 board of 30 mm squares (bits of 3.8 mm) also decoded and was a
little more precise in a sharp picture, but lost corners and precision in a blurry, compressed one; 5 x 7 keeps more
margin for a real webcam's blur and still has 24 corners, with room on A4 for the ruler and the text.

The page measures nothing by itself: its size is measured at registration through the calibrated camera, so a
printer that scaled the page does not matter. What the marker cannot tell is whether the camera moved or the page
did: arm_agrees() checks a move against the arm at rest (as lid.camera_check does), and camera_at_start() puts it
together (marker first, the old check as the fallback).

Also here: paper_reference() (the paper's white and the printed black, as a colour reference for the finders),
meter_exposure() (sets the webcam's manual exposure from the paper's white; not yet run on the real webcam), and
add_page_to_spec() (the page on the table of a MuJoCo scene, for the simulation).
"""
import argparse
import hashlib
import json
import os
import tempfile
import time

import cv2
import numpy as np

from .vision import CamModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB = os.path.join(ROOT, 'home_calib')
RESULTS = os.path.join(ROOT, 'results')
MARKER_FILE = 'marker.json'

# ---- the printed page ----
DICT = 'DICT_4X4_50'
SQUARES = (5, 7)               # (across the page, down the page)
SQUARE_MM = 35.0
MARKER_MM = 27.0
PX_PER_MM = 10                 # the page image: 254 dpi, so that every size on it is a whole number of pixels
DPI = 25.4 * PX_PER_MM
PAGE_MM = (210.0, 297.0)       # A4, portrait
BOARD_AT_MM = (17.5, 40.0)     # the board's top-left corner on the page (the text and the ruler are above it)
RULER_MM = (55.0, 155.0, 17.0)  # the 100 mm ruler: from x, to x, at y
PAPER_Z = 0.0001               # the paper's top above the table (m)

# ---- what a frame must show ----
MIN_REGISTER = 16              # corners (of 24) to register the board
MIN_CORNERS = 8                # corners to solve the camera's pose
MIN_SPREAD = 0.2               # ... covering at least this fraction of the board's corner area
OUTLIER_PX = 2.0               # a corner further than this (and than 4 x the median) from the fit is left out
MAX_RMS_PX = 1.5               # the fit's reprojection error above which the board is not trusted
SIGMA_FLOOR_PX = 0.25          # corner noise assumed at least, for the pose's predicted precision
MAX_SIGMA_MM = 2.0             # predicted 1-sigma error on the workspace table above which the pose is not used
MAX_MOVE_M, MAX_TURN_DEG = 0.25, 30.0     # a bigger "move" of the camera is not believed (the page moved?)
STILL_PX = 1.0                 # the view moved less than this over the workspace: the camera is taken as still
REACH_M = 0.36                 # the page should lie beyond this from the pan axis (the arm's reach)
# the workspace: where the error and the move are measured (table and 8 cm above it)
WORKSPACE = np.array([[x, y, z] for x in np.linspace(0.12, 0.32, 5) for y in np.linspace(-0.2, 0.2, 5)
                      for z in (0.0, 0.08)])


# ------------------------------------------------------------------------------------------------------ the board
def board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    return cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM / 1000, MARKER_MM / 1000, d)


# the chessboard corners in the board's frame (m): x across the page, y down it, from the board's top-left corner
BOARD_XY = board().getChessboardCorners()[:, :2].astype(float)
N_CORNERS = len(BOARD_XY)
_DET = None


def _detector():
    global _DET
    if _DET is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE      # the chessboard corners are refined instead
        p.perspectiveRemovePixelPerCell = 8
        p.minMarkerPerimeterRate = 0.01
        c = cv2.aruco.CharucoParameters()
        c.tryRefineMarkers = True
        _DET = cv2.aruco.CharucoDetector(board(), c, p)
    return _DET


def _refine(g, ids, uv):
    """The corners to a small fraction of a pixel: OpenCV 4.13's CharucoDetector leaves them ~0.5 px off (down and
    right, seen on a perfect board image), so they are refined here with cornerSubPix, in a window that stays clear of
    the markers' borders (each 4 mm from the corner, i.e. ~11 % of a square). Corners that move more than 2 px are
    dropped (half hidden, or a false corner)."""
    if len(ids) < 4:
        return ids, uv
    H, _ = cv2.findHomography(BOARD_XY[ids], uv)
    if H is None:
        return ids, uv
    s = SQUARE_MM / 1000
    B = BOARD_XY[ids]
    side = min(np.linalg.norm(cv2.perspectiveTransform((B + o).reshape(-1, 1, 2), H).reshape(-1, 2) - uv, axis=1).min()
               for o in ([s, 0], [0, s]))
    w = int(np.clip(round(0.11 * side), 2, 6))
    c = uv.astype(np.float32).reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(g, c, (w, w), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3))
    c = c.reshape(-1, 2).astype(float)
    ok = np.linalg.norm(c - uv, axis=1) < 2.0
    return ids[ok], c[ok]


def _detect_grey(g):
    cc, ci, mc, mi = _detector().detectBoard(g)
    n = 0 if ci is None else len(ci)
    ids = np.ravel(ci).astype(int) if n else np.zeros(0, int)
    uv = cc.reshape(-1, 2).astype(float) if n else np.zeros((0, 2))
    ids, uv = _refine(g, ids, uv)
    return dict(n=len(ids), ids=ids, uv=uv, markers=0 if mi is None else len(mi), contrast_boost=False)


def detect(img):
    """The board's chessboard corners in a frame (BGR or grey): dict(n, ids, uv (n x 2 pixels), markers). n = 0 when
    the board is not seen. A dim or unevenly lit frame is tried again with its contrast stretched locally."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = _detect_grey(g)
    if out['n'] < N_CORNERS:
        alt = _detect_grey(cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g))
        if alt['n'] > out['n']:
            out = dict(alt, contrast_boost=True)
    return out


def board_to_robot(m, B):
    """Robot-frame points (n x 3) of board points B (n x 2, nominal metres as in BOARD_XY), for the board lying face
    up at m = dict(origin, yaw, scale) (marker.json): origin is the board's top-left corner, yaw the direction of its
    x axis (across the page), scale the printed size over the nominal one."""
    th, s = float(m['yaw']), float(m['scale'])
    ex = np.array([np.cos(th), np.sin(th), 0.0])
    ey = np.array([np.sin(th), -np.cos(th), 0.0])            # down the page: x turned clockwise, seen from above
    B = np.asarray(B, float).reshape(-1, 2)
    return np.asarray(m['origin'], float) + s * (B[:, :1] * ex + B[:, 1:2] * ey)


def load_marker(d=CALIB):
    p = os.path.join(d, MARKER_FILE)
    return json.load(open(p)) if os.path.exists(p) else None


def _hull_area(B):
    return float(cv2.contourArea(cv2.convexHull(np.asarray(B, np.float32)))) if len(B) >= 3 else 0.0


# ------------------------------------------------------------------------------------------------------- the page
def _font(size_mm, bold=False):
    from PIL import ImageFont
    px = int(round(size_mm * PX_PER_MM))
    for path, idx in (('/System/Library/Fonts/Helvetica.ttc', 1 if bold else 0),
                      ('/Library/Fonts/Arial.ttf', 0), ('DejaVuSans.ttf', 0)):
        try:
            return ImageFont.truetype(path, px, index=idx)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def page_image():
    """The printable page, a PIL image (mode '1', 10 px per mm, A4 portrait)."""
    from PIL import Image, ImageDraw
    mm = lambda v: int(round(v * PX_PER_MM))
    page = Image.new('L', (mm(PAGE_MM[0]), mm(PAGE_MM[1])), 255)
    bw, bh = mm(SQUARES[0] * SQUARE_MM), mm(SQUARES[1] * SQUARE_MM)
    page.paste(Image.fromarray(board().generateImage((bw, bh), marginSize=0, borderBits=1)),
               (mm(BOARD_AT_MM[0]), mm(BOARD_AT_MM[1])))
    dr = ImageDraw.Draw(page)
    dr.text((mm(PAGE_MM[0] / 2), mm(6)), 'Print at 100% / actual size; this line must measure 100 mm',
            font=_font(4.2, bold=True), fill=0, anchor='mt')
    x0, x1, y = RULER_MM
    dr.rectangle([mm(x0) - 1, mm(y) - 2, mm(x1) + 1, mm(y) + 2], fill=0)          # 0.5 mm thick, 100 mm long
    for k in range(101):                                    # ticks every mm, centred on x0 + k mm
        h = 6.0 if k in (0, 100) else 4.0 if k % 10 == 0 else 2.5 if k % 5 == 0 else 1.5
        x = mm(x0 + k)
        dr.rectangle([x - 1, mm(y - h), x + 1, mm(y)], fill=0)
    f = _font(3.2)
    dr.text((mm(x0) - mm(2.5), mm(y)), '0', font=f, fill=0, anchor='rs')
    dr.text((mm(x1) + mm(2.5), mm(y)), '100 mm', font=f, fill=0, anchor='ls')
    lines = (f'Board: ChArUco {SQUARES[0]} x {SQUARES[1]} squares of {SQUARE_MM:.1f} mm (markers {MARKER_MM:.1f} mm, '
             f'ArUco 4x4_50, ids 0-{board().getIds().max()})',
             'Lay it flat on the table, taped down, in view of the webcam, outside where objects go.',
             'Then, once: python -m home.marker --register')
    for k, t in enumerate(lines):
        dr.text((mm(PAGE_MM[0] / 2), mm(21.5 + 5 * k)), t, font=f, fill=0, anchor='mt')
    return page.point(lambda v: 255 if v >= 128 else 0).convert('1')


def write_page(out_dir=RESULTS):
    """results/marker_page.pdf (prints at actual size: the image is saved at its exact dpi) and marker_page.png."""
    os.makedirs(out_dir, exist_ok=True)
    img = page_image()
    pdf, png = os.path.join(out_dir, 'marker_page.pdf'), os.path.join(out_dir, 'marker_page.png')
    img.save(pdf, 'PDF', resolution=DPI)
    img.save(png, dpi=(DPI, DPI))
    return pdf, png


# --------------------------------------------------------------------------------------------------- registration
def register(img, cam, d=CALIB, save=True, ruler_mm=None):
    """Find the board in img (seen through cam, the camera model valid for img) and measure it on the table plane:
    its pose in the robot frame and its printed square size. Saves <d>/marker.json (with save). Returns (marker
    dict, report). Raises RuntimeError when the board is not seen well enough. ruler_mm: what the page's 100 mm ruler
    measured on the print, if given: the size measured through the camera is compared with it (a check of
    camera.json's scale; the measured size is what is kept)."""
    from scipy.optimize import least_squares
    det = detect(img)
    if det['n'] < MIN_REGISTER:
        raise RuntimeError(f'the marker board is not seen well enough to register it ({det["n"]} of {N_CORNERS} '
                           f'corners found, {MIN_REGISTER} needed): the whole page in view, nothing on it, lit')
    B, uv = BOARD_XY[det['ids']], det['uv']
    # first guess: the corners' rays meet the table; a 2-D similarity (the page lies face up, so its y is mirrored)
    T = cam.on_plane(uv, PAPER_Z)[:, :2]
    A = np.zeros((2 * len(B), 4))
    A[0::2] = np.c_[B[:, 0], B[:, 1], np.ones(len(B)), np.zeros(len(B))]
    A[1::2] = np.c_[-B[:, 1], B[:, 0], np.zeros(len(B)), np.ones(len(B))]
    ar, ai, ox, oy = np.linalg.lstsq(A, T.ravel(), rcond=None)[0]
    x0 = np.array([ox, oy, np.arctan2(ai, ar), np.hypot(ar, ai)])
    m_of = lambda x: dict(origin=[x[0], x[1], PAPER_Z], yaw=x[2], scale=x[3])
    keep = np.ones(len(B), bool)
    for _ in range(2):              # then the reprojection error in pixels; corners far off are left out once
        r = least_squares(lambda x: (cam.project(board_to_robot(m_of(x), B[keep])) - uv[keep]).ravel(), x0,
                          loss='soft_l1', f_scale=1.0, x_scale=[1e-3, 1e-3, 1e-2, 1e-2])
        x0 = r.x
        res = np.linalg.norm(cam.project(board_to_robot(m_of(x0), B)) - uv, axis=1)
        keep = res <= max(OUTLIER_PX, 4 * np.median(res))
    m = m_of(x0)
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    page = board_to_robot(m, (np.array([[0, 0], [PAGE_MM[0], 0], [PAGE_MM[0], PAGE_MM[1]], [0, PAGE_MM[1]]])
                              - BOARD_AT_MM) / 1000)
    centre = board_to_robot(m, BOARD_XY.mean(0, keepdims=True))[0]
    m.update(
        yaw_deg=float(np.degrees(x0[2])), square_mm=float(SQUARE_MM * x0[3]), square_mm_nominal=SQUARE_MM,
        marker_mm_nominal=MARKER_MM, squares=list(SQUARES), dictionary=DICT, page_mm=list(PAGE_MM),
        board_at_mm=list(BOARD_AT_MM), centre=centre.tolist(), page_corners=page.tolist(),
        corners_robot=board_to_robot(m, BOARD_XY).tolist(),
        registered=dict(t=time.strftime('%Y-%m-%d %H:%M:%S'), corners=int(keep.sum()), of=N_CORNERS,
                        reprojection_px_rms=round(rms, 3), reprojection_px_max=round(float(res[keep].max()), 3),
                        camera=(cam.info or {}).get('source', ''), camera_center=cam.center.tolist()))
    m['origin'] = [float(v) for v in m['origin']]
    m['yaw'], m['scale'] = float(m['yaw']), float(m['scale'])
    warn = []
    if abs(m['scale'] - 1) > 0.05:
        warn.append(f'the board measures {100 * (m["scale"] - 1):+.1f} % off its nominal size: was it printed at '
                    f'100 %? (check the ruler) is camera.json current?')
    if rms > MAX_RMS_PX:
        warn.append(f'the corners do not lie on a flat page on the table (fit {rms:.1f} px): is the page flat and '
                    f'taped down, and camera.json current?')
    if keep.sum() < N_CORNERS:
        warn.append(f'{N_CORNERS - keep.sum()} of the {N_CORNERS} corners were not used')
    if ruler_mm:
        printed = SQUARE_MM * ruler_mm / 100
        m['ruler_mm'] = float(ruler_mm)
        off = 100 * (m['square_mm'] / printed - 1)
        if abs(off) > 1.5:
            warn.append(f'the camera measures the squares {off:+.1f} % off what the ruler says ({m["square_mm"]:.2f} '
                        f'vs {printed:.2f} mm): camera.json may be off by about as much (redo the camera calibration?)')
    r_min = float(np.hypot(page[:, 0], page[:, 1]).min())
    if r_min < REACH_M:
        warn.append(f'part of the page is {100 * r_min:.0f} cm from the pan axis, within the arm\'s reach: the arm '
                    f'or objects may cover it')
    rep = dict(corners=int(keep.sum()), reprojection_px=round(rms, 2), square_mm=round(m['square_mm'], 2),
               square_mm_ruler=round(SQUARE_MM * ruler_mm / 100, 2) if ruler_mm else None,
               square_mm_nominal=SQUARE_MM, scale=round(m['scale'], 4), centre_cm=np.round(centre * 100, 1).tolist(),
               yaw_deg=round(m['yaw_deg'], 1), warnings=warn)
    if save:
        os.makedirs(d, exist_ok=True)
        json.dump(m, open(os.path.join(d, MARKER_FILE), 'w'), indent=1)
    return m, rep


# ------------------------------------------------------------------------------------------- the camera from it
def _residuals(P, uv, rv, tv, cam):
    q, _ = cv2.projectPoints(P, rv, tv, cam.K, np.ravel(cam.dist))
    return np.linalg.norm(q.reshape(-1, 2) - uv, axis=1)


def _pose(P, uv, cam):
    """The camera's pose from the board corners P (robot frame) seen at uv, the lens fixed: (rvec, tvec, keep,
    residuals). Candidates: the iterative solver started from cam, and both of the planar solver's (IPPE) solutions;
    the best fit wins (the one nearer cam if they fit about as well), then corners far off are left out."""
    K, dist = cam.K, np.ravel(cam.dist)
    rv0, t0 = cv2.Rodrigues(cam.R)[0], np.reshape(cam.t, (3, 1)).astype(float)
    cands = []
    ok, rv, tv = cv2.solvePnP(P, uv, K, dist, rv0.copy(), t0.copy(), True, cv2.SOLVEPNP_ITERATIVE)
    if ok:
        cands.append((rv, tv))
    try:
        _, rvs, tvs, _ = cv2.solvePnPGeneric(P, uv, K, dist, flags=cv2.SOLVEPNP_IPPE)
        cands += list(zip(rvs, tvs))
    except cv2.error:
        pass
    scored = []
    for rv, tv in cands:
        rv, tv = cv2.solvePnPRefineLM(P, uv, K, dist, rv.copy(), tv.copy())
        rms = float(np.sqrt(np.mean(_residuals(P, uv, rv, tv, cam) ** 2)))
        C = -cv2.Rodrigues(rv)[0].T @ tv.ravel()
        scored.append((rms, float(np.linalg.norm(C - cam.center)), rv, tv))
    best_rms = min(s[0] for s in scored)
    rms, _, rv, tv = min((s for s in scored if s[0] <= 1.2 * best_rms + 0.05), key=lambda s: s[1])
    keep = np.ones(len(P), bool)
    for _ in range(2):
        res = _residuals(P, uv, rv, tv, cam)
        keep = res <= max(OUTLIER_PX, 4 * np.median(res))
        if keep.sum() < 4:
            break
        rv, tv = cv2.solvePnPRefineLM(P[keep], uv[keep], K, dist, rv, tv)
    return rv, tv, keep, _residuals(P, uv, rv, tv, cam)


def _table_sigma_mm(cam, P, sigma_px):
    """Predicted 1-sigma error (mm) on the workspace (the worst point) of a pose fitted to corners P with pixel
    noise sigma_px: the pose's covariance from the corners' Jacobian, carried to where workspace pixels meet their
    planes."""
    rv, tv = cv2.Rodrigues(cam.R)[0], np.reshape(cam.t, (3, 1))
    _, J = cv2.projectPoints(P, rv, tv, cam.K, np.ravel(cam.dist))
    Jp = J[:, :6]
    cov = sigma_px ** 2 * np.linalg.pinv(Jp.T @ Jp)
    _, Jw = cv2.projectPoints(WORKSPACE, rv, tv, cam.K, np.ravel(cam.dist))
    u0 = cam.project(WORKSPACE)
    ux = cam.project(WORKSPACE + [1e-3, 0, 0])
    uy = cam.project(WORKSPACE + [0, 1e-3, 0])
    worst = 0.0
    for k in range(len(WORKSPACE)):
        A = np.c_[ux[k] - u0[k], uy[k] - u0[k]] / 1e-3           # pixels per metre on the point's plane
        M = np.linalg.solve(A, Jw[2 * k:2 * k + 2, :6])
        worst = max(worst, float(np.sqrt(np.linalg.eigvalsh(M @ cov @ M.T).max())))
    return 1000 * worst


def view_change(cam, new):
    """How differently new sees the workspace than cam: the largest pixel move of a workspace point, and how far off
    (mm) a point would be found with cam where new is right; also how far the camera moved and turned."""
    u0, u1 = cam.project(WORKSPACE), new.project(WORKSPACE)
    off = np.array([np.linalg.norm(cam.on_plane(u[None], p[2])[0] - p) for u, p in zip(u1, WORKSPACE)])
    turn = np.degrees(np.linalg.norm(cv2.Rodrigues(new.R @ cam.R.T)[0]))
    dC = new.center - cam.center
    return dict(view_shift_px=round(float(np.linalg.norm(u1 - u0, axis=1).max()), 2),
                table_shift_mm=round(1000 * float(off.max()), 1),
                camera_moved_cm=np.round(dC * 100, 2).tolist(), camera_moved_mm=round(1000 * float(np.linalg.norm(dC)), 1),
                camera_turned_deg=round(float(turn), 2))


def camera_from_marker(img, cam, d=CALIB, det=None, marker=None, still_px=STILL_PX):
    """The camera's pose from the marker board in img. cam: the current camera model (its lens is kept; its pose is
    the starting guess and what the move is measured against). Returns (model, report):
      - a new CamModel (report['moved'] True) when the view moved by still_px or more over the workspace;
      - cam itself (report['moved'] False) when it moved less (the board agrees with cam);
      - None, with report['reason'], when there is no marker.json, the board is not seen well enough or does not fit:
        fall back on camtrack.follow.
    report: corners (found), used, markers, spread (of the board's area), reprojection_px (rms) and _max, sigma_mm
    (predicted 1-sigma error on the workspace), view_shift_px, table_shift_mm, camera_moved_cm/_mm, camera_turned_deg.
    det: a detect() result for img, if there is one already; marker: marker.json's content instead of reading it."""
    m = marker if marker is not None else load_marker(d)
    if m is None:
        return None, dict(reason=f'no {MARKER_FILE} in {d}: print the page (python -m home.marker --print), lay it '
                                 f'down and register it (python -m home.marker --register)')
    if det is None:
        det = detect(img)
    rep = dict(corners=int(det['n']), markers=int(det['markers']))
    if det['n'] < MIN_CORNERS:
        rep['reason'] = ('the marker board is not in view' if det['n'] == 0 and det['markers'] == 0 else
                         f'too little of the marker board is seen ({det["n"]} corners, {MIN_CORNERS} needed)')
        return None, rep
    B, uv = BOARD_XY[det['ids']], det['uv']
    rep['spread'] = round(_hull_area(B) / _hull_area(BOARD_XY), 2)
    if rep['spread'] < MIN_SPREAD:
        rep['reason'] = f'the corners seen are bunched in one part of the board (spread {rep["spread"]})'
        return None, rep
    P = board_to_robot(m, B)
    rv, tv, keep, res = _pose(P, uv, cam)
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    rep.update(used=int(keep.sum()), reprojection_px=round(rms, 3), reprojection_px_max=round(float(res[keep].max()), 2))
    if keep.sum() < MIN_CORNERS:
        rep['reason'] = f'only {keep.sum()} corners fit together ({MIN_CORNERS} needed)'
        return None, rep
    if rms > MAX_RMS_PX:
        rep['reason'] = (f'the board does not fit ({rms:.1f} px): is it bent, lifted or partly covered, or is it '
                         f'another board?')
        return None, rep
    new = CamModel(K=cam.K.copy(), dist=np.ravel(cam.dist).copy(), R=cv2.Rodrigues(rv)[0], t=tv.ravel().copy(),
                   size=tuple(cam.size), info=dict(cam.info or {}))
    rep['sigma_mm'] = round(_table_sigma_mm(new, P[keep], max(rms, SIGMA_FLOOR_PX)), 2)
    if rep['sigma_mm'] > MAX_SIGMA_MM:
        rep['reason'] = f'too little of the board is seen for a precise pose (+-{rep["sigma_mm"]:.1f} mm)'
        return None, rep
    rep.update(view_change(cam, new))
    if rep['camera_moved_mm'] > 1000 * MAX_MOVE_M or rep['camera_turned_deg'] > MAX_TURN_DEG:
        rep['reason'] = (f'the board says the camera moved {rep["camera_moved_mm"] / 10:.0f} cm and turned '
                         f'{rep["camera_turned_deg"]:.0f} deg: not believed (was the page moved? register it again)')
        return None, rep
    src, reg_src = (cam.info or {}).get('source'), m.get('registered', {}).get('camera')
    if src and reg_src and src != reg_src:
        rep['note'] = ('camera.json comes from another camera calibration than the one the page was registered with: '
                       'register the page again (python -m home.marker --register)')
    rep['moved'] = rep['view_shift_px'] >= still_px
    if not rep['moved']:
        return cam, rep
    new.info['marker'] = dict(t=time.strftime('%Y-%m-%d %H:%M:%S'), corners=rep['used'], reprojection_px=rep['reprojection_px'],
                              view_shift_px=rep['view_shift_px'], camera_moved_mm=rep['camera_moved_mm'])
    return new, rep


# ------------------------------------------------------------------------- camera or page? the arm at rest decides
def _edges(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    return cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 2)


def _ncc(a, b, m):
    x, y = a[m].astype(float), b[m].astype(float)
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


def arm_agrees(cam, new, kin, q0, img, ref, pad_px=20, margin=0.1):
    """Did the camera move (as the board says: cam -> new), or did the page? The arm at rest is in ref (taken with
    cam) and in img at the same joints q0: if the camera moved, the arm moved in the picture as new predicts. Two
    measures: the arm's shift from ref to img by phase correlation (sub-pixel, for small moves; as lid.camera_check
    measures it), and for larger ones the edges around the arm in img against ref shifted as predicted and against
    ref as it is. Returns dict(verdict: 'agrees' | 'page_moved' | 'unsure', why, predicted_px, measured_px, peak,
    ncc_moved, ncc_still)."""
    from .camtrack import region_shift_px
    pts = kin.cloud_world(q0)
    pred = np.median(new.project(pts) - cam.project(pts), axis=0)
    P = float(np.hypot(*pred))
    out = dict(predicted_px=np.round(pred, 1).tolist())
    if P < 2.0:
        return dict(out, verdict='agrees', why='a move of under 2 px at the arm: nothing to tell apart')
    m_old = kin.silhouette_px(cam, q0, img.shape, pad_px=pad_px) > 0
    m_new = kin.silhouette_px(new, q0, img.shape, pad_px=pad_px) > 0
    if m_old.sum() < 500:
        return dict(out, verdict='unsure', why='the arm at rest is not in the reference picture')
    (dx, dy), peak = region_shift_px(ref, img, m_old.astype(np.uint8))
    meas = np.array([dx, dy])
    out.update(measured_px=np.round(meas, 1).tolist(), peak=round(peak, 3))
    if peak >= 0.15:
        if np.linalg.norm(meas - pred) <= max(1.5, 0.2 * P):
            return dict(out, verdict='agrees', why='the arm moved in the picture as the board says')
        if np.hypot(*meas) <= 1.0:
            return dict(out, verdict='page_moved', why='the arm did not move in the picture')
    e_img, e_ref = _edges(img), _edges(ref)
    M = np.float32([[1, 0, pred[0]], [0, 1, pred[1]]])
    shifted = cv2.warpAffine(e_ref, M, e_ref.shape[::-1])
    mv = m_new & (cv2.warpAffine(np.ones_like(e_ref), M, e_ref.shape[::-1]) > 0.5)
    still = _ncc(e_ref, e_img, m_old)
    moved = _ncc(shifted, e_img, mv) if mv.sum() >= 500 else None
    out.update(ncc_still=round(still, 3), ncc_moved=None if moved is None else round(moved, 3))
    if still >= 0.5 and (moved is None or still > moved + margin):
        return dict(out, verdict='page_moved', why='the arm is where it was')
    if moved is not None and moved >= 0.3 and moved > still + margin:
        return dict(out, verdict='agrees', why='the arm is where the board says')
    if still < 0.25:
        return dict(out, verdict='agrees', why='the arm is no longer where it was (out of the view, say)')
    return dict(out, verdict='unsure', why='the arm does not clearly tell')


def camera_at_start(cam, img, d=CALIB, kin=None, q0=None, log=None, fallback=None, say=print, refresh_ref=True):
    """What a program can call at its start, with the arm at rest, instead of its camera check: the camera from the
    marker; a move confirmed by the arm at rest (with kin and q0, when camera_ref.jpg exists); else fallback() (e.g.
    lambda: lid.camera_check(cam, kin, q0, img, d, log)), or cam when there is none. A camera the board moved is
    saved as camera.json; with refresh_ref, the frame becomes camera_ref.jpg whenever the board confirmed the camera,
    so that the old check has a current picture (this cloth) to fall back on. Returns the camera model to use."""
    log = {} if log is None else log
    new, rep = camera_from_marker(img, cam, d)
    log['camera_marker'] = rep
    back = fallback if fallback is not None else (lambda: cam)
    if new is None:
        say(f'marker: {rep["reason"]}; checking the webcam the old way')
        return back()
    ref_path = os.path.join(d, 'camera_ref.jpg')
    if new is not cam and kin is not None and q0 is not None and os.path.exists(ref_path):
        a = rep['arm'] = arm_agrees(cam, new, kin, q0, img, cv2.imread(ref_path))
        if a['verdict'] == 'page_moved':
            say('the marker page moved, not the webcam (the arm at rest did not move in the picture): put the page '
                'back or register it again (python -m home.marker --register)')
            return back()
        if a['verdict'] != 'agrees':
            say('the marker says the webcam moved but the arm at rest does not clearly confirm it: checking the old way')
            return back()
    if new is not cam:
        say(f'the webcam moved (marker, {rep["used"]} corners): view {rep["view_shift_px"]:.0f} px, camera '
            f'{rep["camera_moved_mm"]:.0f} mm and {rep["camera_turned_deg"]:.1f} deg; followed it')
        new.save(os.path.join(d, 'camera.json'))
    if refresh_ref:
        cv2.imwrite(ref_path, img)
    return new


# ------------------------------------------------------------------------------------- the paper as a reference
def paper_reference(img, src, d=CALIB, marker=None):
    """The paper's white and the printed black in img, as a colour reference: dict(white_bgr, black_bgr,
    white_clipped, clipped_frac, contrast, n_white, n_black), or None when the board is not found. src: a detect()
    result for img, or the CamModel valid for img (with marker.json). White: the page's margins beside and below the
    board, 3-12 mm from it; black: the middle of the black squares. The darker part of the white samples and the
    lighter part of the black ones are left out (an object, a hand or a shadow over part of them)."""
    if isinstance(src, CamModel):
        m = marker if marker is not None else load_marker(d)
        if m is None:
            return None
        to_px = lambda B: src.project(board_to_robot(m, B))
    else:
        if src is None or src['n'] < 6:
            return None
        H, _ = cv2.findHomography(BOARD_XY[src['ids']], src['uv'])
        if H is None:
            return None
        to_px = lambda B: cv2.perspectiveTransform(np.asarray(B, float).reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = img.shape[:2]
    masks = dict(black=np.zeros((h, w), np.uint8), white=np.zeros((h, w), np.uint8))
    s, (nc, nr) = SQUARE_MM / 1000, SQUARES
    rect = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    for i in range(nc):
        for j in range(nr):
            if (i + j) % 2 == 0:                               # the black squares (the top-left one is black)
                cv2.fillConvexPoly(masks['black'], np.round(to_px(rect((i + .2) * s, (j + .2) * s, (i + .8) * s,
                                                                       (j + .8) * s))).astype(np.int32), 1)
    W, Hb, a, b = nc * s, nr * s, 0.003, 0.012
    for r in (rect(-b, 0, -a, Hb), rect(W + a, 0, W + b, Hb), rect(0, Hb + a, W, Hb + 0.009)):
        cv2.fillConvexPoly(masks['white'], np.round(to_px(r)).astype(np.int32), 1)
    out = {}
    k = np.ones((3, 3), np.uint8)
    for name, keep_lo in (('white', True), ('black', False)):
        pix = img[cv2.erode(masks[name], k) > 0].reshape(-1, 3).astype(float)
        if len(pix) < 20:
            return None
        g = pix.mean(1)
        sel = pix[g >= np.percentile(g, 40)] if keep_lo else pix[g <= np.percentile(g, 60)]
        out[name] = sel
        out['n_' + name] = int(len(pix))
    wb, bb = np.median(out['white'], 0), np.median(out['black'], 0)
    clipped = float((out['white'].max(1) >= 250).mean())
    return dict(white_bgr=np.round(wb, 1).tolist(), black_bgr=np.round(bb, 1).tolist(), white_clipped=clipped > 0.05,
                clipped_frac=round(clipped, 3), contrast=round(float(wb.mean() - bb.mean()), 1),
                n_white=out['n_white'], n_black=out['n_black'])


def meter_exposure(read, uvc, target=200, tol=12, max_steps=8, settle=3, say=print):
    """Set the webcam's manual exposure so that the paper's white reads about target (its brightest channel, 0-255)
    without clipping. read(): a frame (BGR); uvc: a home.uvc.UVC (anything with get, set and info). The webcam takes
    a few frames to apply a new exposure: settle frames are dropped after each change. Returns dict(ok, exposure,
    white, steps) (ok False with a reason when the board is not seen or the exposure hit its limit)."""
    info = uvc.info('exposure')
    lo = info.get('min') if isinstance(info.get('min'), int) else 1
    hi = info.get('max') if isinstance(info.get('max'), int) else 10000
    if uvc.get('ae_mode') != 1:
        uvc.set('ae_mode', 1)
    e = int(uvc.get('exposure'))
    steps = []
    for _ in range(max_steps):
        for _ in range(settle):
            read()
        img = read()
        ref = paper_reference(img, detect(img))
        if ref is None:
            return dict(ok=False, exposure=e, steps=steps, reason='the marker board is not seen')
        white = max(ref['white_bgr'])
        steps.append(dict(exposure=e, white=white, clipped=ref['white_clipped']))
        if not ref['white_clipped'] and abs(white - target) <= tol:
            return dict(ok=True, exposure=e, white=white, steps=steps)
        ratio = 0.5 if ref['white_clipped'] else float(np.clip(target / max(white, 1.0), 0.25, 4.0))
        e_new = int(np.clip(round(e * ratio), lo, hi))
        if e_new == e:
            return dict(ok=False, exposure=e, white=white, steps=steps, reason=f'exposure at its limit ({lo}-{hi})')
        uvc.set('exposure', e_new)
        e = e_new
    return dict(ok=False, exposure=e, steps=steps, reason=f'not settled in {max_steps} steps')


# ---------------------------------------------------------------------------------------------- for the simulation
def page_texture(scale_px_per_mm=5, ink=0.07):
    """The page as an RGB PNG for a MuJoCo texture (a cached file in the temp folder); returns its path. ink: the
    printed black's reflectance relative to the paper (printer black reflects some light)."""
    from PIL import Image
    img = page_image().convert('L')
    if scale_px_per_mm != PX_PER_MM:
        img = img.resize((int(PAGE_MM[0] * scale_px_per_mm), int(PAGE_MM[1] * scale_px_per_mm)), Image.LANCZOS)
    img = Image.fromarray(np.round(255 * ink + (1 - ink) * np.asarray(img, float)).astype(np.uint8)).convert('RGB')
    h = hashlib.md5(img.tobytes()).hexdigest()[:10]
    p = os.path.join(tempfile.gettempdir(), f'marker_page_{h}.png')
    if not os.path.exists(p):
        img.save(p)
    return p


def page_corners_robot(centre_xy, yaw=0.0, scale=1.0, z=0.0):
    """The page's four corners (top-left, top-right, bottom-right, bottom-left of the printed page) in the robot frame,
    the page lying face up, its centre at centre_xy and its x axis (across, the text's direction) along yaw."""
    m = dict(origin=[0.0, 0.0, z], yaw=yaw, scale=scale)
    c = board_to_robot(m, np.array([[0, 0], [PAGE_MM[0], 0], [PAGE_MM[0], PAGE_MM[1]], [0, PAGE_MM[1]]]) / 1000)
    return c - c.mean(0) + np.r_[centre_xy, z]


def page_pose(centre_xy, yaw=0.0, scale=1.0, z=PAPER_Z):
    """marker.json's dict(origin, yaw, scale) for the page placed as page_corners_robot places it (the truth, in the
    simulation)."""
    tl = page_corners_robot(centre_xy, yaw, scale, z)[0]
    m0 = dict(origin=tl.tolist(), yaw=yaw, scale=scale)
    return dict(origin=board_to_robot(m0, np.array([BOARD_AT_MM]) / 1000)[0].tolist(), yaw=yaw, scale=scale)


def add_page_to_spec(spec, centre_xy, yaw=0.0, scale=1.0, z=0.0002, name='marker_page', grey=0.85, specular=0.0):
    """The printed page lying on the table of a MuJoCo spec (sim.scene.base_spec), as a thin textured box whose top is
    at z. grey: the paper's reflectance (white paper under the scene's lights would read pure white otherwise).
    Returns the page's corners (robot frame)."""
    import mujoco
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=page_texture())
    mat = spec.add_material(name=name, rgba=[grey, grey, grey, 1], specular=specular, shininess=0.1, reflectance=0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    top = page_corners_robot(centre_xy, yaw, scale, z)                    # TL, TR, BR, BL
    bot = top - [0, 0, 0.0001]
    V = np.vstack([top, bot])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]] * 2, float)
    # faces wound so that their normals point out (the top's up)
    F = [[0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
         [3, 0, 4], [3, 4, 7]]
    if np.cross(top[1] - top[0], top[3] - top[0])[2] > 0:                  # mirrored page: wind the other way
        F = [f[::-1] for f in F]
    spec.add_mesh(name=name, uservert=V.ravel().tolist(), userface=np.ravel(F).tolist(),
                  usertexcoord=uv.ravel().tolist())
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=name, contype=0,
                            conaffinity=0, group=1, density=0)
    return top


# ---------------------------------------------------------------------------------------------------------- CLI
def _frame(a):
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f'cannot read {a.image}')
        return img
    from home.auto import open_camera                     # the webcam as the programs open it
    camera = open_camera(a)
    try:
        for _ in range(3):
            camera.read()
        return camera.read()
    finally:
        camera.close()


def draw(img, det, cam=None, m=None):
    vis = img.copy()
    for (u, v) in det['uv']:
        cv2.drawMarker(vis, (int(round(u)), int(round(v))), (0, 255, 0), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
    if cam is not None and m is not None:
        s = SQUARE_MM / 1000
        out = cam.project(board_to_robot(m, np.array([[0, 0], [SQUARES[0] * s, 0], [SQUARES[0] * s, SQUARES[1] * s],
                                                      [0, SQUARES[1] * s]])))
        cv2.polylines(vis, [np.round(out).astype(np.int32)], True, (0, 200, 255), 1, cv2.LINE_AA)
        for (u, v) in cam.project(board_to_robot(m, BOARD_XY)):
            cv2.circle(vis, (int(round(u)), int(round(v))), 4, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f'marker: {det["n"]} of {N_CORNERS} corners', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--print', dest='do_print', action='store_true', help='write the printable page')
    g.add_argument('--register', action='store_true', help='measure the page where it lies: marker.json')
    g.add_argument('--check', action='store_true', help='the camera from the board now (changes nothing)')
    ap.add_argument('--image', default=None, help='a webcam frame (default: grab one from the webcam)')
    ap.add_argument('--ruler-mm', type=float, default=None,
                    help='--register: what the 100 mm ruler on your print measures (checks camera.json against it)')
    ap.add_argument('--out', default=RESULTS, help='where --print writes (default results/)')
    ap.add_argument('--calib-dir', default=CALIB)
    ap.add_argument('--camera', default='browser', help='"browser" or an index (as the programs)')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    a = ap.parse_args()
    if a.do_print:
        pdf, png = write_page(a.out)
        print(f'{pdf}\n{png}\nprint at 100 % / actual size; the ruler must measure 100 mm; squares {SQUARE_MM:.1f} mm')
        return 0
    d = a.calib_dir
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    img = _frame(a)
    det = detect(img)
    if a.register:
        try:
            m, rep = register(img, cam, d, ruler_mm=a.ruler_mm)
        except RuntimeError as e:
            cv2.imwrite(os.path.join(d, 'marker_seen.jpg'), draw(img, det))
            raise SystemExit(str(e))
        cv2.imwrite(os.path.join(d, 'marker_seen.jpg'), draw(img, det, cam, m))
        print(f'registered: {os.path.join(d, MARKER_FILE)}')
        print(f'  square: measured {rep["square_mm"]:.2f} mm, nominal {SQUARE_MM:.1f} mm ({100 * rep["scale"]:.1f} %: '
              f'the printed size is what counts)' +
              (f'; the ruler says {rep["square_mm_ruler"]:.2f} mm' if rep['square_mm_ruler'] else ''))
        print(f'  board centre at x {rep["centre_cm"][0]:.1f}, y {rep["centre_cm"][1]:.1f} cm, turned '
              f'{rep["yaw_deg"]:.1f} deg; {rep["corners"]} of {N_CORNERS} corners, fit {rep["reprojection_px"]:.2f} px')
        for w in rep['warnings']:
            print(f'  warning: {w}')
        print(f'  picture: {os.path.join(d, "marker_seen.jpg")}')
        return 0
    new, rep = camera_from_marker(img, cam, d, det=det)
    print(json.dumps(rep, indent=1))
    ref = paper_reference(img, det)
    print('paper:', ref)
    cv2.imwrite(os.path.join(d, 'marker_seen.jpg'), draw(img, det, new or cam, load_marker(d)))
    return 0 if new is not None else 1


if __name__ == '__main__':
    raise SystemExit(main())
