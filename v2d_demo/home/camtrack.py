"""Keep the camera calibration valid when the webcam (or the board under the robot) gets nudged.

The program keeps the frame it was calibrated on (camera_ref.jpg). At every start it compares the live frame with
it, using only the table in front of the robot: the table is a plane, so the two views of it are related by a
homography whatever happened, a turn of the camera or a shift. SIFT features matched inside the workspace and a
RANSAC fit give that homography; with the lens known it gives the camera's new pose relative to the robot.
Objects that were moved (the one to pick, say) are outliers to RANSAC; most of the table must be unchanged.

If too few features agree, the program stops and asks for the camera calibration to be redone, rather than guessing.
"""
import cv2
import numpy as np
from scipy.optimize import minimize

from .vision import CamModel

WORK_W = 640                     # registration runs on frames scaled to this width


def _prep(img, s):
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g.astype(np.float32) / 255.0, (0, 0), 1.5)


def _rot(r):
    return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]


def register(cam, ref, img):
    """The camera turn R_d that best maps the reference frame onto the live one (x_live ~ K R_d K^-1 x_ref), fitted
    on scaled, blurred grey frames by normalised cross-correlation. Returns R_d, the correlation (0..1) and the
    initial pixel shift found by phase correlation."""
    s = WORK_W / ref.shape[1]
    a, b = _prep(ref, s), _prep(img, s)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    Ks = np.diag([s, s, 1.0]) @ cam.K
    Ki = np.linalg.inv(Ks)
    ones = np.ones_like(a)

    def ncc(r):
        H = Ks @ _rot(r) @ Ki
        w = cv2.warpPerspective(a, H, a.shape[::-1], flags=cv2.INTER_LINEAR)
        m = cv2.warpPerspective(ones, H, a.shape[::-1], flags=cv2.INTER_NEAREST) > 0.5
        m[:8], m[-8:], m[:, :8], m[:, -8:] = False, False, False, False
        if m.sum() < 0.3 * m.size:                       # most of the view lost: not a plausible turn
            return -1.0
        x, y = w[m], b[m]
        x, y = x - x.mean(), y - y.mean()
        v = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12))
        return v if np.isfinite(v) else -1.0

    f = Ks[0, 0]
    r0 = np.array([-np.arctan(dy / f), np.arctan(dx / f), 0.0])     # turn about the camera's x (tilt), y (pan)
    best = None
    for r_init in (r0, np.zeros(3)):
        res = minimize(lambda r: -ncc(r), r_init, method='Powell', bounds=[(-0.35, 0.35)] * 3,
                       options=dict(xtol=1e-5, ftol=1e-6, maxfev=1500))
        if best is None or res.fun < best.fun:
            best = res
    return _rot(best.x), -float(best.fun), (dx / s, dy / s)


def turned(cam, Rd):
    """The camera model turned by Rd about its own centre."""
    C = cam.center
    R = Rd @ cam.R
    out = CamModel(K=cam.K.copy(), dist=np.ravel(cam.dist).copy(), R=R, t=-R @ C, size=tuple(cam.size),
                   info=dict(cam.info or {}))
    return out, float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rd)[0])))


def workspace_mask(cam, xr=(-0.02, 0.45), yr=(-0.38, 0.38)):
    """Image region of the table in front of the robot (z = 0), as seen by cam."""
    c = np.array([[xr[0], yr[0], 0], [xr[1], yr[0], 0], [xr[1], yr[1], 0], [xr[0], yr[1], 0]])
    m = np.zeros(cam.size[::-1], np.uint8)
    cv2.fillConvexPoly(m, np.round(cam.project(c)).astype(np.int32), 255)
    return m


def plane_homography(cam, ref, img, max_dist=0.75):
    """Homography of the table plane, reference pixels -> live pixels, from SIFT matches inside the workspace."""
    sift = cv2.SIFT_create(nfeatures=4000)
    g1, g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m1 = workspace_mask(cam)
    k1, d1 = sift.detectAndCompute(g1, m1)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 20:
        return None, 0, None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < max_dist * b.distance]
    if len(good) < 20:
        return None, len(good), None
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0, maxIters=5000, confidence=0.999)
    if H is None:
        return None, 0, None
    inl = inl.ravel().astype(bool)
    q = cv2.perspectiveTransform(p1[inl][:, None], H)[:, 0]
    return H, int(inl.sum()), float(np.sqrt(((q - p2[inl]) ** 2).sum(1).mean()))


def moved(cam, H):
    """The camera model whose view of the table plane is the reference view through H."""
    K = cam.K
    G = H @ K @ np.c_[cam.R[:, 0], cam.R[:, 1], cam.t]            # plane (x, y, 1) -> live pixels
    M = np.linalg.inv(K) @ G
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if (lam * M[:, 2])[2] < 0:                                      # the table must be in front of the camera
        lam = -lam
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = U @ Vt
    return CamModel(K=K.copy(), dist=np.ravel(cam.dist).copy(), R=R, t=t, size=tuple(cam.size),
                    info=dict(cam.info or {}))


def region_shift_px(ref, img, mask):
    """How far the image moved inside mask (uint8, 1 = use) from ref to img: phase correlation on the mask's
    bounding box, grey, blurred. Returns (dx, dy) in pixels, and the peak's strength (0..1)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = lambda im: cv2.GaussianBlur(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    (dx, dy), peak = cv2.phaseCorrelate(g(ref), g(img), win)
    return (float(dx), float(dy)), float(peak)


def edge_shift_px(ref, img, mask, search=12):
    """How far the image moved inside mask from ref to img, from the edges only (Canny on the mask's bounding box,
    blurred, whole-pixel search of +-search): unlike region_shift_px, a change of light or exposure does not move
    it. Returns (dx, dy) in pixels and the normalised overlap of the edges at that shift (0..1)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    def e(im):
        g = cv2.GaussianBlur(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        return cv2.GaussianBlur(cv2.Canny(g, 40, 120).astype(np.float32), (9, 9), 0)
    fa, fb = e(ref), e(img)
    n = float(np.sqrt((fa ** 2).sum() * (fb ** 2).sum())) or 1.0
    best = max((float((np.roll(np.roll(fa, dy, 0), dx, 1) * fb).sum()) / n, dx, dy)
               for dx in range(-search, search + 1) for dy in range(-search, search + 1))
    return (float(best[1]), float(best[2])), best[0]


def follow(cam, ref, img, min_inliers=40, max_rms_px=2.5, still_px=2.5):
    """Returns (camera model valid for img, report). Raises RuntimeError when the table can't be matched."""
    H, n, rms = plane_homography(cam, ref, img)
    if H is None or n < min_inliers or rms > max_rms_px:
        raise RuntimeError(f'cannot match the table with the calibration frame ({n} features agree, rms {rms}); '
                           'redo the camera calibration')
    # how far the workspace (the table 5-35 cm in front of the robot) moved in the image
    ws = cam.project(np.array([[x, y, 0.0] for x in (0.05, 0.35) for y in (-0.25, 0.25)])).astype(np.float32)
    shift = float(np.linalg.norm(cv2.perspectiveTransform(ws[:, None], H)[:, 0] - ws, axis=1).max())
    rep = dict(features=n, rms_px=round(rms, 2), view_shift_px=round(shift, 1))
    if shift < still_px:
        return cam, rep
    new = moved(cam, H)
    rep['camera_moved_cm'] = np.round((new.center - cam.center) * 100, 1).tolist()
    return new, rep
