"""Find things on the table by colour, with the calibrated webcam: a bowl to pick (a tapered round shape fitted to
its coloured blob) and a target region to put it in (a flat coloured patch such as a tray or a mat).

Colours are named presets in OpenCV's HSV (hue 0-180), so no clicking is needed; add your own to COLOURS. They are
tested on the picture with the room's light and the webcam's exposure and white balance taken out
(lightnorm.normalise: white made neutral and about 230 of 255), not on the raw picture, so that they hold when the
light changes (home/test_lighting.py checks that). Every finder takes an optional white_bgr: the colour a known white
reads in this picture (the calibration board's paper); without it the white is estimated from the picture.
Positions are in the robot frame (metres): x forward from the pan axis, y to the robot's left, z up from the table.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from . import lightnorm


@dataclass(frozen=True)
class Colour:
    """A colour preset, tested on the normalised picture (white neutral at about V 230; OpenCV HSV, hue 0-180).
    hue: (lo, hi), lo > hi wraps round red. The table-relative tests use the whole picture's median brightness and
    saturation (the table's, as it fills most of the picture): above_table, at least that much brighter (V); vivid, at
    least that many times as saturated (S); dim_ok: on a dark table v_min drops to that much above the table's V (the
    shaded side of a coloured thing on a black cloth is dark but still coloured). dark: the thing is dark rather than coloured (v_max applies, scaled down
    on a dark table, where nothing is darker). g_dominant: green above red and blue (not the pink table, not white
    paper). pale: the thing is pale enough to read white where lit or overexposed: find_bowl takes the bright,
    weakly coloured pixels joined to its colour into its blob. also: another Colour that counts too (a second shade)."""
    hue: tuple
    s_min: int = 0
    v_min: int = 0
    s_max: int = 255
    v_max: int = 255
    above_table: float = None
    vivid: float = None
    dim_ok: float = None
    dark: bool = False
    g_dominant: bool = False
    pale: bool = False
    also: 'Colour' = None


# Before 2026-12-13 the presets were tested on the raw picture and broke when the light changed: the pale pot read
# white, the pink plate salmon, the orange bowl pink (home/test_lighting.py measures it).
COLOURS = {
    'blue': Colour((88, 130), s_min=70, v_min=15),           # the blue bowl: hue 95-107 normalised, saturation 120+
    'green': Colour((28, 95), s_min=15, v_min=60, g_dominant=True, dim_ok=25),   # pale green too (a light plastic
                                                             # tray, hue 36-48; the pale pot, hue 70)
    'red': Colour((170, 8), s_min=110, v_min=40),
    'orange': Colour((4, 24), s_min=70, v_min=140, above_table=30, vivid=1.5),   # a pale (peach) orange bowl: hue
                                                             # 10-14, saturation 100-150, bright. The pink table is hue
                                                             # 172-2 normalised (saturation 30-80; lit patches 70-80),
                                                             # its shadows darker. Raw, the bowl's lit inside turned
                                                             # pink (hue 165-180) when the webcam's colour balance shifted
    'yellow': Colour((18, 35), s_min=110, v_min=60),
    'purple': Colour((125, 12), s_min=20, v_max=60, dark=True),   # a very dark plum bowl: purple hue on its lit
                                                             # rim, plain dark inside (at most 30 % of the table's V)
    'magenta': Colour((140, 172), s_min=90, v_min=60),       # toy plates (hot pink to magenta); the pink table is
                                                             # paler (s < 80)
    'teal': Colour((80, 100), s_min=80, v_min=50),           # a teal toy dish rack (only checked, never picked)
    'pink': Colour((150, 12), s_min=18, v_min=170, s_max=140, above_table=60, pale=True,   # the pale pink toy plate
                   also=Colour((140, 168), s_min=140, v_min=150)),   # on the dark red cloth: hue 165-180 and 0-3
                                                             # normalised, saturation 20-125, V 225+ (the cloth is the
                                                             # same hue but dark, and saturated, mostly 140+, where
                                                             # lit); its well, and all of it when overexposed, read
                                                             # white. Or a vivid pink (hue 140-168, not the cloth's red)
    'white': Colour((0, 180), s_max=50, v_min=160, above_table=40),   # a white dish rack (the arm is white too)
}
BOWL_COLOURS = ('blue', 'orange', 'purple')     # the bowls there are (looked for as obstacles; green is the tray)
SMOOTH_SIGMA = 1.0      # the normalised picture is smoothed this much (pixels) before its colours are tested: sensor
                        # noise and JPEG blocks otherwise break up pale colours pixel by pixel


def bowl_colours_mask(bgr, white_bgr=None):
    """Anything of any bowl colour."""
    m = np.zeros(bgr.shape[:2], bool)
    for c in BOWL_COLOURS:
        m |= colour_mask(bgr, c, white_bgr=white_bgr) > 0
    return m


def normalised(bgr, white_bgr=None):
    """(normalised BGR, its HSV, the whole picture's levels dict(v, s)) for bgr (see lightnorm), lightly smoothed."""
    light = lightnorm.light_of(bgr, white_bgr)
    n = cv2.GaussianBlur(lightnorm.normalise(bgr, light=light), (0, 0), SMOOTH_SIGMA)
    return n, cv2.cvtColor(n, cv2.COLOR_BGR2HSV), lightnorm.levels(bgr, light)


def _raw_mask(nb, hsv, lev, c):
    """bool mask of Colour c on a normalised picture (no clean-up)."""
    lo, hi = c.hue
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_ok = ((h >= lo) & (h <= hi)) if lo <= hi else ((h >= lo) | (h <= hi))
    s_min = c.s_min if c.vivid is None else max(c.s_min, c.vivid * lev['s'])
    v_min = c.v_min if c.dim_ok is None else min(c.v_min, lev['v'] + c.dim_ok)
    if c.dark:              # the hue only shows where light catches it; the rest of the thing is just dark, darker
        vmax = min(c.v_max, 0.3 * lev['v'])                     # than the table (on a black cloth nothing is)
        m = (hue_ok & (s >= s_min) & (v <= vmax)) | (v <= min(35, 0.2 * lev['v']))
    else:
        m = hue_ok & (s >= s_min) & (s <= c.s_max) & (v >= v_min) & (v <= c.v_max)
    if c.above_table is not None:   # well above the table's brightness (its pale or lit parts are not the thing)
        m &= v >= lev['v'] + c.above_table
    if c.g_dominant:
        b, g, r = (nb[..., k].astype(np.int16) for k in range(3))
        m &= (g > r + 1) & (g > b - 3)          # not the pink table (g < r), not white paper in daylight (g < b)
    if c.also is not None:
        m |= _raw_mask(nb, hsv, lev, c.also)
    return m


def _clean(m):
    m = m.astype(np.uint8) * 255
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def colour_mask(bgr, name, white_bgr=None):
    """uint8 mask (255 = of that colour) of the named COLOURS preset, tested on the normalised picture."""
    nb, hsv, lev = normalised(bgr, white_bgr)
    return _clean(_raw_mask(nb, hsv, lev, COLOURS[name]))


def pale_mask(bgr, white_bgr=None, margin=60, max_s=60):
    """Bright, weakly coloured pixels (normalised), well above the table's brightness: white things, and the lit or
    overexposed parts of pale ones."""
    _, hsv, lev = normalised(bgr, white_bgr)
    return _clean((hsv[..., 2] >= max(150, lev['v'] + margin)) & (hsv[..., 1] < max_s))


# ------------------------------------------------------------------------------------------------------- bowl
@dataclass
class BowlSpec:
    """A bowl: round, wider at the rim. Measure the rim (outside) and the height with a ruler; the foot is the
    diameter of the bottom it stands on (about half the rim for an ordinary bowl)."""
    colour: str = 'blue'
    rim_diameter: float = 0.118
    height: float = 0.053
    foot_diameter: float = 0.050
    wall: float = 0.003            # wall thickness at the rim
    name: str = 'bowl'

    @property
    def R(self):
        return self.rim_diameter / 2

    def radius_at(self, z):
        """Outer radius at height z above the table it stands on (straight-sided approximation)."""
        f = np.clip(z / self.height, 0, 1)
        return self.foot_diameter / 2 + f * (self.R - self.foot_diameter / 2)


def bowl_outline(cam, spec, c, z0, R=None):
    """Image outline (convex hull) of the bowl standing at c on a surface at height z0."""
    R = spec.R if R is None else R
    rf = spec.foot_diameter / 2 * R / spec.R
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = lambda r, z: np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full_like(a, z)]
    P = np.vstack([ring(rf, z0), ring(R, z0 + spec.height)])
    return cv2.convexHull(cam.project(P).astype(np.float32)).reshape(-1, 2)


BOWL_CANDIDATES = 3      # find_bowl fits the outline to this many of the largest blobs and keeps the best fit


def bowl_blobs(bgr, spec, ignore=None, white_bgr=None):
    """The blobs that may be the bowl: (labels, stats, centroids, [label ids, largest first]). A pale colour's blob
    takes in the bright weakly coloured pixels joined to it (Colour.pale) and must hold some of the colour itself."""
    c = COLOURS[spec.colour]
    nb, hsv, lev = normalised(bgr, white_bgr)
    col = _clean(_raw_mask(nb, hsv, lev, c))
    m = col | pale_mask(bgr, white_bgr) if c.pale else col.copy()
    if ignore is not None:
        m[ignore > 0] = 0
        col[ignore > 0] = 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    own = np.bincount(lab[col > 0], minlength=n) if c.pale else stats[:, cv2.CC_STAT_AREA]
    ids = [i for i in range(1, n) if own[i] >= 0.05 * stats[i, cv2.CC_STAT_AREA]]
    ids.sort(key=lambda i: -own[i])
    return lab, stats, cent, ids, own


def find_bowl(bgr, cam, spec, z0=0.0, reach=0.45, min_area=400, fit_size=False, ignore=None, white_bgr=None):
    """The bowl: of the largest blobs of the bowl's colour within reach (BOWL_CANDIDATES), the one the bowl's outline
    fits best, with that outline. ignore: optional uint8 mask of pixels that may hide the bowl (e.g. the arm); they
    count for neither the blob nor the outline, and 'visible' says what share of the fitted outline is outside them.
    white_bgr: a known white's colour in this picture (see lightnorm), else estimated.
    Returns None or dict(center, R, iou, visible, outline_px, z0, area_px)."""
    lab, stats, cent, ids, own = bowl_blobs(bgr, spec, ignore, white_bgr)
    cands = []
    for i in ids:
        if own[i] < min_area:
            continue
        p = cam.on_plane(cent[i][None], z0 + spec.height / 2)[0]
        if np.hypot(p[0], p[1]) > reach or p[0] < -0.05:
            continue
        cands.append(i)
        if len(cands) == BOWL_CANDIDATES:
            break
    best = None
    for i in cands:
        f = _fit_bowl(lab == i, cam, spec, z0, cent[i], fit_size, ignore)
        f['area_px'] = int(stats[i, cv2.CC_STAT_AREA])
        if best is None or f['iou'] > best['iou'] + 0.02:
            best = f
    return best


def _fit_bowl(blob_mask, cam, spec, z0, centroid, fit_size, ignore):
    """The bowl's outline fitted to one blob (bool mask): dict(center, R, iou, visible, outline_px, z0, name)."""
    # the blob may have holes (a highlight inside the bowl): compare convex hulls
    cnt, _ = cv2.findContours(blob_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnt, key=cv2.contourArea))
    x0, y0, w, h = cv2.boundingRect(hull)
    pad = 30
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    W, H = min(blob_mask.shape[1], x0 + w + pad) - X0, min(blob_mask.shape[0], y0 + h + pad) - Y0
    blob = np.zeros((H, W), np.float32)
    cv2.fillConvexPoly(blob, (hull.reshape(-1, 2) - [X0, Y0]).astype(np.int32), 1.0)
    keep = np.ones_like(blob) if ignore is None else (ignore[Y0:Y0 + H, X0:X0 + W] == 0).astype(np.float32)
    blob *= keep

    def render(c, R):
        img = np.zeros_like(blob)
        poly = bowl_outline(cam, spec, c, z0, R) - [X0, Y0]
        cv2.fillConvexPoly(img, np.round(poly * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
        return img

    def cost(x):
        R = x[2] if fit_size else spec.R
        if not 0.02 < R < 0.15:
            return 2.0
        r = render(x[:2], R) * keep
        return 1.0 - np.minimum(r, blob).sum() / max(np.maximum(r, blob).sum(), 1e-6)

    c0 = cam.on_plane(np.asarray(centroid, float)[None], z0 + spec.height)[0][:2]
    x0_ = np.r_[c0, spec.R] if fit_size else c0
    step = np.r_[0.008, 0.008, 0.006][:len(x0_)]
    sim = np.vstack([x0_] + [x0_ + np.eye(len(x0_))[k] * step[k] for k in range(len(x0_))])
    res = minimize(cost, x0_, method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=2e-4, fatol=1e-4,
                                                                 maxiter=800))
    R = float(res.x[2]) if fit_size else spec.R
    c = res.x[:2].copy()
    r = render(c, R)
    visible = float((r * keep).sum() / max(r.sum(), 1e-6))
    return dict(center=c, R=R, iou=float(1 - res.fun), visible=visible, z0=z0,
                outline_px=bowl_outline(cam, spec, c, z0, R).tolist(), name=spec.name)


# ----------------------------------------------------------------------------------------------------- target
@dataclass
class TargetSpec:
    """A flat region to put things in, found by colour. rim_height: height of its visible outer edge (its outline
    is measured there); surface: height of the floor the object will stand on."""
    colour: str = 'green'
    rim_height: float = 0.012
    surface: float = 0.010
    margin: float = 0.012          # keep the object's rim this far inside the region's edge
    name: str = 'tray'


def find_target(bgr, cam, spec, min_area=3000, white_bgr=None):
    """The largest blob of the target's colour: its outline on the table (robot frame) and the image contour."""
    m = colour_mask(bgr, spec.colour, white_bgr=white_bgr)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = [c for c in cnt if cv2.contourArea(c) >= min_area]
    if not cnt:
        return None
    c = max(cnt, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(float)
    poly = cam.on_plane(c, spec.rim_height)[:, :2]
    return dict(poly=poly, contour_px=c.tolist(), area_m2=float(abs(cv2.contourArea(poly.astype(np.float32)))),
                name=spec.name, surface=spec.surface)


def place_candidates(target, radius, step=0.01, keep_out=None, easy_reach=0.24, near=None):
    """Points inside the target where a circle of `radius` fits, best first. Best = far from the edge, but beyond
    `easy_reach` from the robot each extra cm of distance costs a cm of edge distance (far spots are hard to reach
    with the gripper vertical). keep_out(xy) -> True drops a point (e.g. too close to the robot). near: a point
    (the object's position) that the spot should be close to when the rest is equal, so that the choice does not
    jump about when the target's outline changes a little from one look to the next."""
    poly = np.asarray(target['poly'], np.float32)
    lo, hi = poly.min(0), poly.max(0)
    xs, ys = np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)
    out = []
    for x in xs:
        for y in ys:
            d = cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(x), float(y)), True)
            if d >= radius and (keep_out is None or not keep_out(np.array([x, y]))):
                score = d - max(0.0, np.hypot(x, y) - easy_reach)
                if near is not None:
                    score -= 0.08 * np.hypot(x - near[0], y - near[1])
                out.append((score, d, x, y))
    out.sort(reverse=True)
    return [(np.array([x, y]), d) for _, d, x, y in out]


def table_candidates(img, cam, target, radius, edge_clear, step=0.01, keep_out=None, reach=(0.16, 0.27), near=None,
                     clear_frac=0.97, height=0.06, margin=0.03, white_bgr=None):
    """Free spots on the table (z = 0) for an object of top radius `radius`: its centre at least `edge_clear` off
    the target region's edge (the object's radius at the height of the target's rim, plus a margin: a bowl's wide
    top may pass over a low tray rim), within comfortable reach (a gripper pointing straight down cannot go far
    out), and the space it will take (a cylinder of radius + margin up to `height`, seen at its bottom, middle and
    top: a tall thing next to it shows at its own height) on bare table in the image: nothing of any bowl's
    colour, nothing white (paper, a cup) and nothing dark. Best first: closest to `near` (where the object came from, say), then nearest
    the middle of the reach band."""
    poly = None if target is None else np.asarray(target['poly'], np.float32).reshape(-1, 1, 2)
    _, hsv, lev = normalised(img, white_bgr)
    busy = bowl_colours_mask(img, white_bgr) | (colour_mask(img, 'white', white_bgr) > 0) | \
        (hsv[..., 2] < min(60, 0.4 * lev['v']))
    busy = cv2.dilate(busy.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    out = []
    for x in np.arange(0.06, reach[1] + 1e-9, step):
        for y in np.arange(-reach[1], reach[1] + 1e-9, step):
            rho = np.hypot(x, y)
            if not reach[0] <= rho <= reach[1] or (keep_out is not None and keep_out(np.array([x, y]))):
                continue
            if poly is not None and cv2.pointPolygonTest(poly, (float(x), float(y)), True) > -edge_clear:
                continue
            rr = radius + margin
            rings = [cam.project(np.c_[x + rr * np.cos(a), y + rr * np.sin(a), np.full_like(a, z)])
                     for z in (0.0, height / 2, height)]
            m = np.zeros(busy.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(np.vstack(rings)).astype(np.int32)), 1)
            n = int(m.sum())
            inside = all(np.all((r_ >= 0) & (r_ < [busy.shape[1], busy.shape[0]])) for r_ in rings)
            if n == 0 or not inside or (busy & (m > 0)).sum() / n > 1 - clear_frac:
                continue
            score = -abs(rho - (reach[0] + reach[1]) / 2) - (0 if near is None else np.hypot(x - near[0], y - near[1]))
            out.append((score, x, y))
    out.sort(reverse=True)
    return [(np.array([x, y]), None) for _, x, y in out]


def draw(img, cam, bowl=None, target=None, place=None, place_radius=None):
    vis = img.copy()
    if target is not None:
        cv2.polylines(vis, [np.round(np.array(target['contour_px'])).astype(np.int32)], True, (60, 220, 60), 2)
    if bowl is not None:
        cv2.polylines(vis, [np.round(np.array(bowl['outline_px'])).astype(np.int32)], True, (255, 200, 0), 2)
        c = cam.project(np.r_[bowl['center'], bowl['z0']])[0]
        cv2.drawMarker(vis, (int(c[0]), int(c[1])), (255, 200, 0), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(vis, f"{bowl['name']} x {bowl['center'][0] * 100:.1f} y {bowl['center'][1] * 100:.1f} cm "
                         f"(fit {bowl['iou']:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
    if place is not None:
        a = np.linspace(0, 2 * np.pi, 48)
        z = target['surface'] if target is not None else 0.0
        ring = cam.project(np.c_[place[0] + place_radius * np.cos(a), place[1] + place_radius * np.sin(a),
                                 np.full_like(a, z)])
        cv2.polylines(vis, [ring.astype(np.int32)], True, (255, 80, 255), 2)
        cv2.putText(vis, f"place x {place[0] * 100:.1f} y {place[1] * 100:.1f} cm", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 80, 255), 2)
    return vis


def spec_dict(s):
    return asdict(s)
