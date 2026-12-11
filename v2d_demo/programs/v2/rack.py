"""Plate into a dish rack (sim/rack.py), on action library v2.

What is task-specific here:
- Seeing the plate (a flat ring of depth points on the table: its outline and the inner edge of its brim) and the
  rack (its outline, the row of fins inside it, plates already standing in it) with the fixed depth camera.
- The grasp: pointing down at the plate's far edge, the fixed jaw inside the well against the well wall, the moving
  jaw outside the rim (the owner's bowl rim grasp, home/rimgrasp.py, applied across a plate's brim).
- Standing the plate up: tilting the gripper until it points horizontally away from the base turns the plate on
  its edge, hanging below the jaws, its face towards the robot. A 5-axis arm can only do this towards a slot whose
  row points at the base (see sim/rack.py).
- Filling the rack from the far end, so the gripper never reaches over a standing plate.

From the videos (skill_rack.json; a pot and a cup put into a dish rack by a person, episodes 27 and 12, episode 13
as a check): the dish is turned during the carry, starting right after the lift and finished before the final
descent; its bottom crosses into the rack 0.53 dish heights above the rack's top; the final descent starts 0.11
dish heights above it at about 6.7 cm/s (here x TIME_SCALE slower), and the hand waits 0.55 s before letting go.
"""
import cv2
import numpy as np

from actions2 import *

ROI = (0.04, 0.40, -0.30, 0.22)
HOOK = 0.002                       # the fixed pad's bottom this far below the plate's top, inside the well: it then
                                   # presses on the steep step where the well meets the rim, level with where the
                                   # moving pad presses on the rim's edge: a parallel pinch across the rim. Deeper,
                                   # the pad meets the sloping wall, which wedges the plate down once it is lifted:
                                   # the pad slides up to the rim's inner corner and the plate, pinched corner to
                                   # corner, rolls out of the jaws (contacts dumped on dev seed 1004)
TABLE_CLEAR = 0.015                # the plate's lowest point at least this high while it turns
SEAT_ABOVE = 0.002                 # plate's lowest point this far above the rack floor at the end of the descent
SEAT_ABOVE_SEEN = 0.004            # ... when the lowest point is measured (the very bottom is rarely seen)
STEP_OFF = 0.004                   # after opening: fixed pad this far down off the well wall
BACK_OUT = 0.045                   # ... then this far back towards the base, out of the well
GRIP_DEEPER = 0.006               # jaw target this much inside the plate's edge-to-wall width: the moving jaw swings in
APPROACH_CLEAR = 0.010   # the fixed pad goes down this far inside the lip, then the centring close slides it out:
                         # a plate seen 5.6 mm off put a 6 mm clearance on the lip's edge (seed 1030)
                                   # under the overhanging brim, so its encoder reads 3-4 mm narrower than the gap at
                                   # the brim (measured, seed 1004); without this it stops on its target before it
                                   # has pushed the plate's well wall against the fixed jaw
HOLD_MARGIN_MM = 1.5               # still holding while the jaw is this far short of its target
LOOK_BAND = 0.03                   # hanging-plate points at least this far below the TCP (the jaws are above)
VOX = 0.004                        # background subtraction: a point within one voxel of the first look's is old
MAX_LEAN_FIX = 0.45                # rad: a larger measured lean is not trusted


def upright_R(az, theta=np.pi / 2):
    """The grasp orientation (pointing down, closing axis at azimuth az) tilted by theta about the horizontal axis
    square to az: theta = pi/2 points the gripper horizontally away from the base (the plate stands on its edge)."""
    t = np.array([-np.sin(az), np.cos(az), 0.0])
    return rot(t, -theta) @ topdown_R(az)


def tcp_for(ref, ref_local, R):
    return np.asarray(ref, float) - R @ ref_local


# ---------------------------------------------------------------------- perception
def fit_outline_circle(xy, c0, n_bins=36):
    """Circle through the outermost point of each angular sector around c0 (the outline of a round object)."""
    v = xy - c0
    ang = np.arctan2(v[:, 1], v[:, 0])
    d = np.linalg.norm(v, axis=1)
    k = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    pts = []
    for b in range(n_bins):
        m = k == b
        if m.sum() >= 3:
            i = np.nonzero(m)[0][np.argsort(d[m])[-2]]          # second outermost: one stray point does not count
            pts.append(xy[i])
    pts = np.array(pts)
    if len(pts) < 8:
        return None
    A = np.c_[2 * pts, np.ones(len(pts))]
    sol = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    c = sol[:2]
    return c, float(np.sqrt(sol[2] + c @ c))


def find_plate(objs):
    """The plate lying on the table: a low, round object 8-14 cm across. Its outline circle, the inner edge of its
    brim (where its points stop: the well's floor is below the camera's 6 mm cut) and its top height."""
    cands = [o for o in objs if o['top'] < 0.03 and 0.08 < o['length'] < 0.15 and 0.08 < o['width'] < 0.15]
    if not cands:
        return None
    o = max(cands, key=lambda o: o['n'])
    Q = o['P']
    c, R = o['center'], 0.5 * (o['length'] + o['width']) / 2
    for _ in range(2):
        fit = fit_outline_circle(Q[:, :2], c)
        if fit is None:
            return None
        c, R = fit
    d = np.linalg.norm(Q[:, :2] - c, axis=1)
    # the well's profile, all round (the plate is round; the camera sees some sides of the well's wall well):
    # median height per 1 mm ring
    edges = np.arange(0.0, R + 0.001, 0.001)
    k = np.digitize(d, edges) - 1
    prof = np.array([(edges[i] + 0.0005, float(np.median(Q[k == i, 2]))) for i in range(len(edges) - 1)
                     if (k == i).sum() >= 5]).reshape(-1, 2)
    # its top: the flat rim's height, the median over the rim's rings (a high percentile of all the points lies
    # about two noise widths above the surface: +3.1 to +3.6 mm on dev seeds 1000-1005)
    rim = prof[(prof[:, 0] > R - 0.010) & (prof[:, 0] < R - 0.003)] if len(prof) else prof
    top = float(np.median(rim[:, 1])) if len(rim) >= 3 else float(np.percentile(Q[:, 2], 90))
    return dict(c=c, R=R, r_in=float(np.percentile(d, 3)), top=top, n=len(Q), profile=prof)


def wall_radius_at(plate, z):
    """Radius of the well's wall at height z, from the plate's profile: the outermost ring inside the brim whose
    median height is still below z (the wall rises outwards)."""
    prof = plate['profile']
    if len(prof) == 0:
        return plate['r_in']
    inner = prof[prof[:, 1] < z]
    inner = inner[inner[:, 0] < plate['R'] - 0.004]
    return float(inner[:, 0].max()) if len(inner) else plate['r_in']


def peaks_1d(u, lo, hi, bin_=0.001, min_sep=0.012, min_frac=0.25):
    h, e = np.histogram(u, bins=np.arange(lo, hi + bin_, bin_))
    h = np.convolve(h, np.ones(5) / 5, mode='same')
    order = np.argsort(-h)
    out = []
    for i in order:
        if h[i] < min_frac * h.max():
            break
        if all(abs(i - j) * bin_ >= min_sep for j in out):
            out.append(i)
    return sorted((e[i] + bin_ / 2) for i in out)


def fit_comb(qu, lo, hi, plate_t, standing, bin_=0.001):
    """Fins along the row from the positions qu of points near the fins' tops: the evenly spaced comb (spacing at
    least the plate's thickness + 8 mm) whose teeth sit on the most points, scored only outside the stretches
    where a plate already stands (standing: those plates, where each is at the fins' top and at the floor), with
    each standing plate between two teeth and no two in the same slot (seed 1030: a comb twice too wide). Returns (fin positions, spacing, scored teeth positions)
    or None."""
    e = np.arange(lo, hi + bin_, bin_)
    H = np.convolve(np.histogram(qu, bins=e)[0], np.ones(3) / 3, mode='same')
    x = e[:-1] + bin_ / 2
    valid = np.ones(len(x), bool)
    for pl in standing:
        valid &= ~((x > pl['fin'] - plate_t / 2 - 0.003) & (x < pl['fin'] + plate_t / 2 + 0.003))
    if valid.sum() < 10 or H[valid].max() <= 0:
        return None
    Hn = H / H[valid].max()
    best = None
    for p in np.arange(plate_t + 0.008, 0.06, 0.0002):
        for ph in np.arange(0.0, p, 0.0005):
            t = np.arange(lo + ph, hi, p)
            i = np.clip(np.round((t - x[0]) / bin_).astype(int), 0, len(x) - 1)
            ok = valid[i]
            sc = float((Hn[i[ok]] - 0.35).sum())
            if standing and len(t) > 1:              # each standing plate between two fins, one plate per slot
                mid = (t[:-1] + t[1:]) / 2
                k = [int(np.argmin(np.abs(mid - pl['fin']))) for pl in standing]
                sc -= sum(1.0 for pl, k_ in zip(standing, k) if abs(mid[k_] - pl['fin']) > p / 2 - plate_t / 2 + 0.002)
                sc -= len(k) - len(set(k))
            if int((Hn[i[ok]] > 0.35).sum()) >= 2 and (best is None or sc > best[0]):
                best = (sc, p, t, t[ok])
    if best is None:
        return None
    _, p, t, _ = best
    # refine: the centroid of the points around each matched tooth, then a least-squares comb through them
    k_, c_ = [], []
    for k, tk in enumerate(t):
        j = int(np.clip(round((tk - x[0]) / bin_), 0, len(x) - 1))
        if not valid[j] or Hn[j] <= 0.35:
            continue
        if any(abs(tk - pl['fin']) < plate_t / 2 + 0.006 for pl in standing):
            continue                                 # a plate leaning on this fin: its face would pull the centroid
        w = (np.abs(x - tk) < 0.0025) & valid
        if H[w].sum() > 0:
            k_.append(k)
            c_.append(float((x[w] * H[w]).sum() / H[w].sum()))
    if len(k_) >= 2:
        u0, p = np.linalg.lstsq(np.c_[np.ones(len(k_)), k_], np.array(c_), rcond=None)[0]
        t = u0 + p * np.arange(len(t))
    return t, float(p), np.array(c_)


def split_plates(tu, plate_t, bin_=0.002):
    """Plates standing in the rack, from where their lower parts lie along the row (tu, sorted): one peak of the
    histogram per plate. Two peaks are two plates when a clear valley lies between them and they are farther apart
    than a plate is thick (+4 mm): neighbouring plates are a slot pitch apart, and a few stray points between them
    must not join them (seed 1028: two plates 28 mm apart read as one, its slot then taken as free)."""
    x = np.arange(tu[0] - 2 * bin_, tu[-1] + 3 * bin_, bin_)
    H = np.convolve(np.histogram(tu, np.r_[x, x[-1] + bin_])[0], [0.25, 0.5, 0.25], 'same')
    pk = [i for i in range(1, len(H) - 1) if H[i] >= 2 and H[i] >= H[i - 1] and H[i] > H[i + 1]]
    merged = True
    while merged and len(pk) > 1:
        merged = False
        for a, b in zip(pk[:-1], pk[1:]):
            valley = H[a:b + 1].min()
            if (x[b] - x[a]) < plate_t + 0.004 or valley > 0.35 * min(H[a], H[b]):
                pk.remove(a if H[a] < H[b] else b)
                merged = True
                break
    cuts = [x[a + int(np.argmin(H[a:b + 1]))] + bin_ / 2 for a, b in zip(pk[:-1], pk[1:])]
    groups = np.split(tu, np.searchsorted(tu, cuts))
    out = []
    for g in groups:                                   # within a group, a gap of over 8 mm still splits off strays
        for h in np.split(g, np.nonzero(np.diff(g) > 0.008)[0] + 1):
            if len(h) >= 8:
                out.append(float(np.median(h)))
    return out


def find_rack(objs, plate_t):
    """The rack: the object with a large footprint and walls (top over 4 cm). Its outline rectangle (the row axis is
    the side closer to pointing at the base: the set-up rule), wall top, floor height, the fins along the row (a
    comb: regular spacing), the slots between them and which slots already hold a plate (points well above the
    walls). Returns a dict or (None, why)."""
    racks = [o for o in objs if o['top'] > 0.04 and min(o['length'], o['width']) > 0.08]
    if not racks:
        return None, 'no rack'
    Q = max(racks, key=lambda o: o['length'] * o['width'])['P']
    low = Q[Q[:, 2] < 0.075]
    (cx, cy), (w1, w2), ang = cv2.minAreaRect(low[:, :2].astype(np.float32))
    a = np.radians(ang)
    e1, e2 = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array([cx, cy])
    rad = c / np.linalg.norm(c)
    u, (Lu, Lv) = (e1, (w1, w2)) if abs(e1 @ rad) > abs(e2 @ rad) else (e2, (w2, w1))
    if u @ rad < 0:
        u = -u
    v = np.array([-u[1], u[0]])
    qu, qv = (Q[:, :2] - c) @ u, (Q[:, :2] - c) @ v
    rim = (np.abs(qv) > Lv / 2 - 0.008) | (np.abs(qu) > Lu / 2 - 0.008)
    z_wall = float(np.percentile(Q[rim & (Q[:, 2] < 0.075), 2], 95))
    inner = (np.abs(qv) < Lv / 2 - 0.012) & (np.abs(qu) < Lu / 2 - 0.010)
    floor = float(np.percentile(Q[inner, 2], 3)) if inner.sum() > 30 else 0.008
    # plates standing in the rack: points well above the walls; their slot from their lower part
    tall = inner & (Q[:, 2] > z_wall + 0.012)
    standing = []                     # each plate standing in the rack: where it is along the row at the fins' top
    if tall.sum() > 20:               # and at the floor (a line through its points: it may lean)
        low = tall & (Q[:, 2] < z_wall + 0.04)
        sel = low if low.sum() > 10 else tall
        z_ref = float(np.median(Q[sel, 2]))
        lines = [(c0, 0.0) for c0 in split_plates(np.sort(qu[sel]), plate_t)]
        U, Z = qu[tall], Q[tall, 2] - z_ref
        for _ in range(3):
            pred = np.array([a + b * Z for a, b in lines]).reshape(len(lines), -1)
            lab = np.argmin(np.abs(U - pred), 0) if lines else None
            for k, (a, b) in enumerate(lines):
                m = (lab == k) & (np.abs(U - pred[k]) < 0.015)
                if m.sum() >= 8 and np.ptp(Z[m]) > 0.02:
                    b_, a_ = np.polyfit(Z[m], U[m], 1)
                    lines[k] = (float(a_), float(np.clip(b_, -0.6, 0.6)))      # leaning 30 degrees at most
        standing = [dict(fin=a + b * (z_wall - 0.012 - z_ref), bottom=a + b * (floor - z_ref),
                         lean_deg=float(np.degrees(np.arctan(b)))) for a, b in lines]
    occ_u = [pl['fin'] for pl in standing]
    # fins: thin lines across the row, a little below the walls' top. A comb: evenly spaced teeth. The faces of
    # plates already standing in the rack make peaks of their own (seed 1000: 5 slots found for 4), so the comb is
    # fitted only where no plate stands, by a grid search over spacing and phase.
    band = inner & (Q[:, 2] > z_wall - 0.022) & (Q[:, 2] < z_wall - 0.003)
    if band.sum() < 30:
        return None, 'fins not found (no points)'
    comb = fit_comb(qu[band], -Lu / 2 + 0.012, Lu / 2 - 0.012, plate_t, standing)   # clear of the end walls
    if comb is None:
        return None, 'fins not found (no comb)'
    fins, pitch, pk = comb
    slots = (fins[:-1] + fins[1:]) / 2
    occupied = [bool(any(abs(ou - su) < pitch / 2 for ou in occ_u)) for su in slots]
    return dict(c=c, u=u, v=v, Lu=Lu, Lv=Lv, z_wall=z_wall, floor=floor, fin_top=z_wall - 0.01, pitch=pitch,
                top=float(np.percentile(Q[:, 2], 99.5)), fins=fins, slots=[c + u * su for su in slots],
                occupied=occupied, occ_u=occ_u, standing=standing, peaks=pk), None


def new_points(P, P_before, vox=VOX):
    """The points of P with no point of the earlier look P_before in their voxel or the 26 around it."""
    def enc(k):
        k = k + 2048
        return (k[:, 0] * 4096 + k[:, 1]) * 4096 + k[:, 2]
    old = np.unique(enc(np.floor(P_before / vox).astype(np.int64)))
    k = np.floor(P / vox).astype(np.int64)
    near = np.zeros(len(P), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                near |= np.isin(enc(k + [dx, dy, dz]), old)
    return P[~near]


def measure_hanging(P, P_before, rack, slot_i, tcp, plate):
    """The plate hanging in the gripper above slot slot_i, from a look at it: the points that are new since the
    first look (the rack and the plates in it are background), within reach of the slot, below the jaws. The
    camera sees the plate nearly edge-on, so along the row (u) its points span its thickness. Returns the plate's
    front (the brim face, towards the base) as a line u = a + b z, its lowest point and its centre across the row
    (v), all in the rack frame, or None."""
    sc = rack['slots'][slot_i]
    u_s, v_s = float((sc - rack['c']) @ rack['u']), float((sc - rack['c']) @ rack['v'])
    Q = P[(P[:, 2] > rack['fin_top'] - 0.005) & (P[:, 2] < tcp[2] - LOOK_BAND)]
    qu, qv = (Q[:, :2] - rack['c']) @ rack['u'], (Q[:, :2] - rack['c']) @ rack['v']
    near = (np.abs(qu - u_s) < 0.045) & (np.abs(qv - v_s) < plate['R'] + 0.015)
    Q = new_points(Q[near], P_before)
    if len(Q) < 40:
        return None
    return fit_hanging(Q, rack, tcp)


def fit_hanging(Q, rack, tcp):
    qu, qv, z = (Q[:, :2] - rack['c']) @ rack['u'], (Q[:, :2] - rack['c']) @ rack['v'], Q[:, 2]
    z_low = float(np.percentile(z, 1))
    zs, fs = [], []
    edges = np.arange(z_low + 0.002, tcp[2] - LOOK_BAND, 0.003)
    for a, b in zip(edges[:-1], edges[1:]):
        k = (z >= a) & (z < b)
        if k.sum() >= 4:
            zs.append((a + b) / 2)
            fs.append(float(np.percentile(qu[k], 5)))
    if len(zs) < 4:
        return None
    zs, fs = np.array(zs), np.array(fs)
    fit = np.polyfit(zs, fs, 1)
    ok = np.abs(np.polyval(fit, zs) - fs) < 0.003                    # one refit without the outliers
    if ok.sum() >= 4:
        fit = np.polyfit(zs[ok], fs[ok], 1)
    bottom = z < z_low + 0.008
    return dict(slope=float(fit[0]), a=float(fit[1]), z_low=z_low, v_c=float(np.median(qv[bottom])), n=len(Q),
                n_bins=len(zs), Q=Q)


def hanging_fix(meas, rack, slot_i, tcp, plate, az, theta):
    """From a measurement of the hanging plate: the gripper tilt (theta, about the horizontal axis square to az)
    that stands the plate vertical, and the TCP move (along the row, across it) that puts the middle of its
    thickness over the slot centre at its lower part. Returns (theta_new, tcp_new, z_low_new) where z_low_new is
    the plate's lowest point after the change."""
    sc = rack['slots'][slot_i]
    u_s, v_s = float((sc - rack['c']) @ rack['u']), float((sc - rack['c']) @ rack['v'])
    d_th = float(np.clip(np.arctan(meas['slope']), -MAX_LEAN_FIX, MAX_LEAN_FIX))
    t = np.array([-np.sin(az), np.cos(az), 0.0])
    Rt = rot(t, -d_th)                                           # what the change of theta does to the plate
    Q = tcp + (meas['Q'] - tcp) @ Rt.T
    m2 = fit_hanging(Q, rack, tcp) or meas
    z_low = m2['z_low']
    z_mid = z_low + min(0.02, plate['R'] / 2)                     # its part that enters between the fins
    mid = m2['a'] + m2['slope'] * z_mid + plate['top'] / 2        # front + half the plate's height = its middle
    du = u_s - mid
    dv = v_s - m2['v_c']
    dv = float(np.clip(dv, -0.02, 0.02)) if abs(dv) > 0.003 else 0.0
    return theta + d_th, tcp + np.r_[rack['u'] * du + rack['v'] * dv, 0.0], z_low, dict(
        d_theta_deg=round(np.degrees(d_th), 1), du_mm=round(du * 1000, 1), dv_mm=round(dv * 1000, 1))


# ---------------------------------------------------------------------- planning
def carry_heights(plate, rack, sk):
    """Plate-centre heights: while carried over the rack (its bottom over the walls by the video's clearance), at
    the start of the final descent (its bottom over the fins by the video's hover clearance) and seated."""
    D = 2 * plate['R']
    carry = rack['z_wall'] + sk['clearance_at_enter_over_dish_height'] * D + plate['R']
    fin_top = rack['fin_top']
    hover = max(fin_top + 0.008, fin_top + sk['hover_clearance_over_dish_height'] * D) + plate['R']
    seat = rack['floor'] + SEAT_ABOVE + plate['R']
    return carry, hover, seat


def lowest_point_z(tcp_z, R, ref_local, radius):
    """Height of the plate's lowest rim point for the TCP at tcp_z with orientation R (the plate lies in the
    gripper's x-y plane around ref_local)."""
    a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    rim = ref_local[None] + radius * np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    return tcp_z + float((rim @ R.T)[:, 2].min())


def holding(r, held):
    """check_holding, but a plate pivoting in the jaws lets the jaw creep in a little: still held while the jaw is
    HOLD_MARGIN_MM short of its target."""
    h = check_holding(r, held)
    return h['ok'] or h['margin_mm'] > HOLD_MARGIN_MM


def run(r, sk, max_retries=2):
    with step(r, 'look') as s:
        rgb, P = r.look(ROI)
        P_first = P
        objs = objects(P[P[:, 2] < 0.2])
        plate = find_plate(objects(P[P[:, 2] < 0.04]))     # low points only: the arm above it would join it
        if plate is None:
            r.show(rgb, texts=['no plate'])
            return s.fail('perception', why='no plate')
        rack, why = find_rack(objs, plate['top'])
        if rack is None:
            r.show(rgb, texts=[why])
            return s.fail('perception', why=why)
        free = [i for i, o in enumerate(rack['occupied']) if not o]
        r.log('detect', plate=plate['c'], radius=round(plate['R'], 4), r_in=round(plate['r_in'], 4),
              plate_top=round(plate['top'], 4), slots=[np.round(x, 4) for x in rack['slots']],
              occupied=rack['occupied'], pitch=round(rack['pitch'], 4), wall=round(rack['z_wall'], 4),
              floor=round(rack['floor'], 4), row_off_radial_deg=round(float(np.degrees(np.arccos(min(1.0, abs(
                  rack['u'] @ (rack['c'] / np.linalg.norm(rack['c']))))))), 1))
        r.show(rgb, polys=[(circle_pts(plate['c'], plate['R'], plate['top']), (0, 255, 0), True)] +
               [(np.array([np.r_[sc - rack['v'] * 0.03, rack['fin_top']], np.r_[sc + rack['v'] * 0.03, rack['fin_top']]]),
                 (0, 0, 255) if o else (255, 200, 0), False) for sc, o in zip(rack['slots'], rack['occupied'])],
               texts=[f"plate {200 * plate['R']:.1f} cm, {len(rack['slots'])} slots, {len(free)} free"])
        if not free:
            return s.fail('perception', why='no free slot')

    carry_z, hover_z, seat_z = carry_heights(plate, rack, sk)
    # slots to try: the farthest free one first (the gripper then never reaches over a standing plate)
    order = sorted(free, key=lambda i: -float(np.linalg.norm(rack['slots'][i])))
    state = dict(plate=plate)

    def poses_for(slot_i, ref_local):
        sc = rack['slots'][slot_i]
        az = float(np.arctan2(sc[1], sc[0]))
        Ru = upright_R(az)
        return [(tcp_for(np.r_[sc, z], ref_local, Ru), Ru) for z in (carry_z, hover_z, seat_z)]

    def find(attempt):
        pl = state['plate']
        if attempt > 0:
            P2 = r.look(ROI)[1]
            pl = find_plate(objects(P2[P2[:, 2] < 0.04]))
            if pl is None:
                return 'perception'
            state['plate'] = pl
        rad_ = radial(pl['c'])
        az = float(np.arctan2(rad_[1], rad_[0]))
        z_tcp = pl['top'] - HOOK + PAD_HALF_H
        rho = wall_radius_at(pl, pl['top'] - HOOK)                  # where the wall is HOOK below the top
        width = pl['R'] - rho - GRIP_DEEPER
        centre = pl['c'] + rad_ * (rho + width / 2)                 # fixed jaw's face on the wall
        r.log('grasp_geometry', rho_mm=round(rho * 1000, 1), r_in_mm=round(pl['r_in'] * 1000, 1),
              brim_mm=round((pl['R'] - rho) * 1000, 1), z_tcp_mm=round(z_tcp * 1000, 1))

        def check(plan):
            for i in order:                                   # the farthest slot the hand can reach
                ok, q = True, plan.q_at
                for p, R in poses_for(i, plan.ref_local):
                    ok_i, q = r.reach(p, R, q)
                    ok &= ok_i
                if ok:
                    return True, 0.0, dict(slot=i)
            return False, 0.0, dict(slot=None)
        plan = plan_grasp(r, centre, width, pl['top'], z=z_tcp, ref=np.r_[pl['c'], pl['top'] / 2],
                          az=[az + np.radians(o) for o in (0, 8, -8, 15, -15)], check=check, first_ok=True,
                          clear=APPROACH_CLEAR)
        if plan.ok:
            transit(plan)
        return plan

    def transit(plan):
        # r.grasp moves the joints from where the arm is straight to the pre-grasp pose. From home the pan swings
        # across the rack's direction, and that swing can pass low over the rack and catch on its wall (seed 1005;
        # going over it is out of reach with plates standing in it). Swing first at a radius inside the rack's near
        # edge, at the grasp's direction, then go out and down to the grasp.
        corners = [rack['c'] + su * rack['u'] * rack['Lu'] / 2 + sv * rack['v'] * rack['Lv'] / 2
                   for su in (-1, 1) for sv in (-1, 1)]
        near = min(float(np.linalg.norm(x)) for x in corners)
        rad_ = radial(plan.above)
        dist = min(float(np.linalg.norm(plan.above[:2])), near - 0.05)
        for z in (0.10, 0.12, 0.08, 0.06):
            ok, q = r.reach(np.r_[rad_ * dist, max(z, plan.above[2])], plan.R, plan.q_pre)
            if ok:
                r.move_joints(q, 1.2)
                return
        r.log('transit_unreachable', near_mm=round(near * 1000, 1), dist_mm=round(dist * 1000, 1))

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=max_retries, set_down=0.003, track_max=None)
        if held is None:
            return s.fail(why)
        slot_i = held.plan.info['slot']
        plate = state['plate']
        s.note(slot=slot_i, ref_local_mm=np.round(held.ref_local * 1000, 1).tolist())

    sc = rack['slots'][slot_i]
    az_s = float(np.arctan2(sc[1], sc[0]))
    loc = held.ref_local
    T_turn = 2.4
    with step(r, 'turn up') as s:
        # rise and tilt the gripper together, the tilt held back so the plate's lowest point stays above the table
        p0 = r.tcp()
        az0 = held.plan.az
        z1 = tcp_for(np.r_[0, 0, carry_z], loc, upright_R(az0))[2]

        def theta(u):
            z = p0[2] + min_jerk(u) * (z1 - p0[2])
            th = np.pi / 2 * min_jerk(min(1.0, u / 0.85))
            while th > 0 and lowest_point_z(z, upright_R(az0, th), loc, plate['R']) < TABLE_CLEAR:
                th -= 0.02
            return max(th, 0.0)
        ok, worst = r.follow(lambda u: p0 + [0, 0, min_jerk(u) * (z1 - p0[2])], lambda u: upright_R(az0, theta(u)),
                             T_turn, w_rot=0.5)
        if theta(1.0) < np.pi / 2 - 0.05:
            return s.fail('unreachable', why='cannot turn the plate up at this height')
        if not holding(r, held):
            return s.fail('dropped', gap_now_mm=r.gap() * 1000)

    with step(r, 'carry over the rack') as s:
        pa = r.tcp()
        pb = tcp_for(np.r_[sc, carry_z], loc, upright_R(az_s))
        ra, rb_ = np.hypot(*pa[:2]), np.hypot(*pb[:2])
        ta, tb = np.arctan2(pa[1], pa[0]), np.arctan2(pb[1], pb[0])
        arc = abs(tb - ta) * (ra + rb_) / 2 + abs(rb_ - ra)
        T_sw = max(1.5, arc / V_CARRY)

        def p_sw(u):
            k = min_jerk(u)
            rr, tt = ra + k * (rb_ - ra), ta + k * (tb - ta)
            return np.r_[rr * np.cos(tt), rr * np.sin(tt), pa[2] + k * (pb[2] - pa[2])]
        ok, worst = r.follow(p_sw, lambda u: upright_R(az0 + min_jerk(u) * wrap(az_s - az0)), T_sw, w_rot=0.5)
        s.note(worst_mm=round(worst * 1000, 1))
        if not holding(r, held):
            return s.fail('dropped', gap_now_mm=r.gap() * 1000)

    with step(r, 'look at the plate') as s:
        # the plate can turn in the jaws (up to ~15 deg seen) and the camera's calibration shifts the rack and the
        # plate alike: measure the hanging plate against the slot seen in the first look, with the same camera
        Ru = upright_R(az_s)
        ph = tcp_for(np.r_[sc, hover_z], loc, Ru)
        r.move_line(ph, Ru, max(0.8, (pb[2] - ph[2]) / 0.05))
        r.hold(0.3)
        theta, z_low = np.pi / 2, None
        for k in range(2):
            meas = measure_hanging(r.look(ROI)[1], P_first, rack, slot_i, r.tcp(), plate)
            if meas is None:
                r.log('hanging_plate', look=k, found=False)
                break
            th_new, ph_new, z_low_new, fix = hanging_fix(meas, rack, slot_i, r.tcp(), plate, az_s, theta)
            r.log('hanging_plate', look=k, found=True, lean_deg=round(np.degrees(np.arctan(meas['slope'])), 1),
                  z_low_mm=round(meas['z_low'] * 1000, 1), n=meas['n'], **fix)
            if k == 1 and abs(fix['du_mm']) < 1.5 and abs(fix['d_theta_deg']) < 2.0:
                z_low = meas['z_low'] - r.tcp()[2]
                break
            lift = max(0.0, rack['fin_top'] + 0.006 - z_low_new)       # keep its bottom over the fins
            ph_new = ph_new + [0, 0, lift]
            Rn = upright_R(az_s, th_new)
            ok_r, _ = r.reach(ph_new, Rn)
            if not ok_r:
                r.log('hanging_plate', look=k, fix_unreachable=True)
                break
            r.move_line(ph_new, Rn, 0.8)
            r.hold(0.3)
            theta, ph, z_low = th_new, ph_new, z_low_new + lift - r.tcp()[2]
        s.note(theta_deg=round(np.degrees(theta), 1))

    with step(r, 'into the slot') as s:
        Ru = upright_R(az_s, theta)
        if z_low is not None:                    # measured: the plate's lowest point this far below the TCP
            pz = np.r_[ph[:2], rack['floor'] + SEAT_ABOVE_SEEN - z_low]
        else:
            pz = tcp_for(np.r_[sc, seat_z], loc, Ru)
        effort = r.servo_effort()
        v_desc = sk['final_descent_speed_mps'] / TIME_SCALE
        T_d = max(1.0, (ph[2] - pz[2]) / v_desc)
        seated, off, worst, search = r.insert(ph[:2], ph[2], pz[2], T_d, Ru, lambda u: 1 - min_jerk(u),
                                              search_axis=rack['u'])
        s.note(seated=bool(seated), offset_mm=np.round(np.asarray(off) * 1000, 1).tolist(),
               worst_mm=round(worst * 1000, 1), search=search, T_descent=round(T_d, 2))
        r.hold(sk['release_wait_s'] * TIME_SCALE)

    with step(r, 'let go'):
        r.relax(Ru, effort)
        r.open(held.plan.gap_open, 0.4)
        r.hold(0.2)
        p = r.tcp()
        r.move_line(p - [0, 0, STEP_OFF], Ru, 0.4)
        back = Ru[:, 2]                                         # gripper z axis: towards the base
        r.move_line(p - [0, 0, STEP_OFF] + back * BACK_OUT, Ru, 1.0)
        r.move_line(r.tcp() + [0, 0, 0.04], Ru, 0.6, w_rot=0.1)
        r.home()

    with step(r, 'check'):
        rgb, P = r.look(ROI)
        rk, _ = find_rack(objects(P[P[:, 2] < 0.2]), plate['top'])
        if rk is not None:
            r.log('check', occupied=rk['occupied'], n_slots=len(rk['slots']))
    return None
