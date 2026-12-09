import math
import numpy as np
from actions import *

# ---------------- geometry helpers (built by hand, no reliance on rot() sign) ----

def _frame(x, z):
    """Right-handed frame with the given (near-)z column; x is orthogonalised."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    x = x / np.linalg.norm(x)
    z = z / np.linalg.norm(z)
    y = np.cross(z, x); y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _tilt(az, d, th):
    """Gripper pointing down; closing axis at azimuth az (= azimuth(d)+90 deg),
    tool z column tilted by th from up towards the horizontal direction d."""
    return _frame([math.cos(az), math.sin(az), 0.0],
                  math.cos(th) * np.array([0.0, 0.0, 1.0]) + math.sin(th) * d)


def _sm(u):
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return u * u * (3.0 - 2.0 * u)


# ------------------------------- main -------------------------------------------

def run(r, sk, **options):
    r.home()
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    r.log('cups', n=len(cups))
    for c in cups:
        r.log('cup', cx=float(c['center'][0]), cy=float(c['center'][1]),
              rad=float(c['radius']), h=float(c['height']), n=int(c['n']))

    # --- identify source (small, tall, holds beads) and target (wide, low) ------
    bs = [c for c in cups if 0.017 <= c['radius'] <= 0.030]
    bt = [c for c in cups if 0.030 < c['radius'] <= 0.050]
    src = tgt = None
    if bs and bt:
        src = max(bs, key=lambda c: c['n']); tgt = max(bt, key=lambda c: c['n'])
    elif len(cups) >= 2:
        srt = sorted(cups, key=lambda c: c['radius'])
        src, tgt = srt[0], srt[-1]
    if src is None or tgt is None:
        return 'perception'

    cs = np.array([float(src['center'][0]), float(src['center'][1])])
    ct = np.array([float(tgt['center'][0]), float(tgt['center'][1])])
    Hs = float(np.clip(src['height'], 0.050, 0.080))
    Ht = float(np.clip(tgt['height'], 0.030, 0.060))
    rs = float(np.clip(src['radius'], 0.019, 0.027))
    rt = float(np.clip(tgt['radius'], 0.030, 0.045))
    dist = float(np.linalg.norm(ct - cs))
    r.log('geom', dist=dist, Hs=Hs, Ht=Ht, rs=rs, rt=rt)
    if dist < 0.085:
        return 'perception'

    d = (ct - cs) / dist
    az = math.atan2(d[1], d[0]) + math.pi / 2.0     # closing axis perpendicular to pour dir
    cv = np.array([math.cos(az), math.sin(az)])
    R0 = _tilt(az, d, 0.0)

    # --- grasp the source cup round its body ------------------------------------
    width = 2.0 * rs + 0.004
    gap_open = 2.0 * rs + 0.024
    z_g = 0.60 * Hs
    at = np.array([cs[0], cs[1], z_g]) - np.array([cv[0], cv[1], 0.0]) * (rs + 0.007)
    closed = np.array([cs[0], cs[1], z_g]) + np.array([cv[0], cv[1], 0.0]) * 0.006
    held = False; g = None
    for attempt in range(3):
        ok1, q = r.reach(at, R0, r.seed(at))
        if not ok1:
            return 'unreachable'
        ok2, q_pre = r.reach(np.array([at[0], at[1], Hs + 0.026]), R0, q)
        if not ok2:
            return 'unreachable'
        g = r.grasp(q_pre, at, closed, R0, width, gap_open, close_s=0.6,
                    lift=0.012, check_before_lift=False)
        r.log('grasp', attempt=attempt, held=bool(g.held), closed=bool(g.closed),
              gap=float(g.gap))
        if g.held:
            held = True
            break
        r.back_off(g, up=0.035, set_down=0.004)
    if not held:
        return 'grasp_miss'
    r.checkpoint('grasped')

    # --- pour path: keep the cup's rim axis point on a line source->target ------
    # with the lip (lowest rim point) above the target mouth.
    dth = Hs - z_g                       # rim above TCP in the cup frame
    lip_h = Ht + 0.028                   # low pour: less bounce, big target mouth
    lip_xy = ct - d * 0.010
    lift = max(0.030, Ht + 0.035 - z_g)  # upright cup bottom clears the target rim
    c_s = np.array([cs[0], cs[1], Hs + lift])

    def pose(th, s, c_t):
        R = _tilt(az, d, th)
        c = c_s * (1.0 - s) + c_t * s
        return c - dth * R[:, 2], R

    def cup_pts(th, c):
        R = _tilt(az, d, th); zc = R[:, 2]
        ex = np.array([math.cos(az), math.sin(az), 0.0])
        ey = np.cross(zc, ex)
        pts = []
        for zz in (0.0, -Hs):
            for k in range(12):
                a = 2.0 * math.pi * k / 12.0
                pts.append(c + zz * zc + rs * (math.cos(a) * ex + math.sin(a) * ey))
        return np.array(pts)

    def need_dz(th, c_t):
        """Extra height so the cup never dips into the target cup or the table."""
        pts = cup_pts(th, c_s * 0.0 + c_t * 0.0 + c_t)  # placeholder (unused path)
        return 0.0

    plan = None
    for thp_deg in (100.0, 92.0, 85.0, 78.0):
        thp = math.radians(thp_deg)
        c_t = np.array([lip_xy[0] - rs * math.cos(thp) * d[0],
                        lip_xy[1] - rs * math.cos(thp) * d[1],
                        lip_h + rs * math.sin(thp)])
        # vertical offset so the tilted cup clears everything along the way
        dz = 0.0
        for k in range(13):
            th = thp * k / 12.0
            s = _sm(min(1.0, th / (0.85 * thp)))
            c = c_s * (1.0 - s) + c_t * s
            for trial in range(6):
                pts = cup_pts(th, c + np.array([0.0, 0.0, trial * dz if trial else 0.0]))
                rho = np.linalg.norm(pts[:, :2] - ct, axis=1)
                need = np.where(rho < rt + 0.012, Ht + 0.010 - pts[:, 2],
                                0.006 - pts[:, 2])
                add = float(np.max(need))
                if add <= 0.001:
                    break
                dz += add + 0.004
            if trial >= 6:
                dz = -1.0
                break
        if dz < 0.0:
            continue
        c_s2 = c_s + np.array([0.0, 0.0, dz]); c_t2 = c_t + np.array([0.0, 0.0, dz])
        # reachability of the waypoints
        okall = True
        for k in range(7):
            th = thp * k / 6.0
            s = _sm(min(1.0, th / (0.85 * thp)))
            p, R = pose(th, s, c_t2)
            ok, _q = r.reach(p, R, r.seed(p))
            if not ok:
                okall = False
                break
        r.log('plan', thp_deg=thp_deg, dz=dz, ok=okall)
        if okall:
            plan = (thp, c_s2, c_t2)
            break
    if plan is None:
        return 'unreachable'
    thp, c_s2, c_t2 = plan
    r.checkpoint('plan', thp_deg=float(math.degrees(thp)), dz=float(dz))

    def p_fn(u, c_t):
        th = thp * _sm(u)
        s = _sm(min(1.0, th / (0.85 * thp)))
        return pose(th, s, c_t)[0]

    def R_fn(u, c_t):
        th = thp * _sm(u)
        s = _sm(min(1.0, th / (0.85 * thp)))
        return pose(th, s, c_t)[1]

    # lift to the start of the pour path
    p0 = c_s2 - dth * R0[:, 2]
    r.move_line(p0, R0, 1.0)

    # tilt up + travel
    ok, w = r.follow(lambda u: p_fn(u, c_t2), lambda u: R_fn(u, c_t2), 2.4)
    r.log('tilt_up', ok=bool(ok), worst=float(w), tilt=float(math.degrees(thp)))
    # let the beads run
    r.hold(2.0)
    # small shake to empty the last beads
    th_extra = min(thp + 0.12, 1.45)
    ok2, _q = r.reach(pose(th_extra, 1.0, c_t2)[0], _tilt(az, d, th_extra), r.seed(p0))
    if ok2:
        def shake_p(u):
            th = thp + (th_extra - thp) * math.sin(math.pi * u)
            return pose(th, 1.0, c_t2)[0]

        def shake_R(u):
            th = thp + (th_extra - thp) * math.sin(math.pi * u)
            return _tilt(az, d, th)
        r.follow(shake_p, shake_R, 1.0)
    r.hold(0.6)
    # tilt back upright, back over the source
    r.follow(lambda u: p_fn(1.0 - u, c_t2), lambda u: R_fn(1.0 - u, c_t2), 2.0)
    r.checkpoint('poured')

    # --- set the empty cup back down upright ------------------------------------
    p_low = np.array([cs[0], cs[1], z_g + 0.003])
    ok, w = r.move_line(p_low, R0, 0.9)
    r.log('setdown', ok=bool(ok), worst=float(w))
    r.relax(R0)
    r.open(gap_open, 0.4)
    r.lift(0.05, R0)
    r.home()
    r.report(attempts=1, thp_deg=float(math.degrees(thp)), dz=float(dz))
    return None
