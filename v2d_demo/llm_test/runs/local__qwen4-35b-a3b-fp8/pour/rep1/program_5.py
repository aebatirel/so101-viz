import math
import numpy as np
from actions import *

# ---- small geometry helpers (built by hand so no sign assumptions on rot()) ----

def _frame(x, z):
    """Right-handed frame: x = closing axis (horizontal), z = wrist 'up' column."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    x = x / np.linalg.norm(x); z = z / np.linalg.norm(z)
    y = np.cross(z, x); y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _tilt(az, d, th):
    """Gripper down, closing axis at azimuth az, z column tilted th from up towards d.
    Rotation is about the horizontal axis perpendicular to d (the closing axis)."""
    d = np.asarray(d, float).reshape(3)
    return _frame([math.cos(az), math.sin(az), 0.0],
                  math.cos(th) * np.array([0.0, 0.0, 1.0]) + math.sin(th) * d)


def _sm(u):
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return u * u * (3.0 - 2.0 * u)


def run(r, sk, **options):
    r.home()
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    r.log('cups', n=len(cups))
    for c in cups:
        r.log('cup', cx=float(c['center'][0]), cy=float(c['center'][1]),
              rad=float(c['radius']), h=float(c['height']), n=int(c['n']))

    bs = [c for c in cups if 0.017 <= c['radius'] <= 0.030]
    bt = [c for c in cups if 0.030 < c['radius'] <= 0.050]
    src = tgt = None
    if bs and bt:
        src = max(bs, key=lambda c: c['n']); tgt = max(bt, key=lambda c: c['n'])
    elif len(cups) >= 2:
        srt = sorted(cups, key=lambda c: c['radius']); src, tgt = srt[0], srt[-1]
    if src is None or tgt is None:
        return 'perception'

    cs = np.array([float(src['center'][0]), float(src['center'][1])])
    ct = np.array([float(tgt['center'][0]), float(tgt['center'][1])])
    Hs = float(np.clip(src['height'], 0.050, 0.080))
    Ht = float(np.clip(tgt['height'], 0.030, 0.060))
    rs = float(np.clip(src['radius'], 0.019, 0.027))
    rt = float(np.clip(tgt['radius'], 0.030, 0.045))
    dist = float(np.linalg.norm(ct - cs)); d = (ct - cs) / max(dist, 1e-6)
    r.log('geom', dist=dist, Hs=Hs, Ht=Ht, rs=rs, rt=rt)
    if dist < 0.085:
        return 'perception'

    az = math.atan2(d[1], d[0]) + math.pi / 2.0        # closing axis across the pour dir
    cv = np.array([math.cos(az), math.sin(az)])
    R0 = _tilt(az, d, 0.0)

    # ---- grasp the source cup across its body ---------------------------------
    width = 2.0 * rs + 0.004
    gap_open = 2.0 * rs + 0.026
    z_g = 0.55 * Hs
    at = np.array([cs[0], cs[1], z_g]) - np.array([cv[0], cv[1], 0.0]) * (rs + 0.007)
    closed = np.array([cs[0], cs[1], z_g]) + np.array([cv[0], cv[1], 0.0]) * 0.004
    held = False; g = None
    for attempt in range(3):
        ok1, q = r.reach(at, R0, r.seed(at))
        if not ok1:
            return 'unreachable'
        ok2, q_pre = r.reach(np.array([at[0], at[1], Hs + 0.028]), R0, q)
        if not ok2:
            return 'unreachable'
        g = r.grasp(q_pre, at, closed, R0, width, gap_open, close_s=0.7,
                    lift=0.012, check_before_lift=False)
        r.log('grasp', attempt=attempt, held=bool(g.held), closed=bool(g.closed),
              gap=float(g.gap))
        if g.held:
            held = True; break
        r.back_off(g, up=0.04, set_down=0.004)
    if not held:
        return 'grasp_miss'
    r.checkpoint('grasped')

    # ---- build the pour path ---------------------------------------------------
    # c = rim centre. Upright: bottom = c - Hs*zcol. Tilted by th towards d the
    # lowest rim point sits at c + rs*(cos th * d, ) with z = c_z - rs*sin th.
    dth = Hs - z_g                                   # rim above TCP in the cup frame
    lip_h = Ht + 0.026                               # low pour: little bounce
    lip_xy = ct - d * 0.010

    def cup_pts(th, c):
        R = _tilt(az, d, th); zc = R[:, 2]
        ex = np.array([math.cos(az), math.sin(az), 0.0]); ey = np.cross(zc, ex)
        pts = []
        for zz in (0.0, -Hs):
            for k in range(12):
                a = 2.0 * math.pi * k / 12.0
                pts.append(c + zz * zc + rs * (math.cos(a) * ex + math.sin(a) * ey))
        return np.array(pts)

    plan = None
    for thp_deg in (112.0, 100.0, 88.0, 76.0):
        thp = math.radians(thp_deg)
        ct0 = np.array([lip_xy[0] - rs * math.cos(thp) * d[0],
                        lip_xy[1] - rs * math.cos(thp) * d[1],
                        lip_h + rs * math.sin(thp)])
        cs0 = np.array([cs[0], cs[1], Hs + max(0.030, Ht + 0.030 - z_g)])
        dz = 0.0
        for k in range(11):
            th = thp * k / 10.0
            s = _sm(min(1.0, th / (0.85 * thp)))
            c = cs0 * (1.0 - s) + ct0 * s
            for _t in range(8):
                pts = cup_pts(th, c + np.array([0.0, 0.0, dz]))
                rho = np.linalg.norm(pts[:, :2] - ct, axis=1)
                need = np.where(rho < rt + 0.013, Ht + 0.012 - pts[:, 2], 0.008 - pts[:, 2])
                add = float(np.max(need))
                if add <= 0.001:
                    break
                dz += add + 0.004
            else:
                dz = -1.0; break
        if dz < 0.0:
            r.log('plan_fail', thp_deg=thp_deg, why='clearance'); continue
        cs2 = cs0 + np.array([0.0, 0.0, dz]); ct2 = ct0 + np.array([0.0, 0.0, dz])

        def P_of(th, s, a=cs2, b=ct2):
            return a * (1.0 - s) + b * s - dth * _tilt(az, d, th)[:, 2]

        def S_of(th, thp_):
            return _sm(min(1.0, th / (0.85 * thp_)))

        okall = True
        for k in range(6):
            th = thp * k / 5.0
            p = P_of(th, S_of(th, thp))
            R = _tilt(az, d, th)
            ok, _q = r.reach(p, R, r.seed(p), loose=True)
            if not ok:
                okall = False; break
        r.log('plan', thp_deg=thp_deg, dz=dz, ok=okall)
        if okall:
            plan = (thp, cs2, ct2, dz); break
    if plan is None:
        return 'unreachable'
    thp, cs2, ct2, dz = plan

    def p_fn(u):
        th = thp * _sm(u)
        return P_of(th, S_of(th, thp))

    def R_fn(u):
        return _tilt(az, d, thp * _sm(u))

    # lift upright to the start of the path
    r.move_line(P_of(0.0, 0.0), R0, 1.0)
    ok, w = r.follow(p_fn, R_fn, 2.6)
    r.log('tilt_up', ok=bool(ok), worst=float(w), tilt=float(math.degrees(thp)))
    r.hold(2.0)

    # extra shake to get the last beads out (best effort)
    th_x = min(thp + 0.10, 1.5)
    if abs(th_x - thp) > 1e-6:
        p_end = P_of(thp, 1.0); R_end = _tilt(az, d, thp)
        ok, _q = r.reach(p_end, _tilt(az, d, th_x), r.seed(p_end), loose=True)
        if ok:
            def shake_p(u, a=p_end, b=_tilt(az, d, th_x)[:, 2]):
                th = thp + (th_x - thp) * math.sin(math.pi * u)
                return P_of(th, 1.0)
            def shake_R(u):
                th = thp + (th_x - thp) * math.sin(math.pi * u)
                return _tilt(az, d, th)
            r.follow(shake_p, shake_R, 1.2)
    r.hold(0.5)

    # tilt back and return over the source
    r.follow(lambda u: p_fn(1.0 - u), lambda u: R_fn(1.0 - u), 2.2)
    r.checkpoint('poured')

    # ---- put the empty cup back down upright ----------------------------------
    p_low = np.array([cs[0], cs[1], 0.022])      # cup bottom ~5 mm above the table
    ok, w = r.move_line(p_low, R0, 1.0)
    r.log('setdown', ok=bool(ok), worst=float(w))
    r.relax(R0)
    r.open(gap_open, 0.4)
    r.lift(0.06, R0)
    r.home()
    r.report(attempts=1, thp_deg=float(math.degrees(thp)), dz=float(dz))
    return None
