import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    # ---- perception: find the two cups -------------------------------------
    source = target = None
    for _ in range(3):
        r.home()
        r.hold(0.2)
        rgb, P = r.look()
        cons = find_open_containers(P, r.rng)
        cups = []
        for c in cons:
            rr = float(c['radius']); hh = float(c['height'])
            if 0.015 <= rr <= 0.055 and 0.035 <= hh <= 0.080:
                c['ar'] = hh / (2.0 * rr)          # height / diameter
                cups.append(c)
        if len(cups) >= 2:
            cups.sort(key=lambda c: c['ar'])
            target = cups[0]   # short & wide  (h/d ~ 0.6)
            source = cups[-1]  # tall & narrow (h/d ~ 1.4)
            if source is not target:
                break
    if source is None or target is None:
        r.log('perception', note='cups not found')
        return 'perception'

    sx, sy = [float(v) for v in source['center']]
    ro = float(source['radius']); hs = float(source['height'])
    tx, ty = [float(v) for v in target['center']]
    rt = float(target['radius']); th = float(target['height'])

    # sanity: source must be the tall narrow cup
    if not (0.017 <= ro <= 0.029 and 0.052 <= hs <= 0.078):
        r.log('perception', note='source size off', r=ro, h=hs)
        return 'perception'

    # ---- grasp the source cup (side grasp, tangential closing axis) --------
    rsd = math.hypot(sx, sy)
    rs = np.array([sx / rsd, sy / rsd])
    az_g = math.atan2(sy, sx)
    zg = hs / 2.0                     # cup centre height when held
    Rg = topdown_R(az_g)
    at = np.array([sx - rs[0] * (ro + 0.006), sy - rs[1] * (ro + 0.006), zg])
    pre = at + np.array([0.0, 0.0, hs - zg + PAD_HALF_H + 0.012])
    ok_at, q_at = r.reach(at, Rg, r.seed(at))
    ok_pre, q_pre = r.reach(pre, Rg, q_at if ok_at else r.seed(pre))
    if not (ok_at and ok_pre):
        return 'unreachable'

    g = None
    for _ in range(max_retries + 1):
        g = r.grasp(q_pre, at,
                    at + np.array([rs[0] * 0.006, rs[1] * 0.006, 0.0]),
                    Rg, 2.0 * ro, 2.0 * ro + 0.026)
        if g.held:
            break
        r.back_off(g, set_down=0.002)
        ok_at, q_at = r.reach(at, Rg, r.q)
        ok_pre, q_pre = r.reach(pre, Rg, q_at if ok_at else r.seed(pre))
        if not (ok_at and ok_pre):
            return 'unreachable'
    if g is None or not g.held:
        return 'grasp_miss'

    # lift clear of the table
    r.lift(0.28, Rg, 1.0)
    r.hold(0.2)

    # ---- pour pose: tool axis stays in the base->TCP vertical plane --------
    tdist = math.hypot(tx, ty)
    rth = np.array([tx / tdist, ty / tdist])          # radial base -> target
    sigma = math.radians(float(sk.get('tilt_deg_peak', 81.2)))
    lip_above = float(sk.get('lip_above_rim_m', 0.052))
    # cup opening direction: mostly horizontal toward +radial, slightly down
    o = np.array([rth[0] * math.sin(sigma), rth[1] * math.sin(sigma), -math.cos(sigma)])
    xp = np.array([-rth[1], rth[0], 0.0])             # closing axis (tangential)
    Rp = np.column_stack([xp, np.cross(o, xp), o])
    # centre the lip lip_above above the target rim
    Zc = th + lip_above + (hs / 2.0) * math.cos(sigma) + ro * math.sin(sigma)
    Pp = np.array([tx, ty, Zc])

    ok_p, q_p = r.reach(Pp, Rp, r.q, loose=True)
    if not ok_p:                                      # milder tilt fallback
        s2 = math.radians(60.0)
        o2 = np.array([rth[0] * math.sin(s2), rth[1] * math.sin(s2), -math.cos(s2)])
        Rp2 = np.column_stack([xp, np.cross(o2, xp), o2])
        Zc2 = th + lip_above + (hs / 2.0) * math.cos(s2) + ro * math.sin(s2)
        ok_p, q_p = r.reach(np.array([tx, ty, Zc2]), Rp2, r.q, loose=True)
        if ok_p:
            Pp, Rp = np.array([tx, ty, Zc2]), Rp2
        else:
            r.release(Rg, g.gap_open, up=0.03)
            r.home()
            return 'unreachable'

    P_hi = Pp + np.array([0.0, 0.0, 0.14])
    r.move_line(P_hi, Rg, 1.0)
    r.move_line(Pp, Rp, 1.2)
    r.hold(1.2)                                       # pour
    r.move_line(Pp, Rg, 1.0)                          # tilt back upright
    r.lift(0.16, Rg, 0.8)
    r.hold(0.2)

    # ---- return the empty source cup upright to its spot -------------------
    r.move_line(np.array([sx, sy, zg]), Rg, 1.0)
    r.hold(0.3)
    r.release(Rg, g.gap_open, up=0.03)
    r.hold(0.3)
    r.lift(0.12, Rg, 0.6)
    r.home()
    return None
