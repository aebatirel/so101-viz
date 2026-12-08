import numpy as np
import math
from actions import *


def _reach_best(r, p, R, seeds, loose):
    """Try reaching pose (p, R) from several IK seeds; return first success."""
    for q0 in seeds:
        try:
            ok, q = r.reach(p, R, q0, loose=loose)
        except Exception:
            ok, q = False, None
        if ok:
            return True, q
    return False, None


def run(r, sk, max_retries=2):
    def log(event, **values):
        r.log(event, **values)

    # ---------------- perception: locate the two cups ----------------
    source = target = None
    for _ in range(2):
        r.home()
        r.hold(0.2)
        rgb, P = r.look()
        cons = find_open_containers(P, r.rng)
        cups = []
        for c in cons:
            rr = float(c['radius'])
            hh = float(c['height'])
            if 0.015 <= rr <= 0.060 and 0.035 <= hh <= 0.095:
                c['ar'] = hh / (2.0 * rr)   # height / diameter
                cups.append(c)
        if len(cups) >= 2:
            cups.sort(key=lambda c: c['ar'])
            target, source = cups[0], cups[-1]   # short-wide target, tall-narrow source
            if source is not target:
                break
    if source is None or target is None:
        log('perception', note='cups not found')
        return 'perception'

    sx, sy = [float(v) for v in source['center']]
    ro = float(source['radius'])
    hs = float(source['height'])
    tx, ty = [float(v) for v in target['center']]
    th = float(target['height'])
    if not (0.017 <= ro <= 0.029 and 0.052 <= hs <= 0.078):
        log('perception', note='source size off', r=ro, h=hs)
        return 'perception'

    src_xy = np.array([sx, sy])
    tgt_xy = np.array([tx, ty])
    rsd = math.hypot(sx, sy)
    rs = np.array([sx / rsd, sy / rsd])
    zg = hs / 2.0                     # cup centre height when upright
    Rg = topdown_R(math.atan2(sy, sx))
    at = np.array([sx - rs[0] * (ro + 0.006), sy - rs[1] * (ro + 0.006), zg])
    pre = at + np.array([0.0, 0.0, hs - zg + PAD_HALF_H + 0.012])

    ok_at, q_at = r.reach(at, Rg, r.seed(at))
    ok_pre, q_pre = r.reach(pre, Rg, q_at if ok_at else r.seed(pre))
    if not (ok_at and ok_pre):
        return 'unreachable'

    # ---------------- grasp the source cup ----------------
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

    log('grasp_ok', held=bool(g.held))
    r.lift(0.30, Rg, 1.0)
    r.hold(0.2)

    def put_back_and_fail(label):
        """Return the held cup upright to its source spot, then give up."""
        try:
            r.move_line(np.array([sx, sy, zg]), Rg, 1.2)
        except Exception:
            pass
        r.hold(0.3)
        try:
            r.release(Rg, g.gap_open, up=0.03)
        except Exception:
            pass
        r.hold(0.3)
        try:
            r.lift(0.12, Rg, 0.6)
        except Exception:
            pass
        try:
            r.home()
        except Exception:
            pass
        return label

    # ---------------- choose a reachable pour pose ----------------
    # Tool (gripper z) axis = cup opening direction; it must stay in the
    # vertical plane through base and TCP, so its horizontal part points
    # radially (toward/away from target). Opening faces down over target.
    rth = tgt_xy / math.hypot(tx, ty)
    seeds = [r.q, r.seed(at)]
    try:
        seeds.append(np.array(HOME))
    except Exception:
        pass

    Pp = Rp = None
    for deg in (12, 25, 40, 55, 70):          # tilt of opening from straight down
        s = math.sin(math.radians(deg))
        c = math.cos(math.radians(deg))
        for sign in (1.0, -1.0):
            o = np.array([sign * rth[0] * s, sign * rth[1] * s, -c])
            oc = np.array([tx, ty, th + 0.055])   # opening centre just above target rim
            p = oc - (hs / 2.0) * o               # TCP at cup centre
            xp = np.cross(np.array([0.0, 0.0, 1.0]), o)
            n = math.hypot(xp[0], xp[1])
            if n < 1e-4:
                xp = np.array([1.0, 0.0, 0.0])
            else:
                xp = xp / n
            yp = np.cross(o, xp)
            R = np.column_stack([xp, yp, o])
            ok_p, q_p = _reach_best(r, p, R, seeds, loose=True)
            if ok_p:
                Pp, Rp = p, R
                log('pour_pose', deg=deg, sign=sign)
                break
        if Pp is not None:
            break

    if Pp is None:
        log('pour_unreachable')
        return put_back_and_fail('unreachable')

    # ---------------- pour ----------------
    p_hi = Pp + np.array([0.0, 0.0, 0.17])
    try:
        ok, _ = r.move_line(p_hi, Rg, 1.2)
    except Exception:
        ok = False
    if not ok:
        return put_back_and_fail('unreachable')
    try:
        ok, _ = r.move_line(Pp, Rp, 1.4)
    except Exception:
        ok = False
    if not ok:
        return put_back_and_fail('unreachable')
    r.hold(1.6)                               # let the beads drain
    try:
        ok, _ = r.move_line(Pp, Rg, 1.2)      # level the cup before lifting
    except Exception:
        ok = False
    if not ok:
        return put_back_and_fail('unreachable')
    r.lift(0.18, Rg, 0.8)
    r.hold(0.2)

    # ---------------- put the empty cup back upright ----------------
    try:
        r.move_line(np.array([sx, sy, zg]), Rg, 1.2)
    except Exception:
        pass
    r.hold(0.3)
    r.release(Rg, g.gap_open, up=0.03)        # cup bottom is on the table
    r.hold(0.3)
    r.lift(0.12, Rg, 0.6)
    r.home()
    return None
