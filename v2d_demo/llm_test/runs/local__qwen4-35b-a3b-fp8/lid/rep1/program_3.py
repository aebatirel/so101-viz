import math
import numpy as np
from actions import *

PAD_M = 0.007          # margin kept between pad bottom and the surface under the knob
CLEAR = 0.005          # fixed-pad clearance outside the object at the close position
PLATE_T = 0.004        # lid plate thickness


def _circfit(xy):
    A = np.c_[2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))]
    b = xy[:, 0] ** 2 + xy[:, 1] ** 2
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except Exception:
        return xy.mean(0), 0.05
    cx, cy, cc = sol
    r2 = cc + cx * cx + cy * cy
    if not (r2 > 0.0):
        return xy.mean(0), 0.05
    return np.array([cx, cy]), math.sqrt(r2)


def _strip(P):
    d = np.hypot(P[:, 0], P[:, 1])
    return P[d > 0.085] if len(P) else P


def _top_info(c):
    """knob centre/top, plate top, knob radius from one cluster holding a lid+knob."""
    xy = c[:, :2]
    z = c[:, 2]
    cen = xy.mean(0)
    zmax = float(z.max())
    hi = c[z > zmax - 0.006]
    if len(hi) < 8:
        hi = c
    hd = np.hypot(hi[:, 0] - cen[0], hi[:, 1] - cen[1])
    k = hi[hd < 0.022]
    kxy = k[:, :2].mean(0) if len(k) >= 12 else cen.copy()
    rr = np.hypot(c[:, 0] - kxy[0], c[:, 1] - kxy[1])
    Rout = float(np.percentile(np.hypot(xy[:, 0] - cen[0], xy[:, 1] - cen[1]), 97))
    band = c[(rr > 0.017) & (rr < Rout - 0.006)]
    plate_top = float(np.median(band[:, 2])) if len(band) > 50 else zmax - 0.018
    plate_top = min(plate_top, zmax - 0.005)
    kp = c[(c[:, 2] > plate_top + 0.002) & (rr < 0.020)]
    if len(kp) > 20:
        krad = float(np.percentile(np.hypot(kp[:, 0] - kxy[0], kp[:, 1] - kxy[1]), 85))
    else:
        krad = 0.011
    krad = min(max(krad, 0.0085), 0.0145)
    return dict(knob=kxy, ktop=zmax, plate_top=plate_top, krad=krad, cen=cen, Rout=Rout)


def _initial(P):
    P = _strip(P)
    if len(P) < 200:
        return None
    cl = clusters(P, 0.004, 60)
    if not cl:
        return None
    c = cl[0]
    xy = c[:, :2]
    cen = xy.mean(0).copy()
    Rl = 0.05
    for _ in range(3):
        d = np.hypot(xy[:, 0] - cen[0], xy[:, 1] - cen[1])
        R = np.percentile(d, 97)
        sel = d > R - 0.008
        if int(sel.sum()) < 25:
            break
        cen, Rl = _circfit(xy[sel])
    info = _top_info(c)
    info['pot'] = cen
    info['pot_r'] = max(Rl - 0.003, 0.030)
    return info


def _grasp_knob(r, info, tag):
    kxy = np.asarray(info['knob'], float)
    pt = float(info['plate_top'])
    kr = float(info['krad'])
    kt = float(info['ktop'])
    az = math.atan2(kxy[1], kxy[0]) + math.pi / 2
    R = topdown_R(az)
    cv = np.array([math.cos(az), math.sin(az)])
    w = 2.0 * kr
    zg = pt + PAD_HALF_H + PAD_M
    zpre = max(zg + 0.030, kt + 0.020)
    at = np.array([kxy[0] - cv[0] * CLEAR, kxy[1] - cv[1] * CLEAR, zg])
    pre = np.array([at[0], at[1], zpre])
    ok1, q = r.reach(at, R, r.seed(at))
    ok2, q_pre = r.reach(pre, R, q)
    r.log(tag, ok1=ok1, ok2=ok2, zg=zg, krad=kr, plate_top=pt, ktop=kt, at=at)
    if not (ok1 and ok2):
        return None
    g = r.grasp(q_pre, at, np.array([kxy[0], kxy[1], zg]), R, w, w + 0.030,
                close_s=0.5, lift=0.02, lift_s=0.6)
    r.log(tag + '_g', held=bool(g.held), closed=bool(g.closed), gap=g.gap, track=g.track)
    return g, R, cv, zg


def _lid_on_table(P, pot_xy, aside, pot_r):
    cl = clusters(P, 0.004, 60)
    best = None
    for c in cl:
        cen = c[:, :2].mean(0)
        if np.hypot(cen[0] - pot_xy[0], cen[1] - pot_xy[1]) < pot_r + 0.035:
            continue
        s = np.hypot(cen[0] - aside[0], cen[1] - aside[1])
        if best is None or s < best[0]:
            best = (s, c)
    if best is None or best[0] > 0.10:
        return None
    return _top_info(best[1])


def _pot_after(P, pot0):
    pots = None
    try:
        pots = find_open_containers(P, None if False else _RNG[0], r_range=(0.020, 0.075),
                                    max_top=0.12)
    except Exception:
        pots = None
    best = None
    for c in pots or []:
        cc = np.asarray(c['center'], float)
        d = np.hypot(cc[0] - pot0[0], cc[1] - pot0[1])
        if best is None or d < best[0]:
            best = (d, cc, float(c['height']), float(c.get('outer', 0.05)))
    if best is not None and best[0] < 0.035:
        return best[1], best[2], best[3]
    cl = clusters(P, 0.004, 60)
    b = None
    for c in cl:
        cen = c[:, :2].mean(0)
        d = np.hypot(cen[0] - pot0[0], cen[1] - pot0[1])
        if b is None or d < b[0]:
            b = (d, c)
    if b is None:
        return None
    c = b[1]
    xy = c[:, :2]
    cen = xy.mean(0).copy()
    Rl = 0.05
    for _ in range(3):
        d = np.hypot(xy[:, 0] - cen[0], xy[:, 1] - cen[1])
        R = np.percentile(d, 97)
        sel = d > R - 0.008
        if int(sel.sum()) < 25:
            break
        cen, Rl = _circfit(xy[sel])
    return cen, float(c[:, 2].max()), Rl


_RNG = [None]


def run(r, sk, max_retries=2):
    try:
        return _run(r, sk, max_retries)
    except TimeoutError as e:
        try:
            r.log('timeout', err=repr(e))
        except Exception:
            pass
        return 'timeout'
    except Exception as e:
        try:
            r.log('crash', err=repr(e))
        except Exception:
            pass
        return 'crash'


def _run(r, sk, max_retries=2):
    _RNG[0] = r.rng
    hj = lambda u: 1.0 - min_jerk(float(u))

    r.home(1.2, 0.3)
    rgb, P = r.look()
    S = _initial(P)
    if S is None:
        return 'perception'
    pot0 = np.asarray(S['pot'], float)
    pr = float(S['pot_r'])
    r.log('init', pot=pot0, pot_r=pr, knob=S['knob'], ktop=S['ktop'],
          plate_top=S['plate_top'], krad=S['krad'])
    r.report(pot_r=pr, krad=S['krad'], plate_top=S['plate_top'])

    # ---- aside spot: beside the pot, out of the pot's radius, reachable
    azp = math.atan2(pot0[1], pot0[0])
    dist = 2.0 * pr + 0.030
    aside = None
    for dang in (1.50, 1.20, 1.80, 0.90, 2.10):
        a = azp + dang
        for dd in (dist, 0.92 * dist):
            t = pot0 + dd * np.array([math.cos(a), math.sin(a)])
            if not (0.06 < t[0] < 0.37 and -0.24 < t[1] < 0.17):
                continue
            if not (0.09 < math.hypot(t[0], t[1]) < 0.30):
                continue
            ok, _ = r.reach(np.r_[t, 0.06], topdown_R(a + math.pi / 2), r.seed(np.r_[t, 0.06]))
            if ok:
                aside = t
                break
        if aside is not None:
            break
    if aside is None:
        r.log('no_aside', pot=pot0)
        return 'unreachable'
    r.log('aside', target=aside)

    # ---- 1) lift the lid off the pot
    got = None
    info = S
    for att in range(max_retries + 1):
        if att > 0:
            r.home(1.0, 0.3)
            rgb, P = r.look()
            S2 = _initial(P)
            if S2 is None:
                break
            info = S2
            pot0 = np.asarray(info['pot'], float)
        res = _grasp_knob(r, info, 'lift%d' % att)
        if res is None:
            continue
        g, R, cv, zg = res
        if g.held:
            got = (g, R, zg, info)
            break
        r.back_off(g, set_down=zg - 0.005)
    if got is None:
        return 'grasp_miss'
    g, R, cv, zg = got
    r.checkpoint('off_pot')

    p = r.tcp_measured()
    dz = float(info['plate_top']) - float(p[2])      # plate top minus TCP z (negative)
    o = np.asarray(info['knob'], float) - p[:2]      # knob centre minus TCP xy
    r.log('held1', tcp=p, dz=dz, off=o)

    zhigh = zg + 0.035
    r.move_line(np.r_[p[0], p[1], zhigh], R, 0.9)
    r.move_line(np.r_[aside[0], aside[1], zhigh], R, 1.8)
    zset = 0.009 - dz                                # plate top ~9 mm above the table
    res = r.descend_compliant(np.asarray(aside, float), zhigh, zset, 2.0, R, hj)
    r.log('aside_down', res0=bool(res[0]) if res else None,
          xy=(res[2] if res is not None else None), worst=(res[3] if res is not None else None))
    r.hold(0.3)
    r.relax(R)
    r.release(R, g.gap_open, up=0.05, T_up=0.9)
    r.checkpoint('aside', target=aside)
    r.report(aside_target=aside[0], aside_target_y=aside[1])

    # ---- 2) re-measure: pot rim/axis, lid lying on the table
    r.home(1.0, 0.3)
    rgb, P = r.look()
    P2 = _strip(P)
    pot = _pot_after(P2, pot0)
    if pot is None:
        return 'perception'
    pot_xy, rim_z, pot_r2 = pot
    L = _lid_on_table(P2, pot_xy, aside, max(pr, pot_r2))
    if L is None:
        return 'perception'
    r.log('scene2', pot=pot_xy, rim=rim_z, knob=L['knob'], plate_top=L['plate_top'],
          ktop=L['ktop'], krad=L['krad'])
    pot0 = np.asarray(pot_xy, float)

    # ---- 3) pick the lid up again
    got2 = None
    info2 = L
    for att in range(max_retries + 1):
        if att > 0:
            r.home(1.0, 0.3)
            rgb, P = r.look()
            P2 = _strip(P)
            S3 = _lid_on_table(P2, pot0, aside, max(pr, pot_r2))
            if S3 is None:
                break
            info2 = S3
        res = _grasp_knob(r, info2, 'pick%d' % att)
        if res is None:
            continue
        g2, R2, cv2, zg2 = res
        if g2.held:
            got2 = (g2, R2, zg2, info2)
            break
        r.back_off(g2, set_down=zg2 - 0.005)
    if got2 is None:
        return 'grasp_miss'
    g2, R2, cv2, zg2 = got2
    r.checkpoint('picked')

    p2 = r.tcp_measured()
    dz2 = float(info2['plate_top']) - float(p2[2])
    o2 = np.asarray(info2['knob'], float) - p2[:2]
    r.log('held2', tcp=p2, dz=dz2, off=o2)

    zhigh2 = zg2 + 0.040
    r.move_line(np.r_[p2[0], p2[1], zhigh2], R2, 0.9)
    tgt = pot0 - o2                                  # TCP xy so the knob sits on the pot axis
    r.move_line(np.r_[tgt[0], tgt[1], zhigh2], R2, 1.8)
    r.log('over_pot', tgt=tgt, pot=pot0, rim=rim_z)

    # hover, then a slow compliant descent: stopping = the skirt resting on the rim
    z_seat = (rim_z + PLATE_T) - dz2
    r.hold(0.3)
    r.move_line(np.r_[tgt[0], tgt[1], z_seat + 0.015], R2, 0.8)
    r.hold(0.25)
    z_low = z_seat - 0.003
    res = r.descend_compliant(tgt, z_seat + 0.015, z_low, 2.4, R2, hj)
    r.log('seat_down', res0=bool(res[0]) if res else None,
          last=(res[1] if res is not None else None),
          xy=(res[2] if res is not None else None),
          worst=(res[3] if res is not None else None), trk=r.tracking_error())
    r.hold(0.4)
    r.relax(R2)
    r.release(R2, g2.gap_open, up=0.05, T_up=1.0)

    # ---- 4) quick verification
    try:
        r.home(0.9, 0.25)
        rgb, P = r.look()
        P3 = _strip(P)
        cl = clusters(P3, 0.004, 60)
        near = [c for c in cl
                if np.hypot(c[:, 0].mean() - pot0[0], c[:, 1].mean() - pot0[1]) < pot_r2 + 0.02]
        zt = max([float(c[:, 2].max()) for c in near], default=0.0)
        r.log('final', pot_top_z=zt, rim=rim_z, ktop=L['ktop'])
    except Exception as e:
        r.log('final_check_fail', err=repr(e))

    r.home(1.2, 0.3)
    return None
