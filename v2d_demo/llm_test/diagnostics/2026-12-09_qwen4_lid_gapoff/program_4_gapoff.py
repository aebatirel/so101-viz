import math
import numpy as np
from actions import *

# --- fixed facts / margins -------------------------------------------------
PAD_M = 0.005          # gap kept between pad bottom and the lid plate top
CLEAR = 0.005          # fixed-pad clearance outside the knob at the close pos
PLATE_T = 0.004        # lid plate thickness
SKIRT = 0.008          # skirt depth -> lid stands on the table at 8 mm plate-under
TABLE_PLATE_TOP = SKIRT + PLATE_T     # 0.012 m above the table


# --- perception helpers ----------------------------------------------------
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
    if len(P) == 0:
        return P
    d = np.hypot(P[:, 0], P[:, 1])
    return P[d > 0.085]


def _top_info(c):
    """Lid plate top, knob centre/top/radius from one cluster holding lid+knob."""
    xy = c[:, :2]
    z = c[:, 2]
    cen = xy.mean(0)
    zmax = float(z.max())
    d = np.hypot(xy[:, 0] - cen[0], xy[:, 1] - cen[1])
    rout = float(np.percentile(d, 97))
    band = c[(d > 0.018) & (d < rout - 0.007)]
    if len(band) < 60:
        return None
    plate = float(np.median(band[:, 2]))
    kh = zmax - plate
    if kh < 0.008 or kh > 0.040:            # need a real knob above the plate
        return None
    hi = c[z > zmax - 0.005]
    hd = np.hypot(hi[:, 0] - cen[0], hi[:, 1] - cen[1])
    sel = hd < 0.020
    kxy = hi[sel][:, :2].mean(0) if int(sel.sum()) >= 10 else cen.copy()
    side = c[(z > plate + 0.004) & (z < zmax - 0.003)]
    sd = np.hypot(side[:, 0] - kxy[0], side[:, 1] - kxy[1])
    m = sd < 0.019
    krad = float(np.median(sd[m])) - 0.001 if int(m.sum()) >= 25 else 0.010
    krad = min(max(krad, 0.0075), 0.0145)   # biased low on purpose
    return dict(knob=np.asarray(kxy, float), ktop=zmax, plate=plate,
                krad=krad, cen=np.asarray(cen, float), rout=rout, kh=kh)


def _fit_outer(xy):
    cen = xy.mean(0).copy()
    R = 0.05
    for _ in range(3):
        d = np.hypot(xy[:, 0] - cen[0], xy[:, 1] - cen[1])
        R = float(np.percentile(d, 97))
        sel = d > R - 0.008
        if int(sel.sum()) < 25:
            break
        cen, R = _circfit(xy[sel])
    return cen, R


def _lids(P):
    """all plausible lid candidates (dicts) in one point cloud"""
    out = []
    for c in clusters(P, 0.004, 60):
        inf = _top_info(c)
        if inf is not None:
            inf['pts'] = c
            out.append(inf)
    return out


def _initial(P):
    """lid on the pot: knob/plate info + pot axis and radius"""
    P = _strip(P)
    lids = _lids(P)
    if not lids:
        return None
    best = max(lids, key=lambda i: i['kh'])
    cen, R = _fit_outer(best['pts'][:, :2])
    best['pot'] = cen
    best['pot_r'] = min(max(R - 0.003, 0.030), 0.060)
    return best


def _lid_on_table(P, pot_xy, aside, pr):
    cl = clusters(P, 0.004, 60)
    best = None
    for c in cl:
        cen = c[:, :2].mean(0)
        if np.hypot(cen[0] - pot_xy[0], cen[1] - pot_xy[1]) < pr + 0.030:
            continue
        s = np.hypot(cen[0] - aside[0], cen[1] - aside[1])
        if best is None or s < best[0]:
            best = (s, c)
    if best is None or best[0] > 0.11:
        return None
    return _top_info(best[1])


def _pot_after(P, pot0):
    """(centre xy, rim z, radius) of the (now empty) pot"""
    pots = None
    try:
        pots = find_open_containers(P, None, r_range=(0.020, 0.080), max_top=0.13)
    except Exception:
        pots = None
    b = None
    for c in pots or []:
        cc = np.asarray(c['center'], float)
        d = float(np.hypot(cc[0] - pot0[0], cc[1] - pot0[1]))
        if b is None or d < b[0]:
            b = (d, cc, float(c['height']), float(c.get('outer', 0.05)))
    if b is not None and b[0] < 0.040 and 0.02 < b[2] < 0.12:
        return b[1], b[2], min(max(b[3], 0.030), 0.060)
    # fallback: tallest cluster near the old pot position
    bb = None
    for c in clusters(P, 0.004, 60):
        cen = c[:, :2].mean(0)
        d = float(np.hypot(cen[0] - pot0[0], cen[1] - pot0[1]))
        if bb is None or d < bb[0]:
            bb = (d, c)
    if bb is None:
        return None
    c = bb[1]
    cen, R = _fit_outer(c[:, :2])
    return cen, float(c[:, 2].max()), min(max(R, 0.030), 0.060)


# --- knob grasp ------------------------------------------------------------
def _attempt(r, info, att, pad_m, tag):
    kxy = np.asarray(info['knob'], float)
    pt = float(info['plate'])
    kt = float(info['ktop'])
    kr = float(info['krad'])
    az = math.atan2(kxy[1], kxy[0]) + math.pi / 2
    R = topdown_R(az)
    cv = np.array([math.cos(az), math.sin(az)])
    w = 2.0 * kr
    zg = pt + PAD_HALF_H + pad_m                 # pad bottom just above the plate
    at = np.r_[kxy - cv * (kr + CLEAR), zg]      # fixed pad outside the knob
    closed_at = np.r_[kxy - cv * kr, zg]         # centring close on the knob
    pre = np.r_[at[0], at[1], max(zg + 0.030, kt + 0.022)]
    ok1, q = r.reach(at, R, r.seed(at))
    ok2, q_pre = r.reach(pre, R, q)
    r.log(tag, ok1=ok1, ok2=ok2, zg=zg, at=at, closed_at=closed_at,
          w=w, krad=kr, plate=pt, ktop=kt, pad_m=pad_m)
    if not (ok1 and ok2):
        return None
    g = r.grasp(q_pre, at, closed_at, R, w, min(w + 0.028, 0.055),
                close_s=0.6, lift=0.030, lift_s=0.8)
    r.log(tag + '_res', held=bool(g.held), closed=bool(g.closed),
          gap=g.gap, track=g.track)
    if not g.held:
        r.back_off(g, set_down=zg + 0.002)
        return None
    return g, R, zg


def _grasp(r, info, attempts, tag):
    pads = [0.005, 0.012, 0.004][:attempts]
    for i in range(len(pads)):
        if i > 0:
            r.home(0.9, 0.25)
            rgb, P = r.look()
            S = _initial(_strip(P))
            if S is None:
                continue
            info = S
        res = _attempt(r, info, i, pads[i], '%s%d' % (tag, i))
        if res is not None:
            return res, info
    return None, info


# --- main ------------------------------------------------------------------
def run(r, sk, max_retries=2):
    try:
        return _run(r, sk, max_retries)
    except TimeoutError:
        try:
            r.log('timeout', t=r.t)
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
    hj = lambda u: 1.0 - min_jerk(float(u))       # fast start, soft landing

    r.home(1.2, 0.3)
    rgb, P = r.look()
    S = _initial(_strip(P))
    if S is None:
        return 'perception'
    pot0 = np.asarray(S['pot'], float)
    pr = float(S['pot_r'])
    r.log('init', pot=pot0, pot_r=pr, knob=S['knob'], ktop=S['ktop'],
          plate=S['plate'], krad=S['krad'], kh=S['kh'])
    r.report(pot_r=pr, krad=S['krad'], knob_kh=S['kh'])

    # ---- where to set the lid down: 2*pot_r + 30 mm to the side, reachable
    azp = math.atan2(pot0[1], pot0[0])
    dist = 2.0 * pr + 0.030
    aside = None
    for dang in (1.50, 1.15, 1.85, 0.85, 2.20):
        a = azp + dang
        for dd in (dist, 0.90 * dist):
            t = pot0 + dd * np.array([math.cos(a), math.sin(a)])
            if not (0.07 < t[0] < 0.36 and -0.25 < t[1] < 0.18):
                continue
            rad = math.hypot(t[0], t[1])
            if not (0.09 < rad < 0.30):
                continue
            p3 = np.r_[t, 0.07]
            ok, _ = r.reach(p3, topdown_R(a + math.pi / 2), r.seed(p3))
            if ok:
                aside = t
                break
        if aside is not None:
            break
    if aside is None:
        r.log('no_aside', pot=pot0)
        return 'unreachable'
    r.log('aside', target=aside)

    # ---- 1) lift the lid off the pot, by the knob
    res, info = _grasp(r, S, max_retries + 1, 'lift')
    if res is None:
        return 'grasp_miss'
    g, R, zg = res
    r.checkpoint('off_pot')
    p = r.tcp_measured()
    dz = float(info['plate']) - float(p[2])       # plate top above TCP (negative)
    off = np.asarray(info['knob'], float) - p[:2]
    r.log('held1', tcp=p, dz=dz, off=off)

    ztr = zg + 0.040
    r.move_line(np.r_[p[0], p[1], ztr], R, 0.8)
    r.move_line(np.r_[aside[0], aside[1], ztr], R, 1.9)
    zset = TABLE_PLATE_TOP - dz                   # lid standing on its skirt
    res2 = r.descend_compliant(np.asarray(aside, float), ztr, zset, 2.2, R, hj)
    r.log('aside_down', reached=bool(res2[0]) if res2 else None,
          xy=(res2[2] if res2 is not None else None),
          worst=(res2[3] if res2 is not None else None), z=zset)
    r.hold(0.3)
    r.relax(R)
    r.release(R, g.gap_open, up=0.06, T_up=0.9)
    r.checkpoint('aside', target=aside)

    # ---- 2) re-measure the scene: pot axis/rim, lid lying on the table
    r.home(1.0, 0.3)
    rgb, P = r.look()
    P2 = _strip(P)
    pk = _pot_after(P2, pot0)
    if pk is None:
        return 'perception'
    pot_xy, rim_z, pr2 = pk
    L = _lid_on_table(P2, np.asarray(pot_xy, float), aside, max(pr, pr2))
    if L is None:
        return 'perception'
    pot_xy = np.asarray(pot_xy, float)
    r.log('scene2', pot=pot_xy, rim=rim_z, pr2=pr2, knob=L['knob'],
          plate=L['plate'], ktop=L['ktop'], krad=L['krad'], kh=L['kh'])

    # ---- 3) pick the lid up again
    res, info2 = _grasp(r, L, max(1, max_retries), 'pick')
    if res is None:
        return 'grasp_miss'
    g2, R2, zg2 = res
    r.checkpoint('picked')
    p2 = r.tcp_measured()
    dz2 = float(info2['plate']) - float(p2[2])
    off2 = np.asarray(info2['knob'], float) - p2[:2]
    off2 = off2 / max(float(np.linalg.norm(off2)), 1e-6) * float(g2.gap) / 2   # DIAGNOSTIC PATCH: knob half the measured gap from the fixed pad
    r.log('held2', tcp=p2, dz=dz2, off=off2)

    ztr2 = zg2 + 0.045
    r.move_line(np.r_[p2[0], p2[1], ztr2], R2, 0.8)
    tgt = pot_xy - off2                           # put the knob (lid centre) on the axis
    r.move_line(np.r_[tgt[0], tgt[1], ztr2], R2, 2.0)

    # ---- 4) seat it: nominal seat a little low; the plate lands on the rim
    z_plate = rim_z + PLATE_T
    z_tcp = z_plate - dz2
    r.hold(0.3)
    r.move_line(np.r_[tgt[0], tgt[1], z_tcp + 0.016], R2, 0.9)
    r.hold(0.25)
    res3 = r.descend_compliant(tgt, z_tcp + 0.016, z_tcp - 0.003, 2.6, R2, hj)
    r.log('seat_down', reached=bool(res3[0]) if res3 else None,
          last=(res3[1] if res3 is not None else None),
          xy=(res3[2] if res3 is not None else None),
          worst=(res3[3] if res3 is not None else None),
          trk=r.tracking_error(), z_tcp=z_tcp, rim=rim_z)
    r.hold(0.4)
    r.relax(R2)
    r.release(R2, g2.gap_open, up=0.06, T_up=1.0)

    # ---- 5) sanity check of the final picture
    try:
        r.home(0.9, 0.25)
        rgb, P = r.look()
        P3 = _strip(P)
        cl = clusters(P3, 0.004, 60)
        zt = -1.0
        for c in cl:
            cen = c[:, :2].mean(0)
            if np.hypot(cen[0] - pot_xy[0], cen[1] - pot_xy[1]) < pr2 + 0.020:
                zt = max(zt, float(c[:, 2].max()))
        r.log('final', pot_top_z=zt, rim=rim_z, seat_dz=(zt - (rim_z + PLATE_T + info2['kh'])))
    except Exception as e:
        r.log('final_check_fail', err=repr(e))

    r.home(1.2, 0.3)
    return None
