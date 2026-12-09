import math
import numpy as np
from actions import *

# fixed facts about the parts / chosen margins
SKIRT = 0.008            # skirt depth: the lid stands with its plate top at 12 mm
PLATE_T = 0.004
TABLE_TOP = SKIRT + PLATE_T      # 0.012 m plate top when resting on the table
PAD_M = 0.005            # gap kept between the pad bottom and the lid plate top
CLEAR = 0.005            # fixed-pad clearance outside the knob at the close position
PAD_TRIES = (0.005, 0.011, 0.004)


# ---------------- perception ----------------
def _circfit(xy):
    A = np.c_[2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))]
    b = xy[:, 0] ** 2 + xy[:, 1] ** 2
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except Exception:
        return np.asarray(xy.mean(0)), 0.05
    cx, cy, cc = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = cc + cx * cx + cy * cy
    if not r2 > 0.0:
        return np.asarray(xy.mean(0)), 0.05
    return np.array([cx, cy]), math.sqrt(r2)


def _strip(P):
    if len(P) == 0:
        return P
    d = np.hypot(P[:, 0], P[:, 1])
    return P[d > 0.085]


def _lid_info(c):
    """One cluster holding a lid (plate + knob): axis, plate top, knob top/radius."""
    if len(c) < 80:
        return None
    xy = c[:, :2]
    z = c[:, 2]
    cen = xy.mean(0)
    d0 = np.hypot(xy[:, 0] - cen[0], xy[:, 1] - cen[1])
    r97 = float(np.percentile(d0, 97))
    if not (0.030 < r97 < 0.085):
        return None
    sel = d0 > r97 - 0.011
    if int(sel.sum()) < 25:
        return None
    axis, R = _circfit(xy[sel])                    # plate outer edge -> lid axis
    if not (0.030 < R < 0.090):
        return None
    d = np.hypot(xy[:, 0] - axis[0], xy[:, 1] - axis[1])
    ring = (d > 0.45 * R) & (d < R - 0.008)        # plate top annulus
    if int(ring.sum()) < 40:
        return None
    plate = float(np.median(z[ring]))
    zmax = float(np.percentile(z, 99.0))
    kh = zmax - plate
    if not (0.009 < kh < 0.045):
        return None
    kn = (z > plate + 0.003) & (d < 0.022)         # knob side + top
    if int(kn.sum()) < 15:
        return None
    krad = min(max(float(np.percentile(d[kn], 85)), 0.009), 0.0142)
    return dict(axis=np.asarray(axis, float), plate=plate, ktop=zmax, krad=krad,
                rout=R, cen=np.asarray(cen, float))


def _lids(P):
    out = []
    for c in clusters(P, 0.004, 60):
        i = _lid_info(c)
        if i is not None:
            i['pts'] = c
            out.append(i)
    return out


def _initial(P):
    """lid on the pot: plus the pot axis (lid plate is concentric within 2.4 mm)"""
    P = _strip(P)
    lids = _lids(P)
    if not lids:
        return None
    b = max(lids, key=lambda i: i['plate'])        # highest plate = the lid on the pot
    b['pot'] = b['axis']
    b['pot_r'] = min(max(b['rout'] - 0.003, 0.030), 0.060)
    return b


def _lid_near(P, xy_ref, rmax):
    best = None
    for i in _lids(P):
        d = float(np.hypot(i['axis'][0] - xy_ref[0], i['axis'][1] - xy_ref[1]))
        if d < rmax and (best is None or d < best[0]):
            best = (d, i)
    return best[1] if best else None


def _pot_after(P, pot0):
    pots = None
    try:
        pots = find_open_containers(P, None if False else _R[0], r_range=(0.020, 0.080),
                                    max_top=0.13)
    except Exception:
        pots = None
    b = None
    for c in pots or []:
        cc = np.asarray(c['center'], float)
        d = float(np.hypot(cc[0] - pot0[0], cc[1] - pot0[1]))
        if b is None or d < b[0]:
            b = (d, cc, float(c['height']), float(c.get('outer', 0.05)))
    if b is not None and b[0] < 0.035 and 0.02 < b[2] < 0.13:
        return b[1], b[2], min(max(b[3], 0.030), 0.060)
    bb = None
    for c in clusters(P, 0.004, 60):
        cen = c[:, :2].mean(0)
        d = float(np.hypot(cen[0] - pot0[0], cen[1] - pot0[1]))
        if bb is None or d < bb[0]:
            bb = (d, c)
    if bb is None:
        return None
    i = _lid_info(bb[1])
    if i is None:
        return None
    return i['axis'], float(bb[1][:, 2].max()), i['rout']


_R = [None]


# ---------------- knob grasp ----------------
def _attempt(r, info, tag, pad_m):
    """Cheap reach search (no motion) then one grasp. Returns (g, R, zg) or None."""
    axis = np.asarray(info['axis'], float)
    pt = float(info['plate'])
    kt = float(info['ktop'])
    kr = float(info['krad'])
    az0 = math.atan2(axis[1], axis[0]) + math.pi / 2
    for daz in (0.0, 0.10, -0.10, 0.22, -0.22):
        az = az0 + daz
        R = topdown_R(az)
        cv = np.array([math.cos(az), math.sin(az)])
        zg = pt + PAD_HALF_H + pad_m
        at = np.r_[axis - cv * (kr + CLEAR), zg]
        for dh in (0.018, 0.028, 0.042):
            pre = np.r_[at[0], at[1], zg + dh]
            ok1, q = r.reach(at, R, r.seed(at))
            if not ok1:
                continue
            ok2, q_pre = r.reach(pre, R, r.seed(pre))
            if not ok2:
                ok2, q_pre = r.reach(pre, R, q)
            if not ok2:
                continue
            r.log(tag, daz=daz, dh=dh, pad_m=pad_m, zg=zg, at=at, pre=pre,
                  closed_at=np.r_[axis - cv * kr, zg], w=2.0 * kr,
                  plate=pt, ktop=kt, krad=kr, axis=axis)
            g = r.grasp(q_pre, at, np.r_[axis - cv * kr, zg], R, 2.0 * kr,
                        min(2.0 * kr + 0.030, 0.060), close_s=0.5, lift=0.030, lift_s=0.7)
            r.log(tag + '_res', held=bool(g.held), closed=bool(g.closed),
                  gap=g.gap, track=g.track)
            if g.held:
                return g, R, zg
            r.back_off(g, set_down=zg + 0.002)
    return None


def _grasp(r, info, pad_idx, tag):
    pad_m = PAD_TRIES[min(pad_idx, len(PAD_TRIES) - 1)]
    out = _attempt(r, info, '%s%d' % (tag, pad_idx), pad_m)
    return out, info


# ---------------- main ----------------
def run(r, sk, **options):
    try:
        return _run(r, sk)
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


def _run(r, sk):
    _R[0] = r.rng
    slow = lambda u: 1.0 - min_jerk(float(u))      # fast start, gentle landing

    r.home(1.2, 0.3)
    rgb, P = r.look()
    S = _initial(P)
    if S is None:
        return 'perception'
    pot0 = np.asarray(S['pot'], float)
    pr = float(S['pot_r'])
    z0 = float(S['plate'])                          # plate top with the lid seated
    r.log('init', pot=pot0, pot_r=pr, axis=S['axis'], ktop=S['ktop'],
          plate=z0, krad=S['krad'], kh=S['ktop'] - z0)
    r.report(pot_r=pr, krad=S['krad'], seat_ref=z0)

    # ---- aside spot: 2*pot_r + 32 mm beside the pot, reachable
    azp = math.atan2(pot0[1], pot0[0])
    dist = 2.0 * pr + 0.032
    aside = None
    for dang in (1.50, 1.15, 1.85, 0.85, 2.20):
        a = azp + dang
        for dd in (dist, 0.90 * dist):
            t = pot0 + dd * np.array([math.cos(a), math.sin(a)])
            if not (0.07 < t[0] < 0.36 and -0.25 < t[1] < 0.18):
                continue
            if not (0.09 < math.hypot(t[0], t[1]) < 0.30):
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

    # ---- 1) lift the lid off the pot
    g = R = None
    zg = 0.0
    info = S
    for i in range(len(PAD_TRIES)):
        if i > 0:
            r.home(0.9, 0.25)
            rgb, P = r.look()
            S2 = _initial(P)
            if S2 is not None:
                info = S2
        out, info = _grasp(r, info, i, 'lift')
        if out is not None:
            g, R, zg = out
            break
    if g is None:
        return 'grasp_miss'
    r.checkpoint('off_pot')

    p = r.tcp_measured()
    off = np.asarray(info['axis'], float) - p[:2]     # lid axis relative to TCP
    r.log('held1', tcp=p, off=off, zg=zg)

    ztab = TABLE_TOP + PAD_HALF_H + PAD_M             # TCP for the lid on its skirt
    tgt = np.asarray(aside, float) - off
    r.move_line(np.r_[p[0], p[1], zg + 0.040], R, 0.6)
    r.move_line(np.r_[tgt[0], tgt[1], zg + 0.040], R, 1.5)
    res = r.descend_compliant(tgt, zg + 0.040, ztab, 1.6, R, slow)
    r.log('aside_down', reached=bool(res[0]) if res else None,
          xy=(res[2] if res is not None else None), z=ztab)
    r.hold(0.2)
    r.relax(R)
    r.release(R, g.gap_open, up=0.06, T_up=0.8)
    r.checkpoint('aside', target=aside)

    # ---- 2) re-measure: empty pot axis, lid lying on the table
    r.home(1.0, 0.25)
    rgb, P = r.look()
    P2 = _strip(P)
    pk = _pot_after(P2, pot0)
    L = _lid_near(P2, aside, 0.10)
    if L is None:
        L = _lid_near(P2, pot0, 0.16)
    if pk is None or L is None:
        return 'perception'
    pot_axis = np.asarray(pk[0], float)
    if np.hypot(*(pot_axis - pot0)) > 0.030:          # implausible: pot cannot jump
        pot_axis = pot0
    p2 = r.tcp_measured() if g is not None else np.zeros(3)
    # bias-free seat reference: TCP height of a fully seated lid
    # = z0 + (tcp_z - plate_top_on_table), both plate measurements share the camera bias
    plate2 = float(L['plate'])
    tcp_ref = 0.06                                    # placeholder, set after re-pick
    r.log('scene2', pot=pot_axis, rim=pk[1], pr2=pk[2], axis=L['axis'],
          plate=plate2, ktop=L['ktop'], krad=L['krad'])

    # ---- 3) pick the lid up again
    g2 = R2 = None
    zg2 = 0.0
    info2 = L
    tcp2 = plate2                                     # measured TCP z of the holding pose
    for i in range(len(PAD_TRIES)):
        if i > 0:
            r.home(0.9, 0.25)
            rgb, P = r.look()
            S2 = _lid_near(_strip(P), aside, 0.10)
            if S2 is not None:
                info2 = S2
        out, info2 = _grasp(r, info2, i, 'pick')
        if out is not None:
            g2, R2, zg2 = out
            break
    if g2 is None:
        return 'grasp_miss'
    r.checkpoint('picked')
    pm = r.tcp_measured()
    tcp2 = float(pm[2])
    off2 = np.asarray(info2['axis'], float) - pm[:2]
    r.log('held2', tcp=pm, off=off2, zg=zg2)

    # TCP height that puts the lid exactly on the pot rim (camera bias cancels)
    z_ref = z0 + (tcp2 - plate2)
    r.report(seat_ref_used=z_ref, seat_dz_est=z_ref - (z0 + PAD_HALF_H + PAD_M))

    # ---- 4) seat it (one corrective attempt if the first one misses)
    for att in range(2):
        tgt = pot_axis - off2
        r.move_line(np.r_[pm[0], pm[1], zg2 + 0.045], R2, 0.6)
        r.move_line(np.r_[tgt[0], tgt[1], zg2 + 0.045], R2, 1.6)
        r.move_line(np.r_[tgt[0], tgt[1], z_ref + 0.015], R2, 0.7)
        r.hold(0.2)
        res = r.descend_compliant(tgt, z_ref + 0.015, z_ref - 0.002, 2.0, R2, slow)
        r.log('seat%d' % att, reached=bool(res[0]) if res else None,
              last=(res[1] if res is not None else None),
              xy=(res[2] if res is not None else None),
              worst=(res[3] if res is not None else None),
              z_ref=z_ref, tgt=tgt, trk=r.tracking_error())
        r.hold(0.3)
        r.relax(R2)
        r.release(R2, g2.gap_open, up=0.06, T_up=0.9)

        # ---- verify
        r.home(0.9, 0.25)
        rgb, P = r.look()
        V = _initial(_strip(P))
        good = False
        if V is not None:
            dz = float(V['plate']) - z_ref
            dd = float(np.hypot(*(np.asarray(V['axis'], float) - pot_axis)))
            r.log('verify%d' % att, plate=V['plate'], dz=dz, offc=dd,
                  ktop=V['ktop'], pot_top_ref=z_ref + V['ktop'] - z0)
            good = (abs(dz) < 0.004) and (dd < 0.007)
        else:
            r.log('verify%d' % att, plate=None)
        if good or att == 1 or r.t > 32.0:
            break
        # corrective attempt: re-grasp the lid where it is and seat it again
        L2 = _lid_near(_strip(P), pot_axis, 0.06)
        if L2 is None:
            L2 = _initial(_strip(P))
        if L2 is None:
            break
        out = _attempt(r, L2, 'fix', PAD_M)
        if out is None:
            break
        g2, R2, zg2 = out
        pm = r.tcp_measured()
        off2 = np.asarray(L2['axis'], float) - pm[:2]
        r.log('fix_held', tcp=pm, off=off2)

    r.home(1.2, 0.3)
    return None
