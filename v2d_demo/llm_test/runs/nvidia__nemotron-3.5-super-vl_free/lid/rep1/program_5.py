import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    lg = r.log
    W = WORKSPACE

    try:
        r.home(T=1.5, settle=0.4)
    except Exception as e:
        lg('home_fail', msg=str(e)[:60])
        return 'perception'
    try:
        rgb, P = r.look(roi=W)
    except Exception as e:
        lg('look_fail', msg=str(e)[:60])
        return 'perception'

    def detect_pot(P):
        cls = clusters(P, cell=0.004, min_pts=30)
        if not cls:
            return None
        pot = None
        for cl in cls:
            if float(cl[:, 2].min()) < 0.03 and float(cl[:, 2].max() - cl[:, 2].min()) > 0.025:
                pot = cl
                break
        if pot is None:
            pot = cls[0]
        low = pot[pot[:, 2] < 0.025][:, :2]
        if low.shape[0] >= 8:
            c = low.mean(axis=0)
        else:
            c = pot[:, :2].mean(axis=0)
        dd = np.linalg.norm(pot[:, :2] - c[None, :], axis=1)
        R = float(np.percentile(dd, 90))
        if R < 0.03:
            R = 0.045
        wm = (dd > R - 0.010) & (dd < R + 0.005) & (pot[:, 2] > 0.015)
        if int(wm.sum()) >= 5:
            Hp = float(np.percentile(pot[wm, 2], 50))
        else:
            Hp = float(np.percentile(pot[:, 2], 50))
        lm = (np.linalg.norm(P[:, :2] - c[None, :], axis=1) < R + 0.022) & (P[:, 2] > Hp - 0.003) & (P[:, 2] < Hp + 0.10)
        lp = P[lm]
        if lp.shape[0] < 20:
            return None
        plate_z = float(np.percentile(lp[:, 2], 35))
        knobm = lp[:, 2] > plate_z + 0.009
        kh = 0.018
        kc = c.copy()
        kd = 0.011
        if int(knobm.sum()) >= 6:
            ktop = float(np.percentile(lp[knobm, 2], 92))
            kc = lp[knobm][:, :2].mean(axis=0)
            kh = ktop - plate_z
            if kh < 0.010:
                kh = 0.018
            kd = float(np.percentile(np.linalg.norm(lp[knobm][:, :2] - kc[None, :], axis=1), 85))
            if kd < 0.008:
                kd = 0.011
        gz = plate_z + 0.5 * kh
        return {'c': c, 'R': R, 'Hp': Hp, 'plate_z': plate_z, 'kc': kc, 'kh': kh, 'kd': kd, 'gz': gz}

    info = detect_pot(P)
    if info is None:
        lg('no_pot_lid')
        return 'perception'
    c = info['c']; Rp = info['R']; Hp = info['Hp']; kc = info['kc']; kh = info['kh']
    kd = info['kd']; gz = info['gz']
    lg('detect', cx=float(c[0]), cy=float(c[1]), R=float(Rp), H=float(Hp),
       kx=float(kc[0]), ky=float(kc[1]), kh=float(kh), gz=float(gz))

    norm = math.hypot(float(c[0]), float(c[1]))
    cv = np.array([float(c[0]) / norm, float(c[1]) / norm]) if norm > 0.05 else np.array([1.0, 0.0])
    Rmat = topdown_R(math.atan2(float(cv[1]), float(cv[0])))
    half_w = float(kd)
    clearance = 0.007
    d = half_w + clearance

    def grasp_at(center_xy, gz_, q0, tag):
        at = np.r_[float(center_xy[0] + cv[0] * d), float(center_xy[1] + cv[1] * d), float(gz_)]
        closed_at = np.r_[float(center_xy[0] + cv[0] * half_w), float(center_xy[1] + cv[1] * half_w), float(gz_)]
        qpre_p = at + np.r_[0.0, 0.0, 0.16]
        ok, qp = r.reach(qpre_p, Rmat, q0)
        if not ok:
            lg(tag + '_pre_unreachable')
            return False, q0, 'unreachable'
        ok2, qa = r.reach(at, Rmat, qp)
        if not ok2:
            lg(tag + '_at_unreachable')
            return False, qp, 'unreachable'
        try:
            g = r.grasp(qp, at, closed_at, Rmat, 2.0 * half_w, 2.0 * half_w + 0.035,
                        close_s=0.6, lift=0.025, lift_s=0.6, check_before_lift=False)
        except Exception as e:
            lg(tag + '_grasp_exc', msg=str(e)[:50])
            return False, r.q, None
        lg(tag, held=bool(g.held), closed=bool(g.closed), track=float(g.track), gap=float(g.gap))
        if g.held:
            return True, r.q, None
        try:
            r.back_off(g, set_down=0.002)
        except Exception:
            pass
        r.hold(0.1)
        return False, r.q, None

    # ---- Phase 1: take the lid off by the knob ----
    q0 = r.q
    held = False
    for attempt in range(max_retries + 1):
        held, q0, lab = grasp_at(kc, gz, q0, 'grasp')
        if lab == 'unreachable':
            return 'unreachable'
        if held:
            break
    if not held:
        lg('grasp_miss')
        return 'grasp_miss'
    lg('lift_off')
    r.lift(0.05, Rmat, 0.6)
    r.hold(0.1)

    # ---- place the lid aside on the table ----
    aside_d = float(sk.get('aside_distance_m', 0.25))
    min_d = 2.0 * Rp + 0.01
    aside_d = min(max(aside_d, min_d + 0.005), 0.16)
    perp = np.array([-cv[1], cv[0]])
    dirs = [perp, -perp, cv, -cv]
    aside_xy = None
    for direction in dirs:
        cand = c + aside_d * direction
        if not (W[0] + 0.03 < cand[0] < W[1] - 0.03 and W[2] + 0.03 < cand[1] < W[3] - 0.03):
            continue
        tcp_cand = cand + cv * d
        ok, _ = r.reach(np.r_[float(tcp_cand[0]), float(tcp_cand[1]), gz + 0.22], Rmat, q0)
        if ok:
            aside_xy = np.array(cand, float)
            break
    if aside_xy is None:
        lg('aside_unreachable')
        return 'unreachable'
    lg('aside_target', x=float(aside_xy[0]), y=float(aside_xy[1]))

    tcp_aside = aside_xy + cv * d
    ok, q0 = r.reach(np.r_[float(tcp_aside[0]), float(tcp_aside[1]), gz + 0.22], Rmat, q0)
    if not ok:
        lg('aside_above_unreachable')
        return 'unreachable'
    r.move_line(np.r_[float(tcp_aside[0]), float(tcp_aside[1]), gz + 0.22], Rmat, 1.0)
    reached, pos, xyo, worst = r.descend_compliant(tcp_aside, gz + 0.22, -0.015, 1.5, Rmat, min_jerk)
    lg('table_down', reached=bool(reached), worst=float(worst))
    try:
        r.relax(Rmat)
    except Exception:
        pass
    r.release(Rmat, 2.0 * half_w + 0.035, up=0.03, T_up=0.6)
    r.hold(0.2)
    r.checkpoint('aside', target=np.array([float(aside_xy[0]), float(aside_xy[1])]))
    lg('checkpoint_aside')
    r.lift(0.20, Rmat, 0.8)
    r.home(T=1.2, settle=0.3)

    # ---- Phase 2: re-pick the lid and put it back on the pot ----
    try:
        rgb, P = r.look(roi=W)
    except Exception as e:
        lg('look2_fail', msg=str(e)[:60])
        return 'perception'
    info2 = detect_pot(P)
    if info2 is None:
        lg('no_pot2')
        return 'perception'
    c2 = info2['c']; Rp2 = info2['R']; Hp2 = info2['Hp']

    cls2 = clusters(P, cell=0.004, min_pts=30)
    lidp = None
    for cl in cls2:
        cent = cl[:, :2].mean(axis=0)
        if np.linalg.norm(cent - c2) > 1.5 * Rp2 and float(cl[:, 2].max()) < 0.07 and float(cl[:, 2].min()) < 0.04:
            lidp = cl
            break
    if lidp is None:
        for cl in cls2:
            cent = cl[:, :2].mean(axis=0)
            if np.linalg.norm(cent - c2) > Rp2 + 0.02 and float(cl[:, 2].max()) < 0.07:
                lidp = cl
                break
    if lidp is None:
        lg('no_lid_table')
        return 'perception'
    lc = lidp[:, :2].mean(axis=0)
    lzlo = float(np.percentile(lidp[:, 2], 20))
    lzhi = float(np.percentile(lidp[:, 2], 95))
    lkh = lzhi - lzlo
    if lkh < 0.01:
        lkh = kh
    lgz = lzlo + 0.5 * lkh + 0.006
    lg('lid_table', x=float(lc[0]), y=float(lc[1]), zlo=float(lzlo), zhi=float(lzhi), kh=float(lkh), gz=float(lgz))

    norm2 = math.hypot(float(c2[0]), float(c2[1]))
    cv2 = np.array([float(c2[0]) / norm2, float(c2[1]) / norm2]) if norm2 > 0.05 else cv
    Rmat2 = topdown_R(math.atan2(float(cv2[1]), float(cv2[0])))
    cv = cv2
    Rmat = Rmat2

    held = False
    for attempt in range(max_retries + 1):
        held, q0, lab = grasp_at(lc, lgz, q0, 'regrab')
        if lab == 'unreachable':
            return 'unreachable'
        if held:
            break
    if not held:
        lg('regrab_miss')
        return 'grasp_miss'
    r.lift(0.22, Rmat, 0.8)

    tcp_pot = c2 + cv * d
    ok, q0 = r.reach(np.r_[float(tcp_pot[0]), float(tcp_pot[1]), lgz + 0.25], Rmat, q0)
    if not ok:
        lg('pot_above_unreachable')
        return 'unreachable'
    r.move_line(np.r_[float(tcp_pot[0]), float(tcp_pot[1]), lgz + 0.25], Rmat, 1.0)
    ok_seat = False
    for _ in range(2):
        reached, pos, xyo, worst = r.descend_compliant(tcp_pot, lgz + 0.25, 0.030, 1.3, Rmat, min_jerk)
        lg('seat_down', reached=bool(reached), worst=float(worst))
        if reached:
            ok_seat = True
            break
        r.lift(0.06, Rmat, 0.5)
    if not ok_seat:
        lg('seat_fail')
        return 'not_seated'
    try:
        r.relax(Rmat)
    except Exception:
        pass
    r.release(Rmat, 2.0 * half_w + 0.035, up=0.03, T_up=0.6)
    r.hold(0.2)
    r.home(T=1.2, settle=0.3)
    lg('done')
    return None
