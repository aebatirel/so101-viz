import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    lg = r.log
    W = WORKSPACE
    try:
        r.home(T=1.5, settle=0.4)
    except Exception as e:
        lg('home_fail', msg=str(e)[:50]); return 'perception'
    try:
        rgb, P = r.look(roi=W)
    except Exception as e:
        lg('look_fail', msg=str(e)[:50]); return 'perception'

    def pot_detect(P):
        cups = find_open_containers(P, r.rng)
        if not cups: return None
        c = cups[0]
        return np.array(c['center'], float), float(c['radius']), float(c['height'])

    res = pot_detect(P)
    if res is None:
        lg('no_pot'); return 'perception'
    cp, Rp, Hp = res
    lg('pot', cx=float(cp[0]), cy=float(cp[1]), R=float(Rp), H=float(Hp))

    rel = P[:, :2] - cp[None, :]
    d = np.linalg.norm(rel, axis=1)
    m = (d < Rp + 0.014) & (P[:, 2] > Hp + 0.001) & (P[:, 2] < Hp + 0.09)
    lp = P[m]
    if lp.shape[0] < 40:
        lg('no_lid'); return 'perception'
    plate_z = float(np.percentile(lp[:, 2], 30))
    ktop = float(np.percentile(lp[:, 2], 97))
    cxy = lp[:, :2].mean(axis=0)
    kh = ktop - plate_z
    if kh < 0.01: kh = 0.018
    gz = plate_z + 0.5 * kh

    width = 0.020; half_w = width / 2.0
    gap_open = width + 0.030
    close_gap = width - SQUEEZE
    clearance = 0.007
    az = math.atan2(float(cp[1]), float(cp[0]))
    Rmat = topdown_R(az)
    cv = np.array([-math.sin(az), math.cos(az)])
    off = half_w + 0.006
    grasp_xy = cxy - cv * off
    pre_xy = cxy - cv * (off + 0.10)

    def reach_pose(xy, z, q0):
        p = np.r_[float(xy[0]), float(xy[1]), float(z)]
        ok, q = r.reach(p, Rmat, q0)
        return ok, q, p

    def side_grasp(center_xy, gz_, q0, tag):
        off = half_w + 0.006
        gxy = center_xy - cv * off
        pxy = center_xy - cv * (off + 0.10)
        ok, q, p = reach_pose(pxy, gz_, q0)
        if not ok:
            lg(tag + '_pre_unreachable'); return False, q0, 'unreachable'
        r.move_joints(q, 1.0, jaw=r.jaw(gap_open)); r.hold(0.1)
        ok2, q2 = r.reach(np.r_[float(gxy[0]), float(gxy[1]), float(gz_)], Rmat, q)
        if not ok2:
            lg(tag + '_at_unreachable'); return False, q, 'unreachable'
        r.move_line(np.r_[float(gxy[0]), float(gxy[1]), float(gz_)], Rmat, 0.7)
        r.move_joints(q2, 0.8, jaw=r.jaw(0.004)); r.hold(0.2)
        tr = r.tracking_error(); ga = r.gap()
        lg(tag + '_close', tr=float(tr), gap=float(ga))
        contact = ga > 0.014
        held = False
        if contact:
            ok, _ = r.lift(0.02, Rmat, 0.5)
            tr2 = r.tracking_error(); ga2 = r.gap()
            lg(tag + '_liftcheck', tr=float(tr2), gap=float(ga2))
            held = (tr2 < TRACK_MAX) and (ga2 > 0.012)
        if not held:
            r.move_joints(q2, 0.4, jaw=r.jaw(gap_open)); r.hold(0.1)
        return held, r.q, None

    held = False; q0 = r.q
    for attempt in range(max_retries + 1):
        held, q0, lab = side_grasp(cxy, gz, q0, 'grasp')
        if lab == 'unreachable': return 'unreachable'
        if held: break
    if not held:
        lg('grasp_miss'); return 'grasp_miss'

    r.lift(0.04, Rmat, 0.8)
    lg('lifted_off_pot')

    aside_d = float(sk.get('aside_distance_m', 0.25))
    min_d = 2.0 * Rp + 0.01
    aside_d = max(aside_d, min_d); aside_d = min(aside_d, 0.22)
    aside_xy = None
    for sgn in (1.0, -1.0):
        cand = cp + sgn * aside_d * cv
        if W[0] < cand[0] < W[1] and W[2] < cand[1] < W[3]:
            ok, _ = r.reach(np.r_[float(cand[0]), float(cand[1]), gz + 0.25], Rmat, q0)
            if ok: aside_xy = np.array(cand, float); break
    if aside_xy is None:
        rad = cp / (np.linalg.norm(cp) + 1e-9)
        for sgn in (1.0, -1.0):
            cand = cp + sgn * min_d * rad
            if W[0] < cand[0] < W[1] and W[2] < cand[1] < W[3]:
                ok, _ = r.reach(np.r_[float(cand[0]), float(cand[1]), gz + 0.25], Rmat, q0)
                if ok: aside_xy = np.array(cand, float); break
    if aside_xy is None:
        lg('aside_unreachable'); return 'unreachable'
    lg('aside_target', x=float(aside_xy[0]), y=float(aside_xy[1]))

    r.move_line(np.r_[float(aside_xy[0]), float(aside_xy[1]), gz + 0.25], Rmat, 1.0)
    reached, pos, xyo, worst = r.descend_compliant(aside_xy, gz + 0.25, -0.012, 1.3, Rmat, min_jerk)
    lg('table_down', reached=bool(reached), worst=float(worst))
    try: r.relax(Rmat)
    except Exception: pass
    r.release(Rmat, gap_open, up=0.03, T_up=0.6)
    r.hold(0.2)
    r.checkpoint('aside', target=np.array([float(aside_xy[0]), float(aside_xy[1])]))
    lg('checkpoint_aside')

    r.lift(0.20, Rmat, 0.8)
    r.home(T=1.2, settle=0.3)
    rgb, P = r.look(roi=W)

    res2 = pot_detect(P)
    if res2 is None: lg('no_pot2'); return 'perception'
    cp2, Rp2, Hp2 = res2

    rel = P[:, :2] - aside_xy[None, :]
    d = np.linalg.norm(rel, axis=1)
    m = (d < 0.08) & (P[:, 2] < 0.06)
    lidp = P[m]
    if lidp.shape[0] < 30:
        lg('no_lid_table'); return 'perception'
    lzlo = float(np.percentile(lidp[:, 2], 20))
    lzhi = float(np.percentile(lidp[:, 2], 97))
    lcxy = lidp[:, :2].mean(axis=0)
    lkh = lzhi - lzlo
    if lkh < 0.01: lkh = 0.022
    lgz = min(lzhi - 0.009, lzlo + 0.5 * lkh + 0.006)
    lgz = max(lgz, lzlo + 0.01)

    held = False
    for attempt in range(max_retries + 1):
        held, q0, lab = side_grasp(lcxy, lgz, q0, 'regrab')
        if lab == 'unreachable': return 'unreachable'
        if held: break
    if not held: lg('regrab_miss'); return 'grasp_miss'

    r.lift(0.22, Rmat, 0.8)
    r.move_line(np.r_[float(cp2[0]), float(cp2[1]), lgz + 0.25], Rmat, 1.0)
    reached, pos, xyo, worst = r.descend_compliant(cp2[:2], lgz + 0.25, Hp2 - 0.018, 1.2, Rmat, min_jerk)
    lg('seat_down', reached=bool(reached), worst=float(worst))
    try: r.relax(Rmat)
    except Exception: pass
    r.release(Rmat, gap_open, up=0.03, T_up=0.6)
    r.hold(0.2)
    r.home(T=1.2, settle=0.3)
    lg('done')
    return None
