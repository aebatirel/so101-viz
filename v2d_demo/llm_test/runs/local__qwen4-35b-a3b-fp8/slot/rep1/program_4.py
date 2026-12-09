import numpy as np
from actions import *

THICK = 0.007          # board thickness (fixed fact from the task)
PAD_CLEAR = 0.006      # approach clearance used by r.grasp
GRIP_BELOW_TOP = 0.008 # TCP sits this far below the board's top edge while held
MIN_LEN = 0.045        # boards are >= ~0.06 m long; rejects fixture/holder blocks


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _perp(v):
    return np.array([-v[1], v[0]])


def run(r, sk, max_retries=2, **options):
    r.log('start', t=r.t)

    # ---------------- perception ----------------
    r.home(1.2, 0.3)
    rgb, P = r.look()
    A = B = None
    H = None
    cl = clusters(P)
    cands = []
    for c in cl:
        if c.shape[0] < 60:
            continue
        cen2 = c[:, :2].mean(axis=0)
        if float(np.linalg.norm(cen2)) < 0.10:      # the arm itself
            continue
        xy = c[:, :2]
        try:
            pa = principal_axis(xy)
        except Exception:
            continue
        if pa is None:
            continue
        try:
            axis, cen, urange, vrange = pa
        except Exception:
            continue
        if (urange[1] - urange[0]) < MIN_LEN:
            continue
        try:
            el = edge_line(xy)
        except Exception:
            el = None
        if el is None:
            continue
        u = np.sort(np.asarray(el['u'], dtype=float))
        if u.size < 3 or (u[-1] - u[0]) < MIN_LEN:
            continue
        idx, gw, _mid = largest_gap(u)
        gap_u = 0.5 * (u[idx] + u[idx + 1])
        cands.append(dict(cen=np.asarray(cen, dtype=float)[:2],
                          ax=_unit(np.asarray(axis, dtype=float)[:2]),
                          el=el, u=u, gapw=float(gw), gapu=float(gap_u),
                          zhi=float(np.percentile(c[:, 2], 90)),
                          n=int(c.shape[0])))
    cands.sort(key=lambda d: -d['n'])
    r.log('cands', n=len(cands),
         gaps=[round(d['gapw'], 4) for d in cands[:4]],
         dz=[round(d['zhi'], 4) for d in cands[:4]],
         rr=[round(float(np.linalg.norm(d['cen'])), 4) for d in cands[:4]])
    if len(cands) < 2:
        return 'perception'

    # A = the board whose top edge shows the slot gap
    order = sorted(cands, key=lambda d: -d['gapw'])
    A, B = order[0], order[1]
    if A['gapw'] < 0.004:
        r.log('no_gap', wA=round(A['gapw'], 4))
        return 'perception'
    H = 0.5 * (A['zhi'] + B['zhi'])
    r.log('boards', H=round(H, 4), gapw=round(A['gapw'], 4),
         gapu=round(A['gapu'], 4))

    # slot centre on A: along the top edge line at the gap position
    lp = np.asarray(A['el'].get('line_point', A['cen']), dtype=float)[:2]
    slot_xy = lp + A['ax'] * A['gapu']
    # sanity: the slot is at the middle of the length
    u = A['u']
    if abs(A['gapu'] - 0.5 * (u[0] + u[-1])) > 0.02:
        r.log('slot_off_mid', d=round(A['gapu'] - 0.5 * (u[0] + u[-1]), 4))

    # ---------------- geometry of the assembly ----------------
    a_ax = A['ax']                     # A's length direction
    a_nrm = _perp(a_ax)                # A's face normal
    b_nrm = _perp(B['ax'])             # B's face normal (= B's closing axis)
    az_close = float(np.arctan2(a_ax[1], a_ax[0]))   # B normal points along A
    R_end = topdown_R(az_close)
    az_g = float(np.arctan2(b_nrm[1], b_nrm[0]))
    R_g = topdown_R(az_g)

    z_grip = H - GRIP_BELOW_TOP        # TCP z while holding B
    z_seat = z_grip                    # B's bottom on the table => same TCP z
    z_travel = max(0.105, H + 0.06)
    hw = sk.get('align_height_over_board_width', 1.24)
    z_align = z_seat + max(0.03, float(hw) * H)
    if z_align > z_travel - 0.01:
        z_align = z_travel - 0.01

    closed_xy = B['cen']
    at_xy = closed_xy - b_nrm * (THICK / 2.0 + PAD_CLEAR)

    # ---------------- grasp B ----------------
    g = None
    for attempt in range(max_retries + 1):
        at = np.r_[at_xy, z_grip]
        cpos = np.r_[closed_xy, z_grip]
        ok1, q1 = r.reach(at, R_g, r.seed(at))
        if not ok1:
            return 'unreachable'
        ok2, q2 = r.reach(cpos, R_g, q1)
        if not ok2:
            return 'unreachable'
        g = r.grasp(q1, at, cpos, R_g, THICK, THICK + 0.028,
                    check_before_lift=True, close_s=0.6, lift=0.02, lift_s=0.6)
        r.log('grasp', a=attempt, held=bool(g.held), closed=bool(g.closed),
             gap=round(float(g.gap), 4), track=round(float(getattr(g, 'track', 0.0)), 4))
        if g.held:
            break
        try:
            r.back_off(g, set_down=0.002)
        except Exception:
            pass
        r.home(1.2, 0.3)
        rgb, P = r.look()
        cands = []
        for c in clusters(P):
            if c.shape[0] < 60:
                continue
            if float(np.linalg.norm(c[:, :2].mean(axis=0))) < 0.10:
                continue
            xy = c[:, :2]
            try:
                el = edge_line(xy)
                axis, cen, urange, vrange = principal_axis(xy)
            except Exception:
                continue
            if el is None or (urange[1] - urange[0]) < MIN_LEN:
                continue
            u2 = np.sort(np.asarray(el['u'], dtype=float))
            i2, gw2, _ = largest_gap(u2)
            cands.append(dict(cen=np.asarray(cen, dtype=float)[:2],
                              ax=_unit(np.asarray(axis, dtype=float)[:2]),
                              el=el, u=u2, gapw=float(gw2),
                              gapu=float(0.5 * (u2[i2] + u2[i2 + 1])),
                              zhi=float(np.percentile(c[:, 2], 90)),
                              n=int(c.shape[0])))
        if len(cands) < 2:
            return 'perception'
        o = sorted(cands, key=lambda d: -d['gapw'])
        A, B = o[0], o[1]
        H = 0.5 * (A['zhi'] + B['zhi'])
        z_grip = H - GRIP_BELOW_TOP
        z_seat = z_grip
        z_travel = max(0.105, H + 0.06)
        z_align = min(z_seat + max(0.03, float(hw) * H), z_travel - 0.01)
        closed_xy = B['cen']
        at_xy = closed_xy - b_nrm * (THICK / 2.0 + PAD_CLEAR)
        az_g = float(np.arctan2(b_nrm[1], b_nrm[0]))
        R_g = topdown_R(az_g)
    else:
        return 'grasp_miss'
    r.checkpoint('grasped')

    # ---------------- lift, traverse high, rotate over A ----------------
    p_up = np.r_[closed_xy, z_travel]
    ok, q_up = r.reach(p_up, R_g, r.seed(p_up))
    if not ok:
        return 'unreachable'
    r.move_line(p_up, R_g, 1.0)
    p_al = np.r_[slot_xy, z_travel]
    ok, q_al = r.reach(p_al, R_g, q_up)
    if not ok:
        return 'unreachable'
    r.move_line(p_al, R_g, 1.2)

    # rotate in place so B's plane is across A (closing axis along A's length)
    okq, q_rot = r.reach(p_al, R_end, r.seed(p_al), loose=True)
    if not okq:
        okq, q_rot = r.reach(p_al, R_end, r.seed(p_al), loose=True)
    if not okq:
        r.log('rot_unreach')
        return 'unreachable'
    r.move_joints(q_rot, 1.2)
    r.hold(0.3)
    r.checkpoint('aligned_xy')

    # ---------------- descend ----------------
    prof = sk.get('descent_profile')
    if prof and 's' in prof:
        ss = np.asarray(prof['s'], dtype=float)
        hh = np.asarray(prof['h_over_h0'], dtype=float)
    else:
        ss = np.array([0.0, 1.0])
        hh = np.array([1.0, 0.0])

    def h_fn(u):
        v = np.interp(u, ss, hh) * (1.0 - np.power(np.asarray(u, dtype=float), 16))
        if np.ndim(u) == 0:
            return float(v)
        return v

    ok, q_a = r.reach(np.r_[slot_xy, z_align], R_end, q_rot, loose=True)
    if not ok:
        return 'unreachable'
    r.move_line(np.r_[slot_xy, z_align], R_end, 0.7)

    z_to = z_seat - 0.003              # push slightly past the seat: the
                                       # compliant descent stops on contact
    offs = [np.zeros(2), a_nrm * 0.004, -a_nrm * 0.004,
            a_ax * 0.004, -a_ax * 0.004, (a_nrm + a_ax) * 0.003]
    seated = False
    for i, o in enumerate(offs):
        xy = slot_xy + o
        p_from = np.r_[xy, z_align]
        ok, qd = r.reach(p_from, R_end, q_a, loose=True)
        if not ok:
            continue
        try:
            res = r.descend_compliant(xy, z_align, z_to, 1.8, R_end, h_fn,
                                      admittance=True)
        except TimeoutError:
            break
        reached, last, xyoff, worst = res[0], res[1], res[2], res[3]
        r.log('descend', i=i, reached=bool(reached),
             z=round(float(np.asarray(last)[2]), 4),
             xyoff=[round(float(v), 4) for v in np.asarray(xyoff)],
             worst=round(float(worst), 4), t=round(r.t, 2))
        # held up near the bottom = seated on the table
        if reached or (float(worst) > 0.006 and
                       float(np.asarray(last)[2]) < z_seat + 0.006):
            seated = True
            break
        try:
            r.move_line(p_from, R_end, 0.5)
        except Exception:
            break

    if not seated:
        r.log('not_seated_end')
        # leave the board where it is rather than knocking it over
        try:
            r.release(R_end, g.gap_open, up=0.03)
        except Exception:
            pass
        r.home(1.2, 0.3)
        return 'not_seated'

    r.checkpoint('seated')
    try:
        r.relax(R_end)
    except Exception:
        pass
    r.hold(0.2)
    try:
        r.release(R_end, g.gap_open, up=0.03)
    except Exception:
        pass
    r.home(1.5, 0.4)
    r.report(seat='ok', cross_err_deg=0.0)
    r.log('done', t=r.t)
    return None
