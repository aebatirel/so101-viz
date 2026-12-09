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


def _scan(P):
    """Board candidates: thin long top edges, with the slot gap along the edge."""
    out = []
    for c in clusters(P):
        if c.shape[0] < 60:
            continue
        if float(np.linalg.norm(c[:, :2].mean(axis=0))) < 0.10:   # the arm
            continue
        xy = c[:, :2]
        try:
            axis, cen, urange, vrange = principal_axis(xy)
            el = edge_line(xy)
        except Exception:
            continue
        if el is None or (urange[1] - urange[0]) < MIN_LEN:
            continue
        u = np.sort(np.asarray(el['u'], dtype=float))
        if u.size < 3 or (u[-1] - u[0]) < MIN_LEN:
            continue
        idx, gw, _mid = largest_gap(u)
        out.append(dict(cen=np.asarray(cen, dtype=float)[:2],
                        ax=_unit(np.asarray(axis, dtype=float)[:2]),
                        el=el, u=u, gapw=float(gw),
                        gapu=float(0.5 * (u[idx] + u[idx + 1])),
                        zhi=float(np.percentile(c[:, 2], 90)),
                        n=int(c.shape[0])))
    out.sort(key=lambda d: -d['n'])
    return out


def run(r, sk, max_retries=2, **options):
    r.log('start', t=r.t)

    # ---------------- perception ----------------
    r.home(1.2, 0.3)
    rgb, P = r.look()
    cands = _scan(P)
    r.log('cands', n=len(cands),
          gaps=[round(d['gapw'], 4) for d in cands[:4]],
          dz=[round(d['zhi'], 4) for d in cands[:4]],
          rr=[round(float(np.linalg.norm(d['cen'])), 4) for d in cands[:4]])
    if len(cands) < 2:
        return 'perception'

    def pick(cs):
        o = sorted(cs, key=lambda d: -d['gapw'])
        return o[0], o[1]

    A, B = pick(cands)
    if A['gapw'] < 0.004:
        r.log('no_gap', wA=round(A['gapw'], 4))
        return 'perception'

    H = 0.5 * (A['zhi'] + B['zhi'])
    r.log('boards', H=round(H, 4), gapw=round(A['gapw'], 4), gapu=round(A['gapu'], 4))

    # geometry of the assembly
    a_ax = A['ax']                     # A's length direction
    a_nrm = _perp(a_ax)                # A's face normal
    b_nrm = _perp(B['ax'])             # B's face normal (= B's closing axis)
    az_close = float(np.arctan2(a_ax[1], a_ax[0]))   # B's normal points along A
    R_end = topdown_R(az_close)
    R_g = topdown_R(float(np.arctan2(b_nrm[1], b_nrm[0])))

    def heights():
        zg = H - GRIP_BELOW_TOP
        zs = zg                       # B's bottom on the table => same TCP z
        zt = max(0.105, H + 0.06)
        hw = float(sk.get('align_height_over_board_width', 1.24) or 1.24)
        za = min(zs + max(0.03, hw * H), zt - 0.01)
        return zg, zs, zt, za

    z_grip, z_seat, z_travel, z_align = heights()

    def grasp_pose():
        closed = np.asarray(B['cen'], dtype=float)[:2]
        at = closed - b_nrm * (THICK / 2.0 + PAD_CLEAR)
        return closed, at

    closed_xy, at_xy = grasp_pose()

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
              gap=round(float(g.gap), 4))
        if g.held:
            break
        try:
            r.back_off(g, set_down=0.002)
        except Exception:
            pass
        r.home(1.2, 0.3)
        cands = _scan(r.look()[1])
        if len(cands) < 2:
            return 'perception'
        A, B = pick(cands)
        H = 0.5 * (A['zhi'] + B['zhi'])
        z_grip, z_seat, z_travel, z_align = heights()
        a_ax = A['ax']
        a_nrm = _perp(a_ax)
        b_nrm = _perp(B['ax'])
        az_close = float(np.arctan2(a_ax[1], a_ax[0]))
        R_end = topdown_R(az_close)
        R_g = topdown_R(float(np.arctan2(b_nrm[1], b_nrm[0])))
        closed_xy, at_xy = grasp_pose()
    else:
        return 'grasp_miss'
    r.checkpoint('grasped')

    # ---------------- lift, traverse high, rotate over A ----------------
    lp = np.asarray(A['el'].get('line_point', A['cen']), dtype=float)[:2]
    slot_xy = lp + a_ax * A['gapu']
    u = A['u']
    if abs(A['gapu'] - 0.5 * (u[0] + u[-1])) > 0.02:
        r.log('slot_off_mid', d=round(A['gapu'] - 0.5 * (u[0] + u[-1]), 4))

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

    def h_fn(uu):
        uu = np.asarray(uu, dtype=float)
        v = np.interp(uu, ss, hh) * (1.0 - np.power(uu, 16))
        return float(v) if uu.ndim == 0 else v

    p_from_all = np.r_[slot_xy, z_align]
    ok, q_a = r.reach(p_from_all, R_end, q_rot, loose=True)
    if not ok:
        return 'unreachable'
    r.move_line(p_from_all, R_end, 0.7)

    z_to = z_seat - 0.003       # push past the seat; compliant stop = seated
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
            reached, last, xyoff, worst = r.descend_compliant(
                xy, z_align, z_to, 1.8, R_end, h_fn, admittance=True)
        except TimeoutError:
            break
        reached = bool(reached)
        zl = float(np.asarray(last)[2])
        r.log('descend', i=i, reached=reached, z=round(zl, 4),
             xyoff=[round(float(v), 4) for v in np.asarray(xyoff)],
             worst=round(float(worst), 4), t=round(r.t, 2))
        if reached or (float(worst) > 0.006 and zl < z_seat + 0.006):
            seated = True
            break
        try:
            r.move_line(p_from, R_end, 0.5)
        except Exception:
            break

    if not seated:
        r.log('not_seated_end')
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
    r.report(seat='ok')
    r.log('done', t=r.t)
    return None
