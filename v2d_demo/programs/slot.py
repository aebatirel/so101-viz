"""Slot assembly (task program on the action library): pick board B by its top edge, turn it across board A, line
B's slot up above A's slot and lower it until both slots engage. Same behaviour as sim/slot.py, whose docstring
explains the choices, except the second look's search window along B. sim/slot.py made it 0.6 x B's TRUE length (read
from the scene: a ground-truth leak). Here it comes from B's measured length:
- window='far_end' (default since 2026-12-08): half the measured length plus the largest offset accepted (SHIFT_N_MAX)
  plus a margin. On dev seeds 7500-7699 it gave the same results and logs as the true-length window on every seed.
- window='length': 0.6 x the measured length (a81d425-9fac21b). It cut off B's far end when B hung 5-8 mm out
  (7 of the 100 fresh seeds 17000-17099, 4 of 200 dev seeds).
- Release and check (defaults since 2026-12-08, results/slot_twist/README.md):
  - step_off=0.005: the fixed pad moves 5 mm off B's face before lifting, instead of 2 mm, so it does not drag B
    round.
  - verify=True, verify_deg=4.0: after the release, B's crossing is measured from its top edge with the camera,
    arm at home. Above 4°, B is gripped again and turned back about the joint, at most VERIFY_ROUNDS times.
  - Dev 7500-7999: 495/500 -> 498/500. Fresh 17200-17399: 197/200 -> 198/200.
  - The old behaviour is step_off=0.002, verify=False.

From the video (skill_slot.json): how high above its seat B is lined up (in board heights), the descent's shape
and duration. Task decisions here: which board has the slot (a gap in its top edge), where to grip B (off centre,
clear of A), the crossing direction, a second look with B held above A, and the release.
"""
import numpy as np

from actions import (PAD_HALF_H, TIME_SCALE, clusters, edge_line, largest_gap, min_jerk, topdown_R, wrap)

BOARD_T = 0.007                    # board thickness (the parts' design)
GRIP_OFF = 0.024                   # B is gripped this far from its centre (pads and fingers clear of A)
GRIP_BELOW_TOP = 0.008             # TCP this far below B's top edge
PAD_CLEAR = 0.009                  # fixed pad this far from the board face before the centring close
BOARD_ZMAX = 0.075                 # depth points above this are not boards
SLOT_MIN_GAP = 0.006               # a gap in a top edge wider than this is a slot
V_CARRY = 0.08
FAR_PCT = 96                       # B's far end in the second look (only its far half is seen)
SHIFT_MAX, SHIFT_N_MAX = 0.009, 0.012   # second look: larger offsets along A / along B are implausible
WINDOW_MARGIN = 0.006              # second look: window='far_end' reaches this far past B's largest accepted far end
RELEASE_OPEN = 0.010               # open the jaw to B's thickness + this before backing off
VERIFY_ROUNDS = 2                  # verify=True: at most this many corrections


def detect_boards(P):
    """Boards seen from above: a thin straight top edge. Returns [dict(axis, normal, center, top, length, slot,
    gap, n)], slot = the middle of a gap in the top edge near its centre (None if none)."""
    out = []
    P = P[P[:, 2] < BOARD_ZMAX]                  # drop the arm above the boards
    for cl in clusters(P, cell=0.003, min_pts=60):
        top = float(np.percentile(cl[:, 2], 98))
        if not 0.025 < top < 0.07:
            continue
        band = cl[cl[:, 2] > top - 0.0025]
        if len(band) < 30:
            continue
        e = edge_line(band[:, :2])
        (u0, u1), (v0, v1) = e['extent'], e['width']
        if not 0.04 < u1 - u0 < 0.12 or v1 - v0 > 0.012:
            continue
        k, gap, mid_gap = largest_gap(e['u'])
        slot = None
        if gap > 0.004 and abs(mid_gap - e['mid']) < 0.015:
            slot = e['line_point'] + e['axis'] * mid_gap
        out.append(dict(axis=e['axis'], normal=e['normal'], center=e['center'], top=top, length=e['length'], slot=slot,
                        gap=gap, n=len(cl)))
    return out


def plan_options(r, A, B, H, h_al, L):
    """Grasp options (grip side along B, closing direction) x insertion options (B's axis = +-A's normal). Returns
    them reachable first, then preferring a clear view of B's free half at the second look, a small wrist-roll
    change and a small roll at the grasp."""
    opts = []
    T = BOARD_T
    zg = B['top'] - GRIP_BELOW_TOP                                  # TCP height at the grasp
    zb = zg - (B['top'] - H)                                        # TCP height above B's bottom edge
    for sg in (1, -1):
        for sc in (1, -1):
            cv = sc * B['normal']
            az = np.arctan2(cv[1], cv[0])
            grip_pt = B['center'] + sg * GRIP_OFF * B['axis']
            g = np.r_[grip_pt - cv * (T / 2 + PAD_CLEAR), zg]
            g_c = np.r_[grip_pt - cv * T / 2, zg]                    # after the centring close
            R0 = topdown_R(az)
            rel = R0[:2, :2].T @ (B['center'] - g_c[:2])             # B's centre from the TCP, gripper frame
            for si in (1, -1):
                ax_new = si * A['normal']                           # B's length axis once inserted
                dpsi = wrap(np.arctan2(ax_new[1], ax_new[0]) - np.arctan2(B['axis'][1], B['axis'][0]))
                az2 = az + dpsi
                R2 = topdown_R(az2)
                tcp_xy = A['slot'] - R2[:2, :2] @ rel
                seat = np.r_[tcp_xy, zb - 0.001]
                align = np.r_[tcp_xy, zb + h_al]
                lift = g_c + [0, 0, h_al + 0.004]
                pre = g + [0, 0, GRIP_BELOW_TOP + PAD_HALF_H + 0.008]   # pads 8 mm above B's top edge
                q, ok, qs = r.seed(g), True, []
                for p, R in [(g, R0), (pre, R0), (lift, R0), (align, R2), (seat, R2), (seat + [0, 0, 0.03], R2)]:
                    ok_i, q = r.reach(p, R, q)
                    ok &= ok_i
                    qs.append(q.copy())
                # the half of B away from the hand, at the second look (top edge)
                grip_al = tcp_xy + R2[:2, 0] * T / 2
                side = -np.sign((grip_al - A['slot']) @ ax_new)
                vis_pts = [np.r_[A['slot'] + ax_new * side * w, align[2] + GRIP_BELOW_TOP]
                           for w in np.linspace(0.006, L / 2 - 0.004, 6)]
                vis = r.camera_sees(qs[3], vis_pts)
                cost = (0 if ok else 10) + 3 * (1 - vis) + abs(dpsi) + 0.3 * abs(qs[0][4])
                opts.append(dict(ok=ok, cost=cost, vis=vis, az=az, az2=az2, g=g, g_c=g_c, seat=seat, align=align,
                                 lift=lift, qs=qs, dpsi=dpsi))
    return sorted(opts, key=lambda o: o['cost'])


def measure_crossing(P, A, H):
    """B's crossing after the release, from its top edge on both sides of A (A's top edge left out). Returns
    (psi, crossing point xy, n): psi = B's direction's angle from A's normal about +z (rad; 0 = square), or None."""
    P = P[(P[:, 2] < BOARD_ZMAX) & (np.abs(P[:, 2] - H) < 0.004)]
    v = (P[:, :2] - A['slot']) @ A['normal']                         # across A
    u = (P[:, :2] - A['slot']) @ A['axis']                           # along A
    m = (np.abs(v) > BOARD_T / 2 + 0.003) & (np.abs(v) < 0.08) & (np.abs(u) < 0.004 + np.abs(v) * np.tan(np.radians(20)))
    if m.sum() < 20:
        return None
    v, u = v[m], u[m]
    keep = np.ones(len(v), bool)
    for _ in range(3):                                                 # line fit, dropping points off the edge
        b, a = np.polyfit(v[keep], u[keep], 1)
        keep = np.abs(u - (a + b * v)) < 0.0015
        if keep.sum() < 20:
            return None
    e1, e2 = A['normal'], A['axis']
    d = (e1 + b * e2) / np.hypot(1, b)
    psi = float(np.arctan2(e1[0] * d[1] - e1[1] * d[0], e1 @ d))
    return psi, A['slot'] + e2 * a, int(keep.sum())


def straighten(r, A, H, psi, c, effort):
    """Grip the seated board B by its top edge again and turn it by -psi about the joint (the slots' play lets it
    turn), then release as after the insertion. Returns False if no reachable grip was found."""
    T = BOARD_T
    e1, e2 = A['normal'], A['axis']
    dB = np.cos(psi) * e1 + np.sin(psi) * np.array([-e1[1], e1[0]])  # B's direction now
    nB = np.array([-dB[1], dB[0]])
    zg = H - GRIP_BELOW_TOP
    for sg in (1, -1):
        for sc in (1, -1):
            cv = sc * nB
            az = np.arctan2(cv[1], cv[0])
            grip_pt = c + sg * GRIP_OFF * dB
            g = np.r_[grip_pt - cv * (T / 2 + PAD_CLEAR), zg]
            g_c = np.r_[grip_pt - cv * T / 2, zg]
            pre = g + [0, 0, GRIP_BELOW_TOP + PAD_HALF_H + 0.008]
            rot2 = lambda x, a_: np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]) @ x
            end = np.r_[c + rot2(g_c[:2] - c, -psi), zg]
            q, ok = r.seed(g), True
            qs = []
            for p_, R_ in [(g, topdown_R(az)), (pre, topdown_R(az)), (g_c, topdown_R(az)), (end, topdown_R(az - psi)),
                           (end + [0, 0, 0.035], topdown_R(az - psi))]:
                ok_i, q = r.reach(p_, R_, q)
                ok &= ok_i
                qs.append(q.copy())
            if not ok:
                continue
            gr = r.grasp(qs[1], g, g_c, topdown_R(az), T, T + PAD_CLEAR + 0.008, close_s=0.5, lift=0.0, lift_s=0.2,
                         track_max=None)
            if not gr.closed:
                r.open(T + PAD_CLEAR + 0.008, 0.3)
                r.move_line(r.tcp() + [0, 0, 0.035], topdown_R(az), 1.0)
                return False
            p0 = g_c
            r.follow(lambda u_: np.r_[c + rot2(p0[:2] - c, -psi * min_jerk(u_)), zg],
                     lambda u_: topdown_R(az - psi * min_jerk(u_)), max(0.8, abs(psi) / np.radians(10)))
            R2 = topdown_R(az - psi)
            r.hold(0.2)
            r.log('corrected', turn_deg=round(float(np.degrees(-psi)), 2))
            r.relax(R2, effort=effort)
            r.open(T + RELEASE_OPEN, 0.5)
            r.hold(0.2)
            p_ = r.tcp()
            r.move_line(p_ - np.r_[R2[:2, 0] * 0.002, 0], R2, 0.3)
            r.move_line(p_ - np.r_[R2[:2, 0] * 0.002, 0] + [0, 0, 0.035], R2, 1.4)
            return True
    return False


def run(r, sk, max_retries=2, admittance=True, second_look=True, soft_release=True, window='far_end',
        push_max=None, verify=True, step_off=0.005, verify_deg=4.0):
    T = BOARD_T
    for attempt in range(max_retries + 1):
        # 1. see both boards: A has the slot in its top edge (the widest gap); B is the largest other board
        rgb, P = r.look()
        boards = detect_boards(P)
        As = sorted([b for b in boards if b['slot'] is not None and b['gap'] > SLOT_MIN_GAP], key=lambda b: -b['gap'])
        Bs = [b for b in boards if not As or b is not As[0]]
        if not As or not Bs:
            r.show(rgb, texts=['boards not found'])
            return 'perception'
        A = As[0]
        B = max(Bs, key=lambda b: b['n'])
        H = 0.5 * (A['top'] + B['top'])                              # board height (both stand on the table)
        k = H / sk['board_width_m']                                   # robot / video size ratio
        h_al = sk['align_height_over_board_width'] * H               # B's bottom this far above its seat
        r.log('detect', attempt=attempt, a_slot=A['slot'], a_axis=A['axis'], b_center=B['center'], H=round(H, 4),
              size_ratio=round(k, 3), slot_gap_mm=round(A['gap'] * 1000, 1))
        r.show(rgb, polys=[(np.c_[np.vstack([A['center'] - A['axis'] * A['length'] / 2,
                                             A['center'] + A['axis'] * A['length'] / 2]), [A['top']] * 2],
                            (255, 200, 0), False),
                           (np.c_[np.vstack([B['center'] - B['axis'] * B['length'] / 2,
                                             B['center'] + B['axis'] * B['length'] / 2]), [B['top']] * 2],
                            (0, 255, 0), False),
                           (np.c_[np.vstack([A['slot'] - A['normal'] * 0.012, A['slot'] + A['normal'] * 0.012]),
                                  [A['top']] * 2], (0, 0, 255), False)],
               texts=['board A: slot found in its top edge', 'board B: to be inserted'])

        # 2. plan: grasp side, closing direction, insertion direction
        opts = plan_options(r, A, B, H, h_al, B['length'])
        o = opts[0]
        r.log('plan', ok=o['ok'], n_ok=sum(x['ok'] for x in opts), view=round(o['vis'], 2),
              dpsi_deg=round(float(np.degrees(o['dpsi'])), 1), h_align=round(h_al, 4))
        if not o['ok']:
            return 'unreachable'

        # 3. grasp B by its top edge (centring close), lift 1.5 cm, check jaw and encoders
        R0 = topdown_R(o['az'])
        gr = r.grasp(o['qs'][1], o['g'], o['g_c'], R0, T, T + PAD_CLEAR + 0.008, close_s=0.5, lift_s=0.6)
        r.log('grasp', attempt=attempt, gap=round(gr.gap, 4), track_err_mm=round(gr.track * 1000, 1))
        if gr.held:
            break
        r.back_off(gr, up=0.03, settle=0.4, set_down=0.001)
        if attempt == max_retries:
            return 'grasp_miss'
    r.report(attempts=attempt + 1)

    # 4. lift clear, carry across while turning B (wrist roll) to cross A, line up above A's slot
    r.move_line(o['lift'], R0, max(0.8, h_al / 0.05))
    p0, p1 = o['lift'], o['align']
    r.follow(lambda u: p0 + min_jerk(u) * (p1 - p0), lambda u: topdown_R(o['az'] + min_jerk(u) * o['dpsi']),
             max(1.5, np.linalg.norm(p1 - p0) / V_CARRY))
    R2 = topdown_R(o['az2'])
    r.hold(0.3)
    effort_free = r.servo_effort()               # holding B in free air (gravity only), for the release

    # 5. look again with B above A: B's top edge against A's slot in the same camera, so most of the camera's
    # calibration error cancels; shift B by the measured offsets along A and along B
    p_now = r.tcp()
    b_top = p_now[2] + GRIP_BELOW_TOP
    grip_xy = p_now[:2] + R2[:2, 0] * T / 2
    rgb, P = r.look()
    uA = (P[:, :2] - A['slot']) @ A['axis']
    wA = (P[:, :2] - A['slot']) @ A['normal']
    w_grip = (grip_xy - A['slot']) @ A['normal']
    reach = 0.6 * B['length'] if window == 'length' else 0.5 * B['length'] + SHIFT_N_MAX + WINDOW_MARGIN
    E = P[(wA * np.sign(w_grip) < -0.003) & (np.abs(wA) < reach) & (np.abs(uA) < 0.012)
          & (P[:, 2] > A['top'] + 0.006) & (P[:, 2] < b_top + 0.006)]       # B's half away from the hand, above A
    shift, shift_n = 0.0, 0.0
    f = -np.sign(w_grip) * A['normal']                                 # along B, away from the hand
    if len(E) > 20:
        E = E[E[:, 2] > np.percentile(E[:, 2], 97) - 0.003]              # its top edge
        u = (E[:, :2] - A['slot']) @ A['axis']
        shift = float((np.percentile(u, 5) + np.percentile(u, 95)) / 2)
        shift_n = float(np.percentile((E[:, :2] - A['slot']) @ f, FAR_PCT) - B['length'] / 2)
        if abs(shift) > SHIFT_MAX or abs(shift_n) > SHIFT_N_MAX or len(E) < 10:   # implausible: keep the plan
            shift, shift_n = 0.0, 0.0
    r.log('aligned', n_edge_pts=int(len(E)), shift_mm=round(shift * 1000, 2), shift_n_mm=round(shift_n * 1000, 2),
          along_b=f, track_err_mm=round(r.tracking_error() * 1000, 1))
    if (shift or shift_n) and second_look:
        corr = np.r_[A['axis'] * shift + f * shift_n, 0]
        o['align'] = o['align'] - corr
        o['seat'] = o['seat'] - corr
        r.move_line(o['align'], R2, 0.6)
        r.hold(0.2)
    r.show(rgb, polys=[(np.c_[E[:, :2], E[:, 2]][::3], (0, 255, 0), False)] if len(E) > 2 else [],
           texts=[f'B vs slot: {1000 * shift:+.1f} mm along A'])

    # 6. the descent: the video's height-over-time shape and duration, compliant, searching along A if held up
    prof_s = np.array(sk['descent_profile']['s'])
    prof_h = np.array(sk['descent_profile']['h_over_h0'])
    prof_h = (prof_h - prof_h[-1]) / (prof_h[0] - prof_h[-1])           # 1 at the start, 0 when seated
    T_desc = sk['descent_s'] * TIME_SCALE
    seated, off, worst, search = r.insert(o['seat'][:2], o['align'][2], o['seat'][2], T_desc, R2,
                                          lambda u: np.interp(u, prof_s, prof_h), A['axis'], admittance=admittance,
                                          push_max=push_max)
    r.hold(0.3)
    r.log('descended', T=round(T_desc, 2), worst_track_mm=round(worst * 1000, 1),
          admit_offset_mm=np.round(off * 1000, 2).tolist(), jam_free=not search, search=search)

    # 7. release: stop pushing (relax), open a little, move the fixed pad off B's face, lift straight up, go home
    if soft_release:
        r.relax(R2, effort=effort_free)
        r.log('relaxed', track_err_mm=round(r.tracking_error() * 1000, 1))
        r.open(T + RELEASE_OPEN, 0.5)
    else:
        r.open(T + RELEASE_OPEN, 0.4)
    r.hold(0.2)
    r.log('opened', gap=round(r.gap(), 4))
    p = r.tcp()
    r.move_line(p - np.r_[R2[:2, 0] * step_off, 0], R2, 0.3)          # the fixed pad off B's face
    r.log('stepped_off')
    r.move_line(p - np.r_[R2[:2, 0] * step_off, 0] + [0, 0, 0.035], R2, 1.4)
    r.log('lifted')
    r.home(1.6, settle=0.8)

    # 8. (verify=True) check B's crossing with the camera; if it turned in the slots' play, grip it and turn it back
    if verify:
        for k in range(VERIFY_ROUNDS + 1):
            rgb, P = r.look()
            m = measure_crossing(P, A, H)
            r.log('verified', round=k, cross_deg=None if m is None else round(float(np.degrees(m[0])), 2),
                  n_pts=0 if m is None else m[2])
            if m is None or abs(m[0]) <= np.radians(verify_deg) or k == VERIFY_ROUNDS:
                break
            done = straighten(r, A, H, m[0], m[1], effort_free)
            r.home(1.6, settle=0.8)
            if not done:
                break
    return None
