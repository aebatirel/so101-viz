"""Slot assembly, on library v2 (actions2): pick board B by its top edge, turn it across board A, line B's slot up
above A's slot and lower it until both slots engage. The same task decisions as programs/slot.py (v1, defaults
window='far_end', verify=True, step_off=0.005); finding boards, grasp planning with later poses, retries, moving and
turning the held board, the compliant descent with a search, and the release are library skills now.

From the video (skill_slot.json): how high above its seat B is lined up (in board heights), the descent's shape
and duration. Task decisions here: which board has the slot (the widest gap in a top edge), where to grip B (off
centre, clear of A), the crossing direction, a second look with B held above A, and a check of B's crossing after
the release (turned back about the joint if it twisted in the slots' play).
"""
import numpy as np

from actions2 import *

BOARD_T = 0.007                    # board thickness (the parts' design)
GRIP_OFF = 0.024                   # B is gripped this far from its centre (pads and fingers clear of A)
GRIP_BELOW_TOP = 0.008             # TCP this far below B's top edge
PAD_CLEAR = 0.009                  # fixed pad this far from the board face before the centring close
BOARD_ZMAX = 0.075                 # depth points above this are not boards
SLOT_MIN_GAP = 0.006               # a gap in a top edge wider than this is a slot
FAR_PCT = 96                       # B's far end in the second look (only its far half is seen)
SHIFT_MAX, SHIFT_N_MAX = 0.009, 0.012   # second look: larger offsets along A / along B are implausible
WINDOW_MARGIN = 0.006              # second look: the window reaches this far past B's largest accepted far end
RELEASE_OPEN = 0.010               # open the jaw to B's thickness + this before backing off
VERIFY_ROUNDS = 2                  # at most this many corrections


def plan_insertion(r, A, B, H, h_al, flip):
    """Grip side along B x closing direction x insertion direction (B's axis = +-A's normal). B's reference point:
    the middle of its bottom edge. Reachable first, then a clear view of B's free half at the second look, a small
    turn and a small wrist roll."""
    best = None
    sides = (1, -1) if not flip else (-1, 1)
    for sg in (1, -1):
        for si in sides:
            ax_new = si * A['normal']                               # B's length axis once inserted
            turn = wrap(np.arctan2(ax_new[1], ax_new[0]) - np.arctan2(B['axis'][1], B['axis'][0]))

            def visible(plan, ax_new=ax_new, turn=turn):
                tcp_al = plan.tcp_for(np.r_[A['slot'], h_al], turn)[0]
                grip_al = tcp_al[:2] + topdown_R(plan.az + turn)[:2, 0] * BOARD_T / 2
                side = -np.sign((grip_al - A['slot']) @ ax_new)
                pts = [np.r_[A['slot'] + ax_new * side * w, tcp_al[2] + GRIP_BELOW_TOP]
                       for w in np.linspace(0.006, B['length'] / 2 - 0.004, 6)]
                vis = r.camera_sees(plan.later_q[1], pts)
                return True, 3 * (1 - vis) + abs(turn), dict(vis=vis, turn=turn)

            plan = plan_grasp(r, B['center'] + sg * GRIP_OFF * B['axis'], BOARD_T, B['top'],
                              z=B['top'] - GRIP_BELOW_TOP, ref=np.r_[B['center'], B['top'] - H],
                              az=[np.arctan2(sc * B['normal'][1], sc * B['normal'][0]) for sc in (1, -1)],
                              later=[pose(np.r_[B['center'], B['top'] - H + h_al + 0.004]),
                                     pose(np.r_[A['slot'], h_al], turn), pose(np.r_[A['slot'], -0.001], turn),
                                     pose(np.r_[A['slot'], 0.029], turn)],
                              check=visible, clear=PAD_CLEAR, open_extra=0.008, roll_weight=0.3, first_ok=False)
            if best is None or plan.cost < best.cost:
                best = plan
    return best


def second_look(r, A, B, held):
    """With B held above A: B's top edge against A's slot in the same camera image, so most of the camera's
    calibration error cancels. Returns the offsets of B along A and along B (m) and the direction along B."""
    p_now = r.tcp()
    R2 = held.R()
    b_top = p_now[2] + GRIP_BELOW_TOP
    grip_xy = p_now[:2] + R2[:2, 0] * BOARD_T / 2
    rgb, P = r.look()
    uA = (P[:, :2] - A['slot']) @ A['axis']
    wA = (P[:, :2] - A['slot']) @ A['normal']
    w_grip = (grip_xy - A['slot']) @ A['normal']
    reach = 0.5 * B['length'] + SHIFT_N_MAX + WINDOW_MARGIN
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
    r.show(rgb, polys=[(E[::3], (0, 255, 0), False)] if len(E) > 2 else [],
           texts=[f'B vs slot: {1000 * shift:+.1f} mm along A'])
    return shift, shift_n, f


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
    """Grip the seated board B by its top edge again and turn it by -psi about the joint c (the slots' play lets
    it turn), then release. Returns False if no reachable grip was found or the jaw missed."""
    e1 = A['normal']
    dB = np.cos(psi) * e1 + np.sin(psi) * np.array([-e1[1], e1[0]])  # B's direction now
    nB = np.array([-dB[1], dB[0]])
    for sg in (1, -1):
        plan = plan_grasp(r, c + sg * GRIP_OFF * dB, BOARD_T, H, z=H - GRIP_BELOW_TOP, ref=np.r_[c, 0.0],
                          az=[np.arctan2(sc * nB[1], sc * nB[0]) for sc in (1, -1)],
                          later=[pose(np.r_[c, 0.0], -psi), pose(np.r_[c, 0.035], -psi)], clear=PAD_CLEAR,
                          open_extra=0.008, roll_ok=np.inf)
        if not plan.ok:
            continue
        held = grab(r, plan, lift=0.0, lift_s=0.2, track_max=None)
        if not held.grasp.closed:
            r.open(plan.gap_open, 0.3)
            r.move_line(r.tcp() + [0, 0, 0.035], plan.R, 1.0)
            return False
        move_object(r, held, np.r_[c, 0.0], turn=-psi, T=max(0.8, abs(psi) / np.radians(10)))
        r.hold(0.2)
        r.log('corrected', turn_deg=round(float(np.degrees(-psi)), 2))
        held.effort = effort
        let_go(r, held, relax=True, open_to=BOARD_T + RELEASE_OPEN, open_s=0.5, step_off=0.002, up=0.035, T_up=1.4,
               w_rot=0.25, home=False)
        return True
    return False


def run(r, sk, max_retries=2, verify=True, verify_deg=4.0):
    state = {}

    def find(attempt):
        # see both boards: A has the slot in its top edge (the widest gap); B is the largest other board
        rgb, P = r.look()
        boards = find_boards(P, z_max=BOARD_ZMAX)
        As = sorted([b for b in boards if b['slot'] is not None and b['gap'] > SLOT_MIN_GAP], key=lambda b: -b['gap'])
        Bs = [b for b in boards if not As or b is not As[0]]
        if not As or not Bs:
            r.show(rgb, texts=['boards not found'])
            return 'perception'
        A, B = As[0], max(Bs, key=lambda b: b['n'])
        H = 0.5 * (A['top'] + B['top'])                              # board height (both stand on the table)
        h_al = sk['align_height_over_board_width'] * H               # B's bottom this far above its seat
        state.update(A=A, B=B, H=H, h_al=h_al)
        r.log('detect', attempt=attempt, a_slot=A['slot'], a_axis=A['axis'], b_center=B['center'], H=round(H, 4),
              size_ratio=round(H / sk['board_width_m'], 3), slot_gap_mm=round(A['gap'] * 1000, 1))
        edge = lambda b: np.c_[np.vstack([b['center'] - b['axis'] * b['length'] / 2,
                                          b['center'] + b['axis'] * b['length'] / 2]), [b['top']] * 2]
        r.show(rgb, polys=[(edge(A), (255, 200, 0), False), (edge(B), (0, 255, 0), False)],
               texts=['board A: slot found in its top edge', 'board B: to be inserted'])
        plan = plan_insertion(r, A, B, H, h_al, flip=attempt % 2 == 1)
        r.log('plan', ok=plan.ok, view=round(plan.info.get('vis', 0), 2),
              dpsi_deg=round(float(np.degrees(plan.info.get('turn', 0))), 1), h_align=round(h_al, 4))
        return plan

    held, why = pick(r, find, retries=max_retries, tag='grasp', set_down=0.001, lift_s=0.6)
    if held is None:
        return why
    A, B, H, h_al = state['A'], state['B'], state['H'], state['h_al']
    turn = held.plan.info['turn']

    # lift clear, carry across while turning B to cross A, line up above A's slot
    p_up = held.where(r)
    move_object(r, held, np.r_[p_up[:2], B['top'] - H + h_al + 0.004], T=max(0.8, h_al / 0.05))
    p0 = held.where(r)
    move_object(r, held, np.r_[A['slot'], h_al], turn=turn,
                T=max(1.5, np.linalg.norm(p0[:2] - A['slot']) / V_CARRY))
    r.hold(0.3)
    effort_free = r.servo_effort()               # holding B in free air (gravity only), for the releases

    # look again with B above A and correct along A and along B
    shift, shift_n, f = second_look(r, A, B, held)
    seat_xy = A['slot'] - A['axis'] * shift - f * shift_n

    # the descent: the video's height-over-time shape and duration, compliant, searching along A if held up
    prof = sk['descent_profile']
    h = prof['h_over_h0']
    T_desc = sk['descent_s'] * TIME_SCALE
    res = lower(r, held, np.r_[seat_xy, -0.001], T=T_desc, profile=curve(prof['s'], h, lo=h[-1], hi=h[0]),
                search_axis=A['axis'], settle=0.2 if (shift or shift_n) else 0.0)
    held.effort = effort_free
    r.hold(0.3)
    r.log('descended', T=round(T_desc, 2), worst_track_mm=round(res['worst'] * 1000, 1),
          admit_offset_mm=np.round(res['offset'] * 1000, 2), jam_free=not res['search'], search=res['search'])

    # release: stop pushing, open a little, the fixed pad off B's face, straight up, home
    let_go(r, held, relax=True, open_to=BOARD_T + RELEASE_OPEN, open_s=0.5, step_off=0.005, up=0.035, T_up=1.4,
           w_rot=0.25, home_s=1.6, settle=0.8)

    # check B's crossing with the camera; if it turned in the slots' play, grip it and turn it back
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
