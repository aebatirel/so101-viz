"""Lid off / lid on (task program on the action library): take the lid off a pot by its knob, set it down beside
the pot, pick it up again and put it back on. Same behaviour as sim/lid.py, whose docstring explains the choices.

From the video (skill_lid.json): how far aside the lid goes (pot diameters), the removal and replacement path
shapes, the hover height over the pot, the speed of the last descent and the phase durations; lengths scale with
the pot size. Task decisions here: what a lid looks like (knob above a plate), where to set it down (a free,
reachable spot), keeping the skirt above the rim while the lid is over the pot, and the seat from the open rim.
"""
import numpy as np

from actions import (PAD_HALF_H, TIME_SCALE, WORKSPACE, circle_pts, clusters, fit_rim, top_face, topdown_R,
                     video_path)

LID_T, SKIRT_H, OVERHANG = 0.004, 0.008, 0.003     # lid plate thickness, skirt height, plate overhang (the lid's CAD)
KNOB_CLEAR = 0.006                 # fixed pad this far outside the detected knob before the centring close


def detect_lid(P):
    """Knob centre / radius / top, lid plate top and radius, from the points of one object (None if not a lid)."""
    F, kc, ktop = top_face(P, band=0.004)
    kr = float(np.percentile(np.linalg.norm(F[:, :2] - kc, axis=1), 92))
    rest = P[np.linalg.norm(P[:, :2] - kc, axis=1) > kr + 0.008]
    if len(rest) < 100 or not 0.006 < kr < 0.02:
        return None
    top = np.percentile(rest[:, 2], 97)
    plate_top = float(np.median(rest[rest[:, 2] > top - 0.005, 2]))
    plate = rest[np.abs(rest[:, 2] - plate_top) < 0.004]
    lid_r = float(np.percentile(np.linalg.norm(plate[:, :2] - kc, axis=1), 97))
    if ktop - plate_top < 0.008:
        return None
    return dict(knob_c=kc, knob_r=kr, knob_top=ktop, plate_top=plate_top, lid_r=lid_r, n=int(len(P)))


def mapped_path(prof, key, xy0, xy1, z_seat, k_up, k_down, z0, z1):
    """The video's removal or replacement path on this scene (heights above the seat)."""
    s = np.r_[0.0, np.array(prof['s']) * 0.97 + 0.03] if key == 'remove' else np.array(prof['s'])
    pr = np.array(prof[key]['progress'])
    rz = np.array(prof[key]['rise'])
    if key == 'remove':                      # the video's track starts at the lift event (1 cm up): start at the seat
        pr, rz = np.r_[0.0, pr], np.r_[0.0, rz]
    return video_path(s, pr, rz, xy0, xy1, z_seat, k_up, k_down, z0, z1)


def keep_clear(X, c, lid_r, z_seat, margin=0.005):
    """Wherever the lid is off its seat but still over the pot, its skirt stays above the rim."""
    X = X.copy()
    for i in range(len(X)):
        off = np.linalg.norm(X[i, :2] - c)
        if 0.0015 < off < 2 * lid_r + margin:
            X[i, 2] = max(X[i, 2], z_seat + SKIRT_H + margin)
    return X


def grasp_knob(r, det, later_poses, flip=False):
    """Top-down grasp of the knob, closing axis near radial (wrist roll near 0), choosing a direction from which
    the rest of the task (later_poses(g) -> [(point, strict)]) is reachable with the same grasp."""
    kc, kr = det['knob_c'], det['knob_r']
    z_tcp = max(det['plate_top'] + PAD_HALF_H + 0.003, det['knob_top'] - PAD_HALF_H + 0.003)
    best = None
    for o in (-90, -70, -110, -50, -130, -30, -150, 0):
        az = np.arctan2(kc[1], kc[0]) + np.pi / 2 + np.radians(o) + (np.pi if flip else 0.0)
        cv = np.array([np.cos(az), np.sin(az)])
        g = np.r_[kc - cv * (kr + KNOB_CLEAR), z_tcp]
        pre = g + [0, 0, det['knob_top'] - (z_tcp - PAD_HALF_H) + 0.008]
        q, qs, ok = r.seed(g), [], True
        for p in [g, pre]:
            ok_i, q = r.reach(p, topdown_R(az), q)
            ok &= ok_i
            qs.append(q)
        for p, strict in later_poses(g):
            ok &= r.reach(p, topdown_R(az), qs[0], loose=not strict)[0]
        cost = (0 if ok else 10) + abs(qs[0][4])
        if best is None or cost < best[0]:
            best = (cost, ok, az, g, qs)
        if ok and abs(qs[0][4]) < 1.2:
            break
    _, ok, az, g, qs = best
    if not ok:
        return False, dict(reason='unreachable')
    R = topdown_R(az)
    cv = np.array([np.cos(az), np.sin(az)])
    gr = r.grasp(qs[1], g, g + np.r_[cv * KNOB_CLEAR, 0], R, 2 * kr, 2 * kr + KNOB_CLEAR + 0.02, close_s=0.4,
                 lift_s=0.5, check_before_lift=True, track_max=None)
    g = gr.closed_at
    # once lifted, the lid hangs against the fixed pad: its centre is half the measured jaw gap inside it
    return gr.held, dict(reason=None if gr.held else 'grasp_miss', g=g, R=R, gap=gr.gap, gap_open=gr.gap_open,
                         off=-cv * gr.gap / 2,                    # TCP minus lid centre (xy)
                         dz=g[2] - (det['plate_top'] - LID_T),     # TCP height above the lid's underside
                         up=0.015, grasp=gr)                       # the lid is now this far above where it was


def grasp_with_retry(r, det, later_poses, near, D, tag, max_retries=2):
    """A miss -> back off, look again and retry from the other side (jaws swapped, which undoes a systematic
    calibration offset)."""
    for attempt in range(max_retries + 1):
        held, g = grasp_knob(r, det, later_poses, flip=attempt % 2 == 1)
        r.log(tag, attempt=attempt, ok=held, gap=g.get('gap'))
        if held or g['reason'] != 'grasp_miss' or attempt == max_retries:
            return held, g, attempt + 1
        r.back_off(g['grasp'], up=0.03, settle=0.3)
        _, P = r.look()
        new = None
        for c in clusters(P):
            if np.linalg.norm(np.median(c[:, :2], 0) - near) < 0.6 * D:
                new = detect_lid(c)
                if new is not None:
                    break
        if new is None:
            return False, dict(g, reason='perception'), attempt + 1
        det = new


def run(r, sk):
    # 1. see the pot with its lid
    rgb, P = r.look()
    cl = clusters(P)
    det = detect_lid(cl[0]) if cl else None
    if det is None:
        r.show(rgb, texts=['no lid found'])
        return 'perception'
    D = 2 * (det['lid_r'] - OVERHANG)                            # pot diameter
    k = D / sk['pot_diameter_m']                                  # robot / video size ratio
    r.log('detect_lid', knob=det['knob_c'], knob_r=det['knob_r'], lid_r=det['lid_r'], plate_top=det['plate_top'],
          size_ratio=round(k, 3))
    r.show(rgb, polys=[(circle_pts(det['knob_c'], det['knob_r'], det['knob_top']), (0, 255, 0), True),
                       (circle_pts(det['knob_c'], det['lid_r'], det['plate_top']), (255, 200, 0), True)],
           texts=[f"lid d={200 * det['lid_r']:.1f} cm, knob d={200 * det['knob_r']:.1f} cm"])

    # 2. where to set the lid down: the video's distance in pot diameters, in a free reachable direction
    c0 = det['knob_c']
    dist = sk['aside_distance_over_pot_d'] * D
    z_seat = det['plate_top'] - LID_T                             # lid underside, seated
    z_table = SKIRT_H                                             # lid underside, on the table on its skirt
    radial = c0 / np.linalg.norm(c0)
    tang = np.array([-radial[1], radial[0]])
    spot = None
    z_tcp0 = max(det['plate_top'] + PAD_HALF_H + 0.003, det['knob_top'] - PAD_HALF_H + 0.003)
    x0, x1, y0, y1 = WORKSPACE                                    # the camera's work area
    for dvec in (tang, -tang, (tang - radial) / np.sqrt(2), (-tang - radial) / np.sqrt(2), -radial):
        cand = c0 + dist * dvec
        r_c = np.linalg.norm(cand)
        if not (0.12 < r_c < 0.25 and x0 + 0.05 < cand[0] < x1 - 0.05 and y0 + 0.05 < cand[1] < y1 - 0.05):
            continue
        p_set = np.r_[cand, z_tcp0 - z_seat + z_table]
        if r.reach(p_set, topdown_R(np.arctan2(cand[1], cand[0])), r.seed(p_set), loose=True)[0]:
            spot = cand
            break
    if spot is None:
        return 'unreachable'

    # 3. grasp the knob (the set-down spot and the lift height reachable with the same grasp)
    held, g1, n1 = grasp_with_retry(r, det, lambda g: [(np.r_[spot + (g[:2] - c0), g[2] - z_seat + z_table], False),
                                                       (g + [0, 0, sk['lift_max_m'] * k], False)], c0, D, 'grasp1')
    r.report(attempts_grasp1=n1)
    if not held:
        return g1['reason']
    off = g1['off']
    c0 = g1['g'][:2] - off                                        # the lid centre as held

    # 4. lift off and set aside along the video's removal path
    s_, X = mapped_path(sk['paths'], 'remove', c0, spot, z_seat, k, (z_seat - z_table) / -sk['lid_on_table_rise_m'],
                        z_seat + g1['up'], z_table - 0.0015)
    X = keep_clear(X, c0, det['lid_r'], z_seat)
    ok, worst = r.follow_points(s_, X + np.r_[off, g1['dz']], sk['remove_s'] * TIME_SCALE, g1['R'])
    r.log('set_aside', worst_ik_mm=round(worst * 1000, 1), spot=spot)
    r.hold(0.2)
    r.release(g1['R'], g1['gap_open'], up=0.03)
    r.home(1.5, settle=0.3)
    r.checkpoint('aside', target=spot)

    # 5. look again: the open pot (its rim gives the seat) and the lid on the table
    rgb, P = r.look()
    pot_det, lid2 = None, None
    for c in clusters(P):
        mid = np.median(c[:, :2], 0)
        if np.linalg.norm(mid - spot) < 0.6 * D and lid2 is None:
            lid2 = detect_lid(c)
        elif np.linalg.norm(mid - c0) < 0.6 * D and pot_det is None:
            pot_det = fit_rim(c, r.rng, (0.6 * D / 2, 1.3 * D / 2))
    if pot_det is None or lid2 is None:
        r.show(rgb, texts=['open pot or lid not found'])
        return 'not_removed' if pot_det is None else 'perception'
    r.log('detect_open_pot', rim_c=pot_det['center'], rim_r=pot_det['radius'], rim_h=pot_det['height'],
          knob2=lid2['knob_c'])
    r.show(rgb, polys=[(circle_pts(pot_det['center'], pot_det['radius'], pot_det['height']), (0, 255, 0), True),
                       (circle_pts(lid2['knob_c'], lid2['knob_r'], lid2['knob_top']), (255, 200, 0), True)],
           texts=[f"open pot: rim d={200 * pot_det['radius']:.1f} cm", 'lid on the table'])

    # 6. pick the lid up again and put it back: the video's replacement path, hover, slow last descent
    seat_xy = pot_det['center']
    z_table2 = lid2['plate_top'] - LID_T
    hover = sk['hover_above_seat_m'] * k
    held, g2, n2 = grasp_with_retry(
        r, lid2, lambda g: [(np.r_[seat_xy + (g[:2] - lid2['knob_c']), g[2] - z_table2 + z_seat + hover], False),
                            (np.r_[seat_xy + (g[:2] - lid2['knob_c']), g[2] - z_table2 + z_seat], True)],
        spot, D, 'grasp2')
    r.report(attempts_grasp2=n2)
    if not held:
        return g2['reason']
    off2 = g2['off']
    s_, X = mapped_path(sk['paths'], 'replace', g2['g'][:2] - off2, seat_xy, z_seat, k,
                        (z_seat - z_table) / -sk['lid_on_table_rise_m'], z_table2 + g2['up'], z_seat + hover)
    X = keep_clear(X, seat_xy, det['lid_r'], z_seat)
    T_replace = (sk['frames_events']['over_pot'] - sk['frames_events']['re_pick']) / sk['fps'] * TIME_SCALE
    ok, worst = r.follow_points(s_, X + np.r_[off2, g2['dz']], T_replace, g2['R'])
    r.hold(0.2)
    v = sk['final_descent_speed_mps'] * k
    r.move_line(np.r_[seat_xy + off2, z_seat + g2['dz'] + 0.0005], g2['R'], max(0.5, hover / v))
    r.log('lid_down', worst_ik_mm=round(worst * 1000, 1), descent_speed=round(v, 4))
    r.hold(0.3)
    r.release(g2['R'], g2['gap_open'], up=0.03)
    r.home(1.5, settle=0.5)
    return None
