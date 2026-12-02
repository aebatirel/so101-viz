"""Lid off / lid on, learned from V2D episode 2 (Pot_with_lid): take the lid off a pot by its knob, set it down
beside the pot, then pick it up again and put it back on.

What comes from the video (skill_lid.json): how far aside the lid is set (in pot diameters), the shape of the
removal and replacement paths (progress and height over time), the hover height above the pot before the lid goes
down, the speed of that last descent, and the phase durations. Lengths are scaled by the pot size (robot pot
diameter / video pot diameter); durations are slowed by TIME_SCALE for the small arm.

What the robot measures with the fixed depth camera: the knob (top face), the lid plate and its radius; after the
lid is off, the open pot's rim (a circle through the top band of its points), which gives the seat; the lid on the
table for the re-pick. Only scoring reads the simulator's object state.
"""
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from .control import min_jerk, topdown_R
from .pick_place import HOME, SQUEEZE
from .scene import PAD_HALF_H, add_cameras, add_ring, base_spec, ring_mesh
from .tasks_common import (circle_pts, clusters, draw_inset, load_skill, look, rim, start_sim, top_disc,
                           true_camera)

FAILURES = ('perception', 'unreachable', 'grasp_miss', 'dropped', 'not_removed', 'not_seated', 'pot_moved')
METRICS = ('seat_offset_mm', 'seat_tilt_deg', 'aside_err_mm')
ROI = (0.04, 0.40, -0.30, 0.22)
LID_T, SKIRT_H, SKIRT_GAP, POT_WALL, OVERHANG = 0.004, 0.008, 0.003, 0.003, 0.003   # the lid and pot design (CAD)
SKIRT_TAPER = np.radians(20)       # the lid's flange leans inward 20 deg: a 2.9 mm lead-in, as on real pot lids
KNOB_CLEAR = 0.006                 # fixed-jaw pad this far outside the detected knob: covers the camera calibration
                                   # error (median 3 mm, 90th percentile 6 mm at the knob)
TIME_SCALE = 2.0


@dataclass
class LidScene:
    pot_r: float = 0.05
    pot_h: float = 0.055
    pot_xy: tuple = (0.21, -0.05)
    lid_off: tuple = (0.0, 0.0)          # lid centre offset from the pot axis at the start (within the skirt play)
    lid_mass: float = 0.09
    knob_r: float = 0.011
    knob_h: float = 0.02
    friction: float = 0.8
    pot_rgba: tuple = (0.92, 0.92, 0.9, 1)
    lid_rgba: tuple = (0.85, 0.85, 0.83, 1)
    cam_pos: tuple = (0.20, -0.30, 0.52)
    cam_target: tuple = (0.19, -0.03, 0.0)


def sample_scene(rng, cal_err=None):
    r, a = rng.uniform(0.15, 0.20), np.radians(rng.uniform(-35, 5))   # where the arm can hold the gripper vertical at knob height
    cp, ct = true_camera(rng, cal_err)
    ang = rng.uniform(0, 2 * np.pi)
    return LidScene(pot_r=rng.uniform(0.042, 0.054), pot_h=rng.uniform(0.035, 0.05), pot_xy=(r * np.cos(a), r * np.sin(a)),
                    lid_off=tuple(rng.uniform(0, SKIRT_GAP * 0.8) * np.array([np.cos(ang), np.sin(ang)])),
                    lid_mass=rng.uniform(0.05, 0.14), knob_r=rng.uniform(0.009, 0.013), knob_h=rng.uniform(0.015, 0.022),
                    friction=rng.uniform(0.5, 1.0),
                    pot_rgba=tuple(rng.choice([(0.92, 0.92, 0.9, 1), (0.75, 0.2, 0.15, 1), (0.25, 0.3, 0.55, 1),
                                               (0.6, 0.62, 0.65, 1)])),
                    cam_pos=cp, cam_target=ct)


def build(s: LidScene):
    spec = base_spec(center=(0.18, 0.0, 0.05))
    wb = spec.worldbody
    pot = wb.add_body(name='pot', pos=[s.pot_xy[0], s.pot_xy[1], 0])
    pot.add_freejoint(name='pot')
    pot.explicitinertial = True
    pot.mass = 0.6
    pot.ipos = [0, 0, 0.35 * s.pot_h]
    i_xx = 0.6 * (3 * s.pot_r ** 2 + s.pot_h ** 2) / 12
    pot.inertia = [i_xx, i_xx, 0.6 * s.pot_r ** 2 / 2]
    v, f = ring_mesh(s.pot_r, s.pot_h, POT_WALL)
    spec.add_mesh(name='pot_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    pot.add_geom(name='pot_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='pot_vis', contype=0, conaffinity=0, group=1,
                 rgba=list(s.pot_rgba), density=0)
    add_ring(pot, 'pot', s.pot_r, s.pot_h, POT_WALL, n_seg=32, friction=0.6)

    lid = wb.add_body(name='lid', pos=[s.pot_xy[0] + s.lid_off[0], s.pot_xy[1] + s.lid_off[1], s.pot_h + 0.0005])
    lid.add_freejoint(name='lid')
    lid.explicitinertial = True
    lid.mass = s.lid_mass
    R = s.pot_r + OVERHANG
    lid.ipos = [0, 0, LID_T]
    lid.inertia = [s.lid_mass * R ** 2 / 4, s.lid_mass * R ** 2 / 4, s.lid_mass * R ** 2 / 2]
    fr = [s.friction, 0.005, 0.0001]
    lid.add_geom(name='lid_plate', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[R, LID_T / 2], pos=[0, 0, LID_T / 2],
                 rgba=list(s.lid_rgba), group=1, friction=[0.6, 0.005, 0.0001], condim=4)
    add_ring(lid, 'skirt', s.pot_r - POT_WALL - SKIRT_GAP, SKIRT_H, 0.002, z0=-SKIRT_H, n_seg=24, bottom=False,
             friction=0.5, taper=SKIRT_TAPER)
    lid.add_geom(name='knob', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[s.knob_r, s.knob_h / 2],
                 pos=[0, 0, LID_T + s.knob_h / 2], rgba=[0.2, 0.2, 0.22, 1], group=1, friction=fr, condim=4)
    add_cameras(spec, s.cam_pos, s.cam_target, 55.0, view_pos=(0.46, -0.50, 0.34), view_target=(0.17, -0.01, 0.04))
    return spec.compile()


# ---------------------------------------------------------------- perception (depth only)
def detect_lid(P, rng):
    """Knob centre / radius / top, lid plate top and radius, from the points of one object."""
    F, kc, ktop = top_disc(P, band=0.004)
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


# ---------------------------------------------------------------- motion helpers
def seed_for(p):
    q = HOME.copy()
    q[:4] = [-np.arctan2(p[1], p[0]), -0.3, 0.6, 1.2]
    return q


def mapped_path(prof, key, xy0, xy1, z_seat, k_up, k_down, z0, z1):
    """Robot path from a video path shape: horizontal progress along xy0 -> xy1; heights above the seat scaled by
    k_up (above) and k_down (below), with a smooth correction so the path starts at z0 and ends at z1."""
    s = np.r_[0.0, np.array(prof['s']) * 0.97 + 0.03] if key == 'remove' else np.array(prof['s'])
    pr = np.array(prof[key]['progress'])
    rz = np.array(prof[key]['rise'])
    if key == 'remove':                      # the track starts at the lift event (1 cm up): start from the seat
        pr, rz = np.r_[0.0, pr], np.r_[0.0, rz]
    pr = np.clip(pr / pr[-1], 0, 1)
    z = z_seat + np.where(rz > 0, k_up * rz, k_down * rz)
    w = min_jerk(s)
    z = z + (z0 - z[0]) * (1 - w) + (z1 - z[-1]) * w
    xy = xy0 + pr[:, None] * (np.asarray(xy1) - xy0)
    return s, np.c_[xy, z]


def follow_points(rb, s, X, T, R, w_rot=0.08):
    return rb.follow(lambda u: np.array([np.interp(u, s, X[:, k]) for k in range(3)]), lambda u: R, T, w_rot=w_rot)


def grasp_knob(rb, det, ok_pts_fn, close_s=0.4, flip=False):
    """Top-down grasp of the knob: returns (ok, info) with the TCP position, azimuth and the lid-to-TCP height."""
    kc, kr = det['knob_c'], det['knob_r']
    z_tcp = max(det['plate_top'] + PAD_HALF_H + 0.003, det['knob_top'] - PAD_HALF_H + 0.003)
    best = None
    for o in (-90, -70, -110, -50, -130, -30, -150, 0):          # closing axis near radial: wrist roll near 0
        az = np.arctan2(kc[1], kc[0]) + np.pi / 2 + np.radians(o) + (np.pi if flip else 0.0)
        cv = np.array([np.cos(az), np.sin(az)])
        g = np.r_[kc - cv * (kr + KNOB_CLEAR), z_tcp]
        pre = g + [0, 0, det['knob_top'] - (z_tcp - PAD_HALF_H) + 0.008]
        q = seed_for(g)
        qs, ok = [], True
        for p in [g, pre]:                        # grasp and pre-grasp: gripper vertical
            q, ep, er = rb.ik(p, topdown_R(az), q)
            ok &= ep < 0.003 and er < 0.05
            qs.append(q)
        for p, strict in ok_pts_fn(g):            # the rest of the task with this grasp
            q2, ep, er = rb.ik(p, topdown_R(az), qs[0], w_rot=0.25 if strict else 0.08)
            ok &= ep < 0.003 and er < (0.05 if strict else 0.35)
        cost = (0 if ok else 10) + abs(qs[0][4])
        if best is None or cost < best[0]:
            best = (cost, ok, az, g, pre, qs)
        if ok and abs(qs[0][4]) < 1.2:
            break
    _, ok, az, g, pre, qs = best
    if not ok:
        return False, dict(reason='unreachable')
    R = topdown_R(az)
    gap_open = 2 * kr + KNOB_CLEAR + 0.02
    rb.move_joints(qs[1], 1.6, jaw=rb.q_for_gap(gap_open))
    rb.move_line(g, R, 1.0)
    jc = rb.q_for_gap(2 * kr - SQUEEZE)
    j0 = rb.q_des[5]
    cv = np.array([np.cos(az), np.sin(az)])
    # centring close: the SO-101 has one moving jaw, so while it closes the arm moves the fixed pad in by the same
    # clearance; both pads then converge on the detected knob, as with a two-finger gripper, and a detection error
    # pushes the lid by that error only (not by the clearance plus the error) - the pot does not get shoved
    g0 = g.copy()
    g = g0 + np.r_[cv * KNOB_CLEAR, 0]
    rb.follow(lambda u: g0 + min_jerk(u) * (g - g0), lambda u: R, close_s, jaw_fn=lambda u: j0 + min_jerk(u) * (jc - j0))
    rb.hold(0.3)
    gap = rb.gap_now()
    held = gap > 2 * kr - SQUEEZE + 0.0015
    if held:
        # lift 1.5 cm and look at the jaw again: once free, the lid is pressed against the fixed pad, its knob centre
        # half the measured jaw gap (joint encoder) inside it, whatever the detection error was
        rb.move_line(g + [0, 0, 0.015], R, 0.5)
        rb.hold(0.2)
        gap = rb.gap_now()
        held = gap > 2 * kr - SQUEEZE + 0.0015
    return held, dict(reason=None if held else 'grasp_miss', az=az, g=g, R=R, gap=gap, gap_open=gap_open,
                      off=-cv * gap / 2,                       # TCP minus lid centre (xy)
                      dz=g[2] - (det['plate_top'] - LID_T),     # TCP height above the lid's underside
                      up=0.015)                                 # the lid is now this far above where it was


def grasp_with_retry(rb, cam, d, rng, det, ok_pts_fn, near, D, log, tag, max_retries=2):
    """A miss (the jaw closed on nothing) -> open, back off, look again and retry from the other side (the fixed
    and moving jaws swapped, which undoes a systematic calibration offset)."""
    for attempt in range(max_retries + 1):
        held, g = grasp_knob(rb, det, ok_pts_fn, flip=attempt % 2 == 1)
        log['events'].append(dict(t=rb.t, ev=tag, attempt=attempt, ok=held, gap=g.get('gap')))
        if held or g['reason'] != 'grasp_miss' or attempt == max_retries:
            return held, g, attempt + 1
        rb.move_joints(rb.q_des, 0.3, jaw=rb.q_for_gap(g['gap_open']))
        p, _ = rb.fk(rb.q_des)
        rb.move_line(p + [0, 0, 0.03], g['R'], 0.6, w_rot=0.08)
        rb.move_joints(HOME, 1.5, jaw=HOME[5])
        rb.hold(0.3)
        _, P = look(cam, d, rng, ROI)
        new = None
        for c in clusters(P):
            if np.linalg.norm(np.median(c[:, :2], 0) - near) < 0.6 * D:
                new = detect_lid(c, rng)
                if new is not None:
                    break
        if new is None:
            return False, dict(g, reason='perception'), attempt + 1
        det = new


def release(rb, gap_open, R, up=0.03):
    rb.move_joints(rb.q_des, 0.3, jaw=rb.q_for_gap(gap_open))
    rb.hold(0.2)
    p, _ = rb.fk(rb.q_des)
    rb.move_line(p + [0, 0, up], R, 0.8, w_rot=0.08)


# ---------------------------------------------------------------- the trial
def run_lid_trial(seed, recorder=None, s=None, cal_err=None, skill=None):
    rng = np.random.default_rng(seed)
    sk = (skill or load_skill('lid'))['main']
    s = s or sample_scene(rng, cal_err)
    m = build(s)
    d, rb, cam = start_sim(m, recorder)
    lid_id, pot_id = m.body('lid').id, m.body('pot').id
    truth = lambda b: (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy())       # scoring only
    snaps = {}
    log = dict(seed=seed, scene=asdict(s), events=[])
    result = dict(success=False, failure=None)
    rb.hold(0.3, jaw=HOME[5])

    def done(failure):
        result['failure'] = failure
        return finish(rb, d, truth, lid_id, pot_id, s, snaps, log, result, recorder)

    # 1. see the pot with its lid
    rgb, P = look(cam, d, rng, ROI)
    cl = clusters(P)
    det = detect_lid(cl[0], rng) if cl else None
    if det is None:
        draw_inset(recorder, cam, rgb, texts=['no lid found'])
        return done('perception')
    D = 2 * (det['lid_r'] - OVERHANG)                            # pot diameter estimate
    k = D / sk['pot_diameter_m']                                  # robot / video size ratio
    log['events'].append(dict(t=rb.t, ev='detect_lid', knob=det['knob_c'].round(4).tolist(), knob_r=det['knob_r'],
                              lid_r=det['lid_r'], plate_top=det['plate_top'], size_ratio=round(k, 3),
                              err_knob_mm=float(np.linalg.norm(det['knob_c'] - truth(lid_id)[0][:2]) * 1000)))
    draw_inset(recorder, cam, rgb, polys=[(circle_pts(det['knob_c'], det['knob_r'], det['knob_top']), (0, 255, 0), True),
                                          (circle_pts(det['knob_c'], det['lid_r'], det['plate_top']), (255, 200, 0), True)],
               texts=[f"lid d={200 * det['lid_r']:.1f} cm, knob d={200 * det['knob_r']:.1f} cm"])

    # 2. where to set the lid down: the video's distance in pot diameters, in a free reachable direction
    c0 = det['knob_c']
    dist = sk['aside_distance_over_pot_d'] * D
    z_seat = det['plate_top'] - LID_T                             # lid underside, seated
    z_table = SKIRT_H                                             # lid underside, resting on the table on its skirt
    radial = c0 / np.linalg.norm(c0)
    tang = np.array([-radial[1], radial[0]])
    spot = None
    z_tcp0 = max(det['plate_top'] + PAD_HALF_H + 0.003, det['knob_top'] - PAD_HALF_H + 0.003)
    for dvec in (tang, -tang, (tang - radial) / np.sqrt(2), (-tang - radial) / np.sqrt(2), -radial):
        cand = c0 + dist * dvec
        r_c = np.linalg.norm(cand)
        if not (0.12 < r_c < 0.25 and ROI[0] + 0.05 < cand[0] < ROI[1] - 0.05 and ROI[2] + 0.05 < cand[1] < ROI[3] - 0.05):
            continue
        p_set = np.r_[cand, z_tcp0 - z_seat + z_table]           # set-down and re-pick, gripper about vertical
        _, ep, er = rb.ik(p_set, topdown_R(np.arctan2(cand[1], cand[0])), seed_for(p_set), w_rot=0.08)
        if ep < 0.003 and er < 0.35:
            spot = cand
            break
    if spot is None:
        return done('unreachable')

    # 3. grasp the knob (checking that the aside spot is reachable with the same grasp)
    held, g1, n1 = grasp_with_retry(rb, cam, d, rng, det, lambda g: [(np.r_[spot + (g[:2] - c0), g[2] - z_seat + z_table], False),
                                                                (g + [0, 0, sk['lift_max_m'] * k], False)],
                                    c0, D, log, 'grasp1')
    result['attempts_grasp1'] = n1
    if not held:
        return done(g1['reason'])
    off = g1['off']                                               # TCP relative to the lid centre
    c0 = g1['g'][:2] - off                                        # the lid centre as held

    # 4. lift off and set aside, along the video's removal path
    s_, X = mapped_path(sk['paths'], 'remove', c0, spot, z_seat, k, (z_seat - z_table) / -sk['lid_on_table_rise_m'],
                        z_seat + g1['up'], z_table - 0.0015)
    X = keep_clear(X, c0, det['lid_r'], z_seat)
    ok, worst = follow_points(rb, s_, X + np.r_[off, g1['dz']], sk['remove_s'] * TIME_SCALE, g1['R'])
    log['events'].append(dict(t=rb.t, ev='set_aside', worst_ik_mm=round(worst * 1000, 1), spot=spot.round(4).tolist()))
    rb.hold(0.2)
    release(rb, g1['gap_open'], g1['R'])
    rb.move_joints(HOME, 1.5, jaw=HOME[5])
    rb.hold(0.3)
    snaps['aside'] = truth(lid_id)[0].copy()
    snaps['aside_target'] = spot.copy()

    # 5. look again: the open pot (rim -> the seat) and the lid on the table
    rgb, P = look(cam, d, rng, ROI)
    cl = clusters(P)
    pot_det, lid2 = None, None
    for c in cl:
        mid = np.median(c[:, :2], 0)
        if np.linalg.norm(mid - spot) < 0.6 * D and lid2 is None:
            lid2 = detect_lid(c, rng)
        elif np.linalg.norm(mid - c0) < 0.6 * D and pot_det is None:
            pot_det = rim(c, rng, (0.6 * D / 2, 1.3 * D / 2))
    if pot_det is None or lid2 is None:
        draw_inset(recorder, cam, rgb, texts=['open pot or lid not found'])
        return done('not_removed' if pot_det is None else 'perception')
    tp, _ = truth(pot_id)
    log['events'].append(dict(t=rb.t, ev='detect_open_pot', rim_c=pot_det['center'].round(4).tolist(),
                              rim_r=pot_det['radius'], rim_h=pot_det['height'],
                              err_rim_mm=float(np.linalg.norm(pot_det['center'] - tp[:2]) * 1000),
                              knob2=lid2['knob_c'].round(4).tolist()))
    draw_inset(recorder, cam, rgb, polys=[(circle_pts(pot_det['center'], pot_det['radius'], pot_det['height']), (0, 255, 0), True),
                                          (circle_pts(lid2['knob_c'], lid2['knob_r'], lid2['knob_top']), (255, 200, 0), True)],
               texts=[f"open pot: rim d={200 * pot_det['radius']:.1f} cm", 'lid on the table'])

    # 6. pick the lid up again and put it back: the video's replacement path, hover, slow last descent
    seat_xy = pot_det['center']
    z_table2 = lid2['plate_top'] - LID_T
    hover = sk['hover_above_seat_m'] * k
    held, g2, n2 = grasp_with_retry(rb, cam, d, rng, lid2,
                                    lambda g: [(np.r_[seat_xy + (g[:2] - lid2['knob_c']), g[2] - z_table2 + z_seat + hover], False),
                                               (np.r_[seat_xy + (g[:2] - lid2['knob_c']), g[2] - z_table2 + z_seat], True)],
                                    spot, D, log, 'grasp2')
    result['attempts_grasp2'] = n2
    if not held:
        return done(g2['reason'])
    off2 = g2['off']
    s_, X = mapped_path(sk['paths'], 'replace', g2['g'][:2] - off2, seat_xy, z_seat, k,
                        (z_seat - z_table) / -sk['lid_on_table_rise_m'], z_table2 + g2['up'], z_seat + hover)
    X = keep_clear(X, seat_xy, det['lid_r'], z_seat)
    ok, worst = follow_points(rb, s_, X + np.r_[off2, g2['dz']], (sk['frames_events']['over_pot'] - sk['frames_events']['re_pick'])
                              / sk['fps'] * TIME_SCALE, g2['R'])
    rb.hold(0.2)
    v = sk['final_descent_speed_mps'] * k
    p_seat = np.r_[seat_xy + off2, z_seat + g2['dz'] + 0.0005]
    rb.move_line(p_seat, g2['R'], max(0.5, hover / v))
    log['events'].append(dict(t=rb.t, ev='lid_down', worst_ik_mm=round(worst * 1000, 1), descent_speed=round(v, 4)))
    rb.hold(0.3)
    release(rb, g2['gap_open'], g2['R'])
    rb.move_joints(HOME, 1.5, jaw=HOME[5])
    rb.hold(0.5)
    return done(None)


def keep_clear(X, c, lid_r, z_seat, margin=0.005):
    """Safety: wherever the lid is off its seat but still over the pot, its skirt stays above the rim."""
    X = X.copy()
    for i in range(len(X)):
        off = np.linalg.norm(X[i, :2] - c)
        if 0.0015 < off < 2 * lid_r + margin:
            X[i, 2] = max(X[i, 2], z_seat + SKIRT_H + margin)
    return X


def finish(rb, d, truth, lid_id, pot_id, s, snaps, log, result, recorder):
    """Scoring: reads the true lid and pot state (after the run)."""
    lp, lR = truth(lid_id)
    pp, pR = truth(pot_id)
    off = float(np.linalg.norm(lp[:2] - pp[:2]))
    tilt = float(np.degrees(np.arccos(np.clip(lR[2, 2], -1, 1))))
    seat_dz = float(lp[2] - (pp[2] + s.pot_h))
    pot_shift = float(np.linalg.norm(pp[:2] - np.array(s.pot_xy)))
    result.update(seat_offset_mm=round(off * 1000, 1), seat_tilt_deg=round(tilt, 1), seat_dz_mm=round(seat_dz * 1000, 1),
                  pot_shift_mm=round(pot_shift * 1000, 1), sim_time_s=round(rb.t, 2))
    if 'aside' in snaps:
        result['aside_err_mm'] = round(float(np.linalg.norm(snaps['aside'][:2] - snaps['aside_target']) * 1000), 1)
        result['aside_on_table'] = bool(snaps['aside'][2] < SKIRT_H + 0.004)
    if result['failure'] is None:
        if abs(seat_dz) < 0.002 and off < SKIRT_GAP + 0.0015 and tilt < 3:
            if pot_shift > 0.01:
                result['failure'] = 'pot_moved'
            else:
                result['success'] = True
        elif lp[2] < 0.03 and off > s.pot_r:
            result['failure'] = 'dropped'
        else:
            result['failure'] = 'not_seated'
    result['log'] = log
    if recorder:
        recorder.end(result)
    return result
