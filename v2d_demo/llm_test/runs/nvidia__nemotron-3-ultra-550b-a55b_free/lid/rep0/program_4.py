import numpy as np
import math
from actions import *

# Constants
PAD_HALF_H = 0.0165
SQUEEZE = 0.004
WORKSPACE = (0.04, 0.40, -0.30, 0.22)
TRACK_MAX = 0.006

def fit_circle_ransac(pts, rng, r_range, n_iter=200):
    if len(pts) < 10:
        return None, None
    xy = pts[:, :2]
    best_center = None
    best_r = None
    best_inliers = 0
    for _ in range(n_iter):
        idx = rng.choice(len(xy), 3, replace=False)
        p1, p2, p3 = xy[idx]
        a = p2 - p1
        b = p3 - p1
        cross = a[0]*b[1] - a[1]*b[0]
        if abs(cross) < 1e-6:
            continue
        a2 = np.dot(a, a)
        b2 = np.dot(b, b)
        denom = 2 * cross
        cx = p1[0] + (b[1]*a2 - a[1]*b2) / denom
        cy = p1[1] + (a[0]*b2 - b[0]*a2) / denom
        center = np.array([cx, cy])
        r = np.linalg.norm(p1 - center)
        if not (r_range[0] <= r <= r_range[1]):
            continue
        dists = np.abs(np.linalg.norm(xy - center, axis=1) - r)
        inliers = np.sum(dists < 0.003)
        if inliers > best_inliers:
            best_inliers = inliers
            best_center = center
            best_r = r
    return best_center, best_r

def rot(axis, angle):
    """Rotation matrix about axis (x,y,z) by angle."""
    axis = np.asarray(axis)
    axis = axis / np.linalg.norm(axis)
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1 - c
    x, y, z = axis
    return np.array([
        [x*x*C + c,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, y*y*C + c,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, z*z*C + c]
    ])

def try_grasp_knob(r, knob_center_xy, knob_top_z, knob_radius, az, tilt_angles=[0.0, 0.4, 0.6, -0.4]):
    """Try to grasp knob with given azimuth and a list of tilt angles (rad). Returns (grasp, R, pre, at, closed_at, width, gap_open) or (None,)*7."""
    width = 2 * knob_radius
    clearance = 0.008
    gap_open = width + 2 * clearance + 0.01
    z_grasp = knob_top_z - 0.005  # grasp near top of knob

    for tilt in tilt_angles:
        R_base = topdown_R(az)
        R = R_base @ rot([0,1,0], tilt)  # tilt about tangential axis
        x_axis = R[:,0]  # closing direction

        object_center = np.r_[knob_center_xy, z_grasp]
        at = object_center - (width/2 + clearance) * x_axis
        closed_at = at + clearance * x_axis
        pre = at + np.array([0,0,0.12])

        ok1, q = r.reach(at, R, r.seed(at))
        ok2, q_pre = r.reach(pre, R, q)
        if not (ok1 and ok2):
            continue

        g = r.grasp(q_pre, at, closed_at, R, width, gap_open, lift=0.05, lift_s=0.5)
        if g.held:
            return g, R, pre, at, closed_at, width, gap_open
        r.back_off(g, set_down=0.002)
    return None, None, None, None, None, None, None

def run(r, sk, **options):
    # ------------------------------------------------------------------
    # Phase 1: perceive pot and lid-on-pot
    # ------------------------------------------------------------------
    r.home()
    rgb, P = r.look()
    if len(P) == 0:
        r.log('perception_fail', reason='empty_pointcloud')
        return 'perception'

    clist = clusters(P, cell=0.004, min_pts=80)
    if not clist:
        r.log('perception_fail', reason='no_clusters')
        return 'perception'
    main = clist[0]

    # Pot lower wall
    low_pts = main[main[:, 2] < 0.02]
    if len(low_pts) < 50:
        r.log('perception_fail', reason='insufficient_low_pts')
        return 'perception'
    pot_center, pot_outer = fit_circle_ransac(low_pts, r.rng, r_range=(0.035, 0.06))
    if pot_center is None:
        r.log('perception_fail', reason='pot_circle_fit_failed')
        return 'perception'

    # Pot height (rim)
    wall_pts = main[np.abs(np.linalg.norm(main[:, :2] - pot_center, axis=1) - pot_outer) < 0.005]
    if len(wall_pts) == 0:
        r.log('perception_fail', reason='no_wall_pts')
        return 'perception'
    pot_height = float(wall_pts[:, 2].max())

    # Knob points: above pot rim + 10mm, near pot center
    knob_mask = (main[:, 2] > pot_height + 0.01) & (np.linalg.norm(main[:, :2] - pot_center, axis=1) < 0.02)
    knob_pts = main[knob_mask]
    if len(knob_pts) < 20:
        r.log('perception_fail', reason='knob_not_found')
        return 'perception'
    lid_center_xy = knob_pts[:, :2].mean(axis=0)
    knob_top_z = knob_pts[:, 2].max()

    # Fit knob radius
    knob_center_xy, knob_radius = fit_circle_ransac(knob_pts, r.rng, r_range=(0.007, 0.015))
    if knob_center_xy is None:
        knob_radius = np.max(np.linalg.norm(knob_pts[:, :2] - lid_center_xy, axis=1))
        knob_center_xy = lid_center_xy

    knob_height = knob_top_z - (pot_height + 0.004)
    r.log('perceived', pot_center=pot_center.tolist(), pot_outer=pot_outer, pot_height=pot_height,
          lid_center=lid_center_xy.tolist(), knob_center=knob_center_xy.tolist(),
          knob_radius=knob_radius, knob_top_z=knob_top_z, knob_height=knob_height)

    # ------------------------------------------------------------------
    # Grasp the knob (try radial and tangential azimuths, with tilts)
    # ------------------------------------------------------------------
    base_to_pot = pot_center
    az_radial = np.arctan2(base_to_pot[1], base_to_pot[0])
    az_tangential = az_radial + np.pi/2

    g = None
    for az in [az_radial, az_tangential, az_radial + np.pi]:
        g, R, pre, at, closed_at, width, gap_open = try_grasp_knob(r, lid_center_xy, knob_top_z, knob_radius, az)
        if g is not None:
            r.log('grasped_knob', az=az)
            break
    if g is None:
        r.log('grasp_miss', phase='knob_initial')
        return 'grasp_miss'

    # ------------------------------------------------------------------
    # Lift clear of the pot
    # ------------------------------------------------------------------
    lift_height = knob_top_z + 0.12
    ok, _ = r.move_line(np.r_[pre[:2], lift_height], R, T=1.2, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # ------------------------------------------------------------------
    # Move horizontally to aside position
    # ------------------------------------------------------------------
    pot_diameter = 2 * pot_outer
    aside_distance = max(0.15, 2.5 * pot_diameter)
    dir_out = base_to_pot / np.linalg.norm(base_to_pot)
    aside_lid_center = pot_center + dir_out * aside_distance
    aside_lid_center = np.clip(aside_lid_center,
                               [WORKSPACE[0], WORKSPACE[2]],
                               [WORKSPACE[1], WORKSPACE[3]])

    # TCP target: knob center at aside_lid_center
    tcp_aside_xy = aside_lid_center
    ok, _ = r.move_line(np.r_[tcp_aside_xy, lift_height], R, T=1.5, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # ------------------------------------------------------------------
    # Lower onto table compliantly (target knob top when seated on table)
    # ------------------------------------------------------------------
    target_knob_z_table = 0.012 + knob_height  # skirt 8mm + plate 4mm + knob height
    start_z = lift_height
    reached, last_pos, xy_offset, worst = r.descend_compliant(
        tcp_aside_xy, start_z, target_knob_z_table - 0.01, T=2.5, R=R,
        h_fn=lambda u: 1 - u,
        admittance=True
    )
    r.log('placed_aside', reached=reached, target_z=target_knob_z_table, last_z=last_pos[2] if last_pos is not None else None)

    # Checkpoint
    r.checkpoint('aside', target=aside_lid_center.tolist())
    r.log('aside_checkpoint', target=aside_lid_center.tolist())

    # Release
    r.release(R, g.gap_open, up=0.05)

    # ------------------------------------------------------------------
    # Phase 2: re-grasp the knob from the table
    # ------------------------------------------------------------------
    r.home()
    rgb, P = r.look()
    if len(P) == 0:
        return 'perception'

    mask = (P[:, 2] > 0.02) & (P[:, 2] < 0.05) & \
           (np.linalg.norm(P[:, :2] - aside_lid_center, axis=1) < 0.02)
    knob_pts2 = P[mask]
    if len(knob_pts2) < 20:
        r.log('perception_fail', reason='knob_not_found_on_table')
        return 'perception'
    knob_center_xy2 = knob_pts2[:, :2].mean(axis=0)
    knob_top_z2 = knob_pts2[:, 2].max()
    _, knob_radius2 = fit_circle_ransac(knob_pts2, r.rng, r_range=(0.007, 0.015))
    if knob_radius2 is None:
        knob_radius2 = np.max(np.linalg.norm(knob_pts2[:, :2] - knob_center_xy2, axis=1))

    g2 = None
    for az in [az_radial, az_tangential, az_radial + np.pi]:
        g2, R2, pre2, at2, closed_at2, width2, gap_open2 = try_grasp_knob(r, knob_center_xy2, knob_top_z2, knob_radius2, az)
        if g2 is not None:
            r.log('regrasped_knob', az=az)
            break
    if g2 is None:
        r.log('grasp_miss', phase='knob_regrasp')
        return 'grasp_miss'

    # ------------------------------------------------------------------
    # Lift and carry back over the pot
    # ------------------------------------------------------------------
    lift_height2 = knob_top_z2 + 0.12
    ok, _ = r.move_line(np.r_[pre2[:2], lift_height2], R2, T=1.2, w_rot=0.05)
    if not ok:
        r.release(R2, g2.gap_open)
        return 'motion_fail'

    # Target: knob center at pot_center
    tcp_pot_xy = pot_center
    ok, _ = r.move_line(np.r_[tcp_pot_xy, lift_height2], R2, T=1.5, w_rot=0.05)
    if not ok:
        r.release(R2, g2.gap_open)
        return 'motion_fail'

    # ------------------------------------------------------------------
    # Lower onto pot compliantly
    # ------------------------------------------------------------------
    target_knob_z_seated = pot_height + 0.004 + knob_height
    start_z2 = lift_height2
    reached2, last_pos2, xy_offset2, worst2 = r.descend_compliant(
        tcp_pot_xy, start_z2, target_knob_z_seated - 0.005, T=3.0, R=R2,
        h_fn=lambda u: 1 - u,
        admittance=True
    )
    r.log('seated_pot', reached=reached2, target_z=target_knob_z_seated, last_z=last_pos2[2] if last_pos2 is not None else None)

    # Release
    r.release(R2, g2.gap_open, up=0.05)

    r.home()
    return None
