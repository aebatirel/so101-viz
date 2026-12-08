import numpy as np
import math
from actions import *

# Constants
PAD_HALF_H = 0.0165
SQUEEZE = 0.004
WORKSPACE = (0.04, 0.40, -0.30, 0.22)
TRACK_MAX = 0.006

def fit_circle_ransac(pts, rng, r_range, n_iter=200):
    """Fit a circle to 2D points using RANSAC. Returns (center_xy, radius) or (None, None)."""
    if len(pts) < 10:
        return None, None
    xy = pts[:, :2]
    best_center = None
    best_r = None
    best_inliers = 0
    for _ in range(n_iter):
        idx = rng.choice(len(xy), 3, replace=False)
        p1, p2, p3 = xy[idx]
        # Circle through three points
        a = p2 - p1
        b = p3 - p1
        cross = a[0]*b[1] - a[1]*b[0]
        if abs(cross) < 1e-6:
            continue
        # Solve for center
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

def run(r, sk, **options):
    # ------------------------------------------------------------------
    # Phase 1: perceive pot and lid-on-pot
    # ------------------------------------------------------------------
    r.home()
    rgb, P = r.look()
    if len(P) == 0:
        r.log('perception_fail', reason='empty_pointcloud')
        return 'perception'

    # Cluster the whole scene; the pot+lid is the largest cluster
    clist = clusters(P, cell=0.004, min_pts=80)
    if not clist:
        r.log('perception_fail', reason='no_clusters')
        return 'perception'
    main = clist[0]  # largest cluster (pot + lid)

    # Pot lower wall: points with z < 20 mm (only pot visible there)
    low_pts = main[main[:, 2] < 0.02]
    if len(low_pts) < 50:
        r.log('perception_fail', reason='insufficient_low_pts')
        return 'perception'

    # Fit circle to low points -> pot center and outer radius
    pot_center, pot_outer = fit_circle_ransac(low_pts, r.rng, r_range=(0.035, 0.06))
    if pot_center is None:
        r.log('perception_fail', reason='circle_fit_failed')
        return 'perception'

    # Pot height: max z of points near the pot wall (radius ~ pot_outer)
    wall_pts = main[np.abs(np.linalg.norm(main[:, :2] - pot_center, axis=1) - pot_outer) < 0.005]
    if len(wall_pts) == 0:
        r.log('perception_fail', reason='no_wall_pts')
        return 'perception'
    pot_height = float(wall_pts[:, 2].max())

    # Knob on the lid: points well above the pot rim, near pot center
    knob_mask = (main[:, 2] > pot_height + 0.01) & (np.linalg.norm(main[:, :2] - pot_center, axis=1) < 0.02)
    knob_pts = main[knob_mask]
    if len(knob_pts) < 20:
        r.log('perception_fail', reason='knob_not_found')
        return 'perception'
    lid_center_xy = knob_pts[:, :2].mean(axis=0)

    # Lid outer radius = pot outer + 3 mm overhang
    lid_outer = pot_outer + 0.003

    # Radial direction from pot center to lid center (closing axis)
    radial_dir = lid_center_xy - pot_center
    if np.linalg.norm(radial_dir) < 1e-3:
        radial_dir = np.array([1.0, 0.0])
    else:
        radial_dir = radial_dir / np.linalg.norm(radial_dir)
    az = np.arctan2(radial_dir[1], radial_dir[0])
    R = topdown_R(az)

    r.log('perceived', pot_center=pot_center.tolist(), pot_outer=pot_outer, pot_height=pot_height,
          lid_center=lid_center_xy.tolist(), lid_outer=lid_outer)

    # ------------------------------------------------------------------
    # Grasp the lid rim (top-down, radial closing axis)
    # ------------------------------------------------------------------
    width = 2 * lid_outer
    clearance = 0.008
    gap_open = width + 2 * clearance + 0.01

    at_xy = lid_center_xy + radial_dir * (lid_outer + clearance)
    at_z = pot_height + 0.002  # mid-plate height
    at = np.r_[at_xy, at_z]
    closed_at = at + np.r_[radial_dir * clearance, 0]
    pre = np.r_[at_xy, at_z + 0.12]

    ok1, q = r.reach(at, R, r.seed(at))
    ok2, q_pre = r.reach(pre, R, q)
    if not (ok1 and ok2):
        r.log('unreachable', phase='grasp_rim')
        return 'unreachable'

    g = r.grasp(q_pre, at, closed_at, R, width, gap_open, lift=0.05, lift_s=0.5)
    if not g.held:
        r.back_off(g, set_down=0.002)
        r.log('grasp_miss', phase='rim')
        return 'grasp_miss'

    r.log('grasped_rim', lid_center=lid_center_xy.tolist())

    # ------------------------------------------------------------------
    # Lift clear of the pot
    # ------------------------------------------------------------------
    lift_height = at_z + 0.15
    ok, _ = r.move_line(np.r_[at_xy, lift_height], R, T=1.2, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # ------------------------------------------------------------------
    # Move horizontally to the aside position
    # ------------------------------------------------------------------
    pot_diameter = 2 * pot_outer
    aside_distance = max(0.15, 2.5 * pot_diameter)  # > 2*radius + 6mm
    aside_lid_center = lid_center_xy + radial_dir * aside_distance
    # Clip to workspace
    aside_lid_center = np.clip(aside_lid_center,
                               [WORKSPACE[0], WORKSPACE[2]],
                               [WORKSPACE[1], WORKSPACE[3]])

    tcp_aside_xy = aside_lid_center + radial_dir * lid_outer
    ok, _ = r.move_line(np.r_[tcp_aside_xy, lift_height], R, T=1.5, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # Lower to release height
    release_z = PAD_HALF_H + 0.001
    ok, _ = r.move_line(np.r_[tcp_aside_xy, release_z], R, T=1.0, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # Checkpoint
    r.checkpoint('aside', target=aside_lid_center.tolist())
    r.log('aside_checkpoint', target=aside_lid_center.tolist())

    # Release
    r.release(R, g.gap_open, up=0.05)

    # ------------------------------------------------------------------
    # Phase 2: re-grasp the lid from the table (by its knob)
    # ------------------------------------------------------------------
    r.home()
    rgb, P = r.look()
    if len(P) == 0:
        return 'perception'

    # The lid on the table: skirt 8mm, plate 4mm, knob 15-22mm on top.
    # Knob top at ~27-34mm. Look for points above 20mm near the expected aside position.
    mask = (P[:, 2] > 0.02) & (P[:, 2] < 0.05) & \
           (np.linalg.norm(P[:, :2] - aside_lid_center, axis=1) < 0.02)
    knob_pts = P[mask]
    if len(knob_pts) < 20:
        r.log('perception_fail', reason='knob_not_found_on_table')
        return 'perception'
    knob_center_xy2 = knob_pts[:, :2].mean(axis=0)
    knob_top_z2 = knob_pts[:, 2].max()
    knob_radius2 = np.max(np.linalg.norm(knob_pts[:, :2] - knob_center_xy2, axis=1))

    # Use same radial direction for consistency
    R2 = topdown_R(az)
    width2 = 2 * knob_radius2
    clearance2 = 0.008
    gap_open2 = width2 + 2 * clearance2 + 0.01

    at_xy2 = knob_center_xy2 + radial_dir * (knob_radius2 + clearance2)
    at_z2 = knob_top_z2
    at2 = np.r_[at_xy2, at_z2]
    closed_at2 = at2 + np.r_[radial_dir * clearance2, 0]
    pre2 = np.r_[at_xy2, at_z2 + 0.12]

    ok1, q = r.reach(at2, R2, r.seed(at2))
    ok2, q_pre = r.reach(pre2, R2, q)
    if not (ok1 and ok2):
        r.log('unreachable', phase='grasp_knob')
        return 'unreachable'

    g2 = r.grasp(q_pre, at2, closed_at2, R2, width2, gap_open2, lift=0.05, lift_s=0.5)
    if not g2.held:
        r.back_off(g2, set_down=0.002)
        r.log('grasp_miss', phase='knob')
        return 'grasp_miss'

    r.log('grasped_knob', knob_center=knob_center_xy2.tolist())

    # ------------------------------------------------------------------
    # Lift and carry back over the pot
    # ------------------------------------------------------------------
    lift_height2 = at_z2 + 0.15
    ok, _ = r.move_line(np.r_[at_xy2, lift_height2], R2, T=1.2, w_rot=0.05)
    if not ok:
        r.release(R2, g2.gap_open)
        return 'motion_fail'

    # Target TCP above the pot so that the knob (lid centre) ends up at pot_center
    target_tcp_xy = pot_center + radial_dir * knob_radius2
    ok, _ = r.move_line(np.r_[target_tcp_xy, lift_height2], R2, T=1.5, w_rot=0.05)
    if not ok:
        r.release(R2, g2.gap_open)
        return 'motion_fail'

    # ------------------------------------------------------------------
    # Lower onto the pot: hover, then compliant descent to seat the lid
    # ------------------------------------------------------------------
    hover_z = pot_height + 0.03
    ok, _ = r.move_line(np.r_[target_tcp_xy, hover_z], R2, T=1.0, w_rot=0.05)
    if not ok:
        r.release(R2, g2.gap_open)
        return 'motion_fail'

    seat_z = pot_height - 0.01
    reached, last_pos, xy_offset, worst = r.descend_compliant(
        target_tcp_xy, hover_z, seat_z, T=2.5, R=R2,
        h_fn=lambda u: 1 - u,
        admittance=True
    )
    r.log('seated', reached=reached, worst_tracking=worst, xy_offset=xy_offset.tolist() if xy_offset is not None else None)

    # Release the lid on the pot
    r.release(R2, g2.gap_open, up=0.05)

    r.home()
    return None
