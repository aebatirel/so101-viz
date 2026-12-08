import numpy as np
import math
from actions import *

# Constants from the API
PAD_HALF_H = 0.0165
SQUEEZE = 0.004
WORKSPACE = (0.04, 0.40, -0.30, 0.22)
TRACK_MAX = 0.006

def run(r, sk, **options):
    """
    Lid off, lid on:
    1. Grasp the lid by its rim (top-down), lift, carry aside, set down on table.
    2. Checkpoint 'aside' with intended lid centre.
    3. Re-grasp the lid by its knob (top-down), carry back, seat on pot.
    """
    # ------------------------------------------------------------------
    # Phase 1: perceive pot and lid-on-pot, grasp the rim
    # ------------------------------------------------------------------
    r.home()
    rgb, P = r.look()
    if len(P) == 0:
        r.log('perception_fail', reason='empty_pointcloud')
        return 'perception'

    # Pot is an open container; radius 42-54 mm, height 35-50 mm
    cups = find_open_containers(P, r.rng, r_range=(0.015, 0.055), max_top=0.12)
    if not cups:
        r.log('perception_fail', reason='no_pot_found')
        return 'perception'
    pot = cups[0]                       # largest cluster
    pot_center = pot['center']          # (x, y)
    pot_outer = pot['outer']            # outer wall radius
    pot_height = pot['height']          # rim height above table

    # Knob on the lid: points above the pot rim, near the pot centre
    mask = (P[:, 2] > pot_height + 0.01) & (np.linalg.norm(P[:, :2] - pot_center, axis=1) < 0.02)
    knob_pts = P[mask]
    if len(knob_pts) < 20:
        r.log('perception_fail', reason='knob_not_found_on_pot')
        return 'perception'
    knob_center_xy = knob_pts[:, :2].mean(axis=0)
    # The lid centre coincides with the knob centre (within 2.4 mm)
    lid_center_xy = knob_center_xy

    # ------------------------------------------------------------------
    # Grasp the lid rim (overhangs pot by 3 mm, plate 4 mm thick)
    # ------------------------------------------------------------------
    lid_outer = pot_outer + 0.003                 # lid outer radius
    radial_dir = lid_center_xy - pot_center
    if np.linalg.norm(radial_dir) < 1e-3:
        radial_dir = np.array([1.0, 0.0])
    else:
        radial_dir = radial_dir / np.linalg.norm(radial_dir)

    # Closing axis = radial direction (gripper x-axis points along radial_dir)
    az = np.arctan2(radial_dir[1], radial_dir[0])
    R = topdown_R(az)

    width = 2 * lid_outer                         # grasp width = lid diameter
    clearance = 0.008                             # 8 mm approach clearance
    gap_open = width + 2 * clearance + 0.01       # jaw opening

    # Grasp geometry: fixed pad contacts the rim at lid_outer from lid centre
    at_xy = lid_center_xy + radial_dir * (lid_outer + clearance)
    at_z = pot_height + 0.002                     # mid-plate height (plate sits on pot rim)
    at = np.r_[at_xy, at_z]
    closed_at = at + np.r_[radial_dir * clearance, 0]  # fixed pad moves in by clearance

    # Pre-grasp well above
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
    # Lift clear of the pot (skirt 8 mm deep, need ~15 mm lift)
    # ------------------------------------------------------------------
    lift_height = at_z + 0.15
    ok, _ = r.move_line(np.r_[at_xy, lift_height], R, T=1.2, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # ------------------------------------------------------------------
    # Move horizontally to the aside position
    # ------------------------------------------------------------------
    # Video: aside_distance ≈ 1.31 × pot_diameter. Requirement: > 2×pot_radius + 6 mm.
    pot_diameter = 2 * pot_outer
    aside_distance = max(0.15, 1.5 * pot_diameter)   # safe margin
    aside_lid_center = lid_center_xy + radial_dir * aside_distance
    # Clip to workspace
    aside_lid_center = np.clip(aside_lid_center,
                               [WORKSPACE[0], WORKSPACE[2]],
                               [WORKSPACE[1], WORKSPACE[3]])

    # TCP must be at lid_center + radial_dir * lid_outer to keep lid centred on target
    tcp_aside_xy = aside_lid_center + radial_dir * lid_outer
    ok, _ = r.move_line(np.r_[tcp_aside_xy, lift_height], R, T=1.5, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # ------------------------------------------------------------------
    # Lower to release height (just above PAD_HALF_H so pads don't hit table)
    # ------------------------------------------------------------------
    release_z = PAD_HALF_H + 0.001   # ~17.5 mm
    ok, _ = r.move_line(np.r_[tcp_aside_xy, release_z], R, T=1.0, w_rot=0.05)
    if not ok:
        r.release(R, g.gap_open)
        return 'motion_fail'

    # Checkpoint: record intended lid centre on the table
    r.checkpoint('aside', target=aside_lid_center.tolist())
    r.log('aside_checkpoint', target=aside_lid_center.tolist())

    # Release: open, wait, lift up
    r.release(R, g.gap_open, up=0.05)

    # ------------------------------------------------------------------
    # Phase 2: re-grasp the lid from the table (by its knob)
    # ------------------------------------------------------------------
    r.home()
    rgb, P = r.look()
    if len(P) == 0:
        return 'perception'

    # Knob on the table: height 15-22 mm, radius 9-13 mm.
    # Plate top is at ~12 mm (skirt 8 mm + plate 4 mm), knob top at 27-34 mm.
    mask = (P[:, 2] > 0.02) & (P[:, 2] < 0.05) & \
           (np.linalg.norm(P[:, :2] - aside_lid_center, axis=1) < 0.02)
    knob_pts = P[mask]
    if len(knob_pts) < 20:
        r.log('perception_fail', reason='knob_not_found_on_table')
        return 'perception'
    knob_center_xy2 = knob_pts[:, :2].mean(axis=0)
    knob_top_z2 = knob_pts[:, 2].max()
    knob_radius2 = np.max(np.linalg.norm(knob_pts[:, :2] - knob_center_xy2, axis=1))

    # Use the same radial direction for consistency (closing axis radial)
    R2 = topdown_R(az)
    width2 = 2 * knob_radius2
    clearance2 = 0.008
    gap_open2 = width2 + 2 * clearance2 + 0.01

    at_xy2 = knob_center_xy2 + radial_dir * (knob_radius2 + clearance2)
    at_z2 = knob_top_z2                      # grasp at the very top of the knob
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

    # Descend compliantly: the skirt will self-align on the pot's inner wall.
    seat_z = pot_height - 0.01   # go slightly below the rim to ensure seating
    reached, last_pos, xy_offset, worst = r.descend_compliant(
        target_tcp_xy, hover_z, seat_z, T=2.5, R=R2,
        h_fn=lambda u: 1 - u,    # linear descent
        admittance=True
    )
    r.log('seated', reached=reached, worst_tracking=worst, xy_offset=xy_offset.tolist() if xy_offset is not None else None)

    # Release the lid on the pot
    r.release(R2, g2.gap_open, up=0.05)

    r.home()
    return None
