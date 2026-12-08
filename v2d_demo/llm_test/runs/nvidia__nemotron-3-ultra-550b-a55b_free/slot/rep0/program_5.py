import numpy as np
import math
from actions import *

def run(r, sk, max_retries=3):
    """
    Slot assembly: pick board B from holder, cross over board A, lower until slots engage.
    """
    # -------------------------------------------------------------------------
    # Perception: find the two upright boards from a top-down depth image
    # -------------------------------------------------------------------------
    board_a = board_b = None
    for attempt in range(max_retries + 1):
        r.home()
        rgb, P = r.look()
        if len(P) == 0:
            r.log('perception_empty')
            continue

        objs = clusters(P, cell=0.004, min_pts=80)
        if len(objs) < 2:
            r.log('perception_few_clusters', n=len(objs))
            continue

        cands = []
        for obj in objs:
            z_min, z_max = obj[:,2].min(), obj[:,2].max()
            h = z_max - z_min
            if not (0.03 < h < 0.06):
                continue
            xy_c = obj[:,:2].mean(axis=0)
            d = np.linalg.norm(xy_c)
            if not (0.10 < d < 0.25):
                continue
            cands.append((obj, h, xy_c))

        if len(cands) < 2:
            r.log('perception_no_board_cands', n=len(cands))
            continue

        board_a = board_b = None
        for obj, h, xy_c in cands:
            top_pts, centroid, top_z = top_face(obj, band=0.004)
            if len(top_pts) < 30:
                continue
            edge = edge_line(top_pts[:,:2])
            if edge is None:
                continue
            gap_idx, gap_w, gap_mid = largest_gap(edge['u'])
            # gap_mid is a scalar position along the edge's u-axis (distance from edge center)
            # Convert to 2D point: edge['center'] + edge['axis'] * gap_mid
            if gap_w > 0.006 and board_a is None:
                slot_center_2d = edge['center'] + edge['axis'] * gap_mid
                board_a = dict(cluster=obj, edge=edge, height=h, slot_center=slot_center_2d, centroid=centroid)
            elif gap_w <= 0.006 and board_b is None:
                board_b = dict(cluster=obj, edge=edge, height=h, centroid=centroid)

        if board_a and board_b:
            r.log('perception_success', attempt=attempt)
            break
        r.log('perception_ab_not_found', has_a=board_a is not None, has_b=board_b is not None)
    else:
        return 'perception'

    # -------------------------------------------------------------------------
    # Grasp and assembly with retries
    # -------------------------------------------------------------------------
    b_edge = board_b['edge']
    b_center = b_edge['center']           # 2D
    b_normal_2d = b_edge['normal']        # 2D (xy)
    H_b = board_b['height']

    a_slot_center = board_a['slot_center']  # 2D (slot center)
    a_edge = board_a['edge']
    a_axis_2d = a_edge['axis']            # 2D
    a_normal_2d = a_edge['normal']        # 2D
    H_a = board_a['height']

    # Extend 2D vectors to 3D (z=0)
    b_normal = np.array([b_normal_2d[0], b_normal_2d[1], 0.0])
    a_axis = np.array([a_axis_2d[0], a_axis_2d[1], 0.0])
    a_normal = np.array([a_normal_2d[0], a_normal_2d[1], 0.0])

    # Grasp board B at 70% height
    grasp_z = 0.7 * H_b
    at_b = np.array([b_center[0], b_center[1], grasp_z])
    az_b = math.atan2(b_normal_2d[1], b_normal_2d[0])
    R_b = topdown_R(az_b)

    ok1, q = r.reach(at_b, R_b, r.seed(at_b))
    pre_z = grasp_z + 0.06  # higher pre-grasp
    ok2, q_pre = r.reach([at_b[0], at_b[1], pre_z], R_b, q)
    if not (ok1 and ok2):
        return 'unreachable'

    width_b = 0.007
    clearance = 0.006
    gap_open_b = width_b + 2*clearance + 0.008
    at_fixed = at_b - b_normal * (width_b/2 + clearance)
    closed_at = at_b - b_normal * (width_b/2)

    # Board B must cross perpendicular to A: B's length along a_normal, B's face normal along ±a_axis
    # Choose the orientation that is reachable
    target_b_axis = a_normal
    target_b_normal = -a_axis
    az_cross = math.atan2(target_b_normal[1], target_b_normal[0])
    R_cross = topdown_R(az_cross)

    # Alignment height from video: 1.24 * board_height above seat (seat = table)
    align_height_bot = 1.24 * H_b
    grasp_height_align = align_height_bot + 0.7 * H_b
    target_grasp_pos = np.array([a_slot_center[0], a_slot_center[1], grasp_height_align])

    ok3, q_align = r.reach(target_grasp_pos, R_cross, r.seed(target_grasp_pos))
    if not ok3:
        # Try opposite normal
        target_b_normal = a_axis
        az_cross = math.atan2(target_b_normal[1], target_b_normal[0])
        R_cross = topdown_R(az_cross)
        ok3, q_align = r.reach(target_grasp_pos, R_cross, r.seed(target_grasp_pos))
        if not ok3:
            return 'unreachable'

    seated_tcp_z = 0.7 * H_b
    z_from = grasp_height_align
    z_to = seated_tcp_z

    # Descent profile from video (fraction of height above seat)
    s_vals = np.array(sk['descent_profile']['s'])
    h_vals = np.array(sk['descent_profile']['h_over_h0'])
    def h_frac(u):
        return np.interp(u, s_vals, h_vals)

    T_descent = sk['descent_s'] * TIME_SCALE

    for grasp_attempt in range(max_retries + 1):
        # Small xy dither on retry to handle perception noise
        dither_xy = np.array([0.0, 0.0])
        if grasp_attempt > 0:
            dither_xy = np.array([0.002 * (grasp_attempt % 2 - 0.5), 0.002 * (grasp_attempt // 2 - 0.5)])
            at_b_dither = at_b + np.r_[dither_xy, 0]
            at_fixed_dither = at_fixed + np.r_[dither_xy, 0]
            closed_at_dither = closed_at + np.r_[dither_xy, 0]
            # Recheck reach with dither
            ok_d, _ = r.reach(at_fixed_dither, R_b, r.seed(at_fixed_dither))
            if not ok_d:
                continue
        else:
            at_b_dither = at_b
            at_fixed_dither = at_fixed
            closed_at_dither = closed_at

        # Grasp board B
        g = r.grasp(q_pre, at_fixed_dither, closed_at_dither, R_b, width_b, gap_open_b,
                    close_s=0.6, lift=0.015, lift_s=0.5, check_before_lift=True)
        if not g.held:
            r.log('grasp_failed', attempt=grasp_attempt)
            r.back_off(g, set_down=0.002)
            if grasp_attempt < max_retries:
                continue
            return 'grasp_miss'

        # Lift clear of holder (8 mm walls + margin) - FIX: added T=1.0
        r.lift(0.06, R_b, T=1.0)
        r.log('b_lifted', tcp_z=r.tcp()[2])

        # Move to alignment pose above board A's slot
        r.move_joints(q_align, T=2.0)
        r.log('aligned_above', tcp=r.tcp())

        # Compliant descent following video profile
        reached, last_pos, xy_off, worst_track = r.descend_compliant(
            xy=a_slot_center,
            z_from=z_from,
            z_to=z_to,
            T=T_descent,
            R=R_cross,
            h_fn=h_frac,
            admittance=True
        )
        r.log('descent_done', reached=reached, last_z=last_pos[2], xy_off=xy_off, track=worst_track)

        # Release and retract
        r.release(R_cross, g.gap_open, up=0.03, T_up=0.8)
        r.home()
        return None

    return 'grasp_miss'
