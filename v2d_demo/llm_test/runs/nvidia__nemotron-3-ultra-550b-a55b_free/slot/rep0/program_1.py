import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    """
    Slot assembly: pick board B from holder, cross over board A, lower until slots engage.
    """
    # -------------------------------------------------------------------------
    # Perception: find the two upright boards from a top-down depth image
    # -------------------------------------------------------------------------
    for attempt in range(max_retries + 1):
        r.home()
        rgb, P = r.look()
        if len(P) == 0:
            r.log('perception_empty')
            continue

        # Cluster points into objects (connected on 4 mm xy grid)
        objs = clusters(P, cell=0.004, min_pts=80)
        if len(objs) < 2:
            r.log('perception_few_clusters', n=len(objs))
            continue

        # Filter candidates: board-like height (30-60 mm), distance 10-25 cm from base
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

        # Analyse top edge of each candidate: Board A has a gap (slot at top), Board B is solid
        board_a = board_b = None
        for obj, h, xy_c in cands:
            top_pts, centroid, top_z = top_face(obj, band=0.004)
            if len(top_pts) < 30:
                continue
            edge = edge_line(top_pts[:,:2])
            if edge is None:
                continue
            gap_idx, gap_w, gap_mid = largest_gap(edge['u'])
            # Board A: gap ~9 mm at centre of edge. Board B: no significant gap.
            if gap_w > 0.006 and board_a is None:
                board_a = dict(cluster=obj, edge=edge, height=h, gap_mid=gap_mid, centroid=centroid)
            elif gap_w <= 0.006 and board_b is None:
                board_b = dict(cluster=obj, edge=edge, height=h, centroid=centroid)

        if board_a and board_b:
            break
        r.log('perception_ab_not_found', has_a=board_a is not None, has_b=board_b is not None)
    else:
        return 'perception'

    # -------------------------------------------------------------------------
    # Grasp board B (upright in holder, slot down) and lift straight up
    # -------------------------------------------------------------------------
    b_edge = board_b['edge']
    b_center = b_edge['center']           # middle of board length (xy)
    b_normal = b_edge['normal']           # perpendicular to board face (closing direction)
    H_b = board_b['height']               # board height ~38-45 mm

    # Grasp at 70% height, well above the 8 mm holder walls
    grasp_z = 0.7 * H_b
    at_b = np.array([b_center[0], b_center[1], grasp_z])

    # Gripper azimuth = board normal (closing axis across the 7 mm thickness)
    az_b = math.atan2(b_normal[1], b_normal[0])
    R_b = topdown_R(az_b)

    # Reach checks
    ok1, q = r.reach(at_b, R_b, r.seed(at_b))
    pre_z = grasp_z + 0.05
    ok2, q_pre = r.reach([at_b[0], at_b[1], pre_z], R_b, q)
    if not (ok1 and ok2):
        return 'unreachable'

    # Grasp parameters: width 7 mm, 6 mm clearance each side
    width_b = 0.007
    clearance = 0.006
    gap_open_b = width_b + 2*clearance + 0.008   # ~27 mm open
    at_fixed = at_b - b_normal * (width_b/2 + clearance)
    closed_at = at_b - b_normal * (width_b/2)    # fixed pad to object surface

    g = r.grasp(q_pre, at_fixed, closed_at, R_b, width_b, gap_open_b,
                close_s=0.6, lift=0.015, lift_s=0.5, check_before_lift=True)
    if not g.held:
        r.back_off(g, set_down=0.002)
        if attempt < max_retries:
            continue
        return 'grasp_miss'

    # Lift clear of holder (8 mm walls + margin)
    r.lift(0.06, R_b)
    r.log('b_lifted', tcp_z=r.tcp()[2])

    # -------------------------------------------------------------------------
    # Move to alignment pose above board A's slot
    # -------------------------------------------------------------------------
    a_edge = board_a['edge']
    a_gap_mid = board_a['gap_mid']       # slot centre (xy)
    a_axis = a_edge['axis']              # board A length direction
    a_normal = a_edge['normal']          # board A face normal
    H_a = board_a['height']

    # Board B must cross perpendicular: its length along a_normal
    # Its face normal (gripper closing axis) along -a_axis (choose reachable side)
    target_b_axis = a_normal
    target_b_normal = -a_axis
    az_cross = math.atan2(target_b_normal[1], target_b_normal[0])
    R_cross = topdown_R(az_cross)

    # Alignment height from video: 1.24 * board_height above seat (seat = table, z=0)
    align_height_bot = 1.24 * H_b        # board B bottom above table
    grasp_height_align = align_height_bot + 0.7 * H_b  # TCP height at alignment
    target_grasp_pos = np.array([a_gap_mid[0], a_gap_mid[1], grasp_height_align])

    ok3, q_align = r.reach(target_grasp_pos, R_cross, r.seed(target_grasp_pos))
    if not ok3:
        # Try opposite normal
        target_b_normal = a_axis
        az_cross = math.atan2(target_b_normal[1], target_b_normal[0])
        R_cross = topdown_R(az_cross)
        ok3, q_align = r.reach(target_grasp_pos, R_cross, r.seed(target_grasp_pos))
        if not ok3:
            r.back_off(g, set_down=0.002)
            return 'unreachable'

    r.move_joints(q_align, T=2.0)
    r.log('aligned_above', tcp=r.tcp())

    # -------------------------------------------------------------------------
    # Compliant descent following video profile
    # -------------------------------------------------------------------------
    seated_tcp_z = 0.7 * H_b             # TCP height when board B bottom on table
    h0 = grasp_height_align - seated_tcp_z

    # Video descent profile (normalised height above seat vs normalised time)
    s_vals = np.array(sk['descent_profile']['s'])
    h_vals = np.array(sk['descent_profile']['h_over_h0'])
    def h_fn(u):
        h_rel = np.interp(u, s_vals, h_vals)
        return seated_tcp_z + h0 * h_rel

    T_descent = sk['descent_s'] * TIME_SCALE   # 3.4 s * 2.0 = 6.8 s

    reached, last_pos, xy_off, worst_track = r.descend_compliant(
        xy=a_gap_mid,
        z_from=grasp_height_align,
        z_to=seated_tcp_z,
        T=T_descent,
        R=R_cross,
        h_fn=h_fn,
        admittance=True
    )
    r.log('descent_done', reached=reached, last_z=last_pos[2], xy_off=xy_off, track=worst_track)

    # -------------------------------------------------------------------------
    # Release and retract
    # -------------------------------------------------------------------------
    r.release(R_cross, g.gap_open, up=0.03, T_up=0.8)
    r.home()
    return None
