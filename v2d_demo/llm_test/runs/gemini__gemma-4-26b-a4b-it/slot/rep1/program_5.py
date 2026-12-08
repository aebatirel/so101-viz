import numpy as np
import math
from actions import *

def run(r, sk, **options):
    """
    Task: Slot Assembly.
    Goal: Pick up board B, rotate it 90 degrees, and lower it into the slot of board A.
    A's slot is at its top edge; B's slot is at its bottom edge.
    
    To fully engage, B's bottom edge must reach the table (z=0), 
    placing B's slot (0 to H/2) over A's solid lower half (0 to H/2),
    and A's slot (H/2 to H) over B's solid upper half (H/2 to H).
    """
    r.home()
    
    # 1. Perception
    rgb, P = r.look()
    if P is None or len(P) == 0:
        return 'perception'
    
    objs = clusters(P)
    if len(objs) < 2:
        return 'perception'
    
    board_a = None
    board_b = None
    
    # Identify Board A and Board B from clusters
    for obj_pts in objs:
        top_res = top_face(obj_pts)
        if top_res is None:
            continue
        pts_top_3d, centroid_top_xy, height_top = top_res
        
        # edge_line expects 2D points (xy)
        edge_res = edge_line(pts_top_3d[:, :2])
        if edge_res is None:
            continue
        
        # Use the largest gap in the top edge to identify Board A
        idx, gap_w, gap_mid = largest_gap(edge_res['u'])
        
        # Slot width is 9mm (0.009m). We look for a gap > 5mm.
        if gap_w > 0.005:
            # Slot position in 2D
            slot_xy = edge_res['line_point'] + gap_mid * edge_res['axis']
            board_a = {
                'centroid': centroid_top_xy,
                'height': height_top,
                'edge': edge_res,
                'slot_pos_xy': slot_xy,
                'slot_z': height_top
            }
        else:
            # Edge center in 2D
            edge_center_xy = edge_res['line_point'] + edge_res['mid'] * edge_res['axis']
            board_b = {
                'centroid': centroid_top_xy,
                'height': height_top,
                'edge': edge_res,
                'edge_center_xy': edge_center_xy
            }
            
    if board_a is None or board_b is None:
        return 'perception'

    # 2. Grasp Board B
    b_edge = board_b['edge']
    b_normal_2d = b_edge['normal']
    b_edge_center_xy = board_b['edge_center_xy']
    b_height = board_b['height']
    
    # Azimuth for gripper such that closing axis (x) is the board's normal
    az_grasp = math.atan2(b_normal_2d[1], b_normal_2d[0])
    
    # Setup 3D positions for grasping at the top edge
    b_edge_center_3d = np.array([b_edge_center_xy[0], b_edge_center_xy[1], b_height])
    at_grasp = b_edge_center_3d + np.array([0, 0, 0.05])
    closed_at_grasp = b_edge_center_3d
    
    # Check reachability
    q_seed = r.seed(at_grasp)
    ok1, q_pre = r.reach(at_grasp, topdown_R(az_grasp), q_seed)
    ok2, q_pre = r.reach(closed_at_grasp, topdown_R(az_grasp), q_pre)
    
    if not (ok1 and ok2):
        return 'unreachable'
        
    # Perform grasp: thickness=0.007m, gap_open=0.03m
    g = r.grasp(q_pre, at_grasp, closed_at_grasp, topdown_R(az_grasp), 0.007, 0.03)
    
    if not g.held:
        r.back_off(g, set_down=0.01)
        return 'grasp_miss'
    
    # Secure lift
    r.lift(0.04, topdown_R(az_grasp), 0.5)
    
    # 3. Alignment and Orientation
    # A's edge direction is board_a['edge']['axis'].
    # We want B's thickness (gripper x-axis) to be parallel to A's edge.
    a_axis_2d = board_a['edge']['axis']
    az_target = math.atan2(a_axis_2d[1], a_axis_2d[0])
    
    # Target: B's bottom edge at z=0, B's top edge (TCP) at z=b_height.
    # This aligns B's slot (0..H/2) with A's solid part (0..H/2) 
    # and A's slot (H/2..H) with B's solid part (H/2..H).
    target_z_tcp = b_height
    target_xy = board_a['slot_pos_xy']
    target_R = topdown_R(az_target)
    target_pos = np.array([target_xy[0], target_xy[1], target_z_tcp])
    
    # Start descent from a height where B's slot is above A's slot.
    # If B's bottom is at z=H, B's slot is H..1.5H.
    start_z = 2 * b_height + 0.05
    align_pos = np.array([target_xy[0], target_xy[1], start_z])
    
    ok_move, _ = r.move_line(align_pos, target_R, 2.0)
    if not ok_move:
        return 'unreachable'

    # 4. Descent (Slot Insertion)
    # Use descend_compliant to utilize the 45-degree lead-in chamfers.
    def h_fn(u): return 1.0 - u
    
    reached, last_pos, xy_off, worst_err = r.descend_compliant(
        target_xy, start_z, target_z_tcp, 4.0, target_R, h_fn
    )
    
    if not reached:
        return 'jammed'
    
    # 5. Release and Finish
    r.release(target_R, 0.03)
    r.home()
    
    return None

