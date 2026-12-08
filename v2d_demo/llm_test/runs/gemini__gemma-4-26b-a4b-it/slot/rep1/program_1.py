import numpy as np
import math
from actions import *

def run(r, sk, **options):
    """
    Task: Slot Assembly.
    Goal: Pick up board B, rotate it 90 degrees, and lower it into the slot of board A.
    """
    # Constants from task description
    # H is 38-45mm, thickness is 7mm.
    # Board A's slot is at its top edge. B's slot is at its bottom edge.
    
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
    # Board A is characterized by a gap (the slot) in its top edge.
    # Board B is the other board.
    for obj_pts in objs:
        top_res = top_face(obj_pts)
        if top_res is None:
            continue
        pts_top, centroid_top, height_top = top_res
        
        edge_res = edge_line(pts_top)
        if edge_res is None:
            continue
        
        # Use the largest gap in the top edge to identify Board A
        idx, gap_w, gap_mid = largest_gap(edge_res.u)
        
        # Slot width is 9mm (0.009m). We look for a gap > 5mm.
        if gap_w > 0.005:
            board_a = {
                'centroid': centroid_top,
                'height': height_top,
                'edge': edge_res,
                'slot_pos': edge_res.line_point + gap_mid * edge_res.axis,
                'slot_z': height_top
            }
        else:
            board_b = {
                'centroid': centroid_top,
                'height': height_top,
                'edge': edge_res,
                'edge_center': edge_res.line_point + edge_res.mid * edge_res.axis
            }
            
    if board_a is None or board_b is None:
        return 'perception'

    # 2. Grasp Board B
    # We grasp B at its top edge. To grasp the 7mm thickness, the gripper's
    # closing axis must be perpendicular to the edge (along the normal).
    b_edge = board_b['edge']
    b_normal = b_edge.normal
    b_edge_center = board_b['edge_center']
    b_height = board_b['height']
    
    az_grasp = math.atan2(b_normal[1], b_normal[0])
    
    # Setup pre-grasp and close positions
    at_grasp = b_edge_center + np.array([0, 0, 0.03])
    closed_at_grasp = b_edge_center
    
    # Check reachability before grasping
    q_seed = r.seed(at_grasp)
    ok1, q_pre = r.reach(at_grasp, topdown_R(az_grasp), q_seed)
    ok2, q_pre = r.reach(closed_at_grasp, topdown_R(az_grasp), q_pre)
    
    if not (ok1 and ok2):
        return 'unreachable'
        
    # Perform grasp: width=0.007m (thickness), gap_open=0.03m
    g = r.grasp(q_pre, at_grasp, closed_at_grasp, topdown_R(az_grasp), 0.007, 0.03)
    
    if not g.held:
        r.back_off(g, set_down=0.01)
        return 'grasp_miss'
    
    # 3. Alignment and Orientation
    # Board B must be rotated 90 degrees relative to Board A.
    # A's edge direction is board_a['edge'].axis.
    # B's target edge direction is a 90-degree rotation of A's edge.
    a_axis = board_a['edge'].axis
    u_b_target = np.array([-a_axis[1], a_axis[0], 0]) 
    
    # Calculate target azimuth for the gripper.
    # The gripper's y-axis (edge direction) in topdown_R(az) is [sin(az), -cos(az), 0].
    # We want [sin(az), -cos(az), 0] == u_b_target.
    az_target = math.atan2(u_b_target[0], -u_b_target[1])
    
    # Position B such that its center (xy) is at A's slot (xy).
    # Since we grasp B at its top edge, B's center (xy) is the same as the 
    # top edge's (xy). We want the top edge of B to be above A's slot mouth.
    # A's slot mouth is at height A_slot_z.
    # We want B's bottom edge to start at A_slot_z + margin.
    # Since TCP is at B's top edge: z_TCP = z_bottom + b_height.
    # Therefore, target_z_tcp = A_slot_z + margin + b_height.
    target_z_tcp = board_a['slot_z'] + b_height + 0.02
    target_xy = board_a['slot_pos'][:2]
    
    target_R = topdown_R(az_target)
    target_pos = np.array([target_xy[0], target_xy[1], target_z_tcp])
    
    # Move to the alignment pose
    ok_move, _ = r.move_line(target_pos, target_R, 2.0)
    if not ok_move:
        return 'unreachable'

    # 4. Descent (Slot Insertion)
    # Lower the TCP from target_z_tcp down to B's top edge being at B_height + margin.
    # This puts B's bottom edge at z = 0.01m above the table.
    start_z = target_z_tcp
    end_z = b_height + 0.01
    
    # Use descending compliant motion to utilize the 45-degree lead-in chamfers.
    def h_fn(u): return 1.0 - u
    
    reached, last_pos, xy_off, worst_err = r.descend_compliant(
        target_xy, start_z, end_z, 2.5, target_R, h_fn
    )
    
    if not reached:
        return 'jammed'
    
    # 5. Release and Finish
    r.release(target_R, 0.03)
    r.home()
    
    return None

