import numpy as np
import math
from actions import *

def run(r, sk, **options):
    """
    Task: Slot assembly of two boards A and B.
    Board A: Fixed upright, slot on top edge.
    Board B: Upright in holder, slot on bottom edge.
    Goal: Pick B, align perpendicular to A, and slide them together.
    """
    
    # Constants based on task description
    BOARD_THICKNESS = 0.007
    SLOT_WIDTH = 0.009
    GRIP_GAP_OPEN = 0.026 
    
    for attempt in range(3):
        r.home()
        rgb, P = r.look()
        
        # 1. Perception: Find boards A and B
        cls = clusters(P, cell=0.004, min_pts=80)
        if len(cls) < 2:
            r.log("perception_fail", num_clusters=len(cls))
            continue
            
        board_data = []
        for c_pts in cls:
            face = top_face(c_pts)
            if face is None: continue
            
            pts, centroid, height = face
            # edge_line expects XY coordinates
            edge = edge_line(pts[:, :2])
            if edge is None: continue
            
            # Identify the slot by looking for the largest gap in the sorted positions along the edge
            gap_idx, gap_width, gap_mid = largest_gap(edge['u'])
            
            # The slot center in 2D world coordinates
            # edge['mid'] is the center of the whole board length; 
            # gap_mid is the coordinate along the edge axis.
            slot_center_xy = edge['line_point'] + gap_mid * edge['axis']
            
            board_data.append({
                'centroid': centroid,
                'height': height,
                'axis': edge['axis'],
                'slot_center': slot_center_xy,
                'gap_width': gap_width,
                'points': pts,
                'edge': edge
            })
            
        if len(board_data) < 2:
            r.log("perception_fail", num_boards=len(board_data))
            continue
            
        # Board A is the one with the visible slot (gap) on its top edge.
        sorted_boards = sorted(board_data, key=lambda x: x['gap_width'], reverse=True)
        board_a = sorted_boards[0]
        board_b = sorted_boards[1]
        
        if board_a['gap_width'] < 0.004:
            r.log("perception_fail", msg="No significant slot found on top edge")
            continue
            
        # Board A parameters
        S_A_xy = board_a['slot_center']
        H_A = board_a['height']
        v_A = board_a['axis']
        az_A = np.arctan2(v_A[1], v_A[0])
        
        # Board B parameters
        C_B_xy = board_b['centroid']
        H_B = board_b['height']
        v_B = board_b['axis']
        az_B = np.arctan2(v_B[1], v_B[0])
        
        # 2. Pick Board B
        # Gripper closing axis (x) must be perpendicular to B's length axis.
        az_grasp = az_B + np.pi/2
        cv_grasp = np.array([np.cos(az_grasp), np.sin(az_grasp)])
        
        # Centring close: the fixed pad moves from 'at' to 'closed_at'.
        # To center the board, the inner face of the fixed pad should end at the board's edge.
        closed_at_xy = C_B_xy - cv_grasp * (BOARD_THICKNESS / 2)
        at_xy = closed_at_xy - cv_grasp * 0.006 # start slightly further out
        
        at = np.r_[at_xy, H_B]
        closed_at = np.r_[closed_at_xy, H_B]
        
        # Use loose=True to accommodate 5-axis kinematics
        q_pre_pos = at + np.array([0, 0, 0.05])
        ok1, q_pre = r.reach(q_pre_pos, topdown_R(az_grasp), r.seed(at), loose=True)
        ok2, q_grasp = r.reach(at, topdown_R(az_grasp), q_pre, loose=True)
        
        if not (ok1 and ok2):
            r.log("unreachable", msg="Board B grasp points")
            # If standard top-down is unreachable, we might be at a singularity or limit
            return 'unreachable'
            
        g = r.grasp(q_pre, at, closed_at, topdown_R(az_grasp), 
                    BOARD_THICKNESS, GRIP_GAP_OPEN)
        
        if not g.held:
            r.log("grasp_miss", attempt=attempt)
            r.back_off(g, set_down=0.002)
            continue
            
        # 3. Assemble B onto A
        # Goal: B perpendicular to A.
        # B's axis is perpendicular to A's. 
        # B axis = v_A_perp. Gripper closing axis (x) = B axis_perp = v_A.
        az_assemble = az_A
        R_assemble = topdown_R(az_assemble)
        
        # B is held by top edge. Seated height for TCP is H_B.
        target_xy = S_A_xy
        z_from = H_B + 0.05
        z_to = H_B
        
        # Check alignment pose
        ok_align, q_align = r.reach(np.r_[target_xy, z_from], R_assemble, r.q, loose=True)
        if not ok_align:
            r.log("unreachable", msg="Assembly alignment pose")
            r.release(R_assemble, GRIP_GAP_OPEN)
            return 'unreachable'
        
        r.move_joints(q_align, 1.5)
        
        # Compliant insertion. Search along A's axis to find the slot.
        search_axis = np.array([np.cos(az_A), np.sin(az_A), 0])
        
        # Linear descent
        res = r.insert(target_xy, z_from, z_to, 3.0, R_assemble, 
                      lambda u: u, search_axis=search_axis)
        
        seated_pos = res[1]
        if seated_pos[2] > z_to + 0.015:
            r.log("jammed", height=seated_pos[2])
            r.release(R_assemble, GRIP_GAP_OPEN)
            continue

        # Success: release and home
        r.relax(R_assemble)
        r.release(R_assemble, GRIP_GAP_OPEN)
        r.home()
        return None
        
    return 'grasp_miss'

