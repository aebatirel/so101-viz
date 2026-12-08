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
    GRIP_GAP_OPEN = 0.026 # Based on the pattern provided in API
    
    for attempt in range(3):
        r.home()
        rgb, P = r.look()
        
        # 1. Perception: Find boards A and B
        # Boards are thin straight objects standing upright.
        cls = clusters(P, cell=0.004, min_pts=80)
        if len(cls) < 2:
            r.log("perception_fail", num_clusters=len(cls))
            continue
            
        board_data = []
        for c_pts in cls:
            # top_face returns (points, centroid xy, height)
            face = top_face(c_pts)
            if face is None: continue
            
            pts, centroid, height = face
            # edge_line expects XY coordinates
            edge = edge_line(pts[:, :2])
            if edge is None: continue
            
            # Identify the slot by looking for the largest gap in the sorted positions along the edge
            gap_idx, gap_width, gap_mid = largest_gap(edge['u'])
            
            board_data.append({
                'centroid': centroid,
                'height': height,
                'axis': edge['axis'],
                'slot_mid': edge['mid'], # Center of the board length
                'gap_width': gap_width,
                'points': pts
            })
            
        if len(board_data) < 2:
            r.log("perception_fail", num_boards=len(board_data))
            continue
            
        # Distinguish A and B: Board A has a visible gap (slot) on its top edge.
        # Board B's top edge is solid.
        # Sort by gap width to find A.
        sorted_boards = sorted(board_data, key=lambda x: x['gap_width'], reverse=True)
        board_a = sorted_boards[0]
        board_b = sorted_boards[1]
        
        if board_a['gap_width'] < 0.005:
            r.log("perception_fail", msg="No significant slot found on top edge of any board")
            continue
            
        # Board A parameters
        # Slot center is the middle of the board length (mid) at its height.
        S_A = np.r_[board_a['slot_mid'], board_a['height']] 
        v_A = board_a['axis']
        az_A = np.arctan2(v_A[1], v_A[0])
        
        # Board B parameters
        C_B = board_b['centroid']
        H_B = board_b['height']
        v_B = board_b['axis']
        az_B = np.arctan2(v_B[1], v_B[0])
        
        # 2. Pick Board B
        # Grasp B at its top edge. Closing axis (gripper x) must be perpendicular to B's length axis.
        az_grasp = az_B + np.pi/2
        cv_grasp = np.array([np.cos(az_grasp), np.sin(az_grasp)])
        
        # TCP is at the center of the inner face of the fixed pad.
        # Position TCP slightly offset from centroid so it closes centered on the board thickness.
        at = np.r_[C_B - cv_grasp * (BOARD_THICKNESS/2 + 0.004), H_B]
        closed_at = at + np.r_[cv_grasp * (BOARD_THICKNESS/2 + 0.004), 0]
        
        # Check reach for pre-grasp and grasp position
        q_pre_pos = at + np.array([0, 0, 0.05])
        ok1, q_pre = r.reach(q_pre_pos, topdown_R(az_grasp), r.seed(at))
        ok2, q_grasp = r.reach(at, topdown_R(az_grasp), q_pre)
        
        if not (ok1 and ok2):
            r.log("unreachable", msg="Board B grasp points")
            return 'unreachable'
            
        # r.grasp lifts the object by 15mm by default, which clears the 8mm holder walls.
        g = r.grasp(q_pre, at, closed_at, topdown_R(az_grasp), 
                    BOARD_THICKNESS, GRIP_GAP_OPEN)
        
        if not g.held:
            r.log("grasp_miss", attempt=attempt)
            r.back_off(g, set_down=0.002)
            continue
            
        # 3. Assemble B onto A
        # Goal: B perpendicular to A.
        # B's axis = v_A_perp. Gripper closing axis = B's axis_perp = v_A.
        az_assemble = az_A
        R_assemble = topdown_R(az_assemble)
        
        # Alignment: we want the TCP (top edge of B) to be directly above A's slot.
        target_xy = S_A[:2]
        z_from = H_B + 0.05  # Start 5cm above the seated height
        z_to = H_B           # Seated height for TCP (which is at top edge of B)
        
        # Check if alignment pose is reachable
        ok_align, q_align = r.reach(np.r_[target_xy, z_from], R_assemble, r.q)
        if not ok_align:
            r.log("unreachable", msg="Assembly alignment pose")
            r.release(R_assemble, GRIP_GAP_OPEN)
            return 'unreachable'
        
        r.move_joints(q_align, 1.5)
        
        # Use compliant insertion to engage slots.
        # Search axis is along Board A's length to handle small XY misalignments.
        search_axis = np.array([np.cos(az_A), np.sin(az_A), 0])
        
        # r.insert will attempt to lower B into A's slot, shifting along search_axis if it hits a ledge.
        # h_fn = lambda u: u provides a linear descent profile.
        res = r.insert(target_xy, z_from, z_to, 3.0, R_assemble, 
                      lambda u: u, search_axis=search_axis)
        
        # res[1] is the last position reached.
        seated_pos = res[1]
        if seated_pos[2] > z_to + 0.015:
            r.log("jammed", height=seated_pos[2])
            # If jammed, try to release and retry the loop
            r.release(R_assemble, GRIP_GAP_OPEN)
            continue

        # Task complete: relax the arm before releasing to avoid shoving the boards.
        r.relax(R_assemble)
        r.release(R_assemble, GRIP_GAP_OPEN)
        r.home()
        return None
        
    return 'grasp_miss'
