import numpy as np
import math
from actions import *

def run(r, sk, **options):
    """
    Task: Slot assembly of two boards A and B.
    Board A is fixed upright in a fixture.
    Board B is upright in a holder.
    Pick B, align it perpendicular to A, and slide them together.
    """
    
    # Constants based on task description
    BOARD_THICKNESS = 0.007
    SLOT_WIDTH = 0.009
    GRIP_GAP_OPEN = 0.026
    
    for attempt in range(3):
        r.home()
        rgb, P = r.look()
        
        # 1. Perception: Find boards A and B
        # Boards are thin straight objects. Use clusters and edge_line.
        cls = clusters(P, cell=0.004, min_pts=80)
        if len(cls) < 2:
            r.log("perception_fail", num_clusters=len(cls))
            continue
            
        board_data = []
        for c_pts in cls:
            # Find the top face of the object
            face = top_face(c_pts)
            if face is None: continue
            
            pts, centroid, height = face
            # Get a straight edge from the top face
            edge = edge_line(pts)
            if edge is None: continue
            
            # Identify the slot: look for the largest gap in the edge points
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
            
        # Distinguish A and B: A has a visible slot (gap) on its top edge.
        # Board A's slot is 9mm wide. Board B's top edge is solid.
        board_a = None
        board_b = None
        
        # Sort by gap width to find A
        sorted_boards = sorted(board_data, key=lambda x: x['gap_width'], reverse=True)
        if sorted_boards[0]['gap_width'] > 0.005:
            board_a = sorted_boards[0]
            board_b = sorted_boards[1]
        else:
            r.log("perception_fail", msg="could not find slot on board A")
            continue
            
        # Board A parameters
        S_A = np.r_[board_a['slot_mid'], board_a['height']] # Slot center at top
        v_A = board_a['axis']
        az_A = np.arctan2(v_A[1], v_A[0])
        
        # Board B parameters
        C_B = board_b['centroid']
        H_B = board_b['height']
        v_B = board_b['axis']
        az_B = np.arctan2(v_B[1], v_B[0])
        
        # 2. Pick Board B
        # Grasp B at its top edge, closing axis perpendicular to board axis
        az_grasp = az_B + np.pi/2
        cv_grasp = np.array([np.cos(az_grasp), np.sin(az_grasp)])
        
        # Gripper target: center on Board B's top edge
        # Fixed pad starts outside and closes towards center
        at = np.r_[C_B - cv_grasp * 0.005, H_B]
        closed_at = at + np.r_[cv_grasp * 0.005, 0]
        
        # Define pre-grasp for reach check
        q_pre_pos = at + np.array([0, 0, 0.05])
        ok1, q_pre = r.reach(q_pre_pos, topdown_R(az_grasp), r.seed(at))
        if not ok1:
            r.log("unreachable", msg="B pre-grasp")
            return 'unreachable'
            
        g = r.grasp(q_pre, at, closed_at, topdown_R(az_grasp), 
                    BOARD_THICKNESS, GRIP_GAP_OPEN)
        
        if not g.held:
            r.log("grasp_miss", attempt=attempt)
            r.back_off(g, set_down=0.002)
            continue
            
        # 3. Assemble B onto A
        # We want Board B's axis to be perpendicular to A's axis.
        # If B's axis is az_A + pi/2, the gripper closing axis (which is B_axis + pi/2) 
        # must be (az_A + pi/2) + pi/2 = az_A + pi (same as az_A for symmetry).
        az_assemble = az_A
        R_assemble = topdown_R(az_assemble)
        
        # Move to alignment position above A's slot
        # TCP is at the top edge of B, so when seated, TCP height is H_B.
        z_from = H_B + 0.05
        z_to = H_B
        
        # Align TCP center with A's slot center
        target_xy = S_A[:2]
        
        # Use compliant insertion to engage the slots
        # Search along A's axis to help find the 9mm gap if offset
        search_axis = np.array([np.cos(az_A), np.sin(az_A), 0])
        
        # Move to pre-insert position
        ok_align, q_align = r.reach(np.r_[target_xy, z_from], R_assemble, r.q)
        if not ok_align:
            r.log("unreachable", msg="assembly align")
            r.release(R_assemble, GRIP_GAP_OPEN)
            return 'unreachable'
        
        r.move_joints(q_align, 1.5)
        
        # Perform insertion
        # h_fn is linear descent
        res = r.insert(target_xy, z_from, z_to, 3.0, R_assemble, 
                      lambda u: u, search_axis=search_axis)
        
        # Check if seated (last position should be near z_to)
        seated_pos = res[1]
        if seated_pos[2] > z_to + 0.01:
            r.log("jammed", height=seated_pos[2])
            # Try to recover by lifting and retrying the assembly if needed
            # but for this task, we'll return a label or try the loop
            r.release(R_assemble, GRIP_GAP_OPEN)
            continue

        # Task complete
        r.relax(R_assemble)
        r.release(R_assemble, GRIP_GAP_OPEN)
        r.home()
        return None
        
    return 'grasp_miss'

