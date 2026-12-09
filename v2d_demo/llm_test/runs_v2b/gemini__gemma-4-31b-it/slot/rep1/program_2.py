import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Slot assembly of two flat boards.
    Board A is fixed upright, slot opening at the top.
    Board B stands upright in a holder, slot opening at the bottom.
    Goal: Pick B, align its bottom slot with A's top slot, and slide it down.
    """
    
    # Fixed board thickness
    BOARD_THICKNESS = 0.007

    with step(r, 'perception') as s:
        rgb, P = r.look()
        boards = find_boards(P)
        if len(boards) < 2:
            return s.fail('perception', n_boards=len(boards))
        
        # Board A's slot opens at its top edge, so it is detected as a 'slot' by find_boards.
        # Board B's slot opens at the bottom edge, so the top edge is solid.
        A_board = None
        B_board = None
        for b in boards:
            if b['slot'] is not None:
                A_board = b
            else:
                B_board = b
        
        if A_board is None or B_board is None:
            # Fallback: use the two largest boards found
            A_board, B_board = boards[0], boards[1]
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # Reference point for Board B: the center of its bottom edge.
    # Target for Board B: its reference point should end up at A's center on the table.
    B_ref_initial = np.r_[B_board['center'], 0.0]
    A_target = np.r_[A_board['center'], 0.0]

    def find_b_grasp(attempt):
        # Look again on retries
        rgb, P = r.look()
        objs = find_boards(P)
        
        # Find the board that is most likely B (the one without the slot, or nearest to original B)
        B_curr = None
        for b in objs:
            if b['slot'] is None:
                B_curr = b
                break
        if B_curr is None:
            min_d = 1.0
            for b in objs:
                d = np.linalg.norm(np.array(b['center']) - np.array(B_board['center']))
                if d < min_d:
                    min_d = d
                    B_curr = b
        
        if B_curr is None:
            return 'perception'
        
        # Grasp Board B's top edge center. 
        # The width to grasp is the board thickness.
        # Reference point is the bottom center of the board.
        return plan_grasp(
            r, 
            center=B_curr['center'], 
            width=BOARD_THICKNESS, 
            top=B_curr['top'], 
            ref=np.r_[B_curr['center'], 0.0], 
            later=[pose(A_target)], 
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick_b') as s:
        # Lift is necessary to clear the 8mm holder walls.
        held, why = pick(r, find_b_grasp, retries=2, lift=0.03, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Alignment:
    # Board B's long axis when gripped is perpendicular to the gripper closing axis (az).
    # B_axis_at_grasp = [cos(az + pi/2), sin(az + pi/2)]
    # We want B's long axis to align with A's normal vector.
    az_grasp = held.plan.az
    B_axis_at_grasp_angle = az_grasp + np.pi/2
    
    A_normal = np.array(A_board['normal'])
    A_normal_angle = np.arctan2(A_normal[1], A_normal[0])
    
    # turn is the angle to rotate B relative to its gripped orientation.
    turn_angle = A_normal_angle - B_axis_at_grasp_angle

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot. 
        # Clearance height is board top + 2cm.
        approach_p = A_target + np.array([0, 0, A_board['top'] + 0.02])
        
        # Move and rotate to align B perpendicular to A.
        carry(r, held, approach_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # Use compliant=True to let the 45-deg lead-in guide B.
        # search_axis allows small shifts if it hits a shoulder.
        res = lower(
            r, 
            held, 
            A_target + np.array([0, 0, 0.001]), 
            turn=turn_angle, 
            speed=0.02, 
            compliant=True, 
            search_axis=A_normal
        )
        
        # 3. Release B.
        # relax=True prevents pushing the board into the table if it's slightly tight.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Check if an object is at A's center.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_board['center'], top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None
