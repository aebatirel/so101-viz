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
        
        # Board A's slot opens at its top edge, so it's detected as a 'slot' by find_boards.
        # Board B's slot opens at the bottom edge, so its top edge is solid.
        A_board = None
        B_board = None
        for b in boards:
            if b['slot'] is not None:
                A_board = b
            else:
                B_board = b
        
        # Robustness: if slots aren't clearly distinguished, use the order from find_boards
        if A_board is None or B_board is None:
            A_board, B_board = boards[0], boards[1]
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # The reference point for Board B is the center of its bottom edge.
    # The target is for Board B's reference point to end up at A's center on the table.
    A_target = np.r_[A_board['center'], 0.0]

    def find_b_grasp(attempt):
        # Re-look for Board B to handle movement during retries
        rgb, P = r.look()
        objs = find_boards(P)
        
        # Identify Board B as the one nearest to the original B position
        B_curr = None
        min_d = 1.0
        for b in objs:
            d = np.linalg.norm(np.array(b['center']) - np.array(B_board['center']))
            if d < min_d:
                min_d = d
                B_curr = b
        
        if B_curr is None:
            return 'perception'
        
        # Stable Grasp: Use the board's normal as the closing axis (az).
        # This ensures we grasp the thickness of the board, which is the most stable way.
        b_normal = B_curr['normal']
        b_normal_az = np.arctan2(b_normal[1], b_normal[0])
        
        # The width to grasp is the board thickness.
        # Reference point is the bottom center of the board.
        # later: ensure the grasp is reachable for the final placement.
        return plan_grasp(
            r, 
            center=B_curr['center'], 
            width=BOARD_THICKNESS, 
            top=B_curr['top'], 
            ref=np.r_[B_curr['center'], 0.0], 
            az=[b_normal_az], 
            later=[pose(A_target)], 
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick_b') as s:
        # Increased lift to ensure we clear the 8mm holder walls safely.
        held, why = pick(r, find_b_grasp, retries=2, lift=0.04, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Alignment Geometry:
    # The closing axis 'az' is Board B's normal (perpendicular to the face).
    # The long axis of Board B is therefore at az + pi/2.
    # We want Board B's long axis to be perpendicular to Board A's long axis.
    # A's long axis is A_board['axis']. The direction perpendicular to that is A_board['normal'].
    # So we want B_axis = A_normal.
    
    az_grasp = held.plan.az
    B_axis_at_grasp_angle = az_grasp + np.pi/2
    
    A_normal = np.array(A_board['normal'])
    A_normal_angle = np.arctan2(A_normal[1], A_normal[0])
    
    # turn is the angle to rotate B relative to its gripped orientation.
    turn_angle = A_normal_angle - B_axis_at_grasp_angle

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot.
        # Use a height that clears the board top significantly.
        approach_p = A_target + np.array([0, 0, A_board['top'] + 0.05])
        
        # Carry to approach position and align orientation.
        carry(r, held, approach_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # Use compliant=True to allow the lead-in (chamfer) to center the board.
        # search_axis is A_normal to handle slight horizontal misalignments.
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
        # relax=True ensures we don't leave the board under tension if it's tight.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Check if an object is present at A's center.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_board['center'], top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None

