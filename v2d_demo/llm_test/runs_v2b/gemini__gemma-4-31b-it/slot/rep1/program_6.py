import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Slot assembly of two flat boards.
    Board A is fixed upright, slot opening at the top.
    Board B stands upright in a holder, slot opening at the bottom.
    Goal: Pick B, align its bottom slot with A's top slot, and slide it down.
    """
    
    # Fixed board thickness (per task description)
    BOARD_THICKNESS = 0.007

    with step(r, 'perception') as s:
        rgb, P = r.look()
        boards = find_boards(P)
        if len(boards) < 2:
            return s.fail('perception', n_boards=len(boards))
        
        # Board A's slot opens at its top edge, so find_boards detects it as a 'slot'.
        # Board B's slot opens at the bottom, so its top edge is solid (slot is None).
        A_board = None
        B_board = None
        for b in boards:
            if b['slot'] is not None:
                A_board = b
            else:
                B_board = b
        
        # Fallback if slot detection is ambiguous
        if A_board is None or B_board is None:
            # Usually, one board has a slot and the other doesn't.
            # If both or neither are detected, we use the distance/size if available.
            A_board = boards[0] if (boards[0]['slot'] is not None) else boards[1]
            B_board = boards[1] if (boards[0]['slot'] is not None) else boards[0]
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # Target for Board B's reference point (bottom center) is Board A's center on the table.
    A_center_xy = np.array(A_board['center'])
    A_target = np.r_[A_center_xy, 0.0]
    A_axis = np.array(A_board['axis'])

    # The target world azimuth for Board B is perpendicular to Board A's axis.
    # We use the direction [-A_axis[1], A_axis[0]] as the target orientation.
    B_axis_final = np.array([-A_axis[1], A_axis[0]])
    target_az_B = np.arctan2(B_axis_final[1], B_axis_final[0])

    # Approach position for the final descent: B's bottom just above A's top.
    approach_p = A_target + np.array([0, 0, A_board['top'] + 0.03])

    def find_b_grasp(attempt):
        # Re-look to ensure accuracy on retries and update B's current pose.
        rgb, P = r.look()
        objs = find_boards(P)
        
        B_curr = None
        min_d = 1.0
        for b in objs:
            d = np.linalg.norm(np.array(b['center']) - np.array(B_board['center']))
            if d < min_d:
                min_d = d
                B_curr = b
        
        if B_curr is None:
            return 'perception'
        
        # Current world azimuth of Board B's long axis.
        actual_az_B = np.arctan2(B_curr['axis'][1], B_curr['axis'][0])
        # The rotation needed to reach target_az_B relative to how it is gripped.
        turn = target_az_B - actual_az_B
        
        # Grasp across the thickness. The closing axis is the board's normal.
        b_normal_az = np.arctan2(B_curr['normal'][1], B_curr['normal'][0])
        
        return plan_grasp(
            r, 
            center=B_curr['center'], 
            width=BOARD_THICKNESS, 
            top=B_curr['top'], 
            ref=np.r_[B_curr['center'], 0.0], 
            az=[b_normal_az, b_normal_az + np.pi], 
            later=[pose(approach_p, turn=turn)], 
            flip=(attempt % 2 == 1),
            info={'turn': turn} # Store the calculated turn in the plan info
        )

    with step(r, 'pick_b') as s:
        # Lift B high enough to clear the 8mm holder walls.
        held, why = pick(r, find_b_grasp, retries=2, lift=0.05, set_down=0.002)
        if held is None:
            return s.fail(why)
        
        # Retrieve the turn calculated during the final successful grasp planning.
        turn_angle = held.plan.info['turn']

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot and align it.
        carry(r, held, approach_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # Search axis is A's width axis (normal to its long axis), 
        # which is the direction along which the slot gap is aligned.
        A_normal = np.array([-A_axis[1], A_axis[0]])
        
        # Compliant=True allows the lead-in (3mm at 45°) to center the board.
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
        # relax=True prevents pushing the board if it seated slightly high.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Verify B is at the target location.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_center_xy, top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None

