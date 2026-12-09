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
        
        # If slots aren't clearly distinguished, try to use the order or center.
        if A_board is None or B_board is None:
            # Fallback: the one with the slot is A, otherwise just pick first/second.
            A_board = boards[0] if (boards[0]['slot'] is not None) else boards[1]
            B_board = boards[1] if (boards[0]['slot'] is not None) else boards[0]
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # The reference point for Board B is the center of its bottom edge.
    # Target for reference point is the center of Board A on the table.
    A_target = np.r_[A_board['center'], 0.0]

    def find_b_grasp(attempt):
        # Re-look to ensure accuracy on retries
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
        
        # Board B's normal is the best closing axis for a stable grasp.
        b_normal_az = np.arctan2(B_curr['normal'][1], B_curr['normal'][0])
        
        # Calculate the turn needed for final assembly to check reachability.
        # We want B's long axis to be perpendicular to A's long axis.
        A_axis = np.array(A_board['axis'])
        B_axis = np.array(B_curr['axis'])
        A_normal_angle = np.arctan2(-A_axis[0], A_axis[1]) # Perpendicular to A's long axis
        B_axis_angle = np.arctan2(B_axis[1], B_axis[0])
        turn_angle = A_normal_angle - B_axis_angle
        
        return plan_grasp(
            r, 
            center=B_curr['center'], 
            width=BOARD_THICKNESS, 
            top=B_curr['top'], 
            ref=np.r_[B_curr['center'], 0.0], 
            az=[b_normal_az], 
            later=[pose(A_target, turn=turn_angle)], 
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick_b') as s:
        # Lift B high enough to clear the 8mm holder walls.
        held, why = pick(r, find_b_grasp, retries=2, lift=0.04, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Calculate final assembly orientation based on detected board axes.
    # The turn is relative to the board's orientation when it was grasped.
    A_axis = np.array(A_board['axis'])
    B_axis = np.array(B_board['axis'])
    # Target axis for B is perpendicular to A's axis.
    target_B_axis_angle = np.arctan2(-A_axis[0], A_axis[1])
    current_B_axis_angle = np.arctan2(B_axis[1], B_axis[0])
    turn_angle = target_B_axis_angle - current_B_axis_angle

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot with a safety clearance.
        approach_p = A_target + np.array([0, 0, A_board['top'] + 0.04])
        
        # Carry to approach position and rotate to alignment.
        carry(r, held, approach_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # Using compliant=True and search_axis allows the lead-in to guide the board.
        # Search axis is the normal of Board A, which is the direction of the slot gap.
        A_normal = np.array([-A_axis[1], A_axis[0]])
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
        # relax=True stops the gripper from pushing the board if it's tight.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Confirm Board B is present at the target location.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_board['center'], top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None

