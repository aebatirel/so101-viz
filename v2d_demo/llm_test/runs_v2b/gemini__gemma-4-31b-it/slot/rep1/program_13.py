import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Slot assembly of two flat boards.
    Board A is fixed upright, slot opening at the top.
    Board B stands upright in a holder, slot opening at the bottom.
    Goal: Pick B, turn it across board A, and lower it onto A so that both slots fully engage.
    """
    
    # Fixed board thickness (per task description)
    BOARD_THICKNESS = 0.007
    # The holder walls are 8mm high; we must lift B straight up to clear them.
    LIFT_HEIGHT = 0.06

    # Store the determined turn angle to keep it consistent across retries
    state = {'turn': 0.0}

    with step(r, 'perception') as s:
        rgb, P = r.look()
        boards = find_boards(P)
        if len(boards) < 2:
            return s.fail('perception', n_boards=len(boards))
        
        # Board A's slot opens at the top edge (detected as 'slot').
        # Board B's slot opens at the bottom, so its top edge is solid.
        A_board = None
        B_board = None
        for b in boards:
            if b.get('slot') is not None:
                A_board = b
            else:
                B_board = b
        
        # If distinction is ambiguous, use distance or simple index
        if A_board is None or B_board is None:
            A_board, B_board = boards[0], boards[1]
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # Board A coordinates and axis
    A_center_xy = np.array(A_board['center'])
    A_axis = np.array(A_board['axis'])
    
    # Target for Board B's reference point (underside center)
    target_p = np.r_[A_center_xy, 0.0]
    
    # Approach and Pre-insertion points.
    # We use slightly higher heights to avoid IK issues and collisions during the transition.
    approach_p = np.r_[A_center_xy, 0.10]
    pre_insert_p = np.r_[A_center_xy, 0.05]

    # B's long axis must be perpendicular to A's long axis.
    B_axis_final_1 = np.array([-A_axis[1], A_axis[0]])
    B_axis_final_2 = np.array([A_axis[1], -A_axis[0]])

    def find_b_grasp(attempt):
        # Refresh board positions to handle potential shifts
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
        
        # The closing axis of the gripper should be the normal to the board
        b_normal_az = np.arctan2(B_curr['normal'][1], B_curr['normal'][0])
        
        # current axis of B to calculate required rotation
        b_axis_curr = np.array(B_curr['axis'])
        curr_az = np.arctan2(b_axis_curr[1], b_axis_curr[0])
        turn1 = wrap(np.arctan2(B_axis_final_1[1], B_axis_final_1[0]) - curr_az)
        turn2 = wrap(np.arctan2(B_axis_final_2[1], B_axis_final_2[0]) - curr_az)

        # Try planning the grasp for both possible perpendicular orientations.
        for turn in [turn1, turn2]:
            # Check reachability at the approach point and the target point.
            # Using loose=True to increase the probability of finding a valid IK solution.
            plan = plan_grasp(
                r, 
                center=B_curr['center'], 
                width=BOARD_THICKNESS, 
                top=B_curr['top'], 
                ref=np.r_[B_curr['center'], 0.0], 
                az=[b_normal_az, b_normal_az + np.pi], 
                later=[pose(approach_p, turn=turn, loose=True), pose(pre_insert_p, turn=turn, loose=True), pose(target_p, turn=turn, loose=True)], 
                flip=(attempt % 2 == 1)
            )
            if plan.ok:
                state['turn'] = turn
                return plan
        
        return 'unreachable'

    with step(r, 'pick_b') as s:
        # Lift B straight up to clear the holder walls (8mm)
        held, why = pick(r, find_b_grasp, retries=2, lift=LIFT_HEIGHT, set_down=0.002)
        if held is None:
            return s.fail(why)
        
        turn_angle = state['turn']

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot.
        # Carry ensures we clear any fixtures around Board A.
        carry(r, held, approach_p, turn=turn_angle, clear=[(A_center_xy, 0.1, A_board['top'] + 0.02)])
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Descend to the pre-insertion point using a straight line.
        # This separates the movement across from the compliant insertion.
        move_object(r, held, pre_insert_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')

        # 3. Lower B into A's slot.
        # compliant=True allows the lead-in to guide B.
        # search_axis=A_axis allows the arm to nudge along A's length to find the slot center.
        lower(
            r, 
            held, 
            target_p, 
            turn=turn_angle, 
            speed=0.01, 
            compliant=True, 
            search_axis=A_axis
        )
        
        # 4. Release and home.
        # relax=True avoids pushing the board and causing it to tip after release.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Final visual check to ensure Board B is present at the target location.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_center_xy, top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None

