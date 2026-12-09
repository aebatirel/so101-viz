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

    # Store rotation info to persist across pick retries
    state = {'turn': 0.0}

    with step(r, 'perception') as s:
        rgb, P = r.look()
        boards = find_boards(P)
        if len(boards) < 2:
            return s.fail('perception', n_boards=len(boards))
        
        # Board A's slot opens at its top edge, detected as a 'slot' by find_boards.
        # Board B's slot opens at the bottom, so its top edge is solid.
        A_board = None
        B_board = None
        for b in boards:
            if b.get('slot') is not None:
                A_board = b
            else:
                B_board = b
        
        # Fallback if slot detection is ambiguous
        if A_board is None or B_board is None:
            if len(boards) >= 2:
                # Heuristic: Slot detection is generally reliable; fallback to first two
                A_board = boards[0]
                B_board = boards[1]
            else:
                return s.fail('perception', msg='too few boards')
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # Board A coordinates
    A_center_xy = np.array(A_board['center'])
    A_target = np.r_[A_center_xy, 0.0]
    A_axis = np.array(A_board['axis'])

    # Target world azimuth for Board B's long axis is perpendicular to Board A's axis.
    # Two options: perpendicular left or right.
    B_axis_final_1 = np.array([-A_axis[1], A_axis[0]])
    B_axis_final_2 = np.array([A_axis[1], -A_axis[0]])

    # Approach position above A's slot.
    # A's top is ~4cm. 5-6cm clearance above the top is usually sufficient.
    approach_p = A_target + np.array([0, 0, A_board['top'] + 0.06])

    def find_b_grasp(attempt):
        # Re-look to update B's current pose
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
        
        # Current world axis of Board B's long axis.
        b_axis_curr = np.array(B_curr['axis'])
        b_normal_az = np.arctan2(B_curr['normal'][1], B_curr['normal'][0])
        
        # Calculate turn for both possible perpendicular final orientations.
        # turn = angle from current axis to final axis.
        turn1 = np.arctan2(B_axis_final_1[1], B_axis_final_1[0]) - np.arctan2(b_axis_curr[1], b_axis_curr[0])
        turn2 = np.arctan2(B_axis_final_2[1], B_axis_final_2[0]) - np.arctan2(b_axis_curr[1], b_axis_curr[0])

        # Try to plan the grasp. We check reachability for the final target and the approach point.
        # We try both turns to see which is more reachable.
        for turn in [turn1, turn2]:
            plan = plan_grasp(
                r, 
                center=B_curr['center'], 
                width=BOARD_THICKNESS, 
                top=B_curr['top'], 
                ref=np.r_[B_curr['center'], 0.0], 
                az=[b_normal_az, b_normal_az + np.pi], 
                later=[pose(approach_p, turn=turn, loose=True), pose(A_target, turn=turn, loose=True)], 
                flip=(attempt % 2 == 1)
            )
            if plan.ok:
                state['turn'] = turn
                return plan
        
        return 'unreachable'

    with step(r, 'pick_b') as s:
        # Lift B high enough to clear the 8mm holder walls.
        held, why = pick(r, find_b_grasp, retries=2, lift=0.06, set_down=0.002)
        if held is None:
            return s.fail(why)
        
        turn_angle = state['turn']

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot and align it.
        carry(r, held, approach_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # search_axis=A_axis allows the robot to nudge along the axis of A if it catches on a corner.
        # compliant=True lets the lead-in guide the board.
        res = lower(
            r, 
            held, 
            A_target + np.array([0, 0, 0.001]), 
            turn=turn_angle, 
            speed=0.015, 
            compliant=True, 
            search_axis=A_axis
        )
        
        # 3. Release B.
        # relax=True ensures we aren't applying force when letting go, reducing the risk of tipping B.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Verify result via sensors
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_center_xy, top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None

