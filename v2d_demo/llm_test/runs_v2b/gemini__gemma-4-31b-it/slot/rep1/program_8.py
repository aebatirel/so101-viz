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
            if len(boards) >= 2:
                # Heuristic: A is usually the one closer to the base axis (though not always)
                # For now, just pick based on the slot attribute if possible.
                A_board = boards[0] if (boards[0].get('slot') is not None) else boards[1]
                B_board = boards[1] if (boards[0].get('slot') is not None) else boards[0]
            else:
                return s.fail('perception', msg='too few boards')
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # Board A coordinates
    A_center_xy = np.array(A_board['center'])
    A_target = np.r_[A_center_xy, 0.0]
    A_axis = np.array(A_board['axis'])

    # Target world azimuth for Board B's long axis is perpendicular to Board A's axis.
    B_axis_final = np.array([-A_axis[1], A_axis[0]])
    target_az_B = np.arctan2(B_axis_final[1], B_axis_final[0])

    # Higher approach position to avoid collision during alignment.
    # Human aligns at ~16cm above seat. A's top is ~4cm.
    approach_p = A_target + np.array([0, 0, A_board['top'] + 0.12])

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
        # The rotation needed to reach target_az_B relative to its current orientation.
        state['turn'] = target_az_B - actual_az_B
        
        # Grasp across the thickness. The closing axis is the board's normal.
        b_normal_az = np.arctan2(B_curr['normal'][1], B_curr['normal'][0])
        
        # Use later=... to ensure reachability at the target and approach poses.
        return plan_grasp(
            r, 
            center=B_curr['center'], 
            width=BOARD_THICKNESS, 
            top=B_curr['top'], 
            ref=np.r_[B_curr['center'], 0.0], 
            az=[b_normal_az, b_normal_az + np.pi], 
            later=[pose(approach_p, turn=state['turn']), pose(A_target, turn=state['turn'])], 
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick_b') as s:
        # Lift B high enough to clear the 8mm holder walls.
        held, why = pick(r, find_b_grasp, retries=2, lift=0.06, set_down=0.002)
        if held is None:
            return s.fail(why)
        
        # The final turn is stored in the state dict from the last call to find_b_grasp.
        turn_angle = state['turn']

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot and align it.
        carry(r, held, approach_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # Lower slightly above table (0.001m) to ensure seat.
        # search_axis is A_axis because the slot's clearance is along that line.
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
        # relax=True is critical to avoid pushing the part or causing jams upon release.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Final look to verify placement.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_center_xy, top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None

