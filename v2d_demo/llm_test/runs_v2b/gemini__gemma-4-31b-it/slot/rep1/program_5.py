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
            A_board = boards[0] if (boards[0]['slot'] is not None) else boards[1]
            B_board = boards[1] if (boards[0]['slot'] is not None) else boards[0]
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # The reference point for Board B is the center of its bottom edge.
    # Target for reference point is the center of Board A on the table.
    A_center_xy = np.array(A_board['center'])
    A_target = np.r_[A_center_xy, 0.0]

    # Calculate target rotation for Board B.
    # B's axis should be perpendicular to A's axis.
    A_axis = np.array(A_board['axis'])
    B_axis_initial = np.array(B_board['axis'])
    # Perpendicular vector to A's axis
    B_axis_final = np.array([-A_axis[1], A_axis[0]])
    
    angle_B_init = np.arctan2(B_axis_initial[1], B_axis_initial[0])
    angle_B_final = np.arctan2(B_axis_final[1], B_axis_final[0])
    turn_angle = angle_B_final - angle_B_init

    # Approach position for the final descent: B's bottom just above A's top.
    approach_p = A_target + np.array([0, 0, A_board['top'] + 0.03])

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
        
        # Grasp the thickness of Board B. The closing axis must be parallel to the board's normal.
        b_normal_az = np.arctan2(B_curr['normal'][1], B_curr['normal'][0])
        
        # To increase reachability, allow both sides of the board as candidates for the closing axis.
        # plan_grasp will check reachability for the pick and the later poses.
        return plan_grasp(
            r, 
            center=B_curr['center'], 
            width=BOARD_THICKNESS, 
            top=B_curr['top'], 
            ref=np.r_[B_curr['center'], 0.0], 
            az=[b_normal_az, b_normal_az + np.pi], 
            later=[pose(approach_p, turn=turn_angle)], 
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick_b') as s:
        # Lift B high enough to clear the 8mm holder walls.
        held, why = pick(r, find_b_grasp, retries=2, lift=0.05, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'assemble') as s:
        # 1. Move B above A's slot with safety clearance and align it.
        # Carry performs: lift -> across -> down.
        carry(r, held, approach_p, turn=turn_angle)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # Compliant=True allows the lead-in to center the board.
        # Search axis is A's normal (the direction of the slot's gap).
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
        # relax=True stops the gripper from pushing the board if it's a tight fit.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Verify B is at the target location.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_center_xy, top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None
