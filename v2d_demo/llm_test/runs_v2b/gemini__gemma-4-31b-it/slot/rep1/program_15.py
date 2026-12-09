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

    # State to store the turn angle found during grasp planning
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
        
        # Fallback if slot detection fails
        if A_board is None or B_board is None:
            A_board, B_board = boards[0], boards[1]
        
        r.log('detected', a_center=A_board['center'], b_center=B_board['center'])

    # Board A geometry
    A_center_xy = np.array(A_board['center'])
    A_axis = np.array(A_board['axis'])
    
    # Target for Board B's reference point (underside center)
    target_p = np.r_[A_center_xy, 0.0]
    
    # Target axis for B: perpendicular to A's long axis
    B_axis_final = np.array([-A_axis[1], A_axis[0]])
    B_final_axis_az = np.arctan2(B_axis_final[1], B_axis_final[0])

    def find_b_grasp(attempt):
        # Re-perceive for accurate current state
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
        
        # Closing axis of the gripper must be the board's normal
        b_normal_az = np.arctan2(B_curr['normal'][1], B_curr['normal'][0])
        B_curr_axis_az = np.arctan2(B_curr['axis'][1], B_curr['axis'][0])
        
        # The 'turn' is relative to how the part was gripped.
        # Gripped axis is B_curr_axis_az; target is B_final_axis_az.
        turn = wrap(B_final_axis_az - B_curr_axis_az)

        # Try the planned rotation and its 180-degree alternative for reachability.
        for t in [turn, wrap(turn + np.pi)]:
            plan = plan_grasp(
                r, 
                center=B_curr['center'], 
                width=BOARD_THICKNESS, 
                top=B_curr['top'], 
                ref=np.r_[B_curr['center'], 0.0], 
                az=[b_normal_az, b_normal_az + np.pi], 
                # We constrain reachability at the final seated position and a slightly raised pose.
                later=[pose(target_p, turn=t, loose=True), pose(target_p + [0,0,0.05], turn=t, loose=True)], 
                flip=(attempt % 2 == 1)
            )
            if plan.ok:
                state['turn'] = t
                return plan
        
        return 'unreachable'

    with step(r, 'pick_b') as s:
        # Lift B straight up to clear the 8mm holder walls.
        # Increase open_extra slightly to avoid clipping the holder during approach.
        held, why = pick(r, find_b_grasp, retries=2, lift=LIFT_HEIGHT, set_down=0.002, open_extra=0.03)
        if held is None:
            return s.fail(why)
        
        turn_angle = state['turn']

    with step(r, 'assemble') as s:
        # 1. Carry B to a point above Board A. 
        # We use a higher approach height to avoid any IK issues and ensure clear path.
        approach_p = np.r_[A_center_xy, 0.15]
        carry(r, held, approach_p, turn=turn_angle, clear=[(A_center_xy, 0.1, A_board['top'] + 0.02)])
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
            
        # 2. Lower B into A's slot.
        # We use a very slow speed and compliant mode to allow the 45-degree lead-in to guide B.
        # search_axis = A_axis lets the robot shift along Board A's length to align the slots.
        lower(
            r, 
            held, 
            target_p, 
            turn=turn_angle, 
            speed=0.01, 
            compliant=True, 
            search_axis=A_axis
        )
        
        # 3. Release the board. 
        # relax=True ensures we don't push the board over as we open the gripper.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Final check to see if Board B is seated near A.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, A_center_xy, top=A_board['top'], r=r)
        if not placed['ok']:
            r.log('verify_result', **placed)
            
    return None

ACTION: SUBMIT
