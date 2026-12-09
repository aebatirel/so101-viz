import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Pick up a mug and place it in a basket with the handle pointing in the +x direction.
    
    Mug: Radius 19-26mm, Height 55-70mm.
    Basket: Center (0.02, 0.185), Inside 12x12cm, Wall 3cm, Floor 4mm.
    Handle: Mid-height, extends 23-29mm beyond wall.
    """
    
    # Constants for the basket
    BASKET_CENTER = np.array([0.02, 0.185])
    BASKET_FLOOR_Z = 0.004
    BASKET_WALL_H = 0.03
    TARGET_POS = np.r_[BASKET_CENTER, BASKET_FLOOR_Z]

    with step(r, 'perception') as s:
        rgb, P = r.look()
        objs = objects(P)
        if len(objs) < 1:
            return s.fail('perception', n_objects=len(objs))
        
        # Identify mug and basket.
        # The basket is fixed at a known location.
        basket = nearest(objs, BASKET_CENTER)
        mug = None
        for o in objs:
            if o is not basket:
                mug = o
                break
        
        if mug is None:
            return s.fail('perception', message="Mug not found")
        
        # Determine handle direction.
        # The 'axis' of the object provided by objects(P) is the principal axis of the points.
        # For a mug with a handle, this axis typically points from the center toward the handle.
        axis = np.array(mug['axis'])
        h_angle = np.arctan2(axis[1], axis[0])
        
        center_2d = np.array(mug['center'])
        r.log('detect', mug_center=mug['center'], handle_angle=h_angle)

    # Goal: handle pointing in +x (azimuth 0).
    # Relative rotation needed from the initial handle position:
    turn_to_x = -h_angle

    def find_mug_grasp(attempt):
        # Re-look to account for any slight shifts.
        rgb, P = r.look()
        objs = objects(P)
        o = nearest(objs, center_2d, 0.05)
        if o is None:
            return 'perception'
        
        # Grasp perpendicular to the handle for stability and to avoid the handle.
        # az is the closing axis of the gripper.
        az_options = [h_angle + np.pi/2, h_angle - np.pi/2]
        
        # Reference point: bottom center of the mug.
        # CRITICAL: The 'later' constraints MUST include the turn. 
        # plan_grasp checks reachability for the pose *after* the turn.
        # We check reachability at the top of the basket and at the bottom.
        return plan_grasp(
            r, 
            o['center'], 
            o['width'], 
            o['top'],
            ref=np.r_[o['center'], 0.0],
            az=az_options,
            later=[
                pose(TARGET_POS + [0, 0, 0.05], turn=turn_to_x), 
                pose(TARGET_POS, turn=turn_to_x)
            ],
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick') as s:
        # Pick with retries; set_down prevents knocking the mug over on a miss.
        held, why = pick(r, find_mug_grasp, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # Lift the reference point (bottom center) above the basket walls.
        # 6cm is usually a safe height to clear 3cm walls.
        carry_z = BASKET_WALL_H + 0.03
        
        # Move the mug over the basket and rotate the handle to +x.
        # We use a generous clearance radius to ensure the arm doesn't collide with the basket.
        carry(
            r, 
            held, 
            TARGET_POS + [0, 0, carry_z - BASKET_FLOOR_Z], 
            turn=turn_to_x, 
            clear=[(BASKET_CENTER, 0.12, BASKET_WALL_H)]
        )
        
        # Verify holding status.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down into the basket.
        # Reference point is the bottom center.
        lower(r, held, TARGET_POS, speed=0.02)
        
        # Release the mug and return home.
        let_go(r, held, relax=True)

    return None

