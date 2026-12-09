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
        # The basket is at a fixed location.
        basket = nearest(objs, BASKET_CENTER)
        mug = None
        for o in objs:
            if o is not basket:
                mug = o
                break
        
        if mug is None:
            return s.fail('perception', message="Mug not found")
        
        # Determine handle direction.
        # The 'axis' of the object in objects(P) is the direction of the longest spread.
        # For a mug with a handle, this is the direction from the center toward the handle.
        axis = np.array(mug['axis'])
        h_angle = np.arctan2(axis[1], axis[0])
        
        center_2d = np.array(mug['center'])
        r.log('detect', mug_center=mug['center'], handle_angle=h_angle)

    # Goal: handle pointing in +x (azimuth 0).
    # Gripper closing axis (az) will be perpendicular to the handle for stability.
    # Relative angle from the current handle azimuth to the target (0) is -h_angle.
    # carry(..., turn=a) rotates the part by 'a' radians relative to its gripped orientation.
    turn_to_x = -h_angle

    def find_mug_grasp(attempt):
        # Look again to update the mug's position in case it shifted.
        rgb, P = r.look()
        objs = objects(P)
        o = nearest(objs, center_2d, 0.05)
        if o is None:
            return 'perception'
        
        # Grasp perpendicular to the handle.
        az_options = [h_angle + np.pi/2, h_angle - np.pi/2]
        
        # Reference point is the bottom center of the mug.
        # We use later constraints to ensure the grasp is compatible with placement.
        # We plan for the reference point to be at TARGET_POS and slightly above it.
        return plan_grasp(
            r, 
            o['center'], 
            o['width'], 
            o['top'],
            ref=np.r_[o['center'], 0.0],
            az=az_options,
            later=[pose(TARGET_POS + [0, 0, 0.05]), pose(TARGET_POS)],
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick') as s:
        # Use set_down to recover from slight misses without knocking the mug over.
        held, why = pick(r, find_mug_grasp, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # Carry the mug over the basket.
        # To avoid collisions and IK issues, we lift the bottom center (ref point)
        # high enough to clear the basket walls (3cm) and some margin.
        carry_z = BASKET_WALL_H + 0.05  # 8cm total height from table
        
        # Move to target, rotating the mug so the handle points to +x.
        # We use a generous clearance radius to ensure the path is clear.
        carry(
            r, 
            held, 
            TARGET_POS + [0, 0, carry_z - BASKET_FLOOR_Z], 
            turn=turn_to_x, 
            clear=[(BASKET_CENTER, 0.12, BASKET_WALL_H)]
        )
        
        # Verify we are still holding the mug before descending.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down onto the basket floor.
        # Reference point is the bottom center of the mug.
        # Lowering slowly helps avoid tipping.
        lower(r, held, TARGET_POS, speed=0.02)
        
        # Release the mug and go home.
        # relax=True helps if the part is slightly constrained.
        let_go(r, held, relax=True)

    return None
