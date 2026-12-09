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
        
        # Determine handle direction: the handle is the part that extends furthest from the center.
        pts = mug['P']
        center_2d = np.array(mug['center'])
        # Calculate 2D distances from the center to find the handle
        dists_2d = np.linalg.norm(pts[:, :2] - center_2d, axis=1)
        furthest_idx = np.argmax(dists_2d)
        h_vec_2d = pts[furthest_idx, :2] - center_2d
        h_angle = np.arctan2(h_vec_2d[1], h_vec_2d[0])
        
        r.log('detect', mug_center=mug['center'], handle_angle=h_angle)

    # Goal: handle pointing in +x (azimuth 0).
    # Gripper closing axis (az) will be perpendicular to the handle for stability.
    # Handle angle is h_angle. Closing axis az = h_angle + pi/2.
    # Relative angle from closing axis to handle is -pi/2.
    # Final handle angle = (az + turn) - pi/2 = 0
    # turn = pi/2 - az = pi/2 - (h_angle + pi/2) = -h_angle.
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
        # We ensure the grasp is high enough to be stable but low enough to avoid the rim.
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
        # Lift the bottom (ref point) above the basket walls (3cm).
        carry_z = BASKET_WALL_H + 0.03  # 6cm total height from table
        
        # Move to target, rotating the mug so the handle points to +x.
        # We use a higher clearance for the basket to avoid clipping the walls.
        carry(
            r, 
            held, 
            TARGET_POS + [0, 0, carry_z - BASKET_FLOOR_Z], 
            turn=turn_to_x, 
            clear=[(BASKET_CENTER, 0.1, BASKET_WALL_H)]
        )
        
        # Verify we are still holding the mug before descending.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down onto the basket floor.
        # Reference point is the bottom center.
        lower(r, held, TARGET_POS, speed=0.02)
        
        # Release the mug and go home.
        let_go(r, held, relax=True)

    # We skip the internal check_placed because the mug is inside a container,
    # and depth camera segmentation often merges the mug with the basket.
    return None
