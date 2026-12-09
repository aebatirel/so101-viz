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
        
        # Determine handle direction from point cloud.
        # The handle is the part that extends furthest from the mug's center.
        pts = mug['P']
        center_2d = np.array(mug['center'])
        dists_2d = np.linalg.norm(pts[:, :2] - center_2d, axis=1)
        furthest_idx = np.argmax(dists_2d)
        h_vec_2d = pts[furthest_idx, :2] - center_2d
        h_angle = np.arctan2(h_vec_2d[1], h_vec_2d[0])
        
        r.log('detect', mug_center=mug['center'], handle_angle=h_angle)

    # Logic for orientation:
    # We want the handle to point in +x (azimuth 0).
    # We will grasp the mug with the closing axis (az) perpendicular to the handle.
    # If az = h_angle + pi/2, the handle is at -pi/2 relative to the closing axis.
    # After a turn 'a', the final handle angle is (az + a) - pi/2.
    # We want: (h_angle + pi/2 + a) - pi/2 = 0  => a = -h_angle.
    turn_to_x = -h_angle

    def find_mug_grasp(attempt):
        # Re-look to account for any slight shifts.
        rgb, P = r.look()
        objs = objects(P)
        o = nearest(objs, center_2d, 0.05)
        if o is None:
            return 'perception'
        
        # Grasp perpendicular to the handle for stability.
        az_options = [h_angle + np.pi/2, h_angle - np.pi/2]
        
        # Reference point: bottom center of the mug.
        # We include later constraints to ensure the grasp is compatible with placement.
        # We use a height above the basket wall for the check.
        return plan_grasp(
            r, 
            o['center'], 
            o['width'], 
            o['top'],
            ref=np.r_[o['center'], 0.0],
            az=az_options,
            later=[pose(TARGET_POS + [0, 0, 0.08]), pose(TARGET_POS)],
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick') as s:
        # Pick with retries; set_down provides a safe way to reset on miss.
        held, why = pick(r, find_mug_grasp, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # Carry the mug over the basket.
        # Lift the reference point (bottom center) well above the basket walls.
        # Use a higher carry_z to reduce IK stress and improve clearance.
        carry_z = BASKET_WALL_H + 0.06  # 9cm total height
        
        # Rotate the mug so the handle points to +x.
        # We use a wide clearance radius for the carry.
        carry(
            r, 
            held, 
            TARGET_POS + [0, 0, carry_z - BASKET_FLOOR_Z], 
            turn=turn_to_x, 
            clear=[(BASKET_CENTER, 0.15, BASKET_WALL_H)]
        )
        
        # Check that the mug is still in the gripper before descending.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down into the basket.
        # Reference point is the bottom center.
        lower(r, held, TARGET_POS, speed=0.02)
        
        # Release the mug and return to home.
        # relax=True helps release the part if it's snug in the basket.
        let_go(r, held, relax=True)

    return None
