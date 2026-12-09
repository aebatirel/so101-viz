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
        
        # Identify basket and mug
        basket = nearest(objs, BASKET_CENTER)
        mug = None
        for o in objs:
            if o is not basket:
                mug = o
                break
        
        if mug is None:
            return s.fail('perception', message="Mug not found")
        
        # Determine handle direction
        # The handle is the most distant part of the mug from its center.
        pts = mug['P']
        center = np.array(mug['center'])
        dists = np.linalg.norm(pts - center, axis=1)
        furthest_idx = np.argmax(dists)
        h_vec = pts[furthest_idx] - center
        h_vec_2d = h_vec[:2] / np.linalg.norm(h_vec[:2])
        h_angle = np.arctan2(h_vec_2d[1], h_vec_2d[0])
        
        r.log('detect', mug_center=mug['center'], handle_angle=h_angle)

    # We want the handle to point in +x (angle = 0).
    # Initial handle angle: h_angle.
    # Required rotation: turn = 0 - h_angle.
    turn_to_x = -h_angle

    def find_mug_grasp(attempt):
        # Look again to update the mug's position in case it shifted
        rgb, P = r.look()
        objs = objects(P)
        # Mug is likely the one closest to the original detected center
        o = nearest(objs, center, 0.05)
        if o is None:
            return 'perception'
        
        # Grasp perpendicular to the handle for stability and easier rotation.
        #Closing axis az is the direction from fixed pad to moving jaw.
        az_options = [h_angle + np.pi/2, h_angle - np.pi/2]
        
        # Plan grasp with later constraints (the placement pose)
        # The reference point is the bottom center of the mug (center at height 0).
        return plan_grasp(
            r, 
            o['center'], 
            o['width'], 
            o['top'],
            ref=np.r_[o['center'], 0.0],
            az=az_options,
            later=[pose(TARGET_POS + [0, 0, 0.02]), pose(TARGET_POS)],
            flip=(attempt % 2 == 1)
        )

    with step(r, 'pick') as s:
        held, why = pick(r, find_mug_grasp, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # Carry the mug over the basket.
        # Lift it above the basket walls (3cm).
        carry_height = BASKET_WALL_H + 0.02 # 5cm
        # We rotate the mug such that the handle points to +x.
        carry(
            r, 
            held, 
            TARGET_POS + [0, 0, carry_height - BASKET_FLOOR_Z], 
            turn=turn_to_x, 
            clear=[(BASKET_CENTER, 0.08, BASKET_WALL_H)]
        )
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug onto the basket floor.
        # Reference point is the bottom center.
        lower(r, held, TARGET_POS, speed=0.02)
        
        # Release the mug.
        let_go(r, held, relax=True)

    with step(r, 'verify') as s:
        # Check if the mug is inside the basket.
        rgb, P = r.look()
        objs = objects(P)
        # The mug should now be at the basket's location.
        placed = check_placed(objs, BASKET_CENTER, top=mug['top'], r=r)
        if not placed['ok']:
            return s.fail('outside_basket', **placed)

    return None

