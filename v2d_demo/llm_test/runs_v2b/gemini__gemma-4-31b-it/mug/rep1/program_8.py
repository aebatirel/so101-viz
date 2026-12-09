import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pick up a mug and place it in a basket with the handle pointing in the +x direction.
    - Basket center: (0.02, 0.185)
    - Basket inside: 12x12 cm, walls 3 cm high, floor 4 mm thick.
    - Handle must end at azimuth 0 radians (+x).
    """
    # Basket constants
    BASKET_CENTER = np.array([0.02, 0.185])
    BASKET_FLOOR_Z = 0.004
    BASKET_RIM_Z = 0.034
    TARGET_POS = np.array([0.02, 0.185, BASKET_FLOOR_Z])
    
    # Transit height for the mug's reference point (bottom center)
    TRANSIT_Z = 0.10

    def estimate_handle_azimuth(mug):
        """
        Estimate the handle azimuth by finding the point furthest from the centroid.
        For a mug, the furthest point in the top-down view is typically the handle.
        """
        center = np.array(mug['center'])
        pts = mug['P'][:, :2]
        rel_pts = pts - center
        dists = np.linalg.norm(rel_pts, axis=1)
        furthest_idx = np.argmax(dists)
        furthest_pt = pts[furthest_idx]
        return np.arctan2(furthest_pt[1] - center[1], furthest_pt[0] - center[0])

    with step(r, 'perception') as s:
        rgb, P = r.look()
        objs = objects(P)
        
        # Identify the mug: the object that is not the fixed basket.
        mug = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug = o
                break
        
        if mug is None:
            return s.fail('perception')
        
        th = estimate_handle_azimuth(mug)
        r.log('detect', mug_center=mug['center'], theta_handle=th)

    def find(attempt):
        """
        Look and plan a grasp for the mug, ensuring it can be rotated to the target azimuth.
        """
        rgb, P = r.look()
        objs = objects(P)
        
        # Re-identify mug in case it shifted
        mug = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug = o
                break
        if mug is None:
            return 'perception'
        
        th = estimate_handle_azimuth(mug)
        
        # To align handle (at th) to world +x (0 rad), we need:
        # final_az + (th - grip_az) = 0  => final_az = grip_az - th
        # turn = final_az - grip_az = -th
        turn_val = -th
        
        # Grasp avoidance: The handle is avoided if the closing axis is perpendicular to the handle.
        # |sin(th - az)| should be large.
        def check_handle(plan):
            # Use a threshold to ensure the jaws don't close on the handle.
            if abs(np.sin(th - plan.az)) < 0.7:
                return (False, 0)
            return (True, 0)

        # Reference point: bottom center of the mug.
        ref = np.array([mug['center'][0], mug['center'][1], 0.0])
        
        # We check reachability for the final target pose (at least just above the basket).
        # The 'lower' skill handles the final descent.
        # Using loose=True to allow small tilts in the IK check.
        return plan_grasp(
            r, 
            mug['center'], 
            mug['width'], 
            mug['top'], 
            ref=ref, 
            check=check_handle,
            later=[
                pose(TARGET_POS + [0, 0, 0.02], turn=turn_val, loose=True),
                pose(TARGET_POS, turn=turn_val, loose=True)
            ], 
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        # Pick the mug with retries. set_down is the height for retries.
        held, why = pick(r, find, retries=2, set_down=0.02)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # The target rotation relative to the initial grip.
        # Re-estimate handle azimuth from the mug used in find() to be consistent.
        rgb, P = r.look()
        objs = objects(P)
        mug_current = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug_current = o
                break
        
        if mug_current is None:
            return s.fail('perception')
            
        th_final = estimate_handle_azimuth(mug_current)
        turn_val = -th_final
        
        # Position mug bottom just above the basket floor.
        carry_target = TARGET_POS + [0, 0, 0.02]
        
        # Move to basket center while rotating.
        # Clear the basket rim (0.034m) to avoid tipping.
        carry(r, held, carry_target, turn=turn_val, clear=[(BASKET_CENTER, 0.06, BASKET_RIM_Z)])
        
        # Verify the part is still held before descending.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down into the basket using compliant descent.
        lower(r, held, TARGET_POS, speed=0.02, compliant=True)
        
        # Release and clear the basket.
        let_go(r, held, up=0.06)

    with step(r, 'verify') as s:
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, BASKET_CENTER, r=r)
        if not placed['ok']:
            r.log('verify_fail', **placed)

    return None
