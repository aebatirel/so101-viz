import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pick up a mug and place it in a basket with the handle pointing in the +x direction.
    - Basket center: (0.02, 0.185)
    - Handle must end at azimuth 0 radians (+x).
    """
    # Basket constants
    BASKET_CENTER = np.array([0.02, 0.185])
    BASKET_FLOOR_Z = 0.004  # Floor thickness
    BASKET_RIM_Z = 0.034    # Wall height (0.03) + floor thickness (0.004)
    TARGET_POS = np.array([0.02, 0.185, BASKET_FLOOR_Z])
    
    # Transit height for the reference point (mug bottom)
    TRANSIT_Z = 0.10
    
    # Shared state to store the estimated handle azimuth
    state = {'theta_handle': 0.0}

    def estimate_handle_azimuth(mug):
        """
        Estimate the handle azimuth by finding the point furthest from the centroid.
        For a mug, the tip of the handle is the furthest point in the top-down view.
        """
        center = np.array(mug['center'])
        pts = mug['P'][:, :2]
        
        # Calculate distances of all points from the centroid
        rel_pts = pts - center
        dists = np.linalg.norm(rel_pts, axis=1)
        
        # The point furthest from the center is usually the handle tip
        furthest_idx = np.argmax(dists)
        furthest_pt = pts[furthest_idx]
        
        # Azimuth is the angle of the vector from center to the furthest point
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
        
        state['theta_handle'] = estimate_handle_azimuth(mug)
        r.log('detect', mug_center=mug['center'], theta_handle=state['theta_handle'])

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
        state['theta_handle'] = th
        
        # Grasp azimuths: closing axis perpendicular to the handle to avoid grasping the handle itself.
        # We provide several candidate azimuths around the perpendiculars to increase IK success rate.
        az_candidates = []
        for base_az in [th + np.pi/2, th - np.pi/2]:
            for offset in [-0.1, 0, 0.1]:
                az_candidates.append(base_az + offset)
        
        # Reference point: bottom center of the mug
        ref = np.array([mug['center'][0], mug['center'][1], 0.0])
        
        # Required rotation: to align the handle (at th) to 0 radians (+x).
        # In actions2, turn is the change in world orientation relative to the initial grip.
        turn_val = -th
        
        # Ensure the grasp is reachable at the transit pose and the final target pose.
        # We use loose=True to avoid being too restrictive with IK during the planning phase.
        return plan_grasp(
            r, 
            mug['center'], 
            mug['width'], 
            mug['top'], 
            ref=ref, 
            az=az_candidates, 
            later=[
                pose(TARGET_POS + [0, 0, TRANSIT_Z - BASKET_FLOOR_Z], turn=turn_val, loose=True),
                pose(TARGET_POS, turn=turn_val, loose=True)
            ], 
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        # Pick the mug with retries. set_down is the height the TCP is lowered to during a retry.
        held, why = pick(r, find, retries=2, set_down=0.02)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # The target rotation relative to the initial grip to align handle to +x.
        turn_val = -state['theta_handle']
        
        # Transit position (mug bottom at TRANSIT_Z)
        carry_target = TARGET_POS + [0, 0, TRANSIT_Z - BASKET_FLOOR_Z]
        
        # Using carry() for a safer 'up-across-down' motion, but we manually handle 
        # the 'down' part later to use lower(). 
        # First, lift to transit height and move to basket center while rotating.
        # We specify the basket rim as an obstacle to ensure clearance.
        carry(r, held, carry_target, turn=turn_val, clear=[(BASKET_CENTER, 0.06, BASKET_RIM_Z)])
        
        # Verify the part is still held before descending.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down into the basket using compliant descent.
        # We target the floor height.
        lower(r, held, TARGET_POS, speed=0.02, compliant=True)
        
        # Release the part and move the arm away.
        let_go(r, held, up=0.05)

    with step(r, 'verify') as s:
        # Final visual check to confirm placement.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, BASKET_CENTER, r=r)
        if not placed['ok']:
            r.log('verify_fail', **placed)

    return None

