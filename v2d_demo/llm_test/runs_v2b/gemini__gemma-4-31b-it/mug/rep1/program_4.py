import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pick up a mug and place it in a basket with the handle pointing in the +x direction.
    - Basket fixed center: (0.02, 0.185)
    - Handle must end at azimuth 0 radians (+x).
    """
    # Basket constants
    BASKET_CENTER = np.array([0.02, 0.185])
    BASKET_FLOOR_Z = 0.004  # Floor thickness
    BASKET_RIM_Z = 0.03     # Wall height
    TARGET_POS = np.array([0.02, 0.185, BASKET_FLOOR_Z])
    
    # Shared state for handle azimuth
    state = {'theta_handle': 0.0}

    def estimate_handle_azimuth(mug):
        """
        Estimate the handle azimuth by finding the point furthest from the centroid.
        For a mug, the furthest point on the top-down projection is almost always 
        on the outer edge of the handle.
        """
        center = np.array(mug['center'])
        pts = mug['P'][:, :2]
        
        # Calculate distances of all points from the centroid
        rel_pts = pts - center
        dists = np.linalg.norm(rel_pts, axis=1)
        
        # The point furthest from the center is the tip of the handle
        furthest_idx = np.argmax(dists)
        furthest_pt = pts[furthest_idx]
        
        # Azimuth is the angle of the vector from center to the furthest point
        return np.arctan2(furthest_pt[1] - center[1], furthest_pt[0] - center[0])

    with step(r, 'perception') as s:
        rgb, P = r.look()
        objs = objects(P)
        
        # Identify the mug: it is the object that is not the basket.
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
        
        # Re-identify mug in case it moved
        mug = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug = o
                break
        if mug is None:
            return 'perception'
        
        th = estimate_handle_azimuth(mug)
        state['theta_handle'] = th
        
        # Grasp azimuths: closing axis perpendicular to the handle to avoid it.
        az_candidates = [th + np.pi/2, th - np.pi/2]
        
        # Reference point: bottom center of the mug
        ref = np.array([mug['center'][0], mug['center'][1], 0.0])
        
        # Required rotation: to move handle from 'th' to 0 radians.
        turn_val = -th
        
        # Ensure the grasp is compatible with the final placement pose.
        return plan_grasp(
            r, 
            mug['center'], 
            mug['width'], 
            mug['top'], 
            ref=ref, 
            az=az_candidates, 
            later=[pose(TARGET_POS, turn=turn_val)], 
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        # Pick the mug with retries.
        held, why = pick(r, find, retries=2, set_down=0.03)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # The target rotation is relative to the initial grip.
        # To align handle (at th) to 0, turn is -th.
        turn_val = -state['theta_handle']
        
        # 1. Carry the mug to the target XY, well above the basket, without turning.
        # This avoids complex IK trajectories that can cause drops.
        carry_target = TARGET_POS + [0, 0, 0.1]
        carry(
            r, 
            held, 
            carry_target, 
            turn=None, 
            clear=[(BASKET_CENTER, 0.1, BASKET_RIM_Z)]
        )
        
        # 2. Rotate the part to the correct handle orientation while staying at height.
        move_object(r, held, carry_target, turn=turn_val)
        
        # Verify the part is still held.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # 3. Lower the mug straight down into the basket.
        # Using compliant=True to handle slight misalignments with the basket walls.
        lower(r, held, TARGET_POS, speed=0.02, compliant=True)
        
        # Release and move away.
        let_go(r, held)

    with step(r, 'verify') as s:
        # Final visual check.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, BASKET_CENTER, r=r)
        if not placed['ok']:
            r.log('verify_fail', **placed)

    return None
