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
    
    # Height for the reference point (mug bottom) during transit
    # We use 10cm to ensure plenty of clearance over the 3.4cm basket rim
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
        az_candidates = [th + np.pi/2, th - np.pi/2]
        
        # Reference point: bottom center of the mug
        ref = np.array([mug['center'][0], mug['center'][1], 0.0])
        
        # Required rotation: to align the handle (at th) to 0 radians (+x).
        # Rotation 'turn' in move_object is relative to the grip.
        # Final world azimuth = (Initial world azimuth) + turn.
        turn_val = -th
        
        # Ensure the grasp is reachable at the transit pose and the final target pose.
        return plan_grasp(
            r, 
            mug['center'], 
            mug['width'], 
            mug['top'], 
            ref=ref, 
            az=az_candidates, 
            later=[
                pose(TARGET_POS + [0, 0, TRANSIT_Z - BASKET_FLOOR_Z], turn=turn_val),
                pose(TARGET_POS, turn=turn_val)
            ], 
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        # Pick the mug with retries.
        held, why = pick(r, find, retries=2, set_down=0.01)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # The target rotation relative to the initial grip to align handle to +x.
        turn_val = -state['theta_handle']
        
        # Sequence to avoid IK jumps and dropped parts:
        # 1. Lift vertically
        lift_target = np.array([held.plan.ref[0], held.plan.ref[1], TRANSIT_Z])
        move_object(r, held, lift_target, speed=0.05)
        
        # 2. Move across to the basket center and rotate
        # We move slowly to reduce inertia and risk of dropping during rotation/stopping
        carry_target = TARGET_POS + [0, 0, TRANSIT_Z - BASKET_FLOOR_Z]
        move_object(r, held, carry_target, turn=turn_val, speed=0.05)
        
        # Verify the part is still held before descending.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # 3. Lower the mug straight down into the basket using compliant descent.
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

