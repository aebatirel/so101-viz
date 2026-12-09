import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pick up a mug and place it in a basket with the handle pointing in the +x direction.
    - Basket center: (0.02, 0.185)
    - Basket inside: 12x12 cm, walls 3 cm high, floor 4 mm thick.
    - Handle must end at world azimuth 0 radians (+x direction).
    """
    # Basket constants
    BASKET_CENTER = np.array([0.02, 0.185])
    BASKET_FLOOR_Z = 0.004
    BASKET_RIM_Z = 0.034
    # Target for the reference point (bottom center of the mug)
    TARGET_POS = np.array([0.02, 0.185, BASKET_FLOOR_Z])
    
    # Increased CARRY_Z to ensure it's well above the rim and in a more reachable workspace area.
    CARRY_Z = 0.10

    def estimate_handle_azimuth(mug):
        """
        Estimate the handle azimuth by finding the points furthest from the centroid.
        The handle is typically the most protruding part of the mug.
        """
        center = np.array(mug['center'])
        pts = mug['P']
        top = mug['top']
        # Handle is usually mid-height. Filter points to avoid the table and the rim.
        mask = (pts[:, 2] > top * 0.2) & (pts[:, 2] < top * 0.8)
        pts_filtered = pts[mask]
        if len(pts_filtered) < 15:
            pts_filtered = pts
            
        rel_pts = pts_filtered[:, :2] - center
        dists = np.linalg.norm(rel_pts, axis=1)
        
        # Use the top 10% furthest points to calculate the average handle direction.
        n_top = max(1, int(len(dists) * 0.1))
        top_indices = np.argsort(dists)[-n_top:]
        avg_furthest_pt = np.mean(pts_filtered[top_indices, :2], axis=0)
        
        return np.arctan2(avg_furthest_pt[1] - center[1], avg_furthest_pt[0] - center[0])

    r.home()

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
        Plan a grasp that is reachable at both the pick location and the target.
        """
        rgb, P = r.look()
        objs = objects(P)
        
        # Re-identify mug in case it shifted.
        mug_current = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug_current = o
                break
        if mug_current is None:
            return 'perception'
        
        th_curr = estimate_handle_azimuth(mug_current)
        
        # Goal: Handle at world azimuth 0 (+x direction).
        # Handle's world azimuth = th_curr + turn. For this to be 0, turn = -th_curr.
        turn_val = -th_curr
        
        # Stability: The closing axis (az) should not be aligned with the handle.
        # We prefer it roughly perpendicular: abs(sin(delta)) >= 0.5.
        def check_handle(plan):
            if abs(np.sin(th_curr - plan.az)) < 0.5:
                return (False, 0)
            return (True, 0)

        # Reference point: bottom center of the mug.
        ref = np.array([mug_current['center'][0], mug_current['center'][1], 0.0])
        
        # Provide many candidate azimuths to find one that is reachable at both pick and place.
        az_candidates = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        
        # We check reachability at a carry height and at the final target.
        # Added a small z offset to the target to avoid floor-contact IK issues in 'later'.
        return plan_grasp(
            r, 
            mug_current['center'], 
            mug_current['width'], 
            mug_current['top'], 
            ref=ref, 
            az=az_candidates,
            check=check_handle,
            later=[
                pose(TARGET_POS + [0, 0, CARRY_Z], turn=turn_val, loose=True),
                pose(TARGET_POS + [0, 0, 0.001], turn=turn_val, loose=True)
            ], 
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        # Standard pick with retries.
        held, why = pick(r, find, retries=2, set_down=0.02, lift=0.05)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # Update handle azimuth one last time for precision.
        rgb, P = r.look()
        objs = objects(P)
        mug_current = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug_current = o
                break
        
        th_final = estimate_handle_azimuth(mug_current) if mug_current else th
        turn_val = -th_final
        
        carry_target = TARGET_POS + [0, 0, CARRY_Z]
        
        # Carry mug to the basket.
        carry(r, held, carry_target, turn=turn_val, height=CARRY_Z, 
              clear=[(BASKET_CENTER, 0.08, BASKET_RIM_Z)])
        
        # Verify hold.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower into basket. compliant=True helps absorb small alignment errors.
        lower(r, held, TARGET_POS, speed=0.02, compliant=True)
        
        # Release and move away.
        let_go(r, held, up=0.10)

    return None

