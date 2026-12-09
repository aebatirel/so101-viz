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
    # Target for the reference point (bottom center of the mug)
    TARGET_POS = np.array([0.02, 0.185, BASKET_FLOOR_Z])
    
    # Height to clear the basket rim safely during the carry phase.
    # Reduced from 0.12 to 0.07 to avoid high IK errors and potential joint limits.
    CARRY_Z = 0.07

    def estimate_handle_azimuth(mug):
        """
        Estimate the handle azimuth by finding the point furthest from the centroid.
        We filter points by height to focus on the handle area and avoid the table.
        """
        center = np.array(mug['center'])
        pts = mug['P']
        top = mug['top']
        # Handle is usually mid-height.
        mask = (pts[:, 2] > top * 0.2) & (pts[:, 2] < top * 0.8)
        pts_filtered = pts[mask]
        if len(pts_filtered) == 0:
            pts_filtered = pts
            
        rel_pts = pts_filtered[:, :2] - center
        dists = np.linalg.norm(rel_pts, axis=1)
        furthest_idx = np.argmax(dists)
        furthest_pt = pts_filtered[furthest_idx, :2]
        return np.arctan2(furthest_pt[1] - center[1], furthest_pt[0] - center[0])

    # Start from home for a predictable configuration.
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
        Look and plan a grasp for the mug, ensuring it can be rotated to the target azimuth.
        """
        rgb, P = r.look()
        objs = objects(P)
        
        # Re-identify mug in case it shifted during a failed attempt.
        mug_current = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug_current = o
                break
        if mug_current is None:
            return 'perception'
        
        th_curr = estimate_handle_azimuth(mug_current)
        
        # Goal: Handle at world azimuth 0 (+x direction).
        # Rotation needed: 0 - current_handle_azimuth.
        turn_val = -th_curr
        
        # Grasp avoidance: Ensure the closing axis is not aligned with the handle.
        def check_handle(plan):
            # Reject if closing axis (plan.az) is too close to handle direction.
            # sin(37 deg) ~ 0.6.
            if abs(np.sin(th_curr - plan.az)) < 0.6:
                return (False, 0)
            return (True, 0)

        # Reference point: bottom center of the mug.
        ref = np.array([mug_current['center'][0], mug_current['center'][1], 0.0])
        
        # Plan the grasp and check reachability for target and carry poses.
        return plan_grasp(
            r, 
            mug_current['center'], 
            mug_current['width'], 
            mug_current['top'], 
            ref=ref, 
            check=check_handle,
            later=[
                pose(TARGET_POS + [0, 0, 0.05], turn=turn_val, loose=True),
                pose(TARGET_POS, turn=turn_val, loose=True)
            ], 
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        # Pick the mug with retries.
        held, why = pick(r, find, retries=2, set_down=0.02, lift=0.03)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # Update handle azimuth from latest look for better accuracy.
        rgb, P = r.look()
        objs = objects(P)
        mug_current = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug_current = o
                break
        
        th_final = estimate_handle_azimuth(mug_current) if mug_current else th
        turn_val = -th_final
        
        # Position mug bottom at CARRY_Z to clear the basket rim (0.034m).
        carry_target = TARGET_POS + [0, 0, CARRY_Z]
        
        # Carry mug to the basket.
        carry(r, held, carry_target, turn=turn_val, height=CARRY_Z, 
              clear=[(BASKET_CENTER, 0.08, BASKET_RIM_Z)])
        
        # Verify the part is still held before descending.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down into the basket.
        # compliant=True allows the mug to slide slightly if it hits the rim.
        lower(r, held, TARGET_POS, speed=0.02, compliant=True)
        
        # Release and clear the basket area.
        let_go(r, held, up=0.08)

    return None
