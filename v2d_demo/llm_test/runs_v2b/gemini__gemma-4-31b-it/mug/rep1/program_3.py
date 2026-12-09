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

    # Store state to persist handle azimuth across phases
    state = {'theta_handle': 0.0}

    def estimate_handle_azimuth(mug):
        """
        Estimate the handle azimuth using the object's principal axis and points.
        The handle is the protrusion that makes the mug asymmetric along its longest spread.
        """
        center = np.array(mug['center'])
        axis = np.array(mug['axis'])  # Longest spread unit vector (xy)
        pts = mug['P'][:, :2]
        
        # Projections of points relative to center onto the principal axis
        rel_pts = pts - center
        proj = rel_pts @ axis
        
        # The handle is the side that extends further from the centroid
        # The axis is a unit vector; projecting points tells us which direction the 'mass' extends.
        if np.max(proj) > -np.min(proj):
            return np.arctan2(axis[1], axis[0])
        else:
            return np.arctan2(-axis[1], -axis[0])

    with step(r, 'perception') as s:
        rgb, P = r.look()
        objs = objects(P)
        
        # Identify the mug: the object that is not the fixed basket at (0.02, 0.185).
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
        Look and plan a grasp for the mug.
        """
        rgb, P = r.look()
        objs = objects(P)
        
        # Re-identify mug to handle potential movement
        mug = None
        for o in objs:
            if np.linalg.norm(np.array(o['center']) - BASKET_CENTER) > 0.05:
                mug = o
                break
        if mug is None:
            return 'perception'
        
        # Update handle estimate for more precision
        th = estimate_handle_azimuth(mug)
        state['theta_handle'] = th
        
        # Grasp azimuths: perpendicular to the handle to avoid gripping the handle itself.
        # closing axis azimuths are those that would grasp the body of the mug.
        az_candidates = [th + np.pi/2, th - np.pi/2]
        
        # Reference point is the bottom center of the mug.
        ref = np.array([mug['center'][0], mug['center'][1], 0.0])
        
        # To align the handle to +x (0 rad), we need a rotation of (0 - current_handle_azimuth).
        turn_val = -th
        
        # Plan the grasp, ensuring it's reachable at the target position with the final turn.
        # We add a slight height offset for the 'later' reachability check.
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
        # Pick with retries.
        held, why = pick(r, find, retries=2, set_down=0.03)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        # The target rotation is relative to the original orientation.
        turn_val = -state['theta_handle']
        
        # Carry the mug to a position well above the basket to avoid collisions.
        # Lift the mug bottom to 10cm.
        carry_target = TARGET_POS + [0, 0, 0.1]
        carry(
            r, 
            held, 
            carry_target, 
            turn=turn_val, 
            clear=[(BASKET_CENTER, 0.1, BASKET_RIM_Z)]
        )
        
        # Verify the part is still held.
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        
        # Lower the mug straight down into the basket.
        # compliant=True helps avoid getting stuck if the walls are hit.
        lower(r, held, TARGET_POS, speed=0.02, compliant=True)
        
        # Release the mug and move home.
        let_go(r, held)

    with step(r, 'verify') as s:
        # Visual check to see if something is now in the basket.
        rgb, P = r.look()
        objs = objects(P)
        placed = check_placed(objs, BASKET_CENTER, r=r)
        if not placed['ok']:
            r.log('verify_fail', **placed)

    return None
