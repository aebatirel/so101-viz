import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    """
    Task: Take the lid off a pot by its knob, set it aside, 
    then pick it up again and put it back.
    """
    # Constants from task description and sk
    POT_DIAMETER = sk['pot_diameter_m']
    POT_RADIUS = POT_DIAMETER / 2.0
    LID_HEIGHT = sk['lid_height_m']
    ASIDE_DIST = sk['aside_distance_m']
    KN_DIAMETER_EST = 0.026  # Knob diameter approx 18-26mm
    KN_RADIUS_EST = KN_DIAMETER_EST / 2.0
    GAP_OPEN = 0.05       # Wide enough to grasp knob
    
    def find_pot_and_knob(P):
        """
        Identifies pot center, height, radius and knob top center/height.
        """
        pots = find_open_containers(P, r.rng)
        
        # Find the knob by looking for the highest cluster
        all_clusters = clusters(P)
        if not all_clusters:
            return None, None, None, None, None
        
        max_z = -1.0
        best_c = None
        for c in all_clusters:
            z_val = np.max(c[:, 2])
            if z_val > max_z:
                max_z = z_val
                best_c = c
        
        if best_c is None:
            return None, None, None, None, None
            
        # Refine knob center/height
        knob_res = top_face(best_c)
        if knob_res:
            knob_center_xy, knob_z = knob_res[1], knob_res[2]
        else:
            knob_center_xy = np.mean(best_c[:, :2], axis=0)
            knob_z = max_z
            
        # If a container (pot) is detected, use its properties.
        if pots:
            pot = pots[0]
            p_center = pot['center']
            p_height = pot['height']
            p_radius = pot['radius']
        else:
            # Fallback: assume knob is roughly in the center of the lid
            p_center = knob_center_xy.copy()
            p_height = knob_z - LID_HEIGHT
            p_radius = POT_RADIUS
            
        return p_center, p_height, p_radius, knob_center_xy, knob_z

    # --- PHASE 1: REMOVE LID ---
    r.home()
    rgb, P = r.look()
    p_center, p_height, p_radius, k_center_xy, k_z = find_pot_and_knob(P)
    
    if p_center is None:
        return 'perception'

    # Attempt to grasp the knob
    grasp_ok = False
    for attempt in range(max_retries + 1):
        # Using a simple azimuth (0) to maximize reachability
        az = 0.0 
        cv = np.array([1.0, 0.0])
        R = topdown_R(az)
        
        # Grasp the side of the knob (the middle of its height)
        grasp_z = max(0.02, k_z - 0.01)
        
        # at: TCP position where the fixed pad is at a clearance outside the knob
        at_xy = k_center_xy - cv * (KN_RADIUS_EST + 0.015)
        at = np.array([at_xy[0], at_xy[1], grasp_z])
        
        # closed_at: TCP position where the fixed pad is at the knob edge (centring close)
        closed_at_xy = k_center_xy - cv * KN_RADIUS_EST
        closed_at = np.array([closed_at_xy[0], closed_at_xy[1], grasp_z])
        
        # Robust reach to pre-grasp
        q_pre_pos = at + [0, 0, 0.06]
        ok_pre, q_pre = r.reach(q_pre_pos, R, r.seed(q_pre_pos), loose=True)
        if not ok_pre:
            ok_pre, q_pre = r.reach(q_pre_pos, R, r.seed(at), loose=True)
            
        if ok_pre:
            g = r.grasp(q_pre, at, closed_at, R, KN_DIAMETER_EST, GAP_OPEN, check_before_lift=True)
            if g.held:
                grasp_ok = True
                break
            else:
                r.back_off(g, set_down=0.002)
        else:
            r.log(f"unreachable_pre_grasp_attempt_{attempt}")
            
    if not grasp_ok:
        return 'grasp_miss'

    # Lift the lid vertically
    r.lift(0.08, topdown_R(0), 0.8)
    
    # Move to the "aside" position
    aside_dir = np.array([1.0, 0.0]) # Direction along x-axis
    aside_xy = p_center + aside_dir * ASIDE_DIST
    r.move_line(aside_xy + [0, 0, 0.06], topdown_R(0), 1.0)
    
    # Set the lid down
    r.move_line(np.array([aside_xy[0], aside_xy[1], 0.01]), topdown_R(0), 0.5)
    r.release(topdown_R(0), GAP_OPEN)
    
    # Required checkpoint
    r.checkpoint('aside', target=aside_xy)

    # --- PHASE 2: REPLACE LID ---
    # The pot might have moved, so look again
    r.hold(0.5)
    rgb, P = r.look()
    p_center, p_height, p_radius, k_center_xy, k_z = find_pot_and_knob(P)
    
    if p_center is None:
        return 'perception'

    # Re-grasp the knob
    grasp_ok = False
    for attempt in range(max_retries + 1):
        az = 0.0
        cv = np.array([1.0, 0.0])
        R = topdown_R(az)
        grasp_z = max(0.02, k_z - 0.01)
        at_xy = k_center_xy - cv * (KN_RADIUS_EST + 0.015)
        at = np.array([at_xy[0], at_xy[1], grasp_z])
        closed_at_xy = k_center_xy - cv * KN_RADIUS_EST
        closed_at = np.array([closed_at_xy[0], closed_at_xy[1], grasp_z])
        
        q_pre_pos = at + [0, 0, 0.06]
        ok_pre, q_pre = r.reach(q_pre_pos, R, r.seed(q_pre_pos), loose=True)
        if not ok_pre:
            ok_pre, q_pre = r.reach(q_pre_pos, R, r.seed(at), loose=True)
            
        if ok_pre:
            g = r.grasp(q_pre, at, closed_at, R, KN_DIAMETER_EST, GAP_OPEN, check_before_lift=True)
            if g.held:
                grasp_ok = True
                break
            else:
                r.back_off(g, set_down=0.002)
        else:
            r.log(f"unreachable_pre_grasp_attempt_{attempt}")
            
    if not grasp_ok:
        return 'grasp_miss'

    # Move to above the pot
    z_hover = p_height + LID_HEIGHT + 0.06
    r.move_line(np.array([p_center[0], p_center[1], z_hover]), topdown_R(0), 1.0)

    # Descent using compliant insertion
    # The lid's plate bottom is at TCP_z - LID_HEIGHT.
    # We want the plate to be at p_height.
    # So TCP_z = p_height + LID_HEIGHT.
    z_start = z_hover
    z_end = p_height + LID_HEIGHT + 0.005 
    
    def h_fn(u): return 1.0 - u
    ok_ins, xy_off, worst, log = r.insert(
        p_center, z_start, z_end, 1.5, topdown_R(0), h_fn, [0, 0, -1]
    )
    
    # Final release
    r.release(topdown_R(0), GAP_OPEN)
    r.hold(0.5)
    r.home()

    if not ok_ins:
        return 'not_seated'

    return None
