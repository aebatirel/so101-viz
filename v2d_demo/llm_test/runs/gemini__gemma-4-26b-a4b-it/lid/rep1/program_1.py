import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    """
    Task: Take the lid off a pot by its knob, set it aside, 
    then pick it up again and put it back.
    """
    # Constants from task description and sk
    POT_RADIUS = sk['pot_diameter_m'] / 2.0
    LID_HEIGHT = sk['lid_height_m']
    ASIDE_DIST = sk['aside_distance_m']
    KN_WIDTH = 0.026  # Knob diameter approx 2*13mm
    GAP_OPEN = 0.04   # Wide enough to grasp knob
    
    def find_pot_and_knob(P):
        """
        Identifies pot center, height, radius and knob top center/height.
        Uses find_open_containers or estimates based on the highest cluster.
        """
        pots = find_open_containers(P, r.rng)
        
        # Find the knob by looking for the highest cluster
        all_clusters = clusters(P)
        if not all_clusters:
            return None, None, None, None, None
        
        max_z = -1.0
        best_c = None
        for c in all_clusters:
            z_val = np.mean(c[:, 2])
            if z_val > max_z:
                max_z = z_val
                best_c = c
        
        if best_c is None:
            return None, None, None, None, None
            
        # Refine knob center/height using top_face
        knob_res = top_face(best_c)
        if knob_res:
            knob_center, knob_z = knob_res[1], knob_res[2]
        else:
            knob_center = np.mean(best_c[:, :2], axis=0)
            knob_z = max_z
            
        # If a container (pot) is detected, use its properties.
        # Otherwise, estimate pot from the knob's position.
        if pots:
            pot = pots[0]
            p_center = pot['center']
            p_height = pot['height']
            p_radius = pot['radius']
        else:
            # Estimate pot properties assuming knob is centered
            p_center = knob_center.copy()
            p_height = knob_z - LID_HEIGHT
            p_radius = POT_RADIUS
            
        return p_center, p_height, p_radius, knob_center, knob_z

    # --- PHASE 1: REMOVE LID ---
    r.home()
    rgb, P = r.look()
    p_center, p_height, p_radius, k_center, k_z = find_pot_and_knob(P)
    
    if p_center is None:
        return 'perception'

    # Attempt to grasp the knob
    grasp_ok = False
    for attempt in range(max_retries + 1):
        R = topdown_R(0)
        # Grasp the top of the knob
        at = np.array([k_center[0], k_center[1], k_z + 0.01])
        closed_at = np.array([k_center[0], k_center[1], k_z])
        
        # Find a safe pre-grasp position
        q_pre_pos = at + [0, 0, 0.04]
        ok_pre, q_pre = r.reach(q_pre_pos, R, r.seed(q_pre_pos))
        if not ok_pre:
            r.log(f"unreachable_pre_grasp_attempt_{attempt}")
            continue
            
        # Execute grasp
        g = r.grasp(q_pre, at, closed_at, R, KN_WIDTH, GAP_OPEN)
        if g.held:
            grasp_ok = True
            break
        else:
            r.back_off(g, set_down=0.002)
            
    if not grasp_ok:
        return 'grasp_miss'

    # Lift the lid vertically
    r.lift(0.06, topdown_R(0), 0.6)
    
    # Move to the "aside" position (at a specified distance from the pot center)
    # We move in a fixed azimuth (0) for simplicity
    aside_xy = p_center + np.array([ASIDE_DIST, 0.0])
    r.move_line(aside_xy, topdown_R(0), 1.2)
    
    # Set the lid down on the table
    r.move_line(np.array([aside_xy[0], aside_xy[1], 0.01]), topdown_R(0), 0.5)
    r.release(topdown_R(0), GAP_OPEN)
    
    # Required checkpoint
    r.checkpoint('aside', target=aside_xy)

    # --- PHASE 2: REPLACE LID ---
    # The pot might have moved, so look again
    r.hold(0.5)
    rgb, P = r.look()
    p_center, p_height, p_radius, k_center, k_z = find_pot_and_knob(P)
    
    if p_center is None:
        return 'perception'

    # Re-grasp the knob
    grasp_ok = False
    for attempt in range(max_retries + 1):
        R = topdown_R(0)
        at = np.array([k_center[0], k_center[1], k_z + 0.01])
        closed_at = np.array([k_center[0], k_center[1], k_z])
        q_pre_pos = at + [0, 0, 0.04]
        ok_pre, q_pre = r.reach(q_pre_pos, R, r.seed(q_pre_pos))
        if not ok_pre:
            continue
        g = r.grasp(q_pre, at, closed_at, R, KN_WIDTH, GAP_OPEN)
        if g.held:
            grasp_ok = True
            break
        else:
            r.back_off(g, set_down=0.002)
            
    if not grasp_ok:
        return 'grasp_miss'

    # Move to above the pot
    # TCP is at knob top, so z_from and z_to are relative to knob top
    z_from = p_height + LID_HEIGHT + 0.04
    z_to = p_height + LID_HEIGHT
    r.move_line(np.array([p_center[0], p_center[1], z_from]), topdown_R(0), 1.0)

    # Use compliant insertion to seat the lid
    def h_fn(u): return 1.0 - u
    # Search axis is straight down
    ok_ins, xy_off, worst, log = r.insert(
        p_center, z_from, z_to, 1.5, topdown_R(0), h_fn, [0, 0, -1]
    )
    
    # Final release
    r.release(topdown_R(0), GAP_OPEN)
    r.hold(0.5)
    r.home()

    if not ok_ins:
        return 'not_seated'

    return None
