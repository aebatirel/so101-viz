import numpy as np
from actions import *

def run(r, sk, **options):
    """
    Task: Take the lid off a pot, set it aside, then put it back on.
    """
    # Constants
    KNOB_RADIUS = 0.011  # Average of 9-13mm
    LID_THICKNESS = 0.004
    SKIRT_DEPTH = 0.008
    SQUEEZE = 0.004
    
    # 1. Locate the lid knob
    r.home()
    rgb, P = r.look()
    cls = clusters(P, r.rng)
    if not cls:
        return 'perception'
    
    # The lid + pot is the largest cluster
    lid_cluster = cls[0]
    res = top_face(lid_cluster)
    if res is None:
        return 'perception'
    
    knob_pts, knob_xy, knob_z = res
    pot_xy_est = knob_xy
    
    # 2. Grasp the knob and lift
    az = np.arctan2(knob_xy[1], knob_xy[0]) + np.pi / 2
    cv = np.array([np.cos(az), np.sin(az)])
    
    # Calculate grasp points for the knob
    # r.grasp uses 'at' as the pre-close position of the fixed pad 
    # and 'closed_at' as the final centring position.
    at_grasp = knob_xy - cv * (KNOB_RADIUS + 0.006)
    closed_at_grasp = knob_xy - cv * (KNOB_RADIUS - SQUEEZE/2)
    
    # Reach check
    ok1, q = r.reach(np.r_[at_grasp, knob_z - 0.01], topdown_R(az), r.seed(knob_xy))
    ok2, q_pre = r.reach(np.r_[at_grasp, knob_z + 0.05], topdown_R(az), q)
    if not (ok1 and ok2):
        return 'unreachable'
        
    g = r.grasp(q_pre, np.r_[at_grasp, knob_z - 0.01], 
                np.r_[closed_at_grasp, knob_z - 0.01], 
                topdown_R(az), 2 * KNOB_RADIUS, 2 * KNOB_RADIUS + 0.02)
    
    if not g.held:
        return 'grasp_miss'
    
    # Lift the lid to clear the pot completely
    r.lift(0.1, topdown_R(az), 1.0)
    
    # 3. Perceive the pot now that the lid is removed
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    if not cups:
        # Fallback to estimated values if perception fails
        pot_xy = pot_xy_est
        pot_height = 0.04  # nominal
    else:
        pot = cups[0]
        pot_xy = pot['center']
        pot_height = pot['height']
        
    # 4. Set the lid aside
    # Determine aside position: radial direction away from base
    dist_pot = np.linalg.norm(pot_xy)
    dir_vec = pot_xy / dist_pot if dist_pot > 0 else np.array([1, 0])
    aside_xy = pot_xy + dir_vec * sk['aside_distance_m']
    
    # Ensure aside_xy is within WORKSPACE bounds (0.04, 0.40, -0.30, 0.22)
    aside_xy[0] = np.clip(aside_xy[0], 0.05, 0.35)
    aside_xy[1] = np.clip(aside_xy[1], -0.25, 0.15)
    
    # Calculate TCP height when lid is resting on its skirt on the table
    # Knob height = knob_z - pot_height - LID_THICKNESS
    h_knob = knob_z - pot_height - LID_THICKNESS
    # On table: skirt bottom at 0, plate bottom at SKIRT_DEPTH
    # Knob center is at SKIRT_DEPTH + LID_THICKNESS + h_knob / 2
    z_tcp_table = SKIRT_DEPTH + LID_THICKNESS + h_knob / 2
    
    # Move to aside spot and lower
    q_aside_pre, _ = r.reach(np.r_[aside_xy, z_tcp_table + 0.05], topdown_R(az), r.q)
    r.move_joints(q_aside_pre, 1.0)
    r.move_line(np.r_[aside_xy, z_tcp_table], topdown_R(az), 1.0)
    
    r.release(topdown_R(az), g.gap_open)
    r.checkpoint('aside', target=aside_xy)
    
    # 5. Pick the lid back up
    # Approach again
    ok1, q = r.reach(np.r_[at_grasp, z_tcp_table], topdown_R(az), r.seed(aside_xy))
    # Shift at_grasp to the new aside location
    at_aside = aside_xy - cv * (KNOB_RADIUS + 0.006)
    closed_at_aside = aside_xy - cv * (KNOB_RADIUS - SQUEEZE/2)
    
    ok1, q = r.reach(np.r_[at_aside, z_tcp_table], topdown_R(az), r.seed(aside_xy))
    ok2, q_pre = r.reach(np.r_[at_aside, z_tcp_table + 0.05], topdown_R(az), q)
    if not (ok1 and ok2):
        return 'unreachable'
        
    g2 = r.grasp(q_pre, np.r_[at_aside, z_tcp_table], 
                 np.r_[closed_at_aside, z_tcp_table], 
                 topdown_R(az), 2 * KNOB_RADIUS, 2 * KNOB_RADIUS + 0.02)
    
    if not g2.held:
        return 'grasp_miss'
    
    r.lift(0.1, topdown_R(az), 1.0)
    
    # 6. Put the lid back on the pot
    # Position TCP over pot center
    q_pot_pre, _ = r.reach(np.r_[pot_xy, pot_height + 0.05], topdown_R(az), r.q)
    r.move_joints(q_pot_pre, 1.0)
    
    # Use r.insert to carefully seat the lid's skirt into the pot
    # The seated height is the pot's rim height
    seated, _, _, _ = r.insert(
        pot_xy, 
        z_from=pot_height + 0.02, 
        z_to=pot_height, 
        T=2.0, 
        R=topdown_R(az), 
        h_fn=lambda u: u, 
        search_axis=np.array([1, 0, 0])
    )
    
    # Final release and home
    r.relax(topdown_R(az))
    r.release(topdown_R(az), g2.gap_open)
    r.home()
    
    return None
