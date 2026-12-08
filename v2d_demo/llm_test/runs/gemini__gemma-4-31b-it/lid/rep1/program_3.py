import numpy as np
from actions import *

def run(r, sk, **options):
    """
    Task: Take the lid off a pot by its knob, set it aside, then put it back on.
    """
    # Constants
    LID_THICKNESS = 0.004
    SKIRT_DEPTH = 0.008
    SQUEEZE = 0.004
    
    # 1. Locate the lid knob
    r.home()
    rgb, P = r.look()
    cls = clusters(P)
    if not cls:
        return 'perception'
    
    # The lid + pot is usually the largest cluster
    res = top_face(cls[0])
    if res is None:
        return 'perception'
    
    knob_pts, knob_xy, knob_z = res
    
    # Estimate the knob width from the top face points
    dists = np.linalg.norm(knob_pts - knob_xy, axis=1)
    if len(dists) > 0:
        knob_radius = np.median(dists)
    else:
        knob_radius = 0.011 # Default
    
    width = 2 * knob_radius
    
    # 2. Grasp the knob
    # Azimuth: perpendicular to the radial vector from base to avoid singularities
    az = np.arctan2(knob_xy[1], knob_xy[0]) + np.pi / 2
    cv = np.array([np.cos(az), np.sin(az)])
    
    # Grasp height: target slightly below the top of the knob
    z_grasp = knob_z - 0.010
    
    # r.grasp: 'at' is pre-close position of fixed pad, 'closed_at' is final centring position
    at = np.r_[knob_xy - cv * (width/2 + 0.006), z_grasp]
    closed_at = np.r_[knob_xy - cv * (width/2), z_grasp]
    
    # Reach checks
    ok1, q = r.reach(at, topdown_R(az), r.seed(knob_xy))
    ok2, q_pre = r.reach(at + [0, 0, 0.05], topdown_R(az), q)
    if not (ok1 and ok2):
        # Try slightly different azimuth if unreachable
        az -= np.pi/4
        cv = np.array([np.cos(az), np.sin(az)])
        at = np.r_[knob_xy - cv * (width/2 + 0.006), z_grasp]
        closed_at = np.r_[knob_xy - cv * (width/2), z_grasp]
        ok1, q = r.reach(at, topdown_R(az), r.seed(knob_xy))
        ok2, q_pre = r.reach(at + [0, 0, 0.05], topdown_R(az), q)
        if not (ok1 and ok2):
            return 'unreachable'
        
    g = r.grasp(q_pre, at, closed_at, topdown_R(az), width, width + 0.02)
    if not g.held:
        return 'grasp_miss'
    
    r.lift(0.1, topdown_R(az), 1.0)
    
    # 3. Perceive the pot after removal to get accurate height
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    if not cups:
        pot_xy = knob_xy
        pot_height = 0.040 
    else:
        pot = cups[0]
        pot_xy = pot['center']
        pot_height = pot['height']
        
    # 4. Set the lid aside
    # Calculate distance to be safely within workspace (< 0.4m) and satisfying scorer (> 2*rad + 6mm)
    # Pot is 15-20cm from base. Using 15cm offset is usually safe.
    dist_aside = 0.15
    dir_vec = pot_xy / np.linalg.norm(pot_xy) if np.linalg.norm(pot_xy) > 0 else np.array([1, 0])
    aside_xy = pot_xy + dir_vec * dist_aside
    
    # Ensure we stay within WORKSPACE (0.04, 0.40, -0.30, 0.22)
    aside_xy[0] = np.clip(aside_xy[0], 0.06, 0.35)
    aside_xy[1] = np.clip(aside_xy[1], -0.25, 0.15)
    
    # Height on table: the lid rests on its skirt.
    # Lid top height on table = SKIRT_DEPTH + LID_THICKNESS + (knob_z - pot_height - LID_THICKNESS)
    # = SKIRT_DEPTH + knob_z - pot_height.
    z_top_table = SKIRT_DEPTH + knob_z - pot_height
    z_grasp_table = z_top_table - 0.010
    
    # Move to aside and lower
    # Check reach for the aside position
    at_aside_final = np.r_[aside_xy - cv * (width/2 + 0.006), z_grasp_table]
    ok_aside, q_aside = r.reach(at_aside_final, topdown_R(az), r.q)
    if not ok_aside:
        # If not reachable, shift aside_xy slightly
        aside_xy += np.array([0, 0.05])
        at_aside_final = np.r_[aside_xy - cv * (width/2 + 0.006), z_grasp_table]
        ok_aside, q_aside = r.reach(at_aside_final, topdown_R(az), r.q)
        if not ok_aside:
            return 'unreachable'

    q_aside_pre, _ = r.reach(at_aside_final + [0, 0, 0.05], topdown_R(az), q_aside)
    r.move_joints(q_aside_pre, 1.0)
    r.move_line(at_aside_final, topdown_R(az), 1.0)
    
    r.release(topdown_R(az), g.gap_open)
    r.checkpoint('aside', target=aside_xy)
    
    # 5. Pick the lid back up
    # The TCP position for the grasp at the aside location
    at_aside_grasp = np.r_[aside_xy - cv * (width/2 + 0.006), z_grasp_table]
    closed_at_aside = np.r_[aside_xy - cv * (width/2), z_grasp_table]
    
    ok_back, q_back = r.reach(at_aside_grasp, topdown_R(az), r.seed(aside_xy))
    ok_back_pre, q_back_pre = r.reach(at_aside_grasp + [0, 0, 0.05], topdown_R(az), q_back)
    if not (ok_back and ok_back_pre):
        return 'unreachable'
        
    g2 = r.grasp(q_back_pre, at_aside_grasp, closed_at_aside, topdown_R(az), width, width + 0.02)
    if not g2.held:
        return 'grasp_miss'
    
    r.lift(0.1, topdown_R(az), 1.0)
    
    # 6. Put the lid back on the pot
    # Position TCP over pot
    q_pot_pre, _ = r.reach(np.r_[pot_xy, pot_height + 0.05], topdown_R(az), r.q)
    if q_pot_pre is not None:
        r.move_joints(q_pot_pre, 1.0)
    
    # Use r.insert to seat the lid skirt (8mm) into the pot
    seated, _, _, _ = r.insert(
        pot_xy, 
        z_from=pot_height + 0.02, 
        z_to=pot_height, 
        T=2.0, 
        R=topdown_R(az), 
        h_fn=lambda u: u, 
        search_axis=np.array([1, 0, 0])
    )
    
    r.relax(topdown_R(az))
    r.release(topdown_R(az), g2.gap_open)
    r.home()
    
    return None
