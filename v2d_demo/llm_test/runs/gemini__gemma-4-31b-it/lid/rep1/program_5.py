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
    # Broad cast fix: subtract 2D centroid from 2D projection of points
    dists = np.linalg.norm(knob_pts[:, :2] - knob_xy, axis=1)
    if len(dists) > 0:
        knob_radius = np.median(dists)
    else:
        knob_radius = 0.011 # Nominal
    
    # The knob diameter is 18-26mm. Ensure we have a reasonable width for the gripper.
    width = 2 * knob_radius
    width = np.clip(width, 0.018, 0.026)
    
    # 2. Grasp the knob
    # Try multiple azimuths to find a reachable pose for the 5-axis arm.
    # The most reachable closing axes are often perpendicular to the vector from the base.
    base_az = np.arctan2(knob_xy[1], knob_xy[0])
    z_grasp = knob_z - 0.010 # Target middle of knob
    
    q_pre = None
    final_az = 0
    
    # Search for a reachable azimuth (prioritize perpendicular to base vector)
    for offset in [np.pi/2, -np.pi/2, 0, np.pi, np.pi/4, -np.pi/4]:
        az = base_az + offset
        cv = np.array([np.cos(az), np.sin(az)])
        at = np.r_[knob_xy - cv * (width/2 + 0.007), z_grasp]
        
        ok1, q = r.reach(at, topdown_R(az), r.seed(at))
        if ok1:
            # Also check if pre-grasp is reachable
            ok2, q_pre_cand = r.reach(at + [0, 0, 0.06], topdown_R(az), q)
            if ok2:
                q_pre = q_pre_cand
                final_az = az
                break
    
    if q_pre is None:
        return 'unreachable'
    
    cv = np.array([np.cos(final_az), np.sin(final_az)])
    at = np.r_[knob_xy - cv * (width/2 + 0.007), z_grasp]
    closed_at = np.r_[knob_xy - cv * (width/2), z_grasp]
    
    g = r.grasp(q_pre, at, closed_at, topdown_R(final_az), width, width + 0.025)
    if not g.held:
        return 'grasp_miss'
    
    # Lift the lid high to clear the pot
    r.lift(0.1, topdown_R(final_az), 1.0)
    
    # 3. Perceive the pot after removal to get its rim height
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
    # Target: distance > 2 * pot_radius + 6mm. 15cm from pot center is safe.
    dist_aside = 0.15
    dir_vec = pot_xy / np.linalg.norm(pot_xy) if np.linalg.norm(pot_xy) > 0 else np.array([1, 0])
    aside_xy = pot_xy + dir_vec * dist_aside
    
    # Stay within workspace
    aside_xy[0] = np.clip(aside_xy[0], 0.06, 0.35)
    aside_xy[1] = np.clip(aside_xy[1], -0.25, 0.15)
    
    # Lid height on table: it stands on its skirt (8mm) + plate (4mm).
    # The top of the knob on table = 0.012 + (knob_z - pot_height)
    z_top_table = 0.012 + (knob_z - pot_height)
    z_grasp_table = z_top_table - 0.010
    
    # Check reach for the aside position and adjust if necessary
    at_aside_final = np.r_[aside_xy - cv * (width/2 + 0.007), z_grasp_table]
    ok_aside, q_aside = r.reach(at_aside_final, topdown_R(final_az), r.q)
    if not ok_aside:
        # Shift slightly to find a reachable spot
        aside_xy += np.array([0, 0.04])
        at_aside_final = np.r_[aside_xy - cv * (width/2 + 0.007), z_grasp_table]
        ok_aside, q_aside = r.reach(at_aside_final, topdown_R(final_az), r.q)
        if not ok_aside:
            return 'unreachable'

    q_aside_pre, _ = r.reach(at_aside_final + [0, 0, 0.06], topdown_R(final_az), q_aside)
    r.move_joints(q_aside_pre, 1.0)
    r.move_line(at_aside_final, topdown_R(final_az), 1.0)
    
    r.release(topdown_R(final_az), g.gap_open)
    r.checkpoint('aside', target=aside_xy)
    
    # 5. Pick the lid back up
    at_aside_grasp = np.r_[aside_xy - cv * (width/2 + 0.007), z_grasp_table]
    closed_at_aside = np.r_[aside_xy - cv * (width/2), z_grasp_table]
    
    ok_back, q_back = r.reach(at_aside_grasp, topdown_R(final_az), r.seed(at_aside_grasp))
    ok_back_pre, q_back_pre = r.reach(at_aside_grasp + [0, 0, 0.06], topdown_R(final_az), q_back)
    if not (ok_back and ok_back_pre):
        return 'unreachable'
        
    g2 = r.grasp(q_back_pre, at_aside_grasp, closed_at_aside, topdown_R(final_az), width, width + 0.025)
    if not g2.held:
        return 'grasp_miss'
    
    r.lift(0.1, topdown_R(final_az), 1.0)
    
    # 6. Put the lid back on the pot
    # Position TCP over the pot center
    q_pot_pre, _ = r.reach(np.r_[pot_xy, pot_height + 0.06], topdown_R(final_az), r.q)
    if q_pot_pre is not None:
        r.move_joints(q_pot_pre, 1.0)
    
    # Insert the lid skirt into the pot
    seated, _, _, _ = r.insert(
        pot_xy, 
        z_from=pot_height + 0.02, 
        z_to=pot_height, 
        T=2.0, 
        R=topdown_R(final_az), 
        h_fn=lambda u: u, 
        search_axis=np.array([1, 0, 0])
    )
    
    r.relax(topdown_R(final_az))
    r.release(topdown_R(final_az), g2.gap_open)
    r.home()
    
    return None
