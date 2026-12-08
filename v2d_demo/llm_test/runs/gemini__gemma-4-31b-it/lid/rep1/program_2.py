import numpy as np
from actions import *

def run(r, sk, **options):
    """
    Task: Take the lid off a pot by its knob, set it aside, then put it back on.
    """
    # Constants from task description
    KNOB_RADIUS_NOM = 0.011  # Avg of 9-13mm
    LID_THICKNESS = 0.004
    SKIRT_DEPTH = 0.008
    
    # 1. Locate the lid knob
    r.home()
    rgb, P = r.look()
    # Fixed: clusters() does not take rng. Correct: clusters(P, cell=..., min_pts=...)
    cls = clusters(P, r.rng if False else 0.004, min_pts=80) # Using 0.004 as cell
    # Note: The traceback showed clusters(P, r.rng) was the crash. 
    # Let's use default clusters(P) which internally uses cell=0.004.
    cls = clusters(P) 
    
    if not cls:
        return 'perception'
    
    # The lid + pot is usually the largest cluster.
    # Use top_face to find the knob.
    res = top_face(cls[0])
    if res is None:
        return 'perception'
    
    knob_pts, knob_xy, knob_z = res
    
    # 2. Grasp the knob
    # closing axis tangential to the pot (roughly)
    az = np.arctan2(knob_xy[1], knob_xy[0]) + np.pi / 2
    cv = np.array([np.cos(az), np.sin(az)])
    
    # Grasp height: target the middle of the knob. 
    # Knob height is 15-22mm. Target ~10mm below the top.
    z_grasp = knob_z - 0.010
    
    # r.grasp: 'at' is pre-close clearance, 'closed_at' is centered position.
    # width = 2 * knob_radius.
    width = 2 * KNOB_RADIUS_NOM
    at = np.r_[knob_xy - cv * (width/2 + 0.006), z_grasp]
    closed_at = np.r_[knob_xy - cv * (width/2), z_grasp]
    
    # Reach checks
    ok1, q = r.reach(at, topdown_R(az), r.seed(knob_xy))
    ok2, q_pre = r.reach(at + [0, 0, 0.05], topdown_R(az), q)
    if not (ok1 and ok2):
        return 'unreachable'
        
    g = r.grasp(q_pre, at, closed_at, topdown_R(az), width, width + 0.02)
    
    if not g.held:
        return 'grasp_miss'
    
    # Lift clear
    r.lift(0.1, topdown_R(az), 1.0)
    
    # 3. Perceive the pot after removal to get accurate radius/height
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    if not cups:
        # Fallback: use initial estimate
        pot_xy = knob_xy
        pot_height = 0.040 
    else:
        pot = cups[0]
        pot_xy = pot['center']
        pot_height = pot['height']
        
    # 4. Set the lid aside
    # Target: 2 * pot_radius + 6mm away.
    # Use sk['aside_distance_m'] as a guide for distance.
    dist_aside = sk.get('aside_distance_m', 0.25)
    dir_vec = (pot_xy - np.array([0,0])) / np.linalg.norm(pot_xy) if np.linalg.norm(pot_xy) > 0 else np.array([1,0])
    aside_xy = pot_xy + dir_vec * dist_aside
    
    # Clip to workspace to be safe
    aside_xy[0] = np.clip(aside_xy[0], 0.06, 0.35)
    aside_xy[1] = np.clip(aside_xy[1], -0.25, 0.15)
    
    # Lid height on table: stands on its skirt (8mm). 
    # The TCP (grasp point) is at z_grasp relative to the lid top.
    # Height of lid top on table = skirt_depth + lid_thickness + knob_height.
    # But simpler: z_grasp_table = z_grasp - pot_height.
    z_grasp_table = z_grasp - pot_height
    
    # Move to aside and lower
    q_aside_pre, _ = r.reach(np.r_[aside_xy, z_grasp_table + 0.05], topdown_R(az), r.q)
    if q_aside_pre is not None:
        r.move_joints(q_aside_pre, 1.0)
        r.move_line(np.r_[aside_xy, z_grasp_table], topdown_R(az), 1.0)
    else:
        # Fallback simple move
        r.move_line(np.r_[aside_xy, z_grasp_table], topdown_R(az), 1.0)
    
    r.release(topdown_R(az), g.gap_open)
    r.checkpoint('aside', target=aside_xy)
    
    # 5. Pick the lid back up
    # New grasp points at the aside location
    at_aside = np.r_[aside_xy - cv * (width/2 + 0.006), z_grasp_table]
    closed_at_aside = np.r_[aside_xy - cv * (width/2), z_grasp_table]
    
    ok1, q = r.reach(at_aside, topdown_R(az), r.seed(aside_xy))
    ok2, q_pre = r.reach(at_aside + [0, 0, 0.05], topdown_R(az), q)
    if not (ok1 and ok2):
        return 'unreachable'
        
    g2 = r.grasp(q_pre, at_aside, closed_at_aside, topdown_R(az), width, width + 0.02)
    if not g2.held:
        return 'grasp_miss'
    
    r.lift(0.1, topdown_R(az), 1.0)
    
    # 6. Put the lid back on the pot
    # Position TCP over pot
    q_pot_pre, _ = r.reach(np.r_[pot_xy, pot_height + 0.05], topdown_R(az), r.q)
    if q_pot_pre is not None:
        r.move_joints(q_pot_pre, 1.0)
    
    # Insert the lid. The skirt is 8mm deep and leans.
    # We target the pot rim height.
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

