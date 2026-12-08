import numpy as np
from actions import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    1. Identify source and target cups.
    2. Grasp the source cup.
    3. Move to a pouring position above the target cup.
    4. Execute the pour based on the video's tilt profile.
    5. Return the source cup to the table upright.
    """
    
    # 1. Perception
    r.home()
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    if len(cups) < 2:
        r.log("perception_fail", n_cups=len(cups))
        return 'perception'
    
    # The source cup is the smaller one (radius 21-25mm vs 33-40mm)
    sorted_cups = sorted(cups, key=lambda c: c['radius'])
    src = sorted_cups[0]
    tgt = sorted_cups[1]
    
    # 2. Grasp Source Cup
    # Closing axis is tangential to the cup
    az_src = np.arctan2(src['center'][1], src['center'][0]) + np.pi / 2
    cv_src = np.array([np.cos(az_src), np.sin(az_src)])
    
    # Grasp at half the height of the source cup
    z_grasp = src['height'] / 2
    # Fixed pad position
    at = np.r_[src['center'] - cv_src * (src['outer'] + 0.006), z_grasp]
    
    # Reachability check
    ok1, q = r.reach(at, topdown_R(az_src), r.seed(at))
    # Pre-grasp position: a few cm above the grasp point
    ok2, q_pre = r.reach(at + [0, 0, 0.06], topdown_R(az_src), q)
    if not (ok1 and ok2):
        return 'unreachable'
    
    # Execute grasp
    # Width for grasp is approx 2 * outer radius
    g = r.grasp(q_pre, at, at + np.r_[cv_src * 0.006, 0], topdown_R(az_src), 
                2 * src['outer'], 2 * src['outer'] + 0.026)
    if not g.held:
        return 'grasp_miss'
    
    # 3. Calculate Pouring Position
    # Pour direction is from source center to target center
    v_pour_xy = tgt['center'] - src['center']
    v_pour_xy /= np.linalg.norm(v_pour_xy)
    v_pour = np.r_[v_pour_xy, 0]
    
    # Tool closing axis (X) must be perpendicular to the pour direction (Y)
    # Tool axis is Z. If tool Z is world -Z, and Tool Y is v_pour, 
    # then Tool X is v_pour_xy rotated by +90 deg.
    cv_pour_xy = np.array([-v_pour_xy[1], v_pour_xy[0]])
    az_pour_tool = np.arctan2(cv_pour_xy[1], cv_pour_xy[0])
    
    theta_peak = np.radians(sk['tilt_deg_peak'])
    R_s = src['radius']
    H_s = src['height']
    
    # Calculate relative lip position at peak tilt
    # Relative to TCP (center of pads), lip is at [0, R_s, H_s/2] in tool frame
    # rotate by theta around tool X axis
    x_rel_peak = R_s * np.cos(theta_peak) + (H_s / 2) * np.sin(theta_peak)
    z_rel_peak = -R_s * np.sin(theta_peak) + (H_s / 2) * np.cos(theta_peak)
    
    # Target lip world position: target center + offset + height
    p_lip_world = np.r_[tgt['center'] + v_pour_xy * sk['lip_from_cup_axis_m'], 
                        tgt['height'] + sk['lip_above_rim_m']]
    
    # Solve for TCP world position
    p_tcp = p_lip_world - v_pour * x_rel_peak - np.array([0, 0, z_rel_peak])
    
    # Check reachability of pour pose
    ok_pour, q_pour = r.reach(p_tcp, topdown_R(az_pour_tool), r.q)
    if not ok_pour:
        # If not reachable, try shifting the TCP slightly towards the robot base
        p_tcp -= v_pour * 0.02
        ok_pour, q_pour = r.reach(p_tcp, topdown_R(az_pour_tool), r.q)
        if not ok_pour:
            return 'unreachable'
    
    # Move to pour starting position (upright)
    r.move_joints(q_pour, 1.5)
    
    # 4. Execute Pour
    # Use the tilt profile from the human video
    s_vals = sk['tilt_profile']['s']
    tilt_vals = sk['tilt_profile']['tilt_over_peak']
    
    for s, tilt_frac in zip(s_vals, tilt_vals):
        theta = tilt_frac * theta_peak
        # Rotate the tool orientation around the closing axis
        R_tilt = rot(cv_pour, theta) @ topdown_R(az_pour_tool)
        r.move_line(p_tcp, R_tilt, T=0.2)
        
    # Return to upright orientation
    r.move_line(p_tcp, topdown_R(az_pour_tool), T=0.5)
    
    # 5. Put Source Cup Back
    # Move back to the original source position
    # We want to place it upright, so use topdown_R(az_src) or the pour tool orientation
    # Let's use the original grasp azimuth for consistency
    p_place = np.r_[src['center'], 0] 
    # Ensure the TCP is at the same height as when we grasped it
    p_place[2] = z_grasp
    
    # Check reachability for placement
    ok_place, q_place = r.reach(p_place, topdown_R(az_src), r.q)
    if ok_place:
        r.move_line(p_place, topdown_R(az_src), T=1.0)
        r.release(topdown_R(az_src), g.gap_open)
    else:
        # Just release and hope for the best if exact position is unreachable
        r.release(topdown_R(az_pour_tool), g.gap_open)
        
    r.home()
    return None

