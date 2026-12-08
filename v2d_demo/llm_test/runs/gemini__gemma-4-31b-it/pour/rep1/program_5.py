import numpy as np
from actions import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    - Identifies source (smaller) and target (larger) cups.
    - Grasps the source cup carefully.
    - Moves to a calculated pouring position above the target cup.
    - Executes the pour based on the human skill tilt profile.
    - Returns the source cup to the table upright.
    """
    
    # 1. Perception
    r.home()
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    if len(cups) < 2:
        r.log("perception_fail", n_cups=len(cups))
        return 'perception'
    
    # Source cup is smaller (radius 21-25mm) than target (33-40mm)
    sorted_cups = sorted(cups, key=lambda c: c['radius'])
    src = sorted_cups[0]
    tgt = sorted_cups[1]
    
    # 2. Grasp Source Cup
    # Use a tangential closing axis for the source cup
    az_src = np.arctan2(src['center'][1], src['center'][0]) + np.pi / 2
    cv_src = np.array([np.cos(az_src), np.sin(az_src)])
    
    # Grasp at roughly 1/3 height for stability
    z_grasp = src['height'] * 0.35
    
    # Set 'at' (start) and 'closed_at' (end) for the fixed pad to center the cup.
    # Increased clearance to avoid pushing the cup before the grasp.
    clearance = 0.012 
    at = np.r_[src['center'] - cv_src * (src['outer'] + clearance), z_grasp]
    closed_at = np.r_[src['center'] - cv_src * (src['outer'] + 0.002), z_grasp]
    
    # Reachability check
    ok1, q = r.reach(at, topdown_R(az_src), r.seed(at), loose=True)
    ok2, q_pre = r.reach(at + [0, 0, 0.06], topdown_R(az_src), q, loose=True)
    
    if not (ok1 and ok2):
        r.log("reach_grasp_fail", at=at)
        return 'unreachable'
    
    # Execute grasp: width is diameter of source cup
    g = r.grasp(q_pre, at, closed_at, topdown_R(az_src), 
                2 * src['outer'], 2 * src['outer'] + 0.030)
    if not g.held:
        r.log("grasp_miss", gap=g.gap)
        return 'grasp_miss'
    
    # 3. Calculate Pouring Position
    # Pour direction: from source center to target center (Y-axis of tool)
    v_pour_xy = tgt['center'] - src['center']
    v_pour_xy /= np.linalg.norm(v_pour_xy)
    
    # Tool X-axis (closing axis) must be perpendicular to the pour direction
    axis_x_xy = np.array([-v_pour_xy[1], v_pour_xy[0]])
    az_pour_tool = np.arctan2(axis_x_xy[1], axis_x_xy[0])
    axis_x_3d = np.r_[axis_x_xy, 0]
    
    theta_peak = np.radians(sk['tilt_deg_peak'])
    R_s = src['radius']
    H_s = src['height']
    
    # Geometry at peak tilt relative to TCP (which is at z_grasp):
    # Upright tool frame: X=closing, Y=pour, Z=down.
    # Relative to TCP, the lip is at: Y=R_s, Z=-(H_s - z_grasp)
    y_upright = R_s
    z_upright = -(H_s - z_grasp)
    
    # Rotate by theta around X-axis:
    # Y_rel = y_upright * cos(theta) - z_upright * sin(theta)
    # Z_rel = y_upright * sin(theta) + z_upright * cos(theta)
    y_rel_peak = y_upright * np.cos(theta_peak) - z_upright * np.sin(theta_peak)
    z_rel_peak = y_upright * np.sin(theta_peak) + z_upright * np.cos(theta_peak)
    
    # We want the lip to be roughly over the target center at peak tilt
    margin = 0.02
    p_lip_world = np.r_[tgt['center'], tgt['height'] + margin]
    
    # TCP = lip_world - (Y_rel * v_pour_xy) - (Z_rel * [0,0,1])
    # Since Tool Z is down, a positive Z_rel means the lip is below the TCP.
    p_tcp = p_lip_world - np.r_[v_pour_xy * y_rel_peak, 0] - np.array([0, 0, z_rel_peak])
    
    # Check reachability of the pour TCP position (starting upright)
    ok_pour, q_pour = r.reach(p_tcp, topdown_R(az_pour_tool), r.q, loose=True)
    if not ok_pour:
        # Try adjusting TCP position to bring it closer to the robot base
        p_tcp -= np.r_[v_pour_xy * 0.04, 0]
        ok_pour, q_pour = r.reach(p_tcp, topdown_R(az_pour_tool), r.q, loose=True)
        if not ok_pour:
            r.log("reach_pour_fail", p_tcp=p_tcp)
            return 'unreachable'
    
    r.move_joints(q_pour, 1.5)
    
    # 4. Execute Pour
    # Use the tilt profile from the skill video (s, tilt_over_peak)
    s_vals = sk['tilt_profile']['s']
    tilt_vals = sk['tilt_profile']['tilt_over_peak']
    
    for s, tilt_frac in zip(s_vals, tilt_vals):
        theta = tilt_frac * theta_peak
        # Rotate the tool orientation around the closing axis (X)
        R_tilt = rot(axis_x_3d, theta) @ topdown_R(az_pour_tool)
        # Use move_line to tilt in place
        r.move_line(p_tcp, R_tilt, T=0.2)
        
    # Return to upright orientation
    r.move_line(p_tcp, topdown_R(az_pour_tool), T=0.5)
    
    # 5. Put Source Cup Back Upright
    # Return to original source XY position, upright
    p_place = np.r_[src['center'], z_grasp]
    
    ok_place, q_place = r.reach(p_place, topdown_R(az_src), r.q, loose=True)
    if ok_place:
        r.move_line(p_place, topdown_R(az_src), T=1.0)
        r.release(topdown_R(az_src), g.gap_open)
    else:
        # Fallback: release in a safe position
        r.release(topdown_R(az_pour_tool), g.gap_open)
        
    r.home()
    return None
