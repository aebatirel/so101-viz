import numpy as np
from actions import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    - Identify source (smaller) and target (larger) cups.
    - Grasp the source cup carefully to avoid knocking it over.
    - Move to a calculated pouring position above the target cup.
    - Execute the pour based on the human skill tilt profile.
    - Return the source cup to the table upright.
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
    
    # Grasp at 1/3 height for stability
    z_grasp = src['height'] * 0.35
    
    # Set 'at' (start) and 'closed_at' (end) for the fixed pad to center the cup.
    # We increase clearance to avoid pushing the cup during the descend.
    clearance = 0.010 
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
    # Pour direction: from source center to target center
    v_pour_xy = tgt['center'] - src['center']
    v_pour_xy /= np.linalg.norm(v_pour_xy)
    v_pour = np.r_[v_pour_xy, 0]
    
    # Tool orientation: X (closing axis) perpendicular to pour direction (Y)
    cv_pour_xy = np.array([-v_pour_xy[1], v_pour_xy[0]])
    az_pour_tool = np.arctan2(cv_pour_xy[1], cv_pour_xy[0])
    
    theta_peak = np.radians(sk['tilt_deg_peak'])
    R_s = src['radius']
    H_s = src['height']
    
    # At peak tilt theta, the lip position relative to the TCP:
    # Y_rel (along pour dir) = R_s*cos(theta) + (H_s/2)*sin(theta)
    # Z_rel (vertical) = -R_s*sin(theta) + (H_s/2)*cos(theta)
    y_rel_peak = R_s * np.cos(theta_peak) + (H_s / 2) * np.sin(theta_peak)
    z_rel_peak = -R_s * np.sin(theta_peak) + (H_s / 2) * np.cos(theta_peak)
    
    # We want the lip to be roughly over the target center.
    # p_tcp_peak = tgt_center - y_rel_peak * v_pour_xy + [0, 0, target_height + margin - z_rel_peak]
    margin = 0.02
    p_tcp = np.r_[tgt['center'] - v_pour_xy * y_rel_peak, 
                  tgt['height'] + margin - z_rel_peak]
    
    # Check reachability of the pour TCP position (starting upright)
    ok_pour, q_pour = r.reach(p_tcp, topdown_R(az_pour_tool), r.q, loose=True)
    if not ok_pour:
        # Adjust TCP to be closer to the robot base if unreachable
        p_tcp -= v_pour * 0.03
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
        # Rotate the TCP around the tool's X-axis (closing axis) to pour
        # v_pour (World) is the tool's Y-axis.
        R_tilt = rot(cv_pour, theta) @ topdown_R(az_pour_tool)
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
        # Fallback: release above the table
        r.release(topdown_R(az_pour_tool), g.gap_open)
        
    r.home()
    return None

