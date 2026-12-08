import numpy as np
from actions import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    - Identifies source (smaller) and target (larger) cups.
    - Grasps the source cup.
    - Moves the source cup above the target cup.
    - Executes a pour based on the tilt profile from the skill data.
    - Returns the source cup to the table upright.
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
    # Closing axis is tangential to the cup for a stable grip
    az_src = np.arctan2(src['center'][1], src['center'][0]) + np.pi / 2
    cv_src = np.array([np.cos(az_src), np.sin(az_src)])
    
    # Grasp at roughly 1/3 to 1/2 height of the source cup
    z_grasp = src['height'] * 0.4
    # Fixed pad position: slightly outside the outer radius
    at = np.r_[src['center'] - cv_src * (src['outer'] + 0.006), z_grasp]
    
    # Reachability check with loose=True to allow for minor orientation flexibility
    ok1, q = r.reach(at, topdown_R(az_src), r.seed(at), loose=True)
    # Pre-grasp position: vertically above the grasp point
    ok2, q_pre = r.reach(at + [0, 0, 0.05], topdown_R(az_src), q, loose=True)
    
    if not (ok1 and ok2):
        r.log("reach_grasp_fail", at=at)
        return 'unreachable'
    
    # Execute grasp: center the object between the jaws
    g = r.grasp(q_pre, at, at + np.r_[cv_src * 0.006, 0], topdown_R(az_src), 
                2 * src['outer'], 2 * src['outer'] + 0.026)
    if not g.held:
        r.log("grasp_miss", gap=g.gap)
        return 'grasp_miss'
    
    # 3. Calculate Pouring Position
    # Pour direction is from source center to target center
    v_pour_xy = tgt['center'] - src['center']
    v_pour_xy /= np.linalg.norm(v_pour_xy)
    v_pour = np.r_[v_pour_xy, 0]
    
    # Tool orientation: X (closing axis) perpendicular to pour direction (Y)
    cv_pour_xy = np.array([-v_pour_xy[1], v_pour_xy[0]])
    az_pour_tool = np.arctan2(cv_pour_xy[1], cv_pour_xy[0])
    
    theta_peak = np.radians(sk['tilt_deg_peak'])
    R_s = src['radius']
    H_s = src['height']
    
    # Lip position relative to TCP when tilted at peak
    # TCP is center of pads. Tool Z is down, Tool Y is pour direction.
    # Rotation theta around X-axis: 
    # Y_rel = R*cos(theta) + (H/2)*sin(theta)
    # Z_rel = -R*sin(theta) + (H/2)*cos(theta)
    x_rel_peak = R_s * np.cos(theta_peak) + (H_s / 2) * np.sin(theta_peak)
    z_rel_peak = -R_s * np.sin(theta_peak) + (H_s / 2) * np.cos(theta_peak)
    
    # Target lip world position: target center + horizontal offset + height
    p_lip_world = np.r_[tgt['center'] + v_pour_xy * sk['lip_from_cup_axis_m'], 
                        tgt['height'] + sk['lip_above_rim_m']]
    
    # TCP world position: move back from lip along the pour and vertical axes
    p_tcp = p_lip_world - v_pour * x_rel_peak - np.array([0, 0, z_rel_peak])
    
    # Check reachability for pour pose (starting upright)
    ok_pour, q_pour = r.reach(p_tcp, topdown_R(az_pour_tool), r.q, loose=True)
    if not ok_pour:
        # Adjust p_tcp slightly to improve reachability (move closer to base)
        p_tcp -= v_pour * 0.02
        ok_pour, q_pour = r.reach(p_tcp, topdown_R(az_pour_tool), r.q, loose=True)
        if not ok_pour:
            r.log("reach_pour_fail", p_tcp=p_tcp)
            return 'unreachable'
    
    # Move to pour starting position
    r.move_joints(q_pour, 1.5)
    
    # 4. Execute Pour
    # Follow the tilt profile from the skill video
    s_vals = sk['tilt_profile']['s']
    tilt_vals = sk['tilt_profile']['tilt_over_peak']
    
    # Pouring consists of tilting down and then back up
    for s, tilt_frac in zip(s_vals, tilt_vals):
        theta = tilt_frac * theta_peak
        # Rotation around the closing axis (X) tilts the tool (Z) towards the target (Y)
        R_tilt = rot(cv_pour, theta) @ topdown_R(az_pour_tool)
        # move_line is used to maintain the TCP position while tilting
        r.move_line(p_tcp, R_tilt, T=0.2)
        
    # Return to upright orientation before moving away
    r.move_line(p_tcp, topdown_R(az_pour_tool), T=0.5)
    
    # 5. Put Source Cup Back
    # Place the cup back near its original location, upright
    p_place = np.r_[src['center'], z_grasp]
    
    # Use a slightly more relaxed reach for placement
    ok_place, q_place = r.reach(p_place, topdown_R(az_src), r.q, loose=True)
    if ok_place:
        r.move_line(p_place, topdown_R(az_src), T=1.0)
        r.release(topdown_R(az_src), g.gap_open)
    else:
        # Fallback: release in a safe high position
        r.release(topdown_R(az_pour_tool), g.gap_open)
        
    r.home()
    return None
