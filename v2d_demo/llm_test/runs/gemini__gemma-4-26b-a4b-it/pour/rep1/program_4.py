import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    """
    Task: Pour beads from a source cup into a target cup and place the source cup upright.
    """
    r.home(T=1.5)
    r.log("Starting pour task")

    # 1. Perception: Identify cups
    rgb, P = r.look()
    cups = find_open_containers(P, r.rng)
    
    if len(cups) < 2:
        r.log("Failed to find two cups")
        return 'perception'
    
    # Identify source (smaller) and target (larger) cups
    cups_sorted = sorted(cups, key=lambda c: c['radius'])
    c_s = cups_sorted[0]
    c_t = cups_sorted[1]
    
    r.log(f"Found source cup (r={c_s['radius']:.3f}) and target cup (r={c_t['radius']:.3f})")

    # 2. Grasping the source cup
    # direction: unit vector from source to target
    diff = c_t['center'] - c_s['center']
    dist = np.linalg.norm(diff[:2])
    direction = diff[:2] / dist if dist > 1e-6 else np.array([1.0, 0.0])
    
    # To pour towards target, we tilt around an axis perpendicular to 'direction'.
    # Let the gripper's closing axis (x) be this tilt axis.
    tilt_axis = np.array([-direction[1], direction[0], 0.0])
    tilt_axis /= np.linalg.norm(tilt_axis)
    az_s = math.atan2(tilt_axis[1], tilt_axis[0])
    R_s = topdown_R(az_s)
    
    # Grasp height: middle of the wall
    z_grasp = c_s['height'] * 0.5
    W_s = 2 * c_s['radius']
    gap_open = W_s + 0.03
    
    # at: initial position of the fixed pad (centring the cup in the gap).
    # The fixed pad is placed at center - (gap/2) * tilt_axis.
    at_s_xy = c_s['center'] - (gap_open / 2.0) * tilt_axis[:2]
    at_s = np.r_[at_s_xy, z_grasp]
    closed_at_s = np.r_[c_s['center'] - (W_s / 2.0) * tilt_axis[:2], z_grasp]
    
    grasp_success = False
    for attempt in range(max_retries + 1):
        r.log(f"Grasp attempt {attempt + 1}")
        
        # Pre-grasp position: above at_s. Using loose=True for a safer approach.
        q_pre_pos = at_s + np.array([0, 0, 0.07])
        ok1, q1 = r.reach(at_s, R_s, r.seed(at_s))
        ok2, q_pre = r.reach(q_pre_pos, R_s, q1, loose=True)
        
        if not (ok1 and ok2):
            r.log("Pre-grasp position unreachable")
            return 'unreachable'
            
        g = r.grasp(q_pre, at_s, closed_at_s, R_s, W_s, gap_open)
        if g.held:
            grasp_success = True
            r.log("Grasp successful")
            break
        else:
            r.log("Grasp failed, backing off")
            # If the cup moved or grasp was bad, try to return to a safe position
            r.back_off(g, up=0.03, set_down=z_grasp)
            
    if not grasp_success:
        return 'grasp_miss'

    # 3. Pouring
    r.log("Starting pouring motion")
    
    # Target spout position in world coordinates
    theta_max = math.radians(sk['tilt_deg_peak'])
    target_rim_z = c_t['height']
    spout_target_xy = c_t['center'] + direction * sk['lip_from_cup_axis_m']
    spout_target_z = target_rim_z + sk['lip_above_rim_m']
    spout_target = np.array([spout_target_xy[0], spout_target_xy[1], spout_target_z])

    # Interpolate tilt from the video data
    s_vals = np.array(sk['tilt_profile']['s'])
    tilt_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    
    def get_tilt(u):
        if u <= 0: return 0.0
        if u >= 1: return tilt_vals[-1]
        return np.interp(u, s_vals, tilt_vals)

    # Relative spout position in the cup's local frame (at theta=0)
    # In gripper frame, x is tilt_axis, y is -direction, z is up.
    # R_s @ [0, -radius, height] = -radius * y_axis + height * z_axis
    # = -radius * (-direction) + height * z = r*direction + h*z. Correct.
    r_s = c_s['radius']
    h_s = c_s['height']
    local_spout = np.array([0.0, -r_s, h_s])

    def p_fn(u):
        theta = theta_max * get_tilt(u)
        # Rotate around the gripper's local x-axis (the tilt axis)
        R_total = R_s @ rot(np.array([1.0, 0.0, 0.0]), theta)
        return spout_target - R_total @ local_spout

    def R_fn(u):
        theta = theta_max * get_tilt(u)
        return R_s @ rot(np.array([1.0, 0.0, 0.0]), theta)

    # Move to a safe hover position above the target spout
    p_hover_start = spout_target + np.array([0, 0, 0.1])
    ok_hover, q_hover = r.reach(p_hover_start, R_s, r.seed(p_hover_start))
    if not ok_hover:
        r.log("Pour hover position unreachable")
        return 'unreachable'
    
    r.move_line(p_hover_start, R_s, 1.0)
    
    # Execute the pour
    r.follow(p_fn, R_fn, 4.5)
    r.hold(1.0)
    
    # Return to upright (theta = 0)
    r.follow(lambda u: p_fn(1-u), lambda u: R_fn(1-u), 2.0)

    # 4. Place the source cup back down
    r.log("Placing source cup back")
    p_place_hover = np.array([c_s['center'][0], c_s['center'][1], 0.1])
    ok_place, q_place = r.reach(p_place_hover, R_s, r.seed(p_place_hover))
    if ok_place:
        r.move_line(p_place_hover, R_s, 1.0)
        r.move_line(np.array([c_s['center'][0], c_s['center'][1], c_s['height'] + 0.02]), R_s, 1.0)
        r.release(R_s, gap_open)
    else:
        # Fallback if place is unreachable
        r.release(R_s, gap_open)

    r.hold(0.5)
    r.home(T=1.0)
    r.log("Task complete")
    return None
