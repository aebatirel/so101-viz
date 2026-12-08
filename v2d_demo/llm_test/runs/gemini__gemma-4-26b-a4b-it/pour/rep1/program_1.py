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
    # Source radius: 21-25mm, Target radius: 33-40mm
    cups_sorted = sorted(cups, key=lambda c: c['radius'])
    c_s = cups_sorted[0]
    c_t = cups_sorted[1]
    
    r.log(f"Found source cup (r={c_s['radius']:.3f}) and target cup (r={c_t['radius']:.3f})")

    # 2. Grasping the source cup
    # The cup is straight-walled, grasp it from the sides.
    # The closing axis (x-axis of gripper) should be tangential to the cup.
    az_s = np.arctan2(c_s['center'][1], c_s['center'][0]) + np.pi / 2
    cv_s = np.array([np.cos(az_s), np.sin(az_s)])
    R_s = topdown_R(az_s)
    
    # Grasp height: middle of the wall
    z_grasp = c_s['height'] * 0.5
    W_s = 2 * c_s['radius']
    
    # r.grasp(q_pre, at, closed_at, R, width, gap_open)
    # at and closed_at are TCP positions (center of the fixed pad).
    # To center the cup, the fixed pad should be at center - cv * (W/2).
    # We start slightly further out and move in.
    at_s = np.array([c_s['center'][0] - cv_s[0] * (c_s['radius'] + 0.01),
                     c_s['center'][1] - cv_s[1] * (c_s['radius'] + 0.01),
                     z_grasp])
    closed_at_s = np.array([c_s['center'][0] - cv_s[0] * (c_s['radius']),
                            c_s['center'][1] - cv_s[1] * (c_s['radius']),
                            z_grasp])
    
    gap_open = 2 * c_s['radius'] + 0.025 # Opening wide enough to clear the cup
    
    grasp_success = False
    for attempt in range(max_retries + 1):
        r.log(f"Grasp attempt {attempt + 1}")
        
        # Pre-grasp position: above at_s
        q_pre_pos = at_s + np.array([0, 0, 0.06])
        ok1, q1 = r.reach(at_s, R_s, r.seed(at_s))
        ok2, q_pre = r.reach(q_pre_pos, R_s, q1)
        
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
            r.back_off(g, up=0.03, set_down=z_grasp)
            
    if not grasp_success:
        return 'grasp_miss'

    # 3. Pouring
    r.log("Starting pouring motion")
    
    # Direction from source to target
    diff = c_t['center'] - c_s['center']
    dist = np.linalg.norm(diff[:2])
    direction = diff[:2] / dist if dist > 1e-6 else np.array([1.0, 0.0])
    
    # Tilt axis is perpendicular to the pour direction and vertical
    tilt_axis = np.array([-direction[1], direction[0], 0])
    tilt_axis_norm = np.linalg.norm(tilt_axis)
    if tilt_axis_norm < 1e-6:
        tilt_axis = np.array([0, 1, 0])
    else:
        tilt_axis /= tilt_axis_norm
    
    theta_max = 1.3 # ~75 degrees
    
    # We want the lip of the cup to stay above the target cup's center.
    # The lip's horizontal offset from the cup center when tilted by theta is R_s * sin(theta).
    # To keep the lip at C_t, the center must be at C_t - direction * (R_s * sin(theta)).
    
    # Pre-pour position: above the target, aligned for start of tilt
    # P_start is center when theta = 0, but we want the lip at C_t.
    # Wait, let's just move the cup center to a safe hover position first.
    # P_hover_start is center at theta=0, so P_hover_start = C_t - direction * (R_s * sin(0)) = C_t.
    # However, to avoid hitting the target cup, let's hover higher.
    
    p_fn = lambda u: (c_t['center'] - direction * (c_s['radius'] * math.sin(theta_max * u)) + 
                      np.array([0, 0, c_t['height'] + 0.06]))
    
    def R_fn(u):
        # Rotation of the gripper around the tilt_axis
        return R_s @ rot(tilt_axis, theta_max * u)

    # Move to a safe starting hover position
    p_hover_start = c_t['center'] + np.array([0, 0, 0.1])
    ok_hover, q_hover = r.reach(p_hover_start, R_s, r.seed(p_hover_start))
    if not ok_hover:
        r.log("Pour hover position unreachable")
        return 'unreachable'
    
    r.move_line(p_hover_start, R_s, 1.0)
    
    # Execute the pour
    # We use a follow to smoothly interpolate position and orientation
    r.follow(p_fn, R_fn, 3.5)
    
    # Hold at peak tilt briefly to ensure pouring
    r.hold(1.0)
    
    # Return to upright (theta = 0)
    # We must move the center back to C_t (since at theta=0, lip is at C_t)
    # Or just follow the trajectory in reverse
    r.follow(lambda u: p_fn(1-u), lambda u: R_fn(1-u), 2.0)

    # 4. Place the source cup back down
    r.log("Placing source cup back")
    # Move to a position above the source cup's original position (or current)
    # Since the cup might have moved, let's just go back to c_s['center']
    p_place = c_s['center'] + np.array([0, 0, 0.1])
    ok_place, q_place = r.reach(p_place, R_s, r.seed(p_place))
    if ok_place:
        r.move_line(p_place, R_s, 1.0)
        r.move_line(c_s['center'], R_s, 1.0)
        r.release(R_s, gap_open)
    else:
        # If unreachable, just try to release where we are
        r.release(R_s, gap_open)

    r.hold(0.5)
    r.home(T=1.0)
    r.log("Task complete")
    return None

