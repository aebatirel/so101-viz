import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Determine pour direction phi.
    3. Search for a reachable grasp and 'at_pour' (lip target) such that 
       the start, middle, and peak of the pour path are reachable.
    4. Pick the source cup.
    5. Carry it to a pre-pour position derived from the pour start pose.
    6. Execute the tilt sequence based on the video's profile.
    7. Return the source cup upright to its original position.
    """
    
    # Constants from sk
    peak_tilt_rad = np.radians(sk['tilt_deg_peak'])
    s_vals = np.array(sk['tilt_profile']['s'])
    t_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    lip_above_rim_m = sk['lip_above_rim_m']
    
    # State variables
    chosen_side = 1
    at_pour = None
    lip_rel_tcp = None

    with step(r, 'perception') as s:
        rgb, P = r.look()
        containers = find_open_containers(P, r.rng)
        if len(containers) < 2:
            return s.fail('perception', n_containers=len(containers))
        
        # Source cup (radius 21-25mm) vs target (33-40mm)
        source = min(containers, key=lambda x: x['radius'])
        target = max(containers, key=lambda x: x['radius'])
        
        C_s = np.array(source['center'])
        C_t = np.array(target['center'])
        R_s = source['radius']
        H_s = source['height']
        R_t = target['radius']
        H_t = target['height']
        
        # Pour direction from source to target
        vec = C_t - C_s
        phi = np.arctan2(vec[1], vec[0])
        
        r.log('detect', source_center=C_s, target_center=C_t)

    def find(attempt):
        nonlocal chosen_side, at_pour, lip_rel_tcp
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # Search for reachable pour configurations
        base_at_pour = np.r_[C_t, H_t + lip_above_rim_m]
        # Try shifting the target aim point within the target cup's radius
        for offset_dist in [0, -0.02, 0.02, -0.04, 0.04]:
            current_at_pour = base_at_pour + np.array([np.cos(phi) * offset_dist, np.sin(phi) * offset_dist, 0])
            
            for side in [1, -1]:
                az = phi + side * (np.pi / 2)
                
                # Approximate lip relative to TCP
                z_grasp = grasp_z(o['height'], 0.0)
                # Lip is opposite to the side sign in the Y-axis of the gripper
                lip_rel_tcp_est = np.array([0, -side * o['radius'], o['height'] - z_grasp])
                
                # Check reachability at start (0), mid (peak/2), and peak tilt
                reachable = True
                for theta_frac in [0.0, 0.5, 1.0]:
                    theta = theta_frac * peak_tilt_rad
                    tcp, R, _ = tilt_pose(current_at_pour, theta, lip_rel_tcp_est, side)
                    if not r.reach(tcp, R)[0]:
                        reachable = False
                        break
                
                if reachable:
                    # Plan grasp ensuring return position is reachable
                    # Width: outer diameter is approx 2 * (radius + wall)
                    plan = plan_grasp(
                        r, o['center'], 2 * (o['radius'] + 0.0025), o['height'],
                        ref=np.r_[o['center'], 0.0],
                        az=az,
                        later=[pose(np.r_[o['center'], 0.0])], 
                        flip=attempt % 2 == 1
                    )
                    if plan.ok:
                        chosen_side = side
                        at_pour = current_at_pour
                        lip_rel_tcp = lip_rel_tcp_est
                        return plan
        return 'unreachable'

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Update lip_rel_tcp using actual held.ref_local for better accuracy
    # Lip is at [0, -chosen_side * R_s, H_s] relative to the bottom center ref point
    lip_rel_ref = np.array([0, -chosen_side * R_s, H_s])
    lip_rel_tcp = held.ref_local + lip_rel_ref

    with step(r, 'pour') as s:
        # 1. Calculate pre-pour position based on theta=0 pose
        tcp_start, R_start, _ = tilt_pose(at_pour, 0, lip_rel_tcp, chosen_side)
        # Convert TCP back to reference point p: p = tcp - R @ ref_local
        pre_pour_ref = tcp_start - R_start @ held.ref_local
        
        # Use carry to move safely to pre-pour, avoiding the target cup
        carry(r, held, pre_pour_ref, clear=[(C_t, R_t + 0.02, H_t)])
        
        # 2. Tilt sequence based on video profile
        def get_tilt(u):
            return np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[1]
            
        r.follow(p_fn, R_fn, 5.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position
        C_s_3d = np.r_[C_s, 0.0]
        # Higher clearance on the way back to avoid any displaced target cup
        carry(r, held, C_s_3d, height=0.20, clear=[(C_t, R_t + 0.05, H_t)])
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

ACTION: TEST
