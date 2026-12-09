import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Calculate the pour direction (phi) and target pour point (at_pour).
    3. Search for a reachable grasp and pour configuration.
    4. Pick the source cup.
    5. Move to the pre-pour position.
    6. Execute the tilt sequence based on the video's profile.
    7. Return the source cup upright to its original position.
    """
    
    # Constants from sk
    peak_tilt_rad = np.radians(sk['tilt_deg_peak'])
    s_vals = np.array(sk['tilt_profile']['s'])
    t_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    lip_above_rim_m = sk['lip_above_rim_m']
    lip_dist_ratio = sk['lip_from_cup_axis_over_cup_radius']
    
    # State variables
    chosen_side = 1
    at_pour = None
    lip_rel_ref = None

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
        
        # The lip is the point on the rim that will pour.
        # We want the lip to be at a distance relative to the target cup's radius.
        dist_from_target = lip_dist_ratio * R_t
        at_pour_xy = C_t + np.array([np.cos(phi + np.pi), np.sin(phi + np.pi)]) * dist_from_target
        at_pour = np.r_[at_pour_xy, H_t + lip_above_rim_m]
        
        r.log('detect', source_center=C_s, target_center=C_t, at_pour=at_pour)

    def find(attempt):
        nonlocal chosen_side, lip_rel_ref
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # Attempt different grasp sides and small offsets for the pour point
        for offset in [0, 0.01, -0.01]:
            current_at_pour = at_pour + np.array([np.cos(phi)*offset, np.sin(phi)*offset, 0])
            for side in [1, -1]:
                az = phi + side * (np.pi / 2)
                
                # Lip relative to bottom center: [0, -side * R_s, H_s]
                # The closing axis is x, so we tilt about x. 
                # Target direction is phi. Gripper Y is phi + side*pi.
                # If side=1, Y is opposite to target, so lip is at -Y.
                # If side=-1, Y is target, so lip is at +Y.
                # In both cases, lip is at [0, -side * R_s, H_s] relative to center.
                curr_lip_rel_ref = np.array([0, -side * R_s, H_s])
                
                # We need a rough estimate of TCP for reachability checks
                # TCP is roughly center - [0, 0, 0.03]
                z_grasp = grasp_z(o['height'], 0.0)
                lip_rel_tcp_est = np.array([0, 0, -z_grasp]) + curr_lip_rel_ref
                
                # Check reachability at key points of the tilt
                reachable = True
                for theta_frac in [0.0, 0.5, 1.0]:
                    theta = theta_frac * peak_tilt_rad
                    tcp, R, _ = tilt_pose(current_at_pour, theta, lip_rel_tcp_est, side)
                    if not r.reach(tcp, R)[0]:
                        reachable = False
                        break
                
                if reachable:
                    # Plan grasp. Ref point is bottom center.
                    plan = plan_grasp(
                        r, o['center'], 2 * (o['radius'] + 0.003), o['height'],
                        ref=np.r_[o['center'], 0.0],
                        az=az,
                        later=[pose(np.r_[o['center'], 0.0])], 
                        flip=attempt % 2 == 1
                    )
                    if plan.ok:
                        chosen_side = side
                        lip_rel_ref = curr_lip_rel_ref
                        return plan
        return 'unreachable'

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Precise lip position relative to TCP
    lip_rel_tcp = held.ref_local + lip_rel_ref

    with step(r, 'pour') as s:
        # 1. Position TCP so that lip is at at_pour with theta=0
        tcp_start, R_start, _ = tilt_pose(at_pour, 0, lip_rel_tcp, chosen_side)
        pre_pour_ref = tcp_start - R_start @ held.ref_local
        
        # Carry to pre-pour position, avoiding target cup
        carry(r, held, pre_pour_ref, clear=[(C_t, R_t + 0.02, H_t)])
        
        # 2. Tilt sequence based on video profile
        def get_tilt(u):
            return np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[1]
            
        # Time for pour based on video phases (approx 3-5 seconds)
        r.follow(p_fn, R_fn, 4.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position
        C_s_3d = np.r_[C_s, 0.0]
        # High clearance to avoid the target cup
        carry(r, held, C_s_3d, height=0.20, clear=[(C_t, R_t + 0.05, H_t)])
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None
