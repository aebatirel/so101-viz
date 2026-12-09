import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups using find_open_containers.
    2. Search for a reachable pour configuration by trying several target pour points 
       (distances from the target center) and both possible sides of the source cup 
       (tangential closing axis).
    3. Check reachability for the tilt sequence (start and peak tilt) to avoid IK errors.
    4. Pick the source cup using the identified configuration.
    5. Carry the cup to a pre-pour position with high clearance to avoid knocking the target.
    6. Execute the tilt sequence based on the video profile.
    7. Return the source cup upright to its original position.
    """
    
    # Constants from sk
    peak_tilt_rad = np.radians(sk['tilt_deg_peak'])
    s_vals = np.array(sk['tilt_profile']['s'])
    t_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    lip_above_rim_m = sk['lip_above_rim_m']
    
    # Scene-specific parameters found during perception
    C_s = None
    C_t = None
    R_s = 0.0
    H_s = 0.0
    R_t = 0.0
    H_t = 0.0
    phi = 0.0
    chosen_side = 1
    at_pour = None
    lip_rel_ref = None

    with step(r, 'perception') as s:
        rgb, P = r.look()
        containers = find_open_containers(P, r.rng)
        if len(containers) < 2:
            return s.fail('perception', n_containers=len(containers))
        
        # Source cup is smaller than target cup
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
        
        # Search for a configuration that is reachable and doesn't collision with target.
        # We try several distances from the target center for the pour point.
        best_plan = None
        # Distances: slightly inside, near rim, slightly outside.
        for dist_to_lip in [R_t * 0.6, R_t * 0.9, R_t * 1.2]:
            for side in [1, -1]:
                # Closing axis (az) is tangential to the pour direction.
                az = phi + side * (np.pi / 2)
                # Lip relative to the bottom center of the source cup.
                lip_rel_ref_cand = np.array([0, -side * R_s, H_s])
                # Pour point: the target location for the source cup's lip.
                at_pour_xy = C_t + np.array([np.cos(phi + np.pi), np.sin(phi + np.pi)]) * dist_to_lip
                at_pour_cand = np.r_[at_pour_xy, H_t + lip_above_rim_m]
                
                # Estimate TCP for reachability check (assume grasp at mid-height).
                z_grasp = grasp_z(H_s, 0.0)
                lip_rel_tcp_est = np.array([0, 0, -z_grasp]) + lip_rel_ref_cand
                
                # Check reachability of the TCP at key tilt angles.
                reachable = True
                for theta in [0.0, peak_tilt_rad]:
                    tcp, R, _ = tilt_pose(at_pour_cand, theta, lip_rel_tcp_est, side)
                    if not r.reach(tcp, R)[0]:
                        reachable = False
                        break
                
                if reachable:
                    # Also ensure the pick/place pose is reachable.
                    plan = plan_grasp(r, C_s, 2 * (R_s + 0.003), H_s,
                                      ref=np.r_[C_s, 0.0], az=az,
                                      later=[pose(np.r_[C_s, 0.0])])
                    if plan.ok:
                        best_plan = plan
                        chosen_side = side
                        at_pour = at_pour_cand
                        lip_rel_ref = lip_rel_ref_cand
                        break
            if best_plan: break
            
        if best_plan is None:
            return s.fail('unreachable')
        
        r.log('detect', source_center=C_s, target_center=C_t, at_pour=at_pour)

    def find(attempt):
        # Re-detect and apply the chosen configuration.
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        # Use the pre-calculated azimuth. flip changes which jaw is which.
        return plan_grasp(r, o['center'], 2 * (o['radius'] + 0.003), o['height'],
                          ref=np.r_[o['center'], 0.0], az=phi + chosen_side * (np.pi / 2),
                          later=[pose(np.r_[o['center'], 0.0])], flip=attempt % 2 == 1)

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Precise lip position relative to the actual TCP achieved.
    lip_rel_tcp = held.ref_local + lip_rel_ref

    with step(r, 'pour') as s:
        # Calculate reference point for the start of the pour (theta=0).
        tcp_start, R_start, _ = tilt_pose(at_pour, 0, lip_rel_tcp, chosen_side)
        pre_pour_ref = tcp_start - R_start @ held.ref_local
        
        # Move to pre-pour position. Use a high carry height to avoid knocking the target.
        carry(r, held, pre_pour_ref, height=0.15, clear=[(C_t, R_t + 0.05, H_t)])
        
        # Tilt sequence following the video profile.
        def get_tilt(u):
            return np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[1]
            
        # Pour for 4 seconds for smooth motion and full drainage.
        r.follow(p_fn, R_fn, 4.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position.
        C_s_3d = np.r_[C_s, 0.0]
        carry(r, held, C_s_3d, height=0.15, clear=[(C_t, R_t + 0.05, H_t)])
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

