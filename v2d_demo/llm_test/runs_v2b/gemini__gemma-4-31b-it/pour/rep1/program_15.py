import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Define a 'pre-pour' reference point (bottom of source cup) just outside 
       the target cup's footprint to avoid knocking it during the carry.
    3. Define the 'at-pour' point (the lip of the source cup) such that it is 
       positioned over the target cup's opening.
    4. Use the 'later' argument in plan_grasp to ensure the chosen grasp 
       azimuth is reachable at the pick, the pre-pour, and the return positions.
    5. Execute a smooth tilt sequence based on the video's tilt profile.
    """
    
    # Constants from sk
    peak_tilt_rad = np.radians(sk['tilt_deg_peak'])
    s_vals = np.array(sk['tilt_profile']['s'])
    t_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    
    # Perception and Planning
    with step(r, 'perception') as s:
        rgb, P = r.look()
        containers = find_open_containers(P, r.rng)
        if len(containers) < 2:
            return s.fail('perception', n_containers=len(containers))
        
        # Source is smaller, target is larger
        source = min(containers, key=lambda x: x['radius'])
        target = max(containers, key=lambda x: x['radius'])
        
        C_s = np.array(source['center'])
        C_t = np.array(target['center'])
        R_s = source['radius']
        H_s = source['height']
        R_t = target['radius']
        H_t = target['height']
        
        # 5-axis Tilt Geometry:
        # The rotation axis must be tangential to the radial vector from the base.
        phi_t = np.arctan2(C_t[1], C_t[0])
        radial_t = np.array([np.cos(phi_t), np.sin(phi_t)])
        
        # side=1: closing axis is phi_t + pi/2, tilt is "inward" towards base
        chosen_side = 1 
        chosen_az = phi_t + np.pi / 2
        
        # Pre-pour reference point: position the bottom of the source cup just outside the target cup
        pre_pour_ref_xy = C_t - radial_t * (R_t + 0.03)
        pre_pour_ref = np.r_[pre_pour_ref_xy, 0.0]
        
        # At-pour point: the position of the lip.
        # At theta=0, the lip is at pre_pour_ref_xy + radial_t * R_s.
        at_pour_xy = pre_pour_ref_xy + radial_t * R_s
        at_pour = np.r_[at_pour_xy, H_t + 0.04] # 4cm above target rim
        
        # Estimate TCP for reachability checks
        z_grasp = grasp_z(H_s, 0.0)
        # The lip is at [0, -side*R_s, H_s] relative to the cup's reference point.
        # We approximate ref_local as [0, 0, -z_grasp] for reachability checks.
        lip_rel_tcp_est = np.array([0, 0, -z_grasp]) + np.array([0, -chosen_side * R_s, H_s])
        
        # Check reachability throughout the tilt range
        reachable = True
        for theta in np.linspace(0.0, peak_tilt_rad, 7):
            tcp, R, _ = tilt_pose(at_pour, theta, lip_rel_tcp_est, chosen_side)
            if not r.reach(tcp, R)[0]:
                reachable = False
                break
        
        if not reachable:
            # Try the opposite side
            chosen_side = -1
            chosen_az = phi_t - np.pi / 2
            lip_rel_tcp_est = np.array([0, 0, -z_grasp]) + np.array([0, -chosen_side * R_s, H_s])
            reachable = True
            for theta in np.linspace(0.0, peak_tilt_rad, 7):
                tcp, R, _ = tilt_pose(at_pour, theta, lip_rel_tcp_est, chosen_side)
                if not r.reach(tcp, R)[0]:
                    reachable = False
                    break
            if not reachable:
                return s.fail('unreachable')

        # Plan grasp and ensure it's reachable at all key task locations
        C_s_3d = np.r_[C_s, 0.0]
        grasp_width = 2 * R_s + 0.002
        plan = plan_grasp(r, C_s, grasp_width, H_s,
                          ref=C_s_3d, az=chosen_az,
                          later=[pose(pre_pour_ref), pose(C_s_3d)])
        if not plan.ok:
            return s.fail('unreachable')
        
        r.log('detect', source_center=C_s, target_center=C_t, at_pour=at_pour, az=chosen_az)

    def find(attempt):
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        return plan_grasp(r, o['center'], 2 * o['radius'] + 0.002, o['height'],
                          ref=np.r_[o['center'], 0.0], az=chosen_az,
                          later=[pose(pre_pour_ref), pose(np.r_[o['center'], 0.0])], flip=attempt % 2 == 1)

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Lip relative to TCP: use the actual held.ref_local measured during the pick
    lip_rel_tcp = held.ref_local + np.array([0, -chosen_side * R_s, H_s])

    with step(r, 'pour') as s:
        # Move to the pre-pour position
        # We use a high clearance (0.2m) and avoid the target cup
        carry(r, held, pre_pour_ref, height=0.2, clear=[(C_t, R_t + 0.05, H_t)])
        
        # Tilt sequence following the video profile
        def get_tilt(u):
            return np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[1]
            
        # Execute tilt smoothly
        r.follow(p_fn, R_fn, 4.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position
        C_s_3d = np.r_[C_s, 0.0]
        carry(r, held, C_s_3d, height=0.2, clear=[(C_t, R_t + 0.05, H_t)])
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None
