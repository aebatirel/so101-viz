import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. To satisfy the 5-axis robot's tilt constraint, the tilt must occur in the radial plane.
       Therefore, the pour position (at_pour) must be collinear with the robot base and the 
       target cup center.
    3. We calculate a pour configuration:
       - azimuth (az) = azimuth of target cup center + pi/2 (closing axis tangential to radial).
       - side = 1 (ensures the tilt axis is aligned for radial tilt).
       - at_pour = target center + slight radial offset, height = target height + clearance.
    4. Reachability Check: Verify that the TCP is reachable at both 0 tilt and peak tilt.
    5. Execution:
       - Pick source cup using the determined azimuth.
       - Carry to pre-pour position (theta=0).
       - Execute the pour tilt sequence using r.follow.
       - Return source cup upright to its start position.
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
        
        source = min(containers, key=lambda x: x['radius'])
        target = max(containers, key=lambda x: x['radius'])
        
        C_s = np.array(source['center'])
        C_t = np.array(target['center'])
        R_s = source['radius']
        H_s = source['height']
        R_t = target['radius']
        H_t = target['height']
        
        # Radial alignment for 5-axis tilt
        phi_t = np.arctan2(C_t[1], C_t[0])
        # The closing axis (az) must be tangential to the radial vector for the arm to tilt.
        chosen_az = phi_t + np.pi / 2
        chosen_side = 1 
        
        # Pour point: place the lip slightly offset from target center along the radial line.
        # We place the pour point slightly "outside" and tilt "in" toward the center.
        dist_offset = R_t * 0.4
        at_pour_xy = C_t + np.array([np.cos(phi_t), np.sin(phi_t)]) * dist_offset
        at_pour = np.r_[at_pour_xy, H_t + 0.05] # 5cm above target rim
        
        # Estimate TCP for reachability check
        z_grasp = grasp_z(H_s, 0.0)
        # Lip relative to TCP: ref_local is roughly [0, 0, -z_grasp]. 
        # Lip is at the rim, offset by radius in the tilt plane.
        lip_rel_tcp_est = np.array([0, -chosen_side * R_s, H_s - z_grasp])
        
        # Reachability check for start and peak of pour
        reachable = True
        for theta in [0.0, peak_tilt_rad]:
            tcp, R, _ = tilt_pose(at_pour, theta, lip_rel_tcp_est, chosen_side)
            if not r.reach(tcp, R)[0]:
                reachable = False
                break
        
        if not reachable:
            # Try the other side if the first one failed
            chosen_side = -1
            chosen_az = phi_t - np.pi / 2
            lip_rel_tcp_est = np.array([0, -chosen_side * R_s, H_s - z_grasp])
            reachable = True
            for theta in [0.0, peak_tilt_rad]:
                tcp, R, _ = tilt_pose(at_pour, theta, lip_rel_tcp_est, chosen_side)
                if not r.reach(tcp, R)[0]:
                    reachable = False
                    break
            if not reachable:
                return s.fail('unreachable')

        # Verify the pick is also reachable with this azimuth
        plan = plan_grasp(r, C_s, 2 * (R_s + 0.003), H_s,
                          ref=np.r_[C_s, 0.0], az=chosen_az,
                          later=[pose(np.r_[C_s, 0.0])])
        if not plan.ok:
            return s.fail('unreachable')
        
        r.log('detect', source_center=C_s, target_center=C_t, at_pour=at_pour, az=chosen_az)

    def find(attempt):
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        return plan_grasp(r, o['center'], 2 * (o['radius'] + 0.003), o['height'],
                          ref=np.r_[o['center'], 0.0], az=chosen_az,
                          later=[pose(np.r_[o['center'], 0.0])], flip=attempt % 2 == 1)

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Actual lip position relative to the achieved TCP
    lip_rel_tcp = held.ref_local + np.array([0, -chosen_side * R_s, H_s])

    with step(r, 'pour') as s:
        # Calculate TCP and Reference point for the start of the pour (theta=0)
        tcp_start, R_start, _ = tilt_pose(at_pour, 0, lip_rel_tcp, chosen_side)
        pre_pour_ref = tcp_start - R_start @ held.ref_local
        
        # Move to pre-pour position with high clearance to avoid knocking target
        carry(r, held, pre_pour_ref, height=0.15, clear=[(C_t, R_t + 0.05, H_t)])
        
        # Tilt sequence following the video profile
        def get_tilt(u):
            return np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[1]
            
        # Execute tilt
        r.follow(p_fn, R_fn, 4.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position
        C_s_3d = np.r_[C_s, 0.0]
        carry(r, held, C_s_3d, height=0.15, clear=[(C_t, R_t + 0.05, H_t)])
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None
