import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Radial tilt is the only way to tilt with a 5-axis arm.
    3. Position the source cup such that the tilt axis is tangential to the radial vector 
       of the target cup, and the lip of the source cup is positioned to pour into the target.
    4. Use a conservative 'at_pour' position (slightly towards the base) to ensure reachability.
    5. Execute a smooth tilt sequence and return the source cup upright.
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
        
        # 5-axis Tilt Geometry:
        # To tilt the part, the closing axis of the gripper must be tangential to 
        # the radial vector from the robot base.
        phi_t = np.arctan2(C_t[1], C_t[0])
        radial_t = np.array([np.cos(phi_t), np.sin(phi_t)])
        
        # We'll use chosen_side = 1, meaning the tilt is "inward" relative to 
        # the closing axis's side.
        chosen_side = 1 
        chosen_az = phi_t + np.pi / 2
        
        # Pour point: place the lip slightly offset from target center, 
        # biased towards the base to keep the arm in its sweet spot (12-25cm).
        # Setting the lip slightly "inside" the target cup's radius.
        at_pour_xy = C_t - radial_t * (R_t * 0.3)
        at_pour = np.r_[at_pour_xy, H_t + 0.06] # 6cm above target rim
        
        # Estimate TCP for reachability check
        # z_grasp is where the jaws will close.
        z_grasp = grasp_z(H_s, 0.0)
        # Lip relative to TCP: bottom center of cup is at held.ref_local.
        # Lip is at the rim, offset by radius in the tilt plane.
        lip_rel_tcp_est = np.array([0, -chosen_side * R_s, H_s - z_grasp])
        
        # Reachability check for the whole pour range
        reachable = True
        for theta in np.linspace(0.0, peak_tilt_rad, 7):
            tcp, R, _ = tilt_pose(at_pour, theta, lip_rel_tcp_est, chosen_side)
            if not r.reach(tcp, R)[0]:
                reachable = False
                break
        
        if not reachable:
            # Try the opposite side (azimuth flipped 180 deg)
            chosen_side = -1
            chosen_az = phi_t - np.pi / 2
            lip_rel_tcp_est = np.array([0, -chosen_side * R_s, H_s - z_grasp])
            reachable = True
            for theta in np.linspace(0.0, peak_tilt_rad, 7):
                tcp, R, _ = tilt_pose(at_pour, theta, lip_rel_tcp_est, chosen_side)
                if not r.reach(tcp, R)[0]:
                    reachable = False
                    break
            if not reachable:
                return s.fail('unreachable')

        # Verify the pick is also reachable with this azimuth
        # Use a slightly tighter width to prevent the cup from slipping during tilt
        grasp_width = 2 * R_s + 0.002
        plan = plan_grasp(r, C_s, grasp_width, H_s,
                          ref=np.r_[C_s, 0.0], az=chosen_az,
                          later=[pose(np.r_[C_s, 0.0])])
        if not plan.ok:
            return s.fail('unreachable')
        
        r.log('detect', source_center=C_s, target_center=C_t, at_pour=at_pour, az=chosen_az)

    def find(attempt):
        # Look again on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        # Retry with flipped jaws if necessary
        return plan_grasp(r, o['center'], 2 * o['radius'] + 0.002, o['height'],
                          ref=np.r_[o['center'], 0.0], az=chosen_az,
                          later=[pose(np.r_[o['center'], 0.0])], flip=attempt % 2 == 1)

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Accurate lip position based on the actual grasp result
    lip_rel_tcp = held.ref_local + np.array([0, -chosen_side * R_s, H_s])

    with step(r, 'pour') as s:
        # TCP and Reference point for the start of the pour (theta=0)
        tcp_start, R_start, _ = tilt_pose(at_pour, 0, lip_rel_tcp, chosen_side)
        pre_pour_ref = tcp_start - R_start @ held.ref_local
        
        # Carry to pre-pour position with high clearance to avoid knocking target
        # height=0.2 ensures we are well above the target cup (H_t ~ 0.05)
        carry(r, held, pre_pour_ref, height=0.2, clear=[(C_t, R_t + 0.05, H_t)])
        
        # Tilt sequence following the video profile
        def get_tilt(u):
            return np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[1]
            
        # Execute tilt smoothly (4 seconds)
        r.follow(p_fn, R_fn, 4.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position
        C_s_3d = np.r_[C_s, 0.0]
        # High clearance again to avoid target
        carry(r, held, C_s_3d, height=0.2, clear=[(C_t, R_t + 0.05, H_t)])
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

