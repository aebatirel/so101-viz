import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Determine a pouring azimuth (tangential to the line between cups).
    3. Use r.reach to ensure both the pick and the peak-tilt pour pose are reachable.
    4. Execute a tilt sequence based on the video profile using r.follow.
    5. Return the source cup upright to its original location.
    """
    
    # Constants from sk
    peak_tilt_rad = np.radians(sk['tilt_deg_peak'])
    s_vals = np.array(sk['tilt_profile']['s'])
    t_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    lip_above_rim_m = sk['lip_above_rim_m']
    
    with step(r, 'perception') as s:
        rgb, P = r.look()
        containers = find_open_containers(P, r.rng)
        if len(containers) < 2:
            return s.fail('perception', n_containers=len(containers))
        
        # Source cup is smaller (radius 21-25mm) vs target (33-40mm)
        source = min(containers, key=lambda x: x['radius'])
        target = max(containers, key=lambda x: x['radius'])
        
        C_s = np.array(source['center'])
        C_t = np.array(target['center'])
        R_s = source['radius']
        H_s = source['height']
        H_t = target['height']
        
        C_s_3d = np.r_[C_s, 0.0]
        r.log('detect', source_center=C_s, target_center=C_t, source_r=R_s, source_h=H_s)

    # Pouring geometry
    vec = C_t - C_s
    phi = np.arctan2(vec[1], vec[0])
    
    # The closing axis (X) should be tangential to the pour direction.
    # We check both sides: az = phi - pi/2 (lip at +Y local) and az = phi + pi/2 (lip at -Y local).
    az_options = [phi - np.pi/2, phi + np.pi/2]
    
    # Target point for the lip (rim of source cup) during peak pour
    at_pour = np.r_[C_t, H_t + lip_above_rim_m]

    def find(attempt):
        # Re-detect source cup on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # We need to know the grasp height to calculate the lip position relative to the TCP
        z_grasp = grasp_z(o['height'], 0.0)
        
        for az in az_options:
            # side=1 corresponds to az = phi - pi/2 (lip at +Y local), side=-1 to az = phi + pi/2
            side = 1 if np.isclose(az, phi - np.pi/2, atol=0.1) else -1
            # Lip relative to TCP: lip is at [0, side*R_s, H_s] relative to bottom center.
            # Bottom center is at [0, 0, -z_grasp] relative to TCP.
            lip_rel_tcp = np.array([0, side * R_s, o['height'] - z_grasp])
            
            # Calculate peak pour TCP pose to check reachability
            tcp_peak, R_peak, _ = tilt_pose(at_pour, peak_tilt_rad, lip_rel_tcp, side)
            ok_pour, _ = r.reach(tcp_peak, R_peak)
            if not ok_pour:
                continue
            
            # Plan grasp and ensure the pick pose is also reachable
            plan = plan_grasp(
                r, o['center'], 2 * o['radius'], o['height'],
                ref=np.r_[o['center'], 0.0],
                az=az,
                later=[pose(np.r_[o['center'], 0.0])], 
                flip=attempt % 2 == 1
            )
            if plan.ok:
                return plan
        
        return 'unreachable'

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Based on the chosen grasp, identify the lip's local position and tilt side
    chosen_az = held.plan.az
    side = 1 if np.isclose(chosen_az, phi - np.pi/2, atol=0.1) else -1
    
    # Consistent lip position relative to the TCP
    # held.ref_local is the vector from TCP to bottom center
    # Lip is at [0, side*R_s, H_s] from bottom center
    lip_rel_tcp = held.ref_local + np.array([0, side * R_s, H_s])

    with step(r, 'pour') as s:
        # 1. Move to pre-pour position (upright, lip aligned with target)
        # We want the lip to be roughly at at_pour, but upright.
        # lip_rel_tcp = lip_rel_bottom_center + ref_local
        # For upright, TCP = at_pour - lip_rel_tcp
        pre_pour_tcp = at_pour - lip_rel_tcp
        # Since we use move_object/carry, we need the reference point p
        # p = TCP - ref_local = (at_pour - lip_rel_tcp) - ref_local
        # = at_pour - (lip_rel_bottom_center + ref_local) - ref_local ? No.
        # Reference point is bottom center. Upright: lip is at [0, side*R_s, H_s] rel to ref.
        # So ref = at_pour - [0, side * R_s, H_s]
        pre_pour_ref = at_pour - np.array([0, side * R_s, H_s])
        
        carry(r, held, pre_pour_ref, clear=[(C_t, 0.06, H_t)])
        
        # 2. Tilt sequence using the video profile
        def get_tilt(u):
            return np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, side)[1]
            
        # Perform the pour over 6 seconds
        r.follow(p_fn, R_fn, 6.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position
        # Use a high clearance to avoid the target cup
        carry(r, held, C_s_3d, height=0.15)
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

