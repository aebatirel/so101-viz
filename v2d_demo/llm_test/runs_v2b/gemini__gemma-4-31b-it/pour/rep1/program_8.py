import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Define pour direction phi from source to target.
    3. Search for a reachable grasp and a target aim point (at_pour) that allows
       the robot to reach the peak tilt pose.
    4. Pick the source cup.
    5. Move to a pre-pour position at a safe distance to avoid knocking the target cup.
    6. Execute a tilt sequence based on the video's profile.
    7. Return the source cup upright to its original position.
    """
    
    # Constants from sk
    peak_tilt_rad = np.radians(sk['tilt_deg_peak'])
    s_vals = np.array(sk['tilt_profile']['s'])
    t_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    lip_above_rim_m = sk['lip_above_rim_m']
    
    # State variables (to be updated in find())
    chosen_side = 1
    at_pour = None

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
        R_t = target['radius']
        H_t = target['height']
        
        # Pour direction from source to target
        vec = C_t - C_s
        phi = np.arctan2(vec[1], vec[0])
        
        # Default aim point for the lip at peak tilt (above target center)
        at_pour = np.r_[C_t, H_t + lip_above_rim_m]
        
        r.log('detect', source_center=C_s, target_center=C_t, source_r=R_s, source_h=H_s)

    def find(attempt):
        nonlocal chosen_side, at_pour
        # Re-detect on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # Try different at_pour offsets to improve reachability
        # Shifting the aim point slightly within the target cup's radius
        base_at_pour = np.r_[C_t, H_t + lip_above_rim_m]
        for offset_dist in [0, -0.02, 0.02, -0.04, 0.04]:
            current_at_pour = base_at_pour + np.array([np.cos(phi) * offset_dist, np.sin(phi) * offset_dist, 0])
            
            for side in [1, -1]:
                # Closing axis az is perpendicular to pour direction phi
                az = phi + side * (np.pi / 2)
                
                # Estimate lip position relative to TCP for reachability check
                z_grasp = grasp_z(o['height'], 0.0)
                # Lip is opposite to the side sign in the Y-axis of the gripper if az = phi + side*pi/2
                lip_rel_tcp_est = np.array([0, -side * o['radius'], o['height'] - z_grasp])
                
                # Reachability check for the peak tilt pose
                tcp_peak, R_peak, _ = tilt_pose(current_at_pour, peak_tilt_rad, lip_rel_tcp_est, side)
                
                if r.reach(tcp_peak, R_peak)[0]:
                    plan = plan_grasp(
                        r, o['center'], 2 * o['radius'], o['height'],
                        ref=np.r_[o['center'], 0.0],
                        az=az,
                        later=[pose(np.r_[o['center'], 0.0])],
                        flip=attempt % 2 == 1
                    )
                    if plan.ok:
                        chosen_side = side
                        at_pour = current_at_pour
                        return plan
        return 'unreachable'

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Recalculate precise lip position relative to TCP using actual held.ref_local
    # Lip is at [0, -chosen_side * R_s, H_s] relative to the bottom center ref point
    lip_rel_ref = np.array([0, -chosen_side * R_s, H_s])
    lip_rel_tcp = held.ref_local + lip_rel_ref

    with step(r, 'pour') as s:
        # 1. Move to pre-pour position
        # Distance should be enough to avoid the target cup (Rs + Rt + margin)
        dist_safe = R_s + R_t + 0.02
        pre_pour_ref = C_t - dist_safe * np.array([np.cos(phi), np.sin(phi)])
        pre_pour_ref_3d = np.r_[pre_pour_ref, 0.1]
        
        carry(r, held, pre_pour_ref_3d, clear=[(C_t, R_t + 0.02, H_t)])
        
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
        
        # High clearance and avoid the target cup on the way back
        carry(r, held, C_s_3d, height=0.20, clear=[(C_t, R_t + 0.02, H_t)])
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None
