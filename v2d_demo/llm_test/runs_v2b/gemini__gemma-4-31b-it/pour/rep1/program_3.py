import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Determine a pouring azimuth (tangential to the line between cups).
    3. Use plan_grasp with 'later' constraints to ensure both the pick 
       and the peak-tilt pour pose are reachable with the same grasp.
    4. Execute a tilt sequence based on the video profile.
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
    # az1: Y-axis points source -> target. az2: Y-axis points target -> source.
    az_options = [phi - np.pi/2, phi + np.pi/2]
    
    # Target point for the lip (rim of source cup) during pour
    at_pour = np.r_[C_t, H_t + lip_above_rim_m]

    def find(attempt):
        # Re-detect source cup on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # Try each tangential azimuth to find one that is reachable for both pick and pour
        for az in az_options:
            # side=1 corresponds to az = phi - pi/2 (lip at +Y local)
            # side=-1 corresponds to az = phi + pi/2 (lip at -Y local)
            side = 1 if np.isclose(az, phi - np.pi/2, atol=0.1) else -1
            lip_rel = np.array([0, side * R_s, H_s])
            
            # Calculate peak pour pose to check reachability
            p_peak, R_peak, _ = tilt_pose(at_pour, peak_tilt_rad, lip_rel, side)
            
            plan = plan_grasp(
                r, o['center'], 2 * o['radius'], o['height'],
                ref=np.r_[o['center'], 0.0],
                az=az,
                later=[
                    pose(np.r_[o['center'], 0.0]), 
                    (p_peak, R_peak)
                ],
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
    # We check which az was chosen from our options
    chosen_az = held.plan.az
    side = 1 if np.isclose(chosen_az, phi - np.pi/2, atol=0.1) else -1
    local_lip = np.array([0, side * R_s, H_s])
    # Actual local coordinate relative to the held reference point
    lip_rel_held = held.ref_local + local_lip

    with step(r, 'pour') as s:
        # 1. Move to pre-pour position: reference point placed so lip is at at_pour
        # Upright ref point = at_pour - local_lip (approx)
        pre_pour_ref = at_pour - local_lip
        carry(r, held, pre_pour_ref, clear=[(C_t, 0.06, H_t)])
        
        # 2. Tilt sequence
        def get_tilt(s_val):
            return np.interp(s_val, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(s_val):
            return tilt_pose(at_pour, get_tilt(s_val), lip_rel_held, side)[0]
        
        def R_fn(s_val):
            return tilt_pose(at_pour, get_tilt(s_val), lip_rel_held, side)[1]
            
        # 6.0s for a smooth pour
        r.follow(p_fn, R_fn, 6.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Move source cup back to original position
        # Lift high to avoid knocking target
        carry(r, held, C_s_3d + np.array([0, 0, 0.15]))
        # Lower straight down
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

