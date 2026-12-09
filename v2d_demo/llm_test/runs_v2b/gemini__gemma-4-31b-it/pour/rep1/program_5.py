import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups.
    2. Plan a grasp such that the closing axis is perpendicular to the pour direction.
    3. Use the video's tilt profile, but ensure the tilt direction is towards the target.
    4. Position the source cup such that the lip is over the target rim at peak tilt.
    5. Use a safe path for return to avoid collisions and IK issues.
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
    
    # We choose the closing axis to be tangential to the pour direction.
    # Azimuth az = phi - pi/2 means the gripper's Y axis is in the direction of the target.
    # This implies side = 1 (lip at +Y in gripper frame).
    chosen_az = phi - np.pi/2
    side = 1 
    
    # Target point for the lip during peak pour
    at_pour = np.r_[C_t, H_t + lip_above_rim_m]

    def find(attempt):
        # Re-detect on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # We check reachability for both the pick and the peak-tilt pour.
        # For side=1, the tilt should be negative to tilt the lip towards the target.
        z_grasp = grasp_z(o['height'], 0.0)
        lip_rel_tcp = np.array([0, side * o['radius'], o['height'] - z_grasp])
        
        # In tilt_pose, theta is about the closing axis. For side=1, -peak_tilt_rad tilts towards target.
        tcp_peak, R_peak, _ = tilt_pose(at_pour, -peak_tilt_rad, lip_rel_tcp, side)
        if not r.reach(tcp_peak, R_peak)[0]:
            # Try the other side if unreachable
            return 'unreachable'
        
        plan = plan_grasp(
            r, o['center'], 2 * o['radius'], o['height'],
            ref=np.r_[o['center'], 0.0],
            az=chosen_az,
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

    # Based on the pick, we know the lip position relative to TCP.
    # Lip is at [0, side*R_s, H_s] relative to bottom center.
    # Bottom center is at held.ref_local relative to TCP.
    lip_rel_tcp = held.ref_local + np.array([0, side * R_s, H_s])

    with step(r, 'pour') as s:
        # 1. Calculate pre-pour position (upright)
        # To avoid knocking the target, we start from a position where the lip is
        # slightly back from the target rim, so it only reaches at_pour during the tilt.
        # Lip upright: [0, side*R_s, H_s] rel to bottom center.
        # Lip peak tilt: rot_X(-peak_tilt) @ [0, side*R_s, H_s].
        # Let's just use a safe offset: 3cm behind the target center.
        pre_pour_ref = at_pour - np.array([0, side * (R_s + 0.03), H_s])
        
        carry(r, held, pre_pour_ref, clear=[(C_t, 0.07, H_t)])
        
        # 2. Tilt sequence
        def get_tilt(u):
            # Use negative tilt for side=1 to pour towards target
            return -side * np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, side)[1]
            
        r.follow(p_fn, R_fn, 6.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position.
        # Use high clearance and a simple path to avoid IK errors.
        # First, move to a neutral upright position above the target cup.
        neutral_ref = np.r_[C_t, 0.15]
        carry(r, held, neutral_ref, height=0.20)
        # Then, move back to source center.
        carry(r, held, C_s_3d, height=0.20)
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

