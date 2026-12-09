import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Strategy:
    1. Detect source (smaller) and target (larger) cups using find_open_containers.
    2. Calculate the pour direction phi from source to target.
    3. Identify a reachable grasp that allows for a peak-tilt pour.
       The closing axis must be tangential to the pour direction (az = phi +/- pi/2).
       We test both sides (lip at +Y or -Y in gripper frame) for reachability.
    4. Execute the pick.
    5. Move to a pre-pour position and execute a tilt sequence based on the video's profile.
    6. Return the source cup upright to its original position.
    """
    
    # Constants from sk
    peak_tilt_rad = np.radians(sk['tilt_deg_peak'])
    s_vals = np.array(sk['tilt_profile']['s'])
    t_vals = np.array(sk['tilt_profile']['tilt_over_peak'])
    lip_above_rim_m = sk['lip_above_rim_m']
    
    # State variables
    chosen_side = 1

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
        
        # Pour direction
        vec = C_t - C_s
        phi = np.arctan2(vec[1], vec[0])
        
        # Point where the lip should be at peak tilt
        at_pour = np.r_[C_t, H_t + lip_above_rim_m]
        
        r.log('detect', source_center=C_s, target_center=C_t, source_r=R_s, source_h=H_s)

    def find(attempt):
        nonlocal chosen_side
        # Re-detect on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # Try both side configurations for reachability
        # side=1: az = phi - pi/2, lip at +Y
        # side=-1: az = phi + pi/2, lip at -Y
        for side in [1, -1]:
            az = phi + side * (-np.pi / 2)
            
            # Approximate the lip's location relative to TCP for a reachability check
            # Reference point is at the bottom center [C_s, 0]
            z_grasp = grasp_z(o['height'], 0.0)
            # TCP is at height z_grasp. Ref point is at height 0.
            # Lip is at height H_s and offset R_s in direction phi.
            # In gripper frame (az = phi - side*pi/2), direction phi is side * Y.
            lip_rel_tcp = np.array([0, side * o['radius'], o['height'] - z_grasp])
            
            # The tilt for pouring: side * peak_tilt_rad
            # This tilts the bottom (opposite of lip) up.
            tcp_peak, R_peak, _ = tilt_pose(at_pour, side * peak_tilt_rad, lip_rel_tcp, side)
            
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
                    return plan
        return 'unreachable'

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Now we have the actual held object and can calculate the precise lip position
    # Lip is at offset side*R_s along Y and height H_s relative to bottom center
    lip_rel_ref = np.array([0, chosen_side * R_s, H_s])
    lip_rel_tcp = held.ref_local + lip_rel_ref

    with step(r, 'pour') as s:
        # 1. Move to pre-pour position (upright)
        # Bottom center should be such that the lip is roughly above the target
        # Lip is at C_t, so bottom center is at C_t - R_s * [cos(phi), sin(phi)]
        pre_pour_ref = C_t - R_s * np.array([np.cos(phi), np.sin(phi)])
        pre_pour_ref_3d = np.r_[pre_pour_ref, 0.0]
        
        carry(r, held, pre_pour_ref_3d, clear=[(C_t, 0.07, H_t)])
        
        # 2. Tilt sequence
        def get_tilt(u):
            # Use the video profile scaled by the peak tilt and side
            return chosen_side * np.interp(u, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[0]
        
        def R_fn(u):
            return tilt_pose(at_pour, get_tilt(u), lip_rel_tcp, chosen_side)[1]
            
        # Total duration for the pour (tilt up, hold, tilt back)
        # Using 6 seconds to ensure smooth motion and enough time for beads to flow
        r.follow(p_fn, R_fn, 6.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Return the source cup upright to its original position.
        # Use a high clearance to avoid hitting the target cup.
        C_s_3d = np.r_[C_s, 0.0]
        
        # First, return to an upright position above the target
        neutral_ref = np.r_[C_t, 0.15]
        carry(r, held, neutral_ref, height=0.20)
        
        # Then, move back to source center
        carry(r, held, C_s_3d, height=0.20)
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

