import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Plan:
    1. Detect source (smaller) and target (larger) cups using find_open_containers.
    2. Calculate the pouring geometry: 
       - Closing axis (X) must be tangential to the path from source to target.
       - Lip of the source cup should be positioned over the target cup's rim.
    3. Grasp the source cup with a reference point at its bottom center.
    4. Carry the cup to a pre-pour position above the target.
    5. Execute the tilt sequence based on the video's tilt profile.
    6. Return the source cup upright to its original position and release.
    """
    
    # Video constants from sk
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
        C_t_3d = np.r_[C_t, 0.0]
        
        r.log('detect', source_center=C_s, target_center=C_t, source_r=R_s, source_h=H_s)

    # Setup pouring geometry
    # Vector from source to target
    vec = C_t - C_s
    phi = np.arctan2(vec[1], vec[0])
    # The closing axis (X) should be tangential: az = phi - pi/2
    # This makes the Y axis point from source to target.
    az_pour = phi - np.pi/2
    
    # Point where the lip should be during the pour
    at_pour = np.r_[C_t, H_t + lip_above_rim_m]
    
    # Local coordinate of the lip relative to the reference point (bottom center)
    # If the gripper Y axis points to the target, the lip is at [0, R_s, H_s]
    lip_rel_ref = np.array([0, R_s, H_s])

    def find(attempt):
        # Re-look on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # We want the reference point (bottom center) to be at C_s initially.
        # Also ensure we can reach the pour position.
        # Estimate pour reference point (cup upright, lip at at_pour):
        pour_ref = at_pour - lip_rel_ref
        
        return plan_grasp(
            r, o['center'], 2 * o['radius'], o['height'],
            ref=np.r_[o['center'], 0.0],
            az=az_pour,
            later=[
                pose(np.r_[o['center'], 0.0]), 
                pose(pour_ref),
            ],
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Now that we have the object, define the exact local coordinate of the lip
    local_lip = held.ref_local + lip_rel_ref

    with step(r, 'pour') as s:
        # 1. Move to pre-pour position (reference point placed so lip is at at_pour)
        pre_pour_ref = at_pour - lip_rel_ref
        carry(r, held, pre_pour_ref, clear=[(C_t, 0.05, H_t)])
        
        # 2. Perform the tilt sequence using the video profile
        def get_tilt(s_val):
            return np.interp(s_val, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(s_val):
            # side=1 tilts the lip (at +Y) towards the target when az = phi - pi/2
            return tilt_pose(at_pour, get_tilt(s_val), local_lip, 1)[0]
        
        def R_fn(s_val):
            return tilt_pose(at_pour, get_tilt(s_val), local_lip, 1)[1]
            
        # Pour duration: roughly the time spent in the video tilt phase
        r.follow(p_fn, R_fn, 6.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Move the source cup back to its original position
        # Lift first to avoid knocking the target cup
        carry(r, held, C_s_3d + np.array([0, 0, 0.1]))
        # Lower it straight down
        lower(r, held, C_s_3d, speed=0.02)
        let_go(r, held)

    return None

