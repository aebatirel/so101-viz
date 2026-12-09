import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Pour beads from a source cup into a target cup.
    
    Plan:
    1. Detect both cups using find_open_containers.
    2. Distinguish source (smaller) and target (larger) cups.
    3. Grasp the source cup with an orientation that allows tangential tilting.
    4. Carry the source cup to a pouring position above the target cup.
    5. Execute the pour by tilting the source cup based on the video profile.
    6. Return the source cup upright to the table and release.
    """
    
    # Video constants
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
        
        r.log('detect', source_center=C_s, target_center=C_t, source_r=R_s, source_h=H_s)

    # Setup pouring geometry
    # Vector from source to target to determine the tangential axis for the gripper
    vec = C_t - C_s
    angle = np.arctan2(vec[1], vec[0])
    # The closing axis (X) should be tangential. az = angle - pi/2 makes X tangential
    # and Y (radial) point from source to target.
    az_pour = angle - np.pi/2
    
    # Lip position (at the rim of the source cup)
    # Target the lip to be centrally above the target cup's rim
    at_pour = np.array([C_t[0], C_t[1], H_t + lip_above_rim_m])
    
    # Local coordinate of the lip relative to the reference point (bottom center)
    # If the gripper is oriented with az_pour, Y is radial and Z is vertical.
    lip_rel_ref = np.array([0, R_s, H_s])

    def find(attempt):
        # Re-look on retry
        objs = find_open_containers(r.look()[1], r.rng)
        if not objs: return 'perception'
        o = min(objs, key=lambda x: x['radius'])
        
        # we need the reference point (bottom center) at C_s initially and later at a pour height
        # we don't know the exact Ref local until we have a held object, 
        # but we can estimate the pose the Ref point will reach during the pour.
        # Approximate Ref point during peak tilt:
        # TCP, R, _ = tilt_pose(at_pour, peak_tilt_rad, np.array([0, 0, 0]) + lip_rel_ref, 1)
        # ref_peak = TCP + R @ np.array([0, 0, 0]) 
        
        # To ensure reachability, we check a few key points the Ref point must reach.
        return plan_grasp(
            r, o['center'], 2 * o['radius'], o['height'],
            ref=np.array([o['center'][0], o['center'][1], 0.0]),
            az=az_pour,
            later=[
                pose(C_s), 
                pose(C_t + np.array([0, 0, 0.1])), # Rough height during pour
            ],
            flip=attempt % 2 == 1
        )

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=2, set_down=0.002)
        if held is None:
            return s.fail(why)

    # Update lip local now that we have the held object
    # local = ref_local + lip_rel_ref
    local_lip = held.ref_local + lip_rel_ref

    with step(r, 'pour') as s:
        # 1. Move to pre-pour position (slightly above the target)
        # The reference point (bottom center) goes to a position that puts the lip near 'at_pour'
        # while upright.
        pre_pour_ref = at_pour - lip_rel_ref
        carry(r, held, pre_pour_ref, clear=[(C_t, 0.05, H_t)])
        
        # 2. Perform the tilt sequence
        def get_tilt(s_val):
            return np.interp(s_val, s_vals, t_vals) * peak_tilt_rad
            
        def p_fn(s_val):
            # side=1 tilts the lip (at +Y) towards the target when az is angle - pi/2
            return tilt_pose(at_pour, get_tilt(s_val), local_lip, 1)[0]
        
        def R_fn(s_val):
            return tilt_pose(at_pour, get_tilt(s_val), local_lip, 1)[1]
            
        # Pour duration ~5 seconds
        r.follow(p_fn, R_fn, 5.0)
        
        if not check_holding(r, held)['ok']:
            return s.fail('dropped_cup')

    with step(r, 'return') as s:
        # Move the source cup back to its original position
        # First move to a safe height
        carry(r, held, C_s + np.array([0, 0, 0.1]))
        # Lower it straight down
        lower(r, held, C_s + np.array([0, 0, 0.001]), speed=0.02)
        let_go(r, held)

    return None

