import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Strategy:
    1. Identify the pot using find_open_containers (to get the rim height)
       and the lid using top_feature (to find the knob).
    2. The reference point (ref) is the bottom of the lid's skirt (12mm below the plate top).
    3. Move the lid to a radial offset on the table (aside_xy).
    4. Re-detect the pot (it may have moved) and the lid to plan the replacement.
    5. Use compliant lowering to seat the lid back onto the pot.
    """

    def get_scene_info(P):
        """
        Identifies the pot and the lid's knob.
        Returns: pot_dict, knob_dict
        """
        # Use find_open_containers to get the pot's rim height accurately
        containers = find_open_containers(P, r.rng)
        if containers:
            pot = containers[0]
            # Ensure we have outer radius for distance calculations
            if 'outer' not in pot:
                pot['outer'] = pot['radius'] + 0.003
        else:
            # Fallback to largest object
            objs = objects(P)
            if not objs:
                return None, None
            pot = {'center': objs[0]['center'], 'height': objs[0]['top'], 'radius': objs[0]['width']/2, 'outer': objs[0]['width']/2 + 0.003}

        # Find the knob by looking for a top feature on any detected object
        objs = objects(P)
        knob = None
        for o in objs:
            feat = top_feature(o['P'])
            if feat:
                knob = feat
                break
        
        return pot, knob

    def plan_lid_grasp(r, knob, target_p, attempt=0):
        """
        Plans a grasp for the knob.
        The reference point (ref) is the bottom of the lid's skirt (12mm below plate top).
        """
        # Lid plate is 4mm thick, skirt is 8mm deep -> 12mm total
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp height: middle of the knob
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        # Plan grasp, ensuring it's reachable for the goal pose
        return plan_grasp(
            r, knob['center'], knob['radius'] * 2.0, knob['top'], 
            z=grasp_z, ref=ref_p, later=[pose(target_p)], 
            flip=(attempt % 2 == 1)
        )

    # --- Phase 1: Initial Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        pot, knob = get_scene_info(P)
        if pot is None or knob is None:
            return s.fail('perception')
        
        pot_center = np.array(pot['center'])
        pot_rim_height = pot['height']
        pot_outer_r = pot['outer']
        r.log('detected', pot_center=pot_center, pot_rim_height=pot_rim_height)

    # --- Phase 2: Plan Aside Position ---
    # Set aside at a radial offset (usually safer and more reachable than tangential)
    # Requirement: distance > 2 * pot_radius + 6mm. 0.15m is safe.
    aside_xy = pot_center + radial(pot_center) * 0.15
    target_aside = np.r_[aside_xy, 0.0]  # Bottom of skirt on table

    # --- Phase 3: Remove Lid ---
    with step(r, 'pick_lid') as s:
        def find_lid_on_pot(attempt):
            # Re-look to avoid staled data
            _, kn = get_scene_info(r.look()[1])
            if kn is None: return 'perception'
            return plan_lid_grasp(r, kn, target_aside, attempt)

        held, why = pick(r, find_lid_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 4: Set Aside ---
    with step(r, 'set_aside') as s:
        # Lift and carry clear of the pot
        carry(r, held, target_aside + [0, 0, 0.05], 
               clear=[(pot_center, pot_outer_r + 0.05, pot_rim_height)])
        
        # Lower lid onto the table
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Required checkpoint
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 5: Re-detect and Re-pick ---
    with step(r, 'repick_lid') as s:
        # Pot may have moved; re-detect pot and lid
        rgb, P = r.look()
        pot, knob = get_scene_info(P)
        if pot is None or knob is None:
            return s.fail('perception')
        
        curr_pot_center = np.array(pot['center'])
        curr_pot_rim_height = pot['height']
        
        # Target seat: bottom of skirt 8mm below the rim
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]

        def find_lid_on_table(attempt):
            # Look again for the lid's current position on the table
            _, kn = get_scene_info(r.look()[1])
            if kn is None: return 'perception'
            return plan_lid_grasp(r, kn, target_seat, attempt)

        held, why = pick(r, find_lid_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 6: Replace Lid ---
    with step(r, 'replace_lid') as s:
        # Hover slightly above the seat for alignment
        hover_p = target_seat + [0, 0, 0.03]
        carry(r, held, hover_p, 
               clear=[(curr_pot_center, pot_outer_r + 0.05, curr_pot_rim_height)])
        
        # Compliant descent to seat the lid. 
        # Search axis helps if there's a slight misalignment.
        lower(r, held, target_seat, speed=0.02, compliant=True, search_axis=tangent(curr_pot_center))
        
        # Relax to avoid moving the pot when releasing
        let_go(r, held, relax=True, up=0.05)

    # --- Phase 7: Final Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        pot, knob = get_scene_info(P)
        if knob is None:
            return s.fail('not_seated')
        
        # Check if knob height is reasonable (not fallen or totally misplaced)
        # Knob top should be approx pot_rim_height + lid_plate_height + knob_height
        if knob['top'] < curr_pot_rim_height:
            return s.fail('not_seated')

    return None

ACTION: SUBMIT
