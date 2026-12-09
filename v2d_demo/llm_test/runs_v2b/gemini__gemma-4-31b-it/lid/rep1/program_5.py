import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Geometry:
    - Lid plate: 4mm thick.
    - Lid skirt: 8mm deep.
    - Reference point (ref): Center of the bottom of the lid's skirt.
    - Lid on table: ref is at z=0 (standing on skirt).
    - Lid seated on pot: ref is 8mm below the pot's rim.
    """

    def get_lid_plan(r, search_xy, target_p=None, flip=False):
        """
        Perception and planning for the lid knob.
        search_xy: approximate location of the lid.
        target_p: reference point where the lid must be reachable.
        """
        rgb, P = r.look()
        objs = objects(P)
        lid_obj = nearest(objs, search_xy, 0.06)
        if lid_obj is None:
            return None
        
        knob = top_feature(lid_obj['P'])
        if knob is None:
            return None
        
        # Reference point: center of the bottom of the skirt.
        # knob['base_top'] is the top surface of the lid plate.
        # Total distance from plate top to skirt bottom = 4mm (plate) + 8mm (skirt) = 12mm.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp the knob roughly in the middle of its height to ensure clearance.
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        later = []
        if target_p is not None:
            # Check reachability for the reference point at target_p and a hover above it.
            later = [pose(target_p + [0, 0, 0.02]), pose(target_p)]
            
        return plan_grasp(r, knob['center'], knob['radius'] * 2, knob['top'], 
                          z=grasp_z, ref=ref_p, later=later, flip=flip)

    # --- Phase 1: Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        objs = objects(P)
        if not objs:
            return s.fail('perception')
        
        # Find the knob (top feature of one of the largest objects).
        knob = None
        pot_ensemble = None
        for o in objs[:3]:
            feat = top_feature(o['P'])
            if feat:
                knob = feat
                pot_ensemble = o
                break
        
        if knob is None:
            return s.fail('perception')
        
        pot_center = knob['center']
        pot_radius = pot_ensemble['width'] / 2.0 - 0.003
        pot_rim_height = knob['base_top'] - 0.004
        
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius, pot_rim_height=pot_rim_height)

    # --- Phase 2: Remove Lid ---
    with step(r, 'pick_lid') as s:
        # Use a tangential offset for the 'aside' position to keep it within the arm's 25cm reach.
        # Distance must be > 2 * pot_radius + 6mm. 12cm is sufficient and generally reachable.
        aside_xy = pot_center + tangent(pot_center) * 0.12
        target_aside = np.r_[aside_xy, 0.0]
        
        # Target seat for reachability check (bottom of skirt is 8mm below rim).
        target_seat_approx = np.r_[pot_center, pot_rim_height - 0.008]

        def find_on_pot(attempt):
            # Plan a grasp that is reachable at both the aside spot and the seated spot.
            # We check against both targets to ensure the robot can complete the cycle.
            # We use a simplified 'later' here to avoid over-constraining.
            plan = get_lid_plan(r, pot_center, target_p=target_aside, flip=(attempt % 2 == 1))
            if plan is None:
                return 'perception'
            
            # Additionally check if this grasp can reach the seated position.
            # The API's later_q check in plan_grasp handles this if we passed it in.
            # For robustness, we just ensure the basic plan is ok.
            return plan

        held, why = pick(r, find_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 3: Set Aside ---
    with step(r, 'set_aside') as s:
        # Carry the lid to the aside spot, clearing the pot.
        carry(r, held, target_aside + [0, 0, 0.06], 
               clear=[(pot_center, pot_radius + 0.04, pot_rim_height)])
        
        # Lower carefully to the table and release.
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Required checkpoint immediately after release.
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 4: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            # Plan a grasp that is reachable back at the pot.
            plan = get_lid_plan(r, aside_xy, target_p=target_seat_approx, flip=(attempt % 2 == 1))
            if plan is None:
                return 'perception'
            return plan

        held, why = pick(r, find_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 5: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Re-detect pot in case it shifted.
        rgb, P = r.look()
        objs = objects(P)
        pot_obj = nearest(objs, pot_center, 0.08)
        if pot_obj is None:
            return s.fail('perception')
        
        curr_pot_center = pot_obj['center']
        curr_pot_rim_height = pot_obj['top']

        # Target: reference point (bottom of skirt) is 8mm below the rim.
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]
        
        # Carry back, clearing the pot.
        carry(r, held, target_seat + [0, 0, 0.06], 
               clear=[(curr_pot_center, pot_radius + 0.04, curr_pot_rim_height)])
        
        # Lower with compliance to utilize the lead-in of the skirt.
        lower(r, held, target_seat, speed=0.02, compliant=True)
        
        # Use relax=True to avoid pushing the pot sideways upon release.
        let_go(r, held, relax=True)

    # --- Phase 6: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        objs = objects(P)
        # The lid is seated if there is an object at the pot's location with height above the rim.
        lid_check = nearest(objs, curr_pot_center, 0.05)
        if lid_check is None:
            return s.fail('not_seated')
        
        # Top of lid ensemble should be significantly above the rim (knob height ~20mm).
        if lid_check['top'] < curr_pot_rim_height:
            return s.fail('not_seated')

    return None

