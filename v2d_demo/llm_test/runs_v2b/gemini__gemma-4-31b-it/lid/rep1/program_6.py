import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Geometry:
    - Pot: radius 42-54mm, height 35-50mm.
    - Lid: plate 4mm thick, skirt 8mm deep.
    - Knob: radius 9-13mm, height 15-22mm.
    - Reference point (ref): Center of the bottom of the lid's skirt.
    - Lid on table: ref is at z=0 (standing on skirt).
    - Lid seated on pot: ref is 8mm below the pot's rim.
    """

    def find_lid(r, search_xy, target_p=None, attempt=0):
        """
        Perception and planning for the lid knob.
        search_xy: approximate location of the lid.
        target_p: reference point where the lid must be reachable.
        attempt: used to flip the grasp.
        """
        rgb, P = r.look()
        objs = objects(P)
        # Find the object nearest to the search area (pot or aside spot).
        lid_obj = nearest(objs, search_xy, 0.10)
        if lid_obj is None:
            return None
        
        # The knob is a small feature on top of the lid plate.
        knob = top_feature(lid_obj['P'])
        if knob is None:
            # Try with a slightly lower threshold for the knob's rise.
            knob = top_feature(lid_obj['P'], min_rise=0.004)
            if knob is None:
                return None
        
        # Reference point: bottom of the skirt.
        # knob['base_top'] is the top surface of the lid plate.
        # distance from plate top to skirt bottom = plate_thickness (4mm) + skirt_depth (8mm) = 12mm.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp the knob roughly in the middle of its height.
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        # reachability constraints for the whole task cycle.
        later = []
        if target_p is not None:
            # Ensure the robot can reach both the target and a hover position above it.
            later = [pose(target_p + [0, 0, 0.02]), pose(target_p)]
            
        # plan_grasp returns a GraspPlan. pick() handles the .ok check.
        return plan_grasp(r, knob['center'], knob['radius'] * 2, knob['top'], 
                          z=grasp_z, ref=ref_p, later=later, flip=(attempt % 2 == 1))

    # --- Phase 1: Initial Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        objs = objects(P)
        if not objs:
            return s.fail('perception')
        
        # The pot + lid ensemble is likely the largest object at the start.
        pot_ensemble = objs[0]
        knob = top_feature(pot_ensemble['P'])
        if knob is None:
            return s.fail('perception')
        
        pot_center = knob['center']
        # Lid overhangs pot by 3mm; lid_width = pot_width + 6mm.
        pot_radius = (pot_ensemble['width'] - 0.006) / 2.0
        # Pot rim is just below the lid plate (4mm plate thickness).
        pot_rim_height = knob['base_top'] - 0.004
        
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius, pot_rim_height=pot_rim_height)

    # --- Phase 2: Remove Lid ---
    with step(r, 'pick_lid') as s:
        # Use a tangential offset for the 'aside' position.
        # Must be > 2*pot_radius + 6mm from pot centre. 14cm is safe and generally reachable.
        aside_xy = pot_center + tangent(pot_center) * 0.14
        target_aside = np.r_[aside_xy, 0.0]

        def find_on_pot(attempt):
            return find_lid(r, pot_center, target_p=target_aside, attempt=attempt)

        held, why = pick(r, find_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 3: Set Aside ---
    with step(r, 'set_aside') as s:
        # Carry the lid to the aside spot, clearing the pot.
        carry(r, held, target_aside + [0, 0, 0.06], 
               clear=[(pot_center, pot_radius + 0.04, pot_rim_height)])
        
        # Lower to table and release.
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Required checkpoint immediately after release.
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 4: Re-detect Pot and Lid ---
    # We look again to check if the pot shifted and to find the lid on the table.
    with step(r, 're_detect') as s:
        rgb, P = r.look()
        objs = objects(P)
        
        # Find pot again to get updated center and height.
        pot_obj = nearest(objs, pot_center, 0.08)
        if pot_obj is None:
            return s.fail('perception')
        
        curr_pot_center = pot_obj['center']
        curr_pot_rim_height = pot_obj['top']
        
        # Target for re-placing: reference point (bottom of skirt) 8mm below the rim.
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]
        r.log('pot_updated', center=curr_pot_center, height=curr_pot_rim_height)

    # --- Phase 5: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            return find_lid(r, aside_xy, target_p=target_seat, attempt=attempt)

        held, why = pick(r, find_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 6: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Carry back, clearing the pot.
        carry(r, held, target_seat + [0, 0, 0.06], 
               clear=[(curr_pot_center, pot_radius + 0.04, curr_pot_rim_height)])
        
        # Lower with compliance to use the skirt's 20 deg lead-in for self-centering.
        lower(r, held, target_seat, speed=0.02, compliant=True)
        
        # Use relax=True to avoid pushing the pot during final release.
        let_go(r, held, relax=True)

    # --- Phase 7: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        objs = objects(P)
        # Check if there is an object (the lid) seated on the pot.
        lid_check = nearest(objs, curr_pot_center, 0.05)
        if lid_check is None:
            return s.fail('not_seated')
        
        # The knob height (~20mm) should make the total height significantly above the rim.
        if lid_check['top'] < curr_pot_rim_height:
            return s.fail('not_seated')

    return None

ACTION: TEST
