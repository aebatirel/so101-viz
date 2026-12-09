import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Strategy:
    1. Robustly detect the pot and the lid's knob using object heights and top_feature.
    2. Plan a grasp on the knob with a reference point at the bottom of the lid's skirt.
    3. Move the lid to a reachable 'aside' position (tangential offset).
    4. Use the compliant 'lower' skill to reseat the lid on the pot.
    """

    def get_knob_and_pot(P):
        """
        Detects the pot and the knob. 
        Pot is typically the largest object.
        Knob is the highest part of the scene.
        """
        objs = objects(P)
        if not objs:
            return None, None, None
        
        # Pot is the largest object (by point count)
        pot_obj = objs[0]
        
        # Scenario A: Lid and pot are merged into one object
        knob = top_feature(pot_obj['P'])
        if knob:
            # knob['base_top'] is the top of the lid plate
            return pot_obj, knob, pot_obj
            
        # Scenario B: Lid/Knob is a separate object
        highest = None
        for o in objs:
            if highest is None or o['top'] > highest['top']:
                highest = o
        
        # If the highest object is significantly above the pot rim, it's the knob
        if highest and highest['top'] > pot_obj['top'] + 0.01:
            knob = {
                'center': highest['center'],
                'top': highest['top'],
                'radius': highest['width'] / 2.0,
                'base_top': pot_obj['top'] # Approximate lid plate height as pot rim
            }
            return pot_obj, knob, pot_obj
            
        return None, None, None

    def plan_lid_grasp(r, knob, pot_obj, target_p, attempt=0):
        """
        Plans a grasp for the knob.
        Reference point (ref): Bottom of the lid skirt (approx 12mm below lid plate).
        """
        # Lid plate height is knob['base_top']. 
        # Plate thickness 4mm + Skirt depth 8mm = 12mm total from top of plate to bottom of skirt.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp height: middle of the knob
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        # Reachability: the grasp must work for both picking and placing
        return plan_grasp(r, knob['center'], knob['radius'] * 2.0, knob['top'], 
                          z=grasp_z, ref=ref_p, later=[pose(target_p)], 
                          flip=(attempt % 2 == 1))

    # --- Phase 1: Initial Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        pot_obj, knob, _ = get_knob_and_pot(P)
        if knob is None:
            return s.fail('perception')
        
        pot_center = np.array(pot_obj['center'])
        pot_radius = pot_obj['width'] / 2.0
        pot_rim_height = pot_obj['top']
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius)

    # --- Phase 2: Plan Aside Position ---
    # 0.13m tangential offset is usually reachable (approx 23-24cm from base) 
    # and satisfies distance > 2R + 6mm.
    aside_xy = pot_center + tangent(pot_center) * 0.13
    target_aside = np.r_[aside_xy, 0.0] # ref point at table

    # --- Phase 3: Remove Lid ---
    with step(r, 'pick_lid') as s:
        def find_on_pot(attempt):
            rgb, P = r.look()
            p_obj, kn, _ = get_knob_and_pot(P)
            if kn is None: return 'perception'
            return plan_lid_grasp(r, kn, p_obj, target_aside, attempt)

        held, why = pick(r, find_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 4: Set Aside ---
    with step(r, 'set_aside') as s:
        # Lift and carry away, clearing the pot
        carry(r, held, target_aside + [0, 0, 0.05], 
               clear=[(pot_center, pot_radius + 0.05, pot_rim_height)])
        
        # Lower onto table
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 5: Re-detect for Replacement ---
    with step(r, 're_detect') as s:
        rgb, P = r.look()
        pot_obj, knob, _ = get_knob_and_pot(P)
        if knob is None:
            return s.fail('perception')
        
        curr_pot_center = np.array(pot_obj['center'])
        curr_pot_rim_height = pot_obj['top']
        
        # Target seat: bottom of skirt is 8mm below the pot rim
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]

    # --- Phase 6: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            rgb, P = r.look()
            p_obj, kn, _ = get_knob_and_pot(P)
            if kn is None: return 'perception'
            return plan_lid_grasp(r, kn, p_obj, target_seat, attempt)

        held, why = pick(r, find_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 7: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Hover above the pot to align before the compliant descent
        hover_p = target_seat + [0, 0, 0.03]
        carry(r, held, hover_p, 
               clear=[(curr_pot_center, pot_radius + 0.05, curr_pot_rim_height)])
        
        # Use compliant descent to seat the lid. Search along the tangent to center it.
        lower(r, held, target_seat, speed=0.02, compliant=True, search_axis=tangent(curr_pot_center))
        
        # relax=True helps prevent pushing the pot during release
        let_go(r, held, relax=True, up=0.05)

    # --- Phase 8: Final Check ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        p_obj, kn, _ = get_knob_and_pot(P)
        if kn is None:
            return s.fail('not_seated')
        
        # The lid is seated if the knob is high above the table and centered
        if kn['top'] < curr_pot_rim_height + 0.01:
            return s.fail('not_seated')

    return None

ACTION: TEST
