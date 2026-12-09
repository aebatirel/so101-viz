import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    The reference point for the lid is the center of the bottom of the skirt.
    Lid dimensions: plate 4mm thick, skirt 8mm deep. Total depth below plate top = 12mm.
    """

    def get_lid_grasp(r, xy, is_on_pot=True):
        """Helper to look and plan a grasp on the lid's knob."""
        rgb, P = r.look()
        objs = objects(P)
        lid_obj = nearest(objs, xy, 0.05)
        if lid_obj is None:
            return None # Perception failure
        
        knob = top_feature(lid_obj['P'])
        if knob is None:
            return None
        
        # Reference point: center of the bottom of the skirt
        # base_top is the top of the lid plate. Plate (4mm) + Skirt (8mm) = 12mm.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # The knob radius is provided by top_feature.
        # We plan a top-down grasp across the knob.
        return plan_grasp(r, knob['center'], knob['radius'] * 2, knob['top'], ref=ref_p)

    # --- Phase 1: Detection ---
    with step(r, 'detect_pot') as s:
        rgb, P = r.look()
        containers = find_open_containers(P)
        if not containers:
            return s.fail('perception')
        pot = containers[0]
        r.log('pot_detected', center=pot['center'], height=pot['height'])

    # --- Phase 2: Remove Lid ---
    with step(r, 'pick_lid_from_pot') as s:
        def find_on_pot(attempt):
            # Use the pot's center as the search area for the lid
            plan = get_lid_grasp(r, pot['center'], is_on_pot=True)
            if plan is None:
                return 'perception'
            # Ensure the grasp is viable for the whole removal process
            # we must be able to reach the 'aside' position and the final 'seated' position.
            # We don't know the aside position yet, so we'll add those constraints if needed.
            # For now, just flip for retry.
            if attempt % 2 == 1:
                # In a real scenario, we'd modify the plan.grasp.az or similar.
                # plan_grasp's flip=True does this.
                return plan_grasp(r, plan.ref[0:2], plan.width, plan.above[2], 
                                  ref=plan.ref, flip=True)
            return plan

        held, why = pick(r, find_on_pot, retries=2)
        if held is None:
            return s.fail(why)

    # --- Phase 3: Set Aside ---
    with step(r, 'set_lid_aside') as s:
        # Calculate the aside target: distance from pot center in radial direction
        radial_vec = radial(pot['center'])
        aside_xy = pot['center'] + radial_vec * sk['aside_distance_m']
        
        # The lid's reference point (bottom of skirt) goes to the table (z=0)
        target_aside = np.r_[aside_xy, 0.0]
        
        # Carry the lid away, clearing the pot
        # Clearance: pot center, radius + margin, height
        carry(r, held, target_aside + [0, 0, 0.05], 
               clear=[(pot['center'], pot['radius'] + 0.02, pot['height'])])
        
        # Lower to the table
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Requirement: call checkpoint exactly when released
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 4: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            plan = get_lid_grasp(r, aside_xy, is_on_pot=False)
            if plan is None:
                return 'perception'
            if attempt % 2 == 1:
                return plan_grasp(r, plan.ref[0:2], plan.width, plan.above[2], 
                                  ref=plan.ref, flip=True)
            return plan

        held, why = pick(r, find_on_table, retries=2)
        if held is None:
            return s.fail(why)

    # --- Phase 5: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Re-verify pot position in case it shifted slightly (though it shouldn't)
        rgb, P = r.look()
        containers = find_open_containers(P)
        if containers:
            pot = containers[0]

        # Target for reference point (bottom of skirt) when seated: 
        # The skirt is 8mm deep, so bottom is at pot_height - 8mm.
        target_seat = np.r_[pot['center'], pot['height'] - 0.008]
        
        # Carry the lid back to be above the pot
        carry(r, held, target_seat + [0, 0, 0.05], 
               clear=[(pot['center'], pot['radius'] + 0.02, pot['height'])])
        
        # Lower with compliance to allow the skirt's lead-in to guide the lid
        lower(r, held, target_seat, speed=0.02, compliant=True)
        let_go(r, held)

    # --- Phase 6: Final Check ---
    with step(r, 'final_check') as s:
        rgb, P = r.look()
        objs = objects(P)
        # Check if the lid is present near the pot center
        lid_check = nearest(objs, pot['center'], 0.03)
        if lid_check is None:
            return s.fail('not_seated')
        
        # Check height: the lid top should be approx pot_height + 4mm (plate thickness)
        if lid_check['top'] < pot['height']:
            return s.fail('not_seated')

    return None

