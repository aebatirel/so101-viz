import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    Reference point: center of the bottom of the skirt.
    Lid dimensions: Plate 4mm thick, skirt 8mm deep (total 12mm from plate top to skirt bottom).
    """

    def get_lid_plan(r, xy, flip=False):
        """Perception and planning for the lid knob."""
        rgb, P = r.look()
        objs = objects(P)
        lid_obj = nearest(objs, xy, 0.05)
        if lid_obj is None:
            return None
        
        # Find the knob on the lid
        knob = top_feature(lid_obj['P'])
        if knob is None:
            return None
        
        # Reference point: center of the bottom of the skirt.
        # top_feature['base_top'] is the top surface of the lid plate.
        # Distance from plate top to skirt bottom = 4mm (plate) + 8mm (skirt) = 12mm.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Plan a top-down grasp across the knob.
        # We use the knob's radius for width.
        return plan_grasp(r, knob['center'], knob['radius'] * 2, knob['top'], ref=ref_p, flip=flip)

    # --- Phase 1: Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        containers = find_open_containers(P, r.rng)
        if not containers:
            return s.fail('perception')
        pot = containers[0]
        # Note: pot['radius'] is outer radius.
        r.log('detected', pot_center=pot['center'], pot_radius=pot['radius'], pot_height=pot['height'])

    # --- Phase 2: Remove Lid ---
    with step(r, 'pick_lid') as s:
        def find_on_pot(attempt):
            plan = get_lid_plan(r, pot['center'], flip=(attempt % 2 == 1))
            if plan is None:
                return 'perception'
            return plan

        held, why = pick(r, find_on_pot, retries=2)
        if held is None:
            return s.fail(why)

    # --- Phase 3: Set Aside ---
    with step(r, 'set_aside') as s:
        # Target position: radial direction from base, distance from sk.
        # Ensure it satisfies: dist > 2 * pot_radius + 6mm.
        radial_vec = radial(pot['center'])
        aside_xy = pot['center'] + radial_vec * sk['aside_distance_m']
        
        # Reference point (bottom of skirt) goes to the table (z=0).
        target_aside = np.r_[aside_xy, 0.0]
        
        # Lift and carry away, clearing the pot.
        # Use a safe clearance height.
        carry(r, held, target_aside + [0, 0, 0.05], 
               clear=[(pot['center'], pot['radius'] + 0.02, pot['height'])])
        
        # Lower and release.
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Checkpoint immediately after release.
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 4: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            plan = get_lid_plan(r, aside_xy, flip=(attempt % 2 == 1))
            if plan is None:
                return 'perception'
            return plan

        held, why = pick(r, find_on_table, retries=2)
        if held is None:
            return s.fail(why)

    # --- Phase 5: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Re-detect pot in case it shifted.
        rgb, P = r.look()
        containers = find_open_containers(P, r.rng)
        if containers:
            pot = containers[0]

        # Reference point (bottom of skirt) target: 
        # Seated depth is 8mm (skirt depth).
        target_seat = np.r_[pot['center'], pot['height'] - 0.008]
        
        # Carry back, clearing the pot.
        carry(r, held, target_seat + [0, 0, 0.05], 
               clear=[(pot['center'], pot['radius'] + 0.02, pot['height'])])
        
        # Lower with compliance to use the lead-in of the skirt.
        lower(r, held, target_seat, speed=0.02, compliant=True)
        # Use relax=True to avoid pushing the pot during release.
        let_go(r, held, relax=True)

    # --- Phase 6: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        objs = objects(P)
        lid_check = nearest(objs, pot['center'], 0.03)
        if lid_check is None:
            return s.fail('not_seated')
        
        # The lid is seated if its top is above the pot's rim.
        if lid_check['top'] < pot['height']:
            return s.fail('not_seated')

    return None

