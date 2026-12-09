import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    Reference point: Center of the bottom of the lid's skirt.
    Lid dimensions: Plate 4mm thick, skirt 8mm deep. Total distance from 
    plate top to skirt bottom is 12mm.
    """

    def get_lid_plan(r, xy, target_p=None, flip=False):
        """
        Perception and planning for the lid knob.
        target_p: where the reference point should eventually go for reachability check.
        """
        rgb, P = r.look()
        objs = objects(P)
        # Find the object nearest to the expected lid location
        lid_obj = nearest(objs, xy, 0.06)
        if lid_obj is None:
            return None
        
        # Find the knob on the lid
        knob = top_feature(lid_obj['P'])
        if knob is None:
            return None
        
        # Reference point: center of the bottom of the skirt.
        # knob['base_top'] is the top surface of the lid plate (4mm thick).
        # Total distance from plate top to skirt bottom = 4mm + 8mm = 12mm.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # To avoid pushing the pot during the pick, we want to grasp the knob high up.
        # Grasp height z should be near the top of the knob.
        grasp_z = knob['top'] - 0.005
        
        later = []
        if target_p is not None:
            # Check reachability for the target and a slight hover above it.
            later = [pose(target_p + [0, 0, 0.02]), pose(target_p)]
            
        # Plan a top-down grasp across the knob's width.
        return plan_grasp(r, knob['center'], knob['radius'] * 2, knob['top'], 
                          z=grasp_z, ref=ref_p, later=later, flip=flip)

    # --- Phase 1: Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        objs = objects(P)
        if not objs:
            return s.fail('perception')
        
        # Initially, the lid is on the pot. The ensemble is likely the largest object.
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
        # Estimate pot radius from the ensemble's width (lid diameter = 2*(pot_radius + 3mm))
        pot_radius = pot_ensemble['width'] / 2.0 - 0.003
        # Estimate pot rim height: knob['base_top'] is top of the 4mm plate.
        pot_rim_height = knob['base_top'] - 0.004
        
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius, pot_rim_height=pot_rim_height)

    # --- Phase 2: Remove Lid ---
    with step(r, 'pick_lid') as s:
        # Calculate where we intend to put the lid to ensure the grasp is reachable there.
        radial_vec = radial(pot_center)
        aside_xy = pot_center + radial_vec * sk['aside_distance_m']
        target_aside = np.r_[aside_xy, 0.0]

        def find_on_pot(attempt):
            plan = get_lid_plan(r, pot_center, target_p=target_aside, flip=(attempt % 2 == 1))
            if plan is None:
                return 'perception'
            return plan

        # Increase track_max because the knob is small and tracking can be noisy.
        held, why = pick(r, find_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 3: Set Aside ---
    with step(r, 'set_aside') as s:
        # Reference point (bottom of skirt) goes to the table (z=0).
        # Lift and carry away, clearing the pot.
        carry(r, held, target_aside + [0, 0, 0.06], 
               clear=[(pot_center, pot_radius + 0.04, pot_rim_height)])
        
        # Lower and release.
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Required checkpoint immediately after release.
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 4: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        # We don't know exactly where the pot is yet (might have shifted),
        # but we know the general area.
        def find_on_table(attempt):
            # Use a generic target area for reachability check (pot_center area).
            plan = get_lid_plan(r, aside_xy, target_p=pot_center + [0,0,0], flip=(attempt % 2 == 1))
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
        # Find object closest to original pot center.
        pot_obj = nearest(objs, pot_center, 0.05)
        if pot_obj is None:
            return s.fail('perception')
        
        curr_pot_center = pot_obj['center']
        curr_pot_rim_height = pot_obj['top']

        # Reference point (bottom of skirt) target: 
        # The lid is seated when the plate rests on the rim, meaning 
        # the skirt (8mm deep) is 8mm below the rim.
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]
        
        # Carry back, clearing the pot.
        carry(r, held, target_seat + [0, 0, 0.06], 
               clear=[(curr_pot_center, pot_radius + 0.04, curr_pot_rim_height)])
        
        # Lower with compliance to use the 20-degree lead-in of the skirt.
        lower(r, held, target_seat, speed=0.02, compliant=True)
        
        # Use relax=True to stop pushing the pot during release.
        let_go(r, held, relax=True)

    # --- Phase 6: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        objs = objects(P)
        # Check if an object is now at the pot's location.
        lid_check = nearest(objs, pot_center, 0.05)
        if lid_check is None:
            return s.fail('not_seated')
        
        # The lid is seated if its top is significantly above the pot's rim.
        if lid_check['top'] < pot_rim_height - 0.005:
            return s.fail('not_seated')

    return None

