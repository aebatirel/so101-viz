import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Strategy:
    1. Detect the pot and the lid's knob. The pot is the largest object; 
       the knob is a top feature of the lid (or the combined pot-lid object).
    2. Define a reference point (ref) at the bottom of the lid's skirt.
       Total height from lid plate top to skirt bottom is 12mm (4mm plate + 8mm skirt).
    3. Remove the lid and place it at a tangential offset on the table.
    4. Call checkpoint 'aside' once the lid is released.
    5. Re-pick the lid and use compliant lowering to seat it back on the pot.
    """

    def get_knob_and_pot(P):
        """
        Identifies the pot and the knob feature.
        Returns: (pot_obj, knob_feature)
        """
        objs = objects(P)
        if not objs:
            return None, None
        
        # The pot is expected to be the largest object by point count
        pot_obj = objs[0]
        
        # The knob is a small feature on top of the lid.
        # Case 1: Lid and pot are detected as one object (lid on pot)
        knob = top_feature(pot_obj['P'])
        
        # Case 2: Lid is a separate object (lid on table)
        if knob is None and len(objs) > 1:
            # Find the object that isn't the pot (usually the second largest)
            lid_obj = objs[1]
            knob = top_feature(lid_obj['P'])
            
        # Fallback: If top_feature fails but we have a second object, 
        # treat that object as the knob/lid.
        if knob is None and len(objs) > 1:
            lid_obj = objs[1]
            knob = {
                'center': lid_obj['center'],
                'top': lid_obj['top'],
                'radius': lid_obj['width'] / 2.0,
                'base_top': lid_obj['top'] - 0.02 # Guess plate height
            }
            
        return pot_obj, knob

    def plan_lid_grasp(r, knob, target_p, attempt=0):
        """
        Plans a grasp for the knob.
        Reference point (ref): Bottom of the lid skirt.
        """
        # Distance from top of lid plate to bottom of skirt is 12mm (0.012m)
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp height: Roughly the middle of the knob
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        # The grasp must be reachable for the current pick AND the final target_p
        # target_p is the location of the ref point (bottom of skirt)
        return plan_grasp(r, knob['center'], knob['radius'] * 2.0, knob['top'], 
                          z=grasp_z, ref=ref_p, later=[pose(target_p)], 
                          flip=(attempt % 2 == 1))

    # --- Phase 1: Initial Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        pot_obj, knob = get_knob_and_pot(P)
        if knob is None:
            return s.fail('perception')
        
        pot_center = np.array(pot_obj['center'])
        pot_radius = pot_obj['width'] / 2.0
        pot_rim_height = pot_obj['top']
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius)

    # --- Phase 2: Plan Aside Position ---
    # Target is a tangential offset from the pot. 
    # Requirement: distance > 2*R + 6mm. 0.15m is generally safe and reachable.
    aside_xy = pot_center + tangent(pot_center) * 0.15
    target_aside = np.r_[aside_xy, 0.0] # Bottom of skirt on table

    # --- Phase 3: Remove Lid ---
    with step(r, 'pick_lid') as s:
        def find_lid_on_pot(attempt):
            _, kn = get_knob_and_pot(r.look()[1])
            if kn is None: return 'perception'
            return plan_lid_grasp(r, kn, target_aside, attempt)

        held, why = pick(r, find_lid_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 4: Set Aside ---
    with step(r, 'set_aside') as s:
        # Move clear of the pot first
        carry(r, held, target_aside + [0, 0, 0.05], 
               clear=[(pot_center, pot_radius + 0.05, pot_rim_height)])
        
        # Lower the lid onto the table
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Required checkpoint
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 5: Re-detect and Re-pick ---
    with step(r, 'repick_lid') as s:
        # Re-look to see if pot moved and find lid's new position
        rgb, P = r.look()
        pot_obj, knob = get_knob_and_pot(P)
        if knob is None:
            return s.fail('perception')
        
        curr_pot_center = np.array(pot_obj['center'])
        curr_pot_rim_height = pot_obj['top']
        
        # The lid is seated when the bottom of the skirt is 8mm below the rim
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]

        def find_lid_on_table(attempt):
            _, kn = get_knob_and_pot(r.look()[1])
            if kn is None: return 'perception'
            return plan_lid_grasp(r, kn, target_seat, attempt)

        held, why = pick(r, find_lid_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 6: Replace Lid ---
    with step(r, 'replace_lid') as s:
        # Hover above the seat to align
        hover_p = target_seat + [0, 0, 0.03]
        carry(r, held, hover_p, 
               clear=[(curr_pot_center, pot_radius + 0.05, curr_pot_rim_height)])
        
        # Use compliant descent to seat the lid. 
        # search_axis helps find the center if slightly offset.
        lower(r, held, target_seat, speed=0.02, compliant=True, search_axis=tangent(curr_pot_center))
        
        # Relax effort to avoid pushing the pot when opening jaws
        let_go(r, held, relax=True, up=0.05)

    # --- Phase 7: Final Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        _, kn = get_knob_and_pot(P)
        if kn is None:
            return s.fail('not_seated')
        
        # Verify that the knob is at the expected height above the table
        # If it's too low, the lid didn't seat properly.
        if kn['top'] < curr_pot_rim_height + 0.01:
            return s.fail('not_seated')

    return None

