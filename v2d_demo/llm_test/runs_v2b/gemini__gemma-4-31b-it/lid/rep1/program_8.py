import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Strategy:
    1. Detect pot and lid (knob) as a single ensemble.
    2. Pick the knob. Ensure the grasp is reachable at the pot, the aside spot, and the seating position.
    3. Move the lid to an 'aside' spot along an arc at a constant distance from the base to avoid IK singularities.
    4. Re-detect the pot to account for any shift, then re-pick the lid.
    5. Seat the lid using compliance and the lead-in skirt.
    """

    def find_lid(r, search_xy, target_p=None, attempt=0):
        """
        Perception and planning for the lid knob.
        """
        rgb, P = r.look()
        objs = objects(P)
        # Find the object nearest to the search area.
        lid_obj = nearest(objs, search_xy, 0.15)
        if lid_obj is None:
            return None
        
        # The knob is a small feature on top of the lid plate.
        knob = top_feature(lid_obj['P'])
        if knob is None:
            knob = top_feature(lid_obj['P'], min_rise=0.004)
            if knob is None:
                return None
        
        # Reference point: bottom of the skirt.
        # Plate thickness (4mm) + skirt depth (8mm) = 12mm below plate top.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp the knob in the middle of its height.
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        # Reachability constraints: ensure the grasp works for all critical phases.
        later = []
        if target_p is not None:
            # Check both the target and a hover position above it.
            later = [pose(target_p + [0, 0, 0.03]), pose(target_p)]
            
        return plan_grasp(r, knob['center'], knob['radius'] * 2, knob['top'], 
                          z=grasp_z, ref=ref_p, later=later, flip=(attempt % 2 == 1))

    # --- Phase 1: Initial Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        objs = objects(P)
        if not objs:
            return s.fail('perception')
        
        # The pot + lid ensemble is the largest object at the start.
        ensemble = objs[0]
        knob = top_feature(ensemble['P'])
        if knob is None:
            knob = top_feature(ensemble['P'], min_rise=0.004)
            if knob is None:
                return s.fail('perception')
        
        pot_center = np.array(knob['center'])
        # Lid width is approx pot outer diameter + 6mm.
        pot_radius = (ensemble['width'] - 0.006) / 2.0
        # Pot rim is just below the lid plate (4mm plate thickness).
        pot_rim_height = knob['base_top'] - 0.004
        
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius, pot_rim_height=pot_rim_height)

    # --- Phase 2: Plan Aside Position ---
    # Move the lid along an arc to maintain a similar arm configuration (avoiding IK limits).
    dist_base = np.linalg.norm(pot_center)
    angle_base = np.arctan2(pot_center[1], pot_center[0])
    # 0.7 radians roughly corresponds to a chord distance of 0.14m for dist_base=0.2m.
    aside_xy = np.array([dist_base * np.cos(angle_base + 0.7), dist_base * np.sin(angle_base + 0.7)])
    target_aside = np.r_[aside_xy, 0.0]

    # --- Phase 3: Remove Lid ---
    with step(r, 'pick_lid') as s:
        # We plan the grasp knowing it must be valid at the aside target.
        def find_on_pot(attempt):
            return find_lid(r, pot_center, target_p=target_aside, attempt=attempt)

        held, why = pick(r, find_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 4: Set Aside ---
    with step(r, 'set_aside') as s:
        # Carry the lid to the aside spot, clearing the pot.
        carry(r, held, target_aside + [0, 0, 0.06], 
               clear=[(pot_center, pot_radius + 0.04, pot_rim_height)])
        
        # Lower to table.
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Required checkpoint immediately after release.
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 5: Re-detect Pot and Lid ---
    with step(r, 're_detect') as s:
        rgb, P = r.look()
        objs = objects(P)
        
        # Find the pot again to check for shift (largest object near original center).
        pot_obj = nearest(objs, pot_center, 0.15)
        if pot_obj is None:
            return s.fail('perception')
        
        curr_pot_center = np.array(pot_obj['center'])
        # Pot rim height is the top of the pot without the lid.
        curr_pot_rim_height = pot_obj['top']
        
        # Target for seating: reference point (bottom of skirt) is 8mm below the rim.
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]
        r.log('pot_updated', center=curr_pot_center, height=curr_pot_rim_height)

    # --- Phase 6: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            # Ensure grasp is valid for the new seat position.
            return find_lid(r, aside_xy, target_p=target_seat, attempt=attempt)

        held, why = pick(r, find_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 7: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Hover above the seat.
        hover_p = target_seat + [0, 0, 0.04]
        carry(r, held, hover_p, 
               clear=[(curr_pot_center, pot_radius + 0.04, curr_pot_rim_height)])
        
        # Lower with compliance to allow the skirt's lead-in to guide the lid.
        # search_axis along the tangent to help centering if slightly offset.
        lower(r, held, target_seat, speed=0.02, compliant=True, search_axis=tangent(curr_pot_center))
        
        # Use relax=True to avoid pushing the pot when releasing the jaw.
        let_go(r, held, relax=True, up=0.05)

    # --- Phase 8: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        objs = objects(P)
        lid_check = nearest(objs, curr_pot_center, 0.05)
        if lid_check is None:
            return s.fail('not_seated')
        
        # Verify that the object at the pot center has the expected height (rim + lid + knob).
        if lid_check['top'] < curr_pot_rim_height:
            return s.fail('not_seated')

    return None

