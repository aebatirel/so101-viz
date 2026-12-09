import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Strategy:
    1. Detect the lid and pot by looking for the knob (top_feature).
    2. Pick the knob, ensuring the grasp is reachable at both the pot and the 'aside' spot.
    3. Move the lid to the 'aside' spot, keeping it far enough from the pot to satisfy requirements.
    4. Re-detect both the pot (which may have moved) and the lid.
    5. Use a compliant descent to seat the lid back onto the pot using the lead-in skirt.
    """

    def get_lid_and_pot(P):
        """
        Identifies the lid (object with the knob) and the pot (largest object without the knob).
        """
        objs = objects(P)
        lid_obj = None
        lid_knob = None
        
        # The lid is the only object with a small cylindrical feature on top.
        for obj in objs:
            knob = top_feature(obj['P'], min_rise=0.005)
            if knob is not None:
                lid_obj = obj
                lid_knob = knob
                break
        
        if lid_obj is None:
            return None, None, None

        # The pot is the largest object that is not the lid.
        pot_obj = None
        for obj in objs:
            if obj is lid_obj:
                continue
            if pot_obj is None or obj['n'] > pot_obj['n']:
                pot_obj = obj
                
        return lid_obj, lid_knob, pot_obj

    def plan_lid_grasp(r, lid_obj, knob, target_p=None, attempt=0):
        """
        Plans a grasp for the lid knob.
        Reference point is the bottom of the lid skirt.
        """
        # Plate thickness (4mm) + skirt depth (8mm) = 12mm below plate top.
        # knob['base_top'] is the height of the lid plate.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp the knob in the middle of its height.
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        later = []
        if target_p is not None:
            # Check for reachability at the target and a hover position above it.
            later = [pose(target_p + [0, 0, 0.03]), pose(target_p)]
            
        return plan_grasp(r, knob['center'], knob['radius'] * 2, knob['top'], 
                          z=grasp_z, ref=ref_p, later=later, flip=(attempt % 2 == 1))

    # --- Phase 1: Initial Detection ---
    with step(r, 'detect') as s:
        rgb, P = r.look()
        lid_obj, knob, pot_obj = get_lid_and_pot(P)
        if lid_obj is None or pot_obj is None:
            return s.fail('perception')
        
        pot_center = np.array(pot_obj['center'])
        pot_radius = pot_obj['width'] / 2.0
        pot_rim_height = pot_obj['top']
        
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius, pot_rim_height=pot_rim_height)

    # --- Phase 2: Plan Aside Position ---
    # Place the lid far enough from the pot: > 2 * radius + 6mm.
    # We move it along an arc from the base to avoid IK singularities.
    dist_base = np.linalg.norm(pot_center)
    angle_base = np.arctan2(pot_center[1], pot_center[0])
    # 0.8 rad offset ensures the lid is placed far from the pot and reachable.
    aside_xy = np.array([dist_base * np.cos(angle_base + 0.8), dist_base * np.sin(angle_base + 0.8)])
    target_aside = np.r_[aside_xy, 0.0] # Reference point (skirt bottom) at z=0

    # --- Phase 3: Remove Lid ---
    with step(r, 'pick_lid') as s:
        def find_on_pot(attempt):
            rgb, P = r.look()
            l_obj, kn, p_obj = get_lid_and_pot(P)
            if l_obj is None or kn is None:
                return 'perception'
            return plan_lid_grasp(r, l_obj, kn, target_p=target_aside, attempt=attempt)

        held, why = pick(r, find_on_pot, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 4: Set Aside ---
    with step(r, 'set_aside') as s:
        # Lift and move to the aside spot, clearing the pot.
        carry(r, held, target_aside + [0, 0, 0.06], 
               clear=[(pot_center, pot_radius + 0.05, pot_rim_height)])
        
        # Lower the lid so the skirt rests on the table.
        lower(r, held, target_aside, speed=0.02)
        let_go(r, held)
        
        # Required checkpoint.
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 5: Re-detect Pot and Lid ---
    # The pot might have shifted during the 'aside' phase.
    with step(r, 're_detect') as s:
        rgb, P = r.look()
        lid_obj, knob, pot_obj = get_lid_and_pot(P)
        if lid_obj is None or pot_obj is None:
            return s.fail('perception')
        
        curr_pot_center = np.array(pot_obj['center'])
        curr_pot_rim_height = pot_obj['top']
        
        # target_seat: the reference point (bottom of skirt) is 8mm below the rim.
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]
        r.log('pot_updated', center=curr_pot_center, height=curr_pot_rim_height)

    # --- Phase 6: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            rgb, P = r.look()
            l_obj, kn, p_obj = get_lid_and_pot(P)
            if l_obj is None or kn is None:
                return 'perception'
            return plan_lid_grasp(r, l_obj, kn, target_p=target_seat, attempt=attempt)

        held, why = pick(r, find_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 7: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Hover slightly above the seat before the final descent.
        hover_p = target_seat + [0, 0, 0.03]
        carry(r, held, hover_p, 
               clear=[(curr_pot_center, pot_radius + 0.05, curr_pot_rim_height)])
        
        # Lower with compliance. The lead-in skirt (2.9mm) allows for slight misalignment.
        # Using the tangent as a search axis helps centering.
        lower(r, held, target_seat, speed=0.02, compliant=True, search_axis=tangent(curr_pot_center))
        
        # Use relax=True to avoid pushing the pot during release.
        let_go(r, held, relax=True, up=0.05)

    # --- Phase 8: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        l_obj, kn, p_obj = get_lid_and_pot(P)
        # Verify the lid is back on the pot.
        if l_obj is None:
            return s.fail('not_seated')
        
        # Check that the lid is at the correct height (above the pot rim).
        if l_obj['top'] < curr_pot_rim_height:
            return s.fail('not_seated')

    return None

