import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Strategy:
    1. Detect the lid and pot. The lid is identified by its knob (top feature or separate object).
    2. Pick the knob, ensuring the grasp is reachable at both the pot and the target aside spot.
    3. Move the lid to the 'aside' spot, keeping it far enough from the pot to satisfy requirements.
    4. Re-detect both the pot (which may have moved) and the lid.
    5. Use a compliant descent to seat the lid back onto the pot using the lead-in skirt.
    """

    def get_lid_and_pot(P):
        """
        Identifies the lid (object with the knob) and the pot.
        Returns (lid_obj, knob_info, pot_obj).
        """
        objs = objects(P)
        if not objs:
            return None, None, None
        
        # The pot is generally the largest object in the scene.
        pot_obj = objs[0]
        
        lid_obj = None
        knob = None
        
        # Strategy 1: Knob is a feature on top of the lid object.
        for obj in objs:
            # Lower min_rise to be more robust to noise.
            k = top_feature(obj['P'], min_rise=0.004)
            if k:
                lid_obj = obj
                knob = k
                break
        
        # Strategy 2: Knob is a separate object on the table.
        if lid_obj is None:
            # The knob is small (radius 9-13mm, width 18-26mm).
            # The lid is medium (radius 45-57mm, width 90-114mm).
            small_objs = [o for o in objs if 0.015 < o['width'] < 0.035]
            med_objs = [o for o in objs if 0.08 < o['width'] < 0.13]
            
            if small_objs and med_objs:
                # The knob is the one closest to the lid object.
                # We assume the first med_obj is the lid if it's not the pot.
                lid_candidate = med_objs[0] if med_objs[0] is not pot_obj else (med_objs[1] if len(med_objs) > 1 else None)
                if lid_candidate:
                    lid_obj = lid_candidate
                    # Find the small object closest to this lid.
                    best_knob = None
                    min_dist = float('inf')
                    for s_obj in small_objs:
                        d = np.linalg.norm(np.array(s_obj['center']) - np.array(lid_obj['center']))
                        if d < min_dist:
                            min_dist = d
                            best_knob = s_obj
                    
                    if best_knob:
                        knob = {
                            'center': best_knob['center'],
                            'radius': best_knob['width'] / 2,
                            'top': best_knob['top'],
                            'base_top': lid_obj['top']
                        }
        
        return lid_obj, knob, pot_obj

    def plan_lid_grasp(r, lid_obj, knob, target_p=None, attempt=0):
        """
        Plans a grasp for the lid knob.
        Reference point (ref): bottom of the lid skirt.
        """
        # Lid Plate (4mm) + skirt depth (8mm) = 12mm below plate top.
        # knob['base_top'] is the top of the lid plate.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp the knob in the middle of its height.
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        later = []
        if target_p is not None:
            # Check for reachability at the target and a hover position.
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
        r.log('detected', pot_center=pot_center, pot_radius=pot_radius)

    # --- Phase 2: Plan Aside Position ---
    # Place the lid far enough from the pot: > 2 * radius + 6mm.
    dist_base = np.linalg.norm(pot_center)
    angle_base = np.arctan2(pot_center[1], pot_center[0])
    # 0.8 rad offset ensures distance is sufficient and usually reachable.
    aside_xy = np.array([dist_base * np.cos(angle_base + 0.8), dist_base * np.sin(angle_base + 0.8)])
    target_aside = np.r_[aside_xy, 0.0] # Reference point (skirt bottom) at table level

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
        
        # Required checkpoint for the scorer.
        r.checkpoint('aside', target=aside_xy)

    # --- Phase 5: Re-detect Pot and Lid ---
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
        
        # Lower with compliance. The lead-in skirt allows for centering.
        lower(r, held, target_seat, speed=0.02, compliant=True, search_axis=tangent(curr_pot_center))
        
        # Use relax=True to avoid pushing the pot during release.
        let_go(r, held, relax=True, up=0.05)

    # --- Phase 8: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        l_obj, kn, p_obj = get_lid_and_pot(P)
        if l_obj is None:
            return s.fail('not_seated')
        
        # Ensure the lid is actually on top of the pot.
        if l_obj['top'] < curr_pot_rim_height:
            return s.fail('not_seated')

    return None

