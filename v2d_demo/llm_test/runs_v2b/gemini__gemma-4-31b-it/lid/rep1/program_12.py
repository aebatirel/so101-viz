import numpy as np
from actions2 import *

def run(r, sk, **options):
    """
    Task: Remove lid from pot by its knob, set it aside, then put it back.
    
    Strategy:
    1. Detect the pot (largest object) and the lid (object with the highest point/knob).
    2. Pick the lid by the knob. Reference point is the bottom of the lid's skirt.
    3. Set the lid aside at a reachable position using a tangent offset from the pot.
    4. Re-detect the pot and lid to account for any movement.
    5. Place the lid back on the pot using a compliant descent for centering.
    """

    def get_lid_and_pot(P):
        """
        Identifies the lid and the pot from point cloud P.
        Returns (lid_obj, knob, pot_obj).
        """
        objs = objects(P)
        if len(objs) < 2:
            return None, None, None
        
        # Pot is generally the largest object in the scene.
        pot_obj = objs[0]
        
        # Find the object with the absolute highest point (the knob).
        highest_obj = None
        max_z = -1.0
        for obj in objs:
            if obj['top'] > max_z:
                max_z = obj['top']
                highest_obj = obj
        
        if highest_obj is None:
            return None, None, pot_obj

        # Try to find the knob as a feature on the highest object.
        knob = top_feature(highest_obj['P'])
        if knob:
            # highest_obj is the merged lid (plate + knob).
            return highest_obj, knob, pot_obj
        
        # If top_feature failed, the highest_obj might be just the knob.
        # Search for the lid plate among other objects.
        for obj in objs[1:]:
            k = top_feature(obj['P'])
            if k:
                return obj, k, pot_obj
        
        # Fallback: assume the second largest object is the lid plate
        # and the highest_obj is the knob sitting on top of it.
        lid_obj = objs[1]
        knob = {
            'center': highest_obj['center'],
            'top': highest_obj['top'],
            'base_top': lid_obj['top'],
            'radius': highest_obj['width'] / 2.0
        }
        return lid_obj, knob, pot_obj

    def plan_lid_grasp(r, knob, target_p=None, attempt=0):
        """
        Plans a grasp for the lid knob.
        Reference point (ref): bottom of the lid skirt.
        Distance from plate top to skirt bottom: 4mm (plate) + 8mm (skirt) = 12mm.
        """
        # ref_p = bottom of the skirt.
        ref_p = np.r_[knob['center'], knob['base_top'] - 0.012]
        
        # Grasp the knob in the middle of its height (above the plate).
        grasp_z = (knob['top'] + knob['base_top']) / 2.0
        
        later = []
        if target_p is not None:
            # Plan for reachability at target and a small hover above it.
            later = [pose(target_p + [0, 0, 0.03]), pose(target_p)]
            
        return plan_grasp(r, knob['center'], knob['radius'] * 2.0, knob['top'], 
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
    # Use a tangent offset from the pot center to keep the lid within the reachable 
    # annular workspace of the SO-101 (roughly 12-25 cm from base).
    aside_xy = pot_center + tangent(pot_center) * 0.15
    target_aside = np.r_[aside_xy, 0.0] # Reference point (skirt bottom) at table level

    # --- Phase 3: Remove Lid ---
    with step(r, 'pick_lid') as s:
        def find_on_pot(attempt):
            rgb, P = r.look()
            l_obj, kn, p_obj = get_lid_and_pot(P)
            if l_obj is None or kn is None:
                return 'perception'
            return plan_lid_grasp(r, kn, target_p=target_aside, attempt=attempt)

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
        
        # Target seat: reference point (bottom of skirt) is 8mm below the rim.
        target_seat = np.r_[curr_pot_center, curr_pot_rim_height - 0.008]
        r.log('pot_updated', center=curr_pot_center, height=curr_pot_rim_height)

    # --- Phase 6: Re-pick Lid ---
    with step(r, 'repick_lid') as s:
        def find_on_table(attempt):
            rgb, P = r.look()
            l_obj, kn, p_obj = get_lid_and_pot(P)
            if l_obj is None or kn is None:
                return 'perception'
            return plan_lid_grasp(r, kn, target_p=target_seat, attempt=attempt)

        held, why = pick(r, find_on_table, retries=2, track_max=0.01)
        if held is None:
            return s.fail(why)

    # --- Phase 7: Put Lid Back ---
    with step(r, 'replace_lid') as s:
        # Hover slightly above the seat before the final descent.
        hover_p = target_seat + [0, 0, 0.03]
        carry(r, held, hover_p, 
               clear=[(curr_pot_center, pot_radius + 0.05, curr_pot_rim_height)])
        
        # Lower with compliance. The lead-in skirt (20° inward) allows for centering.
        # Search along the tangent to avoid pushing the pot too hard radially.
        lower(r, held, target_seat, speed=0.02, compliant=True, search_axis=tangent(curr_pot_center))
        
        # relax=True prevents the robot from pushing the pot when releasing.
        let_go(r, held, relax=True, up=0.05)

    # --- Phase 8: Verification ---
    with step(r, 'verify') as s:
        rgb, P = r.look()
        l_obj, kn, p_obj = get_lid_and_pot(P)
        if l_obj is None:
            return s.fail('not_seated')
        
        # Verify height: plate (lid_obj['top']) should be near the rim height.
        if l_obj['top'] < curr_pot_rim_height - 0.005:
            return s.fail('not_seated')

    return None

