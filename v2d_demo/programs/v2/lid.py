"""Lid off / lid on, on library v2 (actions2): take the lid off a pot by its knob, set it down beside the pot, pick
it up again and put it back on. The same task decisions as programs/lid.py (v1); the generic parts (finding a
knob on a plate, grasp planning with later poses, retries, in-hand position, moving the part, the release) are
library skills now.

From the video (skill_lid.json): how far aside the lid goes (pot diameters), the removal and replacement path
shapes, the hover height over the pot, the speed of the last descent and the phase durations; lengths scale with
the pot size. Task decisions here: what a lid looks like (a knob at least 8 mm above a plate), the reference point
(the middle of the lid's underside), keeping the skirt above the rim while the lid is over the pot, and the seat
from the open pot's rim.
"""
import numpy as np

from actions2 import *

LID_T, SKIRT_H, OVERHANG = 0.004, 0.008, 0.003     # lid plate thickness, skirt height, plate overhang (the lid's CAD)
KNOB_CLEAR = 0.006                 # fixed pad this far outside the detected knob before the centring close
GRASP = dict(close_s=0.4, check_before_lift=True, track_max=None, back_up=0.03, settle=0.3)


def find_lid(P, near=None, within=None):
    """A knob at least 8 mm above a plate, on the largest object (or the largest object within `within` of near)."""
    objs = objects(P)
    if near is not None:
        objs = [o for o in objs if np.linalg.norm(o['center'] - near) < within]
    return top_feature(objs[0]['P'], min_rise=0.008, r_range=(0.006, 0.02)) if objs else None


def plan_knob(r, lid, later, flip):
    """Grasp across the knob; the lid's reference point is the middle of its underside."""
    if lid is None:
        return 'perception'
    return plan_grasp(r, lid['center'], 2 * lid['radius'], lid['top'], floor=lid['base_top'],
                      ref=np.r_[lid['center'], lid['base_top'] - LID_T], later=later, flip=flip, clear=KNOB_CLEAR)


def lid_path(sk, key, xy0, xy1, z_seat, k, z0, z1):
    """The video's removal or replacement path of the lid's underside on this scene (heights above the seat)."""
    prof = sk['paths']
    s = np.r_[0.0, np.array(prof['s']) * 0.97 + 0.03] if key == 'remove' else np.array(prof['s'])
    pr, rz = np.array(prof[key]['progress']), np.array(prof[key]['rise'])
    if key == 'remove':                      # the video's track starts at the lift event (1 cm up): start at the seat
        pr, rz = np.r_[0.0, pr], np.r_[0.0, rz]
    k_down = (z_seat - SKIRT_H) / -sk['lid_on_table_rise_m']
    return video_path(s, pr, rz, xy0, xy1, z_seat, k, k_down, z0, z1)


def run(r, sk):
    # 1. see the pot with its lid
    rgb, P = r.look()
    lid = find_lid(P)
    if lid is None:
        r.show(rgb, texts=['no lid found'])
        return 'perception'
    lid_r = lid['base_radius']
    D = 2 * (lid_r - OVERHANG)                                    # pot diameter
    k = D / sk['pot_diameter_m']                                  # robot / video size ratio
    r.log('detect_lid', knob=lid['center'], knob_r=lid['radius'], lid_r=lid_r, plate_top=lid['base_top'],
          size_ratio=round(k, 3))
    r.show(rgb, polys=[(circle_pts(lid['center'], lid['radius'], lid['top']), (0, 255, 0), True),
                       (circle_pts(lid['center'], lid_r, lid['base_top']), (255, 200, 0), True)],
           texts=[f"lid d={200 * lid_r:.1f} cm, knob d={200 * lid['radius']:.1f} cm"])
    c0 = lid['center']
    z_seat, z_table = lid['base_top'] - LID_T, SKIRT_H            # lid underside: seated / on the table (on its skirt)

    # 2. where to set the lid down: the video's distance in pot diameters, in a free reachable direction
    z_grip = grasp_z(lid['top'], lid['base_top'])
    spot = free_spot(r, c0, sk['aside_distance_over_pot_d'] * D, z_grip - z_seat + z_table)
    if spot is None:
        return 'unreachable'

    # 3. grasp the knob, from a side where the set-down spot and the lift height are reachable with the same grasp
    later = [pose(np.r_[spot, z_table], loose=True),
             pose(np.r_[c0, z_seat + sk['lift_max_m'] * k], loose=True, tol=0.006)]   # the path may come up short
    held, why = pick(r, lambda a: plan_knob(r, lid if a == 0 else find_lid(r.look()[1], c0, 0.6 * D), later,
                                            flip=a % 2 == 1), tag='grasp1', **GRASP)
    if held is None:
        return why

    # 4. lift off and set aside along the video's removal path, the skirt kept above the rim while over the pot
    c0 = held.where(r)[:2]                                        # the lid's centre as held
    s_, X = lid_path(sk, 'remove', c0, spot, z_seat, k, held.where(r)[2], z_table - 0.0015)
    X = keep_above(X, [(c0, 2 * lid_r + 0.005, z_seat + SKIRT_H, 0.0015)])
    ok, worst = follow_object(r, held, s_, X, sk['remove_s'] * TIME_SCALE)
    r.log('set_aside', worst_ik_mm=round(worst * 1000, 1), spot=spot)
    r.hold(0.2)
    let_go(r, held, settle=0.3)
    r.checkpoint('aside', target=spot)

    # 5. look again: the open pot (its rim gives the seat) and the lid on the table
    rgb, P = r.look()
    objs = objects(P)
    o_lid, o_pot = nearest(objs, spot, 0.6 * D), nearest(objs, c0, 0.6 * D)
    pot = fit_rim(o_pot['P'], r.rng, (0.6 * D / 2, 1.3 * D / 2)) if o_pot is not None else None
    lid2 = top_feature(o_lid['P'], min_rise=0.008, r_range=(0.006, 0.02)) if o_lid is not None else None
    if pot is None or lid2 is None:
        r.show(rgb, texts=['open pot or lid not found'])
        return 'not_removed' if pot is None else 'perception'
    r.log('detect_open_pot', rim_c=pot['center'], rim_r=pot['radius'], rim_h=pot['height'], knob2=lid2['center'])
    r.show(rgb, polys=[(circle_pts(pot['center'], pot['radius'], pot['height']), (0, 255, 0), True),
                       (circle_pts(lid2['center'], lid2['radius'], lid2['top']), (255, 200, 0), True)],
           texts=[f"open pot: rim d={200 * pot['radius']:.1f} cm", 'lid on the table'])

    # 6. pick the lid up again and put it back: the video's replacement path, hover, slow last descent
    seat = pot['center']
    hover = sk['hover_above_seat_m'] * k
    later = [pose(np.r_[seat, z_seat + hover], loose=True), pose(np.r_[seat, z_seat])]
    held, why = pick(r, lambda a: plan_knob(r, lid2 if a == 0 else find_lid(r.look()[1], spot, 0.6 * D), later,
                                            flip=a % 2 == 1), tag='grasp2', **GRASP)
    if held is None:
        return why
    p0 = held.where(r)
    s_, X = lid_path(sk, 'replace', p0[:2], seat, z_seat, k, p0[2], z_seat + hover)
    X = keep_above(X, [(seat, 2 * lid_r + 0.005, z_seat + SKIRT_H, 0.0015)])
    ok, worst = follow_object(r, held, s_, X, video_seconds(sk, sk['frames_events']['re_pick'],
                                                            sk['frames_events']['over_pot']))
    v = sk['final_descent_speed_mps'] * k
    lower(r, held, np.r_[seat, z_seat + 0.0005], speed=v)
    r.log('lid_down', worst_ik_mm=round(worst * 1000, 1), descent_speed=round(v, 4))
    r.hold(0.3)
    let_go(r, held, settle=0.5)
    return None
