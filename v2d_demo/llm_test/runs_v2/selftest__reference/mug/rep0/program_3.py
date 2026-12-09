"""Mug into the basket, handle towards +x: the held-out task (sim/mug.py), written after library v2 was frozen
(so101-viz c5f8179) and using it unchanged. What is task-specific here: telling the mug from the basket, finding
the handle's direction (rim points outside the mug), grasping across the mug square to the handle, turning the
mug while carrying it, and placing it off the basket's centre so the mug and its handle together clear the walls.

From the video (skill_mug.json, a person putting a cup into another cup): the grasp height (high, at the rim),
the clearance over the container's rim (in cup heights), the speed of the last descent (scaled by the cup size)
and the wait before letting go.
"""
import numpy as np

from actions2 import *

ROI = (-0.10, 0.40, -0.30, 0.30)    # the basket reaches past WORKSPACE
FLOOR = 0.004                      # height of the basket's floor (the task description)
WALL_H = 0.03                      # basket wall height
HANDLE_OUT = 0.006                 # handle points lie at least this far outside the mug's rim
Z_CUT = 0.10                       # keep points below this: the arm above the basket would join it into one object


def find_mug_and_basket(r, P):
    """The basket: the biggest object, low (top under 4.5 cm). The mug: the largest other object; its rim (a
    circle), its handle's direction and reach (points outside the rim), and the basket's centre (the middle of its
    walls' top band)."""
    objs = objects(P[P[:, 2] < Z_CUT])
    baskets = [o for o in objs if o['top'] < 0.045 and o['length'] > 0.09]
    if not baskets:
        return None, 'no basket'
    basket = max(baskets, key=lambda o: o['length'] * o['width'])
    mugs = [o for o in objs if o is not basket and 0.04 < o['top'] < 0.085]
    if not mugs:
        return None, 'no mug'
    mug = max(mugs, key=lambda o: o['n'])
    rim = fit_rim(mug['P'], r.rng, (0.015, 0.03))
    if rim is None:
        return None, 'no rim'
    v = mug['P'][:, :2] - rim['center']
    d = np.linalg.norm(v, axis=1)
    out = d > rim['outer'] + HANDLE_OUT
    if out.sum() < 15:
        return None, 'no handle'
    u = (v[out] / d[out, None]).sum(0)
    band = basket['P'][basket['P'][:, 2] > basket['top'] - 0.006]
    lo, hi = np.percentile(band[:, :2], 2, axis=0), np.percentile(band[:, :2], 98, axis=0)
    return dict(c=rim['center'], R=rim['outer'], H=rim['height'], handle_az=float(np.arctan2(u[1], u[0])),
                handle_reach=float(np.percentile(d[out], 95) - rim['outer']), n_handle=int(out.sum()),
                basket=(lo + hi) / 2, basket_top=basket['top']), None


def run(r, sk, max_retries=2):
    k = None
    with step(r, 'look') as s:
        rgb, P = r.look(ROI)
        m, why = find_mug_and_basket(r, P)
        if m is None:
            r.show(rgb, texts=[why])
            return s.fail('perception', why=why)
        k = m['H'] / sk['cup_height_m']                                  # robot / video size ratio
        r.log('detect', mug=m['c'], mug_r=m['R'], mug_h=m['H'], handle_deg=round(np.degrees(m['handle_az']), 1),
              handle_reach_mm=round(m['handle_reach'] * 1000, 1), n_handle=m['n_handle'], basket=m['basket'])
        r.show(rgb, polys=[(circle_pts(m['c'], m['R'], m['H']), (0, 255, 0), True),
                           (np.c_[[m['c'], m['c'] + 0.05 * np.r_[np.cos(m['handle_az']), np.sin(m['handle_az'])]],
                                  [m['H']] * 2], (0, 0, 255), False)],
               texts=[f"mug d={200 * m['R']:.1f} cm, handle {np.degrees(m['handle_az']):.0f} deg"])

    # where the mug goes: off the basket's centre by half the handle's reach, so mug + handle sit in the middle
    target = m['basket'] - np.array([1.0, 0.0]) * (m['handle_reach'] / 2)
    clear_z = WALL_H + sk['lift_clearance_over_container_rim_over_H'] * m['H']   # mug bottom over the walls
    state = dict(m=m)

    def find(attempt):
        mm = state['m']
        if attempt > 0:                                                    # look again after a miss
            mm, why = find_mug_and_basket(r, r.look(ROI)[1])
            if mm is None:
                return 'perception'
            state['m'] = mm
        turn = wrap(0.0 - mm['handle_az'])                                 # the handle ends at +x
        az = [mm['handle_az'] + side * np.pi / 2 + np.radians(o) for side in ((1, -1) if attempt % 2 == 0 else (-1, 1))
              for o in (0, 20, -20, 40, -40)]                              # jaws square to the handle
        z = mm['H'] - PAD_HALF_H + 0.003 if sk['grasp_height_on_cup_over_H'] > 0.6 else None   # high, as the person
        plan = plan_grasp(r, mm['c'], 2 * mm['R'], mm['H'], z=z, ref=np.r_[mm['c'], 0.0], az=az,
                          later=[pose(np.r_[target, clear_z], turn), pose(np.r_[target, FLOOR + 0.002], turn)],
                          first_ok=False)
        plan.info.update(turn=turn)
        return plan

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=max_retries, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'carry and place') as s:
        turn = held.plan.info['turn']
        carry(r, held, np.r_[target, clear_z], turn=turn, clear=[(m['basket'], 0.095, m['basket_top'])])
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        lower(r, held, np.r_[target, FLOOR + 0.002], speed=sk['descent_speed_mps_last_5cm'] * k)
        r.hold(sk['phases_s']['release_wait'] * TIME_SCALE)
        let_go(r, held)

    with step(r, 'check'):                                                 # for the log: the mug seen in the basket
        rgb, P = r.look(ROI)
        mm, why = find_mug_and_basket(r, P)
        if mm is not None:
            r.log('check', mug=mm['c'], handle_deg=round(np.degrees(mm['handle_az']), 1),
                  off_target_mm=round(float(np.linalg.norm(mm['c'] - target)) * 1000, 1))
    return None
