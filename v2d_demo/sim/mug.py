"""Held-out task 'mug', defined after action library v2 was frozen (so101-viz c5f8179) to test whether the library
generalises: put the mug into the basket, standing, with its handle pointing +x.

The scene and the scoring are those of the original pick-and-place task (sim/pick_place.py and sim/scene.py:
a mug with a handle, radius 19-26 mm, height 55-70 mm, 20-80 g, friction 0.5-1.1, 12-21 cm from the base at an
azimuth of -40 to +20 deg, any handle direction; a basket with a 12 x 12 cm inside and 3 cm walls; the camera's
calibration error), with one condition added: the handle must point within HANDLE_TOL_DEG of +x at the end (the
original task's controller already turned it so, median 1.1 deg, and reported the error without requiring it).

From public episode 11 (Cup_Stack, a cup put into another cup; demo_ep11.json): the video numbers in skill_mug.json.
Only finish() reads the simulator's state, after the program has returned.
"""
import numpy as np

from .pick_place import sample_scene as _sample_scene
from .pick_place import wrap
from .scene import build as _build

HANDLE_TOL_DEG = 20.0
TILT_MAX_DEG = 20.0
FAILURES = ('perception', 'unreachable', 'grasp_miss', 'dropped', 'outside_basket', 'tipped', 'handle')
METRICS = ('place_err_mm', 'handle_err_deg', 'tilt_deg', 'sim_time_s')


def sample_scene(rng, cal_err=None):
    return _sample_scene(rng, conveyor=False, cal_err=cal_err)


def build(s):
    return _build(s)[0]


def finish(rb, d, tr, cup_id, s, log, result, recorder):
    """Success: the mug's bottom centre inside the basket's inside (and below 3 cm), tilted under 20 deg, handle
    within 20 deg of +x. Failure labels: a label the program returned is kept; else dropped (not over the basket at
    all), outside_basket (over it but not inside, e.g. on a wall), tipped, handle."""
    p, R = tr(cup_id)
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    bx, by = s.basket_xy
    ix, iy = s.basket_inner
    inside = abs(p[0] - bx) < ix / 2 and abs(p[1] - by) < iy / 2 and p[2] < 0.03
    handle_err = float(np.degrees(abs(wrap(float(np.arctan2(R[1, 0], R[0, 0]))))))
    result.update(cup_final=p.round(4).tolist(), tilt_deg=round(tilt, 1), handle_err_deg=round(handle_err, 1),
                  place_err_mm=round(float(np.linalg.norm(p[:2] - np.array([bx, by])) * 1000), 1),
                  sim_time_s=round(rb.t, 2))
    if result['failure'] is None:
        if not inside:
            result['failure'] = 'dropped' if not (abs(p[0] - bx) < ix and abs(p[1] - by) < iy) else 'outside_basket'
        elif tilt > TILT_MAX_DEG:
            result['failure'] = 'tipped'
        elif handle_err > HANDLE_TOL_DEG:
            result['failure'] = 'handle'
        else:
            result['success'] = True
    result['log'] = log
    if recorder:
        recorder.end(result)
    return result
