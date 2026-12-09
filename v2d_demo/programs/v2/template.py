"""The template program of actions2/API_v2.md (extracted by a test; kept in step with the doc)."""
import numpy as np
from actions2 import *


def run(r, sk, max_retries=2):
    with step(r, 'look') as s:
        rgb, P = r.look()
        objs = objects(P)
        if len(objs) < 2:
            return s.fail('perception', n_objects=len(objs))
        part, goal = objs[0], objs[1]                  # the task's decision: which object is which
        r.log('detect', part=part['center'], part_top=part['top'], goal=goal['center'], goal_top=goal['top'])
    target = np.r_[goal['center'], goal['top']]        # where the part's reference point (its underside) goes

    def find(attempt):                                 # look (again on a retry) and plan
        o = part
        if attempt > 0:
            o = nearest(objects(r.look()[1]), part['center'], 0.03)
            if o is None:
                return 'perception'
        return plan_grasp(r, o['center'], o['width'], o['top'],
                          later=[pose(target + [0, 0, 0.02]), pose(target)], flip=attempt % 2 == 1)

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=max_retries, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        carry(r, held, target + [0, 0, 0.02], clear=[(goal['center'], 0.05, goal['top'])])
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        lower(r, held, target + [0, 0, 0.001], speed=0.02)
        let_go(r, held)

    with step(r, 'check') as s:
        placed = check_placed(objects(r.look()[1]), goal['center'], r=r)
        if not placed['ok']:
            return s.fail('not_placed', **placed)
    return None
