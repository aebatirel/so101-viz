"""Edited copies of the real demonstration, to test that the robot's motion follows the demonstration.

These are synthetic: the cup path extracted from the ep11 video is edited in one respect each, everything else
(file format, events, cup and container sizes) is kept. The robot code is not changed between demonstrations.

  demo_edit_straight.json   the cup rises straight up to the same peak, moves across at the top, then goes straight
                            down (the real video moves across while rising: peak at 57 % of the way)
  demo_edit_fast_lower.json the same path, but the lowering after the peak takes a third of the time

Usage: python make_edited_demos.py  (writes into demos_edited/)
"""
import copy
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def min_jerk(u):
    u = np.clip(u, 0, 1)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def straight(demo):
    d = copy.deepcopy(demo)
    P = d['path_task_frame_over_H']
    cup = np.array(P['cup'])
    cont = np.array(P['container'])
    ev = d['events_frame']
    i0, ipk, i1 = ev['grasp'] - 1, ev['peak'], ev['set_down']
    rest = cup[max(0, i0 - 4):i0 + 1].mean(0)
    end = cup[i1]
    peak_z = cup[i0:i1 + 1, 2].max()
    n_up, n_tot = ipk - i0, i1 - i0
    n_across = int(round(0.35 * (n_tot - n_up)))
    new = cup.copy()
    for k in range(i0, i1 + 1):
        j = k - i0
        if j <= n_up:                                    # straight up, same height profile as the video
            xy, z = rest[:2], rest[2] + (cup[k, 2] - rest[2]) * (peak_z - rest[2]) / (cup[ipk, 2] - rest[2])
        elif j <= n_up + n_across:                       # across at the top
            u = min_jerk((j - n_up) / n_across)
            xy, z = rest[:2] + u * (end[:2] - rest[:2]), peak_z
        else:                                            # straight down
            u = min_jerk((j - n_up - n_across) / (n_tot - n_up - n_across))
            xy, z = end[:2], peak_z + u * (end[2] - peak_z)
        new[k] = np.r_[xy, z]
    new[i1 + 1:] = cup[i1 + 1:] - cup[i1] + new[i1]
    P['cup'] = np.round(new, 4).tolist()
    d['source'] += ' -- EDITED (synthetic): straight up, across at the top, straight down'
    d['notes'] = ['SYNTHETIC EDIT of the real demonstration, for a test; see make_edited_demos.py.'] + d['notes']
    return d


def fast_lower(demo, factor=3.0):
    d = copy.deepcopy(demo)
    P = d['path_task_frame_over_H']
    cup, hand = np.array(P['cup']), np.array(P['hand'])
    ev = dict(d['events_frame'])
    ipk, i1 = ev['peak'], ev['set_down']
    n_new = int(round((i1 - ipk) / factor))
    src = np.r_[np.arange(ipk), ipk + np.arange(n_new + 1) * (i1 - ipk) / n_new, np.arange(i1 + 1, len(cup))]
    res = lambda A: np.stack([np.interp(src, np.arange(len(A)), A[:, k]) for k in range(A.shape[1])], 1)
    P['cup'], P['hand'] = np.round(res(cup), 4).tolist(), np.round(res(hand), 4).tolist()
    P['t'] = np.round(np.arange(len(src)) / d['fps'], 3).tolist()
    shift = (i1 - ipk) - n_new
    for k in ev:
        if ev[k] >= i1:
            ev[k] -= shift
    d['events_frame'] = ev
    d['events_s'] = {k: round(v / d['fps'], 2) for k, v in ev.items()}
    d['frames'] = len(src)
    d['phases_s']['lower'] = round(d['phases_s']['lower'] / factor, 2)
    d['source'] += ' -- EDITED (synthetic): lowering %.0fx faster' % factor
    d['notes'] = ['SYNTHETIC EDIT of the real demonstration, for a test; see make_edited_demos.py.'] + d['notes']
    return d


if __name__ == '__main__':
    demo = json.load(open(os.path.join(HERE, 'demo_ep11.json')))
    out = os.path.join(HERE, 'demos_edited')
    os.makedirs(out, exist_ok=True)
    for name, d in (('demo_edit_straight.json', straight(demo)), ('demo_edit_fast_lower.json', fast_lower(demo))):
        json.dump(d, open(os.path.join(out, name), 'w'), indent=1)
        print('wrote', name)
