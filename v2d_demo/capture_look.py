#!/usr/bin/env python3
"""Save the robot camera's first look of one slot-assembly trial (depth image and the points above the table) for the
'depth-only perception' panel of the short video (make_promo.py). Diagnostic only; the trial runs unchanged.

Usage: MUJOCO_GL=egl python capture_look.py --seed 17000 --out look_slot.npz
"""
import argparse

import numpy as np

from sim import perception, slot, tasks_common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=17000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cap = {'renders': [], 'looks': []}
    render, look = perception.Camera.render, tasks_common.look

    def render_(self, *x, **k):
        out = render(self, *x, **k)
        cap['renders'].append(out)
        return out

    def look_(*x, **k):
        out = look(*x, **k)
        cap['looks'].append(out[1])
        return out
    perception.Camera.render = render_
    tasks_common.look = look_
    if hasattr(slot, 'look'):
        slot.look = look_
    r = slot.run_slot_trial(a.seed)
    rgb, depth = cap['renders'][0]
    np.savez_compressed(a.out, rgb=rgb, depth=depth, P=cap['looks'][0])
    print(a.out, 'success' if (r.get('success') if isinstance(r, dict) else r) else 'failure', len(cap['looks'][0]),
          'points')


if __name__ == '__main__':
    main()
