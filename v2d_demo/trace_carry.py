"""Diagnostics for the carry comparison: re-runs trials and records the cup's true path in the simulator.

The tracer only reads the simulator state and stores it; nothing it records is passed to the controller, which
sees only the camera image and the joint encoders, as in every other run. The trials are deterministic, so a
traced trial is the same trial as the one with that seed in results/carry_* (checked: the outcome must match).

Usage: python trace_carry.py [--n 20] [--seed0 8000] [--seeds 8041,8046] [--configs planner,learned]
                             [--out carry_traces] [--workers 4]
Writes results/<out>/<config>.jsonl, one line per seed: outcome, events and the cup path every 0.05 s.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from sim.pick_place import BASKET_XY, load_demo, run_trial

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {   # name: (carry mode, demonstration file)
    'planner': ('planner', None),
    'learned': ('learned', None),
    'copy': ('copy', None),
    'learned_edit_straight': ('learned', 'demos_edited/demo_edit_straight.json'),
    'learned_edit_fast_lower': ('learned', 'demos_edited/demo_edit_fast_lower.json'),
}


class TruthTracer:
    """Recorder interface (begin / camera_frame / hook / end) that stores the cup body's position."""
    def __init__(self, every=0.05):
        self.every, self.pts = every, []

    def begin(self, m, d, rb):
        self.d, self.cup, self.next_t = d, m.body('cup').id, 0.0

    def camera_frame(self, *a):
        pass

    def hook(self, rb):
        if rb.t + 1e-9 >= self.next_t:
            self.next_t += self.every
            self.pts.append([round(rb.t, 3)] + self.d.xpos[self.cup].round(4).tolist())

    def end(self, result):
        pass


def one(args):
    name, seed = args
    carry, demo_path = CONFIGS[name]
    tr = TruthTracer()
    demo = load_demo(os.path.join(HERE, demo_path)) if demo_path else None
    r = run_trial(seed, demo=demo, recorder=tr, carry=carry)
    ev = [{k: v for k, v in e.items() if k in ('t', 'ev', 'mode', 'attempt')} for e in r['log']['events']]
    return dict(config=name, seed=seed, success=r['success'], failure=r['failure'],
                place_err_mm=r.get('place_err_mm'), sim_time_s=r['sim_time_s'], basket_xy=list(BASKET_XY),
                events=ev, trace=tr.pts)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed0', type=int, default=8000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', default='', help='explicit seeds, instead of --seed0 / --n')
    ap.add_argument('--configs', default=','.join(CONFIGS))
    ap.add_argument('--out', default='carry_traces')
    a = ap.parse_args()
    out = os.path.join(HERE, 'results', a.out)
    os.makedirs(out, exist_ok=True)
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else [a.seed0 + i for i in range(a.n)]
    jobs = [(c, sd) for c in a.configs.split(',') for sd in seeds]
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs)
    for c in a.configs.split(','):
        with open(os.path.join(out, c + '.jsonl'), 'w') as f:
            for r in res:
                if r['config'] == c:
                    f.write(json.dumps(r) + '\n')
        ok = sum(r['success'] for r in res if r['config'] == c)
        print(c, ok, '/', len(seeds))
