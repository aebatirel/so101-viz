"""Attribution check for the one intended difference between programs/slot.py and sim/slot.py.

sim/slot.py's second look selects board B's points within 0.6 x the TRUE board length (s.L, from the scene: a
ground-truth leak). programs/slot.py uses B's measured length. This script runs programs/slot.py with that one window
put back to the true length, in a copy of the module loaded under the same name. If every seed's result and log then
equals the original's, the leak fix accounts for all the differences between the two. Diagnostic only: it reads
ground truth on purpose and is not a way to run the task.

    cd v2d_demo && MUJOCO_GL=egl python results/library/leak_check.py --n 100 --seed0 17000 --workers 4 \
        --out results/library/leak_check_slot_17000
"""
import argparse
import importlib.util
import json
import os
import sys
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
OLD, NEW = "reach = 0.6 * B['length'] if", "reach = 0.6 * TRUE_L if"   # with window='length'
# (written for a81d425, where the line read: np.abs(wA) < 0.6 * B['length'])


def patched_slot():
    src = open(os.path.join(ROOT, 'programs', 'slot.py')).read()
    assert src.count(OLD) == 1
    spec = importlib.util.spec_from_loader('programs.slot', loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(ROOT, 'programs', 'slot.py')
    exec(compile(src.replace(OLD, NEW), mod.__file__, 'exec'), mod.__dict__)
    sys.modules['programs.slot'] = mod
    return mod


def one(seed):
    import numpy as np
    import programs                                    # noqa: F401  (package first, then the patched module)
    mod = sys.modules.get('programs.slot') or patched_slot()
    from sim.slot import sample_scene
    from programs.harness import run_trial
    mod.TRUE_L = sample_scene(np.random.default_rng(seed), None).L   # same draw as the harness makes next
    r = run_trial('slot', seed, window='length')
    r['seed'] = seed
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed0', type=int, default=17000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as pool, open(os.path.join(a.out, 'trials.jsonl'), 'w') as f:
        for r in pool.imap(one, range(a.seed0, a.seed0 + a.n)):
            f.write(json.dumps(r, default=float) + '\n')
            f.flush()
            print(r['seed'], 'OK' if r['success'] else r['failure'], flush=True)
