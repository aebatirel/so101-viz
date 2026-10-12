#!/usr/bin/env python3
"""Dump the DS reference (`plan_offline.plan_reference`) for the Rust port.

Writes the scenario obstacles/start/goal and the ready-made `x_ref`/`phi_ref`
so ``arm4r_solver plan --model <model.json> --ref <plan_ref.json>`` can rebuild
it (FMM is exact via the vendored scikit-fmm core) and diff the rollout.

    python3 -m arm4r_gazebo.plan_ref --scenario easy --out output/plan_ref_easy.json
"""

import argparse
import json
import os

import numpy as np

from .plan_offline import (generate_scene, plan_reference, plan_reference_multi,
                           ik, DT_REF, K_MODES, K_BASE)
from .paths import default_data_dir


def build(difficulty, seed):
    scene = generate_scene(seed, difficulty)
    ref = plan_reference_multi(scene) if scene.get('targets') else plan_reference(scene)
    x_ref, phi_ref = ref['x_ref'], ref['phi_ref']

    # Optimiser start point (`A_ik` from the DST of the IK ramp), for the bench.
    from scipy.fft import dst
    tau_f = (len(x_ref) - 1) * DT_REF
    t_ref = np.arange(len(x_ref)) * DT_REF

    def ref_at(tau):
        return np.stack([np.interp(tau, t_ref, x_ref[:, k]) for k in range(3)], -1)

    n_d = 240
    s_d = np.arange(1, n_d + 1) / (n_d + 1)
    p_d = ref_at(s_d * tau_f)
    f_d = np.interp(s_d * tau_f, t_ref, phi_ref)
    q_ik_d = np.array([ik(p, f) for p, f in zip(p_d, f_d)])
    q_start = ik(scene['start'], phi_ref[0])
    q_goal = ik(x_ref[-1], phi_ref[-1])
    ramp = q_start + np.outer(s_d, q_goal - q_start)
    A_ik = (dst(q_ik_d - ramp, type=1, axis=0) / (n_d + 1))[:K_MODES].T
    Kp = K_BASE + 1
    x0 = np.concatenate([np.column_stack([A_ik, np.zeros(4)]).ravel(), np.zeros(3 * Kp)])

    return dict(
        difficulty=difficulty, seed=seed,
        obstacles=[[float(c[0]), float(c[1]), float(c[2]), float(r)] for c, r in scene['obstacles']],
        walls=[[float(v) for v in w] for w in (scene.get('walls') or [])],
        targets=[[float(v) for v in t] for t in (scene.get('targets') or [])],
        cfg={k: float(v) for k, v in (scene.get('cfg') or {}).items()},
        start=[float(v) for v in scene['start']],
        goal=[float(v) for v in scene['goal']],
        x_ref=[[float(v) for v in p] for p in x_ref],
        phi_ref=[float(v) for v in phi_ref],
        x0=[float(v) for v in x0],
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenario', default='easy',
                    choices=['easy', 'medium', 'hard', 'shelf_easy', 'shelf_medium', 'shelf_hard'])
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    seed = a.seed if a.seed is not None else {
        'easy': 11, 'medium': 22, 'hard': 33,
        'shelf_easy': 101, 'shelf_medium': 102, 'shelf_hard': 103}[a.scenario]
    data = build(a.scenario, seed)
    out = a.out or os.path.join(default_data_dir(), f'plan_ref_{a.scenario}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(data, f)
    print(f'wrote {out}: {len(data["x_ref"])} ref pts, goal={data["goal"]}')


if __name__ == '__main__':
    main()
