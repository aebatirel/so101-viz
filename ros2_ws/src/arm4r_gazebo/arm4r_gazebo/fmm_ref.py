#!/usr/bin/env python3
"""Dump a scikit-fmm travel-time solve for the Rust FMM wrapper to compare.

Reproduces the exact input `plan_offline.plan_reference` gives skfmm::

    phi  = distance-to-goal - SEED_R, masked where the grid is not free
    speed = 1
    dx   = RES
    order = 2

and writes `phi`, `mask`, `expected_u` (inf -> null) plus shape/res so
``arm4r_solver fmm --ref <file>`` can recompute it with the vendored FMM.

    python3 -m arm4r_gazebo.fmm_ref --scenario easy --out output/fmm_ref_easy.json
"""

import argparse
import json
import os

import numpy as np
import skfmm

from .plan_offline import generate_scene, scene_occupancy, SDFGrid, RES, M_SAFE, SEED_R, BOX
from .paths import default_data_dir


def build(difficulty, seed):
    scene = generate_scene(seed, difficulty)
    SDF = SDFGrid(scene_occupancy(scene), box=scene.get('box', BOX))
    free = SDF.sdf > M_SAFE
    goal = scene['goal']
    X, Y, Z = SDF.XYZ
    d_g = np.sqrt((X - goal[0]) ** 2 + (Y - goal[1]) ** 2 + (Z - goal[2]) ** 2)
    phi0 = d_g - SEED_R
    U_ma = skfmm.travel_time(np.ma.MaskedArray(phi0, mask=~free),
                             np.ones(X.shape), dx=RES)
    U = np.where(free, np.ma.filled(U_ma, np.inf), np.inf)
    return dict(
        shape=list(U.shape), res=RES, order=2,
        phi=[float(v) for v in np.asarray(phi0, float).ravel(order='C')],
        mask=[int(v) for v in (~free).astype(int).ravel(order='C')],
        expected_u=[None if not np.isfinite(v) else float(v) for v in U.ravel(order='C')],
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenario', default='easy', choices=['easy', 'medium', 'hard'])
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    seed = a.seed if a.seed is not None else {'easy': 11, 'medium': 22, 'hard': 33}[a.scenario]
    data = build(a.scenario, seed)
    out = a.out or os.path.join(default_data_dir(), f'fmm_ref_{a.scenario}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(data, f)
    nfinite = sum(1 for v in data['expected_u'] if v is not None)
    print(f'wrote {out}: shape={data["shape"]} cells={len(data["phi"])} finite={nfinite}')


if __name__ == '__main__':
    main()
