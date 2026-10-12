#!/usr/bin/env python3
"""Render the Gazebo run as GIFs comparable one-to-one with the Python GIFs.

Reads the plan (`trajectory_<scenario>.npz`) and the state logged during a
Gazebo run (`gazebo_run_<scenario>.csv`, written by trajectory_controller when
``record:=true``) and draws ``gazebo_<scenario>_{top,3d}.gif`` using the *same*
renderer (``render_animation``) as the Python simulation GIFs, with the planned
trajectory marked.

Called automatically at the end of a run by ``trajectory_controller`` (via
``render_run``) and also available directly:

    ros2 run arm4r_gazebo gazebo_gif --scenario easy
"""

import argparse
import os

import numpy as np

from . import arm_model as AM
from .paths import scenario_file, default_data_dir
from .plan_offline import render_animation, GIF_FPS

CSV_COLUMNS = ['t', 'plan_t', 'bx', 'by', 'bpsi', 'q1', 'q2', 'q3', 'q4']


def load_run_csv(path):
    arr = np.loadtxt(path, delimiter=',', skiprows=1)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.size == 0:
        raise RuntimeError(f'{path}: no recorded samples (was the plan reached?)')
    if arr.shape[1] < len(CSV_COLUMNS):
        raise RuntimeError(f'{path}: expected {len(CSV_COLUMNS)} columns, got {arr.shape[1]}')
    return dict(zip(CSV_COLUMNS, arr.T))


def build_traces(npz, run):
    """Measured traces (world frame) from the recorded run + the plan."""
    Q = np.column_stack([run['q1'], run['q2'], run['q3'], run['q4']])
    psi = run['bpsi']
    p_b = np.column_stack([run['bx'], run['by'], np.zeros_like(run['bx'])])
    p_kin = np.array([AM.tcp_pos(q, AM.ARM) for q in Q])
    tcp = AM.to_world(p_kin, p_b, AM.Rz_batch(psi))

    T_real = npz['T_real']
    tcp_w = npz['tcp_w']
    T_end = float(T_real[-1])
    plan_t = np.clip(run['plan_t'], 0.0, T_end)
    target = np.column_stack([np.interp(plan_t, T_real, tcp_w[:, c]) for c in range(3)])
    err = np.linalg.norm(tcp - target, axis=1) * 1e3
    return Q, p_b, psi, tcp, target, err


def render_run(scenario, data_dir=None, out_dir=None, run_csv=None, fps=GIF_FPS, n_frames=140):
    """Render ``gazebo_<scenario>_{top,3d}.gif`` from the recorded run."""
    data_dir = data_dir or default_data_dir()
    npz_path = scenario_file(scenario, data_dir)
    csv_path = run_csv or os.path.join(data_dir, f'gazebo_run_{scenario}.csv')
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f'plan not found: {npz_path}')
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f'run log not found: {csv_path} '
                                f'(run the sim with record:=true)')

    npz = np.load(npz_path)
    run = load_run_csv(csv_path)
    q, p_b, psi, tcp, target, err = build_traces(npz, run)
    if len(q) < 2:
        raise RuntimeError(f'{csv_path}: not enough recorded samples ({len(q)})')

    obstacles = list(zip(npz['obs_centers'], npz['obs_radii']))
    walls = list(npz['obs_walls']) if 'obs_walls' in npz else None
    box = None
    if 'box' in npz and npz['box'].size == 6:
        b = npz['box']
        box = dict(x=(float(b[0]), float(b[1])), y=(float(b[2]), float(b[3])),
                   z=(float(b[4]), float(b[5])))
    seed = int(npz['meta'][0]) if 'meta' in npz else 0
    occ2d = occ_meta = None
    if 'occ2d' in npz and 'occ_meta' in npz:
        m = npz['occ_meta']
        occ2d = npz['occ2d'].astype(bool)
        occ_meta = dict(res=float(m[0]), x0=float(m[1]), y1=float(m[2]),
                        nrows=int(m[3]), ncols=int(m[4]))
    out_dir = out_dir or data_dir
    print(f'gazebo_gif: {len(q)} samples, TCP err max {err.max():.1f} mm '
          f'(mean {err.mean():.1f})')
    # Same time grid as the Python GIF: 0 -> T_end at fps.
    render_animation('gazebo', scenario, seed, obstacles, npz['start'], npz['goal'],
                     npz['x_ref'], q, p_b, psi, run['t'], tcp, target, err,
                     out_dir, fps=fps, duration=float(npz['T_real'][-1]),
                     walls=walls, box=box, occ2d=occ2d, occ_meta=occ_meta)
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default='easy',
                    choices=['easy', 'medium', 'hard', 'shelf_easy', 'shelf_medium', 'shelf_hard',
                             'house'])
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--run-csv', default=None, help='default: <data>/gazebo_run_<scenario>.csv')
    ap.add_argument('--out', default=None)
    ap.add_argument('--fps', type=int, default=GIF_FPS)
    ap.add_argument('--n-frames', type=int, default=140)
    a = ap.parse_args(argv)
    try:
        render_run(a.scenario, data_dir=a.data_dir, out_dir=a.out,
                   run_csv=a.run_csv, fps=a.fps, n_frames=a.n_frames)
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main()
