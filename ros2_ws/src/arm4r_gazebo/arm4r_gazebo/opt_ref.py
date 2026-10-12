#!/usr/bin/env python3
"""Dump a reference objective / structured-gradient / optimiser run for the Rust
optimiser port to compare against.

For a scenario this computes the DS reference + SDF, builds the Fourier
trajectory context (arm and base both have a smoothstep "settle" column), runs
scipy L-BFGS-B, and writes everything the Rust ``arm4r_solver opt|min|solve``
commands need: the objective/gradient at a fixed perturbed vector, the start
``x0``, the scipy optimum ``sol_x`` and the assembled plan.

    python3 -m arm4r_gazebo.opt_ref --scenario easy --out output/opt_ref_easy.json
    arm4r_solver opt --model output/model.json --ref output/opt_ref_easy.json

Run inside the dev container with ``PYTHONPATH`` set to the directory that
contains the ``arm4r_gazebo`` package (i.e. ``ros2_ws/src/arm4r_gazebo``).
"""

import argparse
import json
import os

import numpy as np

from .plan_offline import (
    generate_scene, plan_reference, plan_reference_multi, potentials, ik,
    base_basis, base_eval,
    DT_REF, N_SAMP, K_MODES, K_BASE, MU_SMOOTH_ARM, MU_SMOOTH_BASE, MU_AMP_BASE,
    MAXITER, A_BOUND_ARM, A_BOUND_BASE_T, A_BOUND_BASE_YAW, OFF_MAX, YAW_MAX,
)
from .paths import default_data_dir

trapezoid = getattr(np, 'trapezoid', None) or np.trapz


def build(difficulty, seed, n_d=240):
    scene = generate_scene(seed, difficulty)
    ref = plan_reference_multi(scene) if scene.get('targets') else plan_reference(scene)
    x_ref, phi_ref, SDF = ref['x_ref'], ref['phi_ref'], ref['SDF']
    cfg = scene.get('cfg', {})
    TAU_F = (len(x_ref) - 1) * DT_REF
    t_ref = np.arange(len(x_ref)) * DT_REF

    def ref_at(tau):
        p = np.stack([np.interp(tau, t_ref, x_ref[:, k]) for k in range(3)], -1)
        return p, np.interp(tau, t_ref, phi_ref)

    Km = K_MODES + 1
    Kp = K_BASE + 1
    s_grid = np.linspace(0, 1, N_SAMP)
    tau_s = s_grid * TAU_F
    wt = np.full(N_SAMP, tau_s[1] - tau_s[0])
    wt[[0, -1]] *= 0.5
    modes = np.arange(1, K_MODES + 1)
    bmodes = np.arange(1, K_BASE + 1)
    sig = s_grid ** 2 * (3 - 2 * s_grid)
    B_arm = np.column_stack([np.sin(np.pi * np.outer(s_grid, modes)), sig])
    Bb, dBb, ddBb = base_basis(tau_s, TAU_F)
    wk_arm = np.concatenate([(modes * np.pi / TAU_F) ** 4, [0.0]])
    wk_base = np.concatenate([(bmodes * np.pi / TAU_F) ** 4, [0.0]])
    ref_p_s, ref_phi_s = ref_at(tau_s)
    q_start = ik(scene['start'], phi_ref[0])
    q_goal = ik(x_ref[-1], phi_ref[-1])
    ramp = lambda s: q_start + np.outer(s, q_goal - q_start)

    s_d = np.arange(1, n_d + 1) / (n_d + 1)
    p_d, f_d = ref_at(s_d * TAU_F)
    q_ik_d = np.array([ik(p, f) for p, f in zip(p_d, f_d)])
    from scipy.fft import dst
    A_ik = (dst(q_ik_d - ramp(s_d), type=1, axis=0) / (n_d + 1))[:K_MODES].T
    A_ik_ext = np.column_stack([A_ik, np.zeros(4)])

    def unpack(x):
        return x[:4 * Km].reshape(4, Km), x[4 * Km:].reshape(3, Kp)

    def pen(A, Ab):
        return (MU_SMOOTH_ARM * np.sum(wk_arm[None] * A ** 2),
                MU_SMOOTH_BASE * np.sum(wk_base[None] * Ab ** 2),
                MU_AMP_BASE * np.sum(Ab ** 2))

    def eval_terms(A, Ab):
        Q = ramp(s_grid) + B_arm @ A.T
        off = np.stack([Bb @ Ab[0], Bb @ Ab[1], np.zeros(N_SAMP)], -1)
        psi = Bb @ Ab[2]
        acc = np.stack([ddBb @ Ab[0], ddBb @ Ab[1], np.zeros(N_SAMP)], -1)
        return potentials(Q, ref_p_s, ref_phi_s, off, psi, acc, SDF, scene=scene, cfg=cfg)

    def objective(x):
        A, Ab = unpack(x)
        T = eval_terms(A, Ab)
        J_act = trapezoid(T['V'] * T['rho'], tau_s)
        pa, pb, pc = pen(A, Ab)
        return float(J_act + pa + pb + pc)

    def value_and_grad(x, h=1e-6):
        A, Ab = unpack(x)
        Q = ramp(s_grid) + B_arm @ A.T
        bv = np.stack([Bb @ Ab[0], Bb @ Ab[1], Bb @ Ab[2], ddBb @ Ab[0], ddBb @ Ab[1]], 1)
        Qs, Bs = [Q], [bv]
        for j in range(4):
            Qj = Q.copy()
            Qj[:, j] += h
            Qs.append(Qj)
            Bs.append(bv)
        for r in range(5):
            Br = bv.copy()
            Br[:, r] += h
            Qs.append(Q)
            Bs.append(Br)
        Qa, Ba = np.concatenate(Qs), np.concatenate(Bs)
        z = np.zeros(len(Qa))
        T = potentials(Qa, np.tile(ref_p_s, (10, 1)), np.tile(ref_phi_s, 10),
                       np.stack([Ba[:, 0], Ba[:, 1], z], -1), Ba[:, 2],
                       np.stack([Ba[:, 3], Ba[:, 4], z], -1), SDF, scene=scene, cfg=cfg)
        I = (T['V'] * T['rho']).reshape(10, N_SAMP)
        dI = (I[1:] - I[0]) / h
        gA = (dI[:4] * wt) @ B_arm + 2 * MU_SMOOTH_ARM * wk_arm[None] * A
        gb = np.zeros((3, Kp))
        gb[0] = (dI[4] * wt) @ Bb + (dI[7] * wt) @ ddBb
        gb[1] = (dI[5] * wt) @ Bb + (dI[8] * wt) @ ddBb
        gb[2] = (dI[6] * wt) @ Bb
        gb += 2 * (MU_SMOOTH_BASE * wk_base[None] + MU_AMP_BASE) * Ab
        pa, pb, pc = pen(A, Ab)
        return float(wt @ I[0] + pa + pb + pc), np.concatenate([gA.ravel(), gb.ravel()])

    x0 = np.concatenate([A_ik_ext.ravel(), np.zeros(3 * Kp)])
    x_test = x0 + 0.01 * np.random.default_rng(0).standard_normal(x0.size)
    J = objective(x_test)
    _, g = value_and_grad(x_test)

    from scipy.optimize import minimize
    bt = cfg.get('a_bound_base_t', A_BOUND_BASE_T)
    byaw = cfg.get('a_bound_base_yaw', A_BOUND_BASE_YAW)
    off_max = cfg.get('off_max', OFF_MAX)
    yaw_max = cfg.get('yaw_max', YAW_MAX)
    base_bounds = ([(-bt, bt)] * K_BASE + [(-off_max, off_max)]
                   + [(-bt, bt)] * K_BASE + [(-off_max, off_max)]
                   + [(-byaw, byaw)] * K_BASE + [(-yaw_max, yaw_max)])
    bounds = [(-A_BOUND_ARM, A_BOUND_ARM)] * (4 * Km) + base_bounds
    sol = minimize(value_and_grad, x0, jac=True, method='L-BFGS-B', bounds=bounds,
                   options=dict(maxiter=MAXITER, ftol=1e-10))

    # The replayed plan from the scipy optimum (validates plan assembly).
    A_opt, Ab_opt = unpack(sol.x)
    tau_d = np.linspace(0, TAU_F, 2001)
    sd = tau_d / TAU_F
    B_arm_d = np.column_stack([np.sin(np.pi * np.outer(sd, modes)), sd ** 2 * (3 - 2 * sd)])
    Q_d = ramp(sd) + B_arm_d @ A_opt.T
    bd = base_eval(Ab_opt, tau_d, TAU_F)
    ref_p_d, ref_phi_d = ref_at(tau_d)
    T_d = potentials(Q_d, ref_p_d, ref_phi_d, bd['off'], bd['psi'], bd['acc'], SDF, scene=scene, cfg=cfg)
    T_real = np.concatenate([[0.0], np.cumsum(0.5 * (T_d['rho'][1:] + T_d['rho'][:-1]) * np.diff(tau_d))])

    return dict(
        difficulty=difficulty, seed=seed,
        obstacles=[[float(c[0]), float(c[1]), float(c[2]), float(r)] for c, r in scene['obstacles']],
        walls=[[float(v) for v in w] for w in (scene.get('walls') or [])],
        targets=[[float(v) for v in t] for t in (scene.get('targets') or [])],
        cfg={k: float(v) for k, v in (scene.get('cfg') or {}).items()},
        start=[float(v) for v in scene['start']], goal=[float(v) for v in scene['goal']],
        x_ref=[[float(v) for v in p] for p in x_ref], phi_ref=[float(v) for v in phi_ref],
        x_test=[float(v) for v in x_test],
        n_samp=N_SAMP, k_modes=K_MODES, k_base=K_BASE, tau_f=float(TAU_F),
        expected_J=float(J), expected_grad=[float(v) for v in g],
        x0=[float(v) for v in x0], sol_x=[float(v) for v in sol.x],
        expected_J1=float(objective(sol.x)),
        plan_tau_d=[float(v) for v in tau_d],
        plan_Qd=[[float(v) for v in row] for row in Q_d],
        plan_treal=[float(v) for v in T_real],
        plan_bd_off=[[float(v) for v in row] for row in bd['off'][:, :2]],
        plan_bd_psi=[float(v) for v in bd['psi']],
        plan_tcp_w=[[float(v) for v in row] for row in T_d['tcp_w']],
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenario', default='easy')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    seed = a.seed if a.seed is not None else dict(
        [('easy', 11), ('medium', 22), ('hard', 33),
         ('shelf_easy', 101), ('shelf_medium', 102), ('shelf_hard', 103)])[a.scenario]
    data = build(a.scenario, seed)
    out = a.out or os.path.join(default_data_dir(), f'opt_ref_{a.scenario}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(data, f)
    print(f'wrote {out}: J={data["expected_J"]:.6f} '
          f'|grad|={np.linalg.norm(data["expected_grad"]):.4e} '
          f'({len(data["x_ref"])} ref pts, {len(data["x_test"])} coeffs)')


if __name__ == '__main__':
    main()
