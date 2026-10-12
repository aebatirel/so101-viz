#!/usr/bin/env python3
"""Wall-clock benchmark of the Python planner's online budget.

Times the same three stages as ``arm4r_solver bench`` (build with
``cargo build --release``):

  plan_reference  -- SDF + skfmm + DS rollout (two-phase for shelf scenes)
  optimise        -- scipy L-BFGS-B over the Fourier coefficients
  assemble_plan   -- Q_d / T_real / base plan / TCP

    python3 -m arm4r_gazebo.bench --scenario easy --reps 3
"""

import argparse
import time

import numpy as np

from .plan_offline import (
    generate_scene, plan_reference, plan_reference_multi, potentials, ik,
    base_basis, base_eval,
    DT_REF, N_SAMP, K_MODES, K_BASE, MU_SMOOTH_ARM, MU_SMOOTH_BASE, MU_AMP_BASE,
    MAXITER, A_BOUND_ARM, A_BOUND_BASE_T, A_BOUND_BASE_YAW, OFF_MAX, YAW_MAX,
)
from scipy.optimize import minimize
from scipy.fft import dst

trapezoid = getattr(np, 'trapezoid', None) or np.trapz
SEEDS = [('easy', 11), ('medium', 22), ('hard', 33),
         ('shelf_easy', 101), ('shelf_medium', 102), ('shelf_hard', 103)]


def _context(scene, ref):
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
    sig = s_grid ** 2 * (3 - 2 * s_grid)
    B_arm = np.column_stack([np.sin(np.pi * np.outer(s_grid, modes)), sig])
    Bb, dBb, ddBb = base_basis(tau_s, TAU_F)
    wk_arm = np.concatenate([(modes * np.pi / TAU_F) ** 4, [0.0]])
    wk_base = np.concatenate([(np.arange(1, K_BASE + 1) * np.pi / TAU_F) ** 4, [0.0]])
    ref_p_s, ref_phi_s = ref_at(tau_s)
    q_start = ik(scene['start'], phi_ref[0])
    q_goal = ik(x_ref[-1], phi_ref[-1])
    ramp = lambda s: q_start + np.outer(s, q_goal - q_start)

    def unpack(x):
        return x[:4 * Km].reshape(4, Km), x[4 * Km:].reshape(3, Kp)

    def pen(A, Ab):
        return (MU_SMOOTH_ARM * np.sum(wk_arm[None] * A ** 2),
                MU_SMOOTH_BASE * np.sum(wk_base[None] * Ab ** 2),
                MU_AMP_BASE * np.sum(Ab ** 2))

    def value_and_grad(x, h=1e-6):
        A, Ab = unpack(x)
        Q = ramp(s_grid) + B_arm @ A.T
        bv = np.stack([Bb @ Ab[0], Bb @ Ab[1], Bb @ Ab[2], ddBb @ Ab[0], ddBb @ Ab[1]], 1)
        Qs, Bs = [Q], [bv]
        for j in range(4):
            Qj = Q.copy(); Qj[:, j] += h; Qs.append(Qj); Bs.append(bv)
        for r in range(5):
            Br = bv.copy(); Br[:, r] += h; Qs.append(Q); Bs.append(Br)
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

    s_d = np.arange(1, 241) / 241
    p_d, f_d = ref_at(s_d * TAU_F)
    q_ik_d = np.array([ik(p, f) for p, f in zip(p_d, f_d)])
    A_ik = (dst(q_ik_d - ramp(s_d), type=1, axis=0) / 241)[:K_MODES].T
    x0 = np.concatenate([np.column_stack([A_ik, np.zeros(4)]).ravel(), np.zeros(3 * Kp)])
    bt = cfg.get('a_bound_base_t', A_BOUND_BASE_T)
    byaw = cfg.get('a_bound_base_yaw', A_BOUND_BASE_YAW)
    off_max = cfg.get('off_max', OFF_MAX)
    yaw_max = cfg.get('yaw_max', YAW_MAX)
    bounds = ([(-A_BOUND_ARM, A_BOUND_ARM)] * (4 * Km)
              + [(-bt, bt)] * K_BASE + [(-off_max, off_max)]
              + [(-bt, bt)] * K_BASE + [(-off_max, off_max)]
              + [(-byaw, byaw)] * K_BASE + [(-yaw_max, yaw_max)])

    def assemble(x):
        A, Ab = unpack(x)
        tau_d = np.linspace(0, TAU_F, 2001)
        sd = tau_d / TAU_F
        B_arm_d = np.column_stack([np.sin(np.pi * np.outer(sd, modes)), sd ** 2 * (3 - 2 * sd)])
        Q_d = ramp(sd) + B_arm_d @ A.T
        bd = base_eval(Ab, tau_d, TAU_F)
        rp, rf = ref_at(tau_d)
        T_d = potentials(Q_d, rp, rf, bd['off'], bd['psi'], bd['acc'], SDF, scene=scene, cfg=cfg)
        return Q_d

    return value_and_grad, x0, bounds, assemble


def run(difficulty, seed, reps):
    scene = generate_scene(seed, difficulty)
    t_ref, t_opt, t_plan = [], [], []
    for _ in range(reps):
        t = time.perf_counter()
        ref = plan_reference_multi(scene) if scene.get('targets') else plan_reference(scene)
        t_ref.append(time.perf_counter() - t)
        value_and_grad, x0, bounds, assemble = _context(scene, ref)
        t = time.perf_counter()
        sol = minimize(value_and_grad, x0, jac=True, method='L-BFGS-B', bounds=bounds,
                       options=dict(maxiter=MAXITER, ftol=1e-10))
        t_opt.append(time.perf_counter() - t)
        t = time.perf_counter()
        assemble(sol.x)
        t_plan.append(time.perf_counter() - t)
    return (float(np.mean(t_ref)), float(np.mean(t_opt)), float(np.mean(t_plan)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenario', default='easy', choices=['easy', 'medium', 'hard', 'all',
                                                           'shelf_easy', 'shelf_medium', 'shelf_hard'])
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args(argv)
    names = [s for s, _ in SEEDS] if a.scenario == 'all' else [a.scenario]
    seeds = dict(SEEDS)
    print(f"python bench (reps={a.reps})")
    for name in names:
        tr, to, tp = run(name, seeds[name], a.reps)
        print(f"  [{name:12s}] plan_reference {tr:.3f} s   optimise {to:.3f} s   "
              f"assemble {tp:.3f} s   TOTAL {tr + to + tp:.3f} s")


if __name__ == '__main__':
    main()
