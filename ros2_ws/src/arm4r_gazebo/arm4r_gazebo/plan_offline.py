#!/usr/bin/env python3
"""Offline planner: FMM + DS reference, Fourier trajectory optimisation.

This is the original self-contained simulator reorganised so that the plant
model lives in :mod:`arm4r_gazebo.arm_model` (shared with the Gazebo
controller) and so that each run also exports everything the runtime needs
(trajectory, base spline, obstacles, start pose, initial joint config) to
``trajectory_<scenario>.npz``.

Run (inside the container)::

    ros2 run arm4r_gazebo plan_offline --scenario easy

or::

    python3 -m arm4r_gazebo.plan_offline --scenario all
"""

import argparse
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use(os.environ.get('MPLBACKEND', 'Agg'))
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.fft import dst
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline

from .arm_model import (  # noqa: F401  (re-exported for the plotting code)
    ARM, ARM_HAT, R_LINK, R_PED, Q_MIN, Q_MAX, TAU_MAX, START, EZ,
    Rz, Ry, Rz_batch, rotations, joint_positions, _pt_pos_jac, tcp_jac,
    tcp_pos, J_PHI, pts_batch, task_jac_batch, to_world, link_data,
    mass_matrix, gravity, mass7, joint_dynamics, forward_dynamics, BS_ZERO,
)
from .paths import default_data_dir

np.seterr(all='ignore')
trap = getattr(np, 'trapezoid', None) or np.trapz

# ---------------- constants -----------------
RES, M_SAFE, SMOOTH = 0.05, 0.07, 0.6
SEED_R = 1.5 * RES
V_DS, R_SLOW, R_BLEND, CART_W, ALPHA_CBF = 0.6, 0.30, 0.50, 0.20, 5.0
PHI_GOAL, R_ORI = np.radians(-17.0), 0.60
DT_REF = 0.01
GIF_FPS = 20          # shared frame rate for BOTH the Python and Gazebo GIFs

W_R, W_P = 1.0, 1.0 / 0.05 ** 2
K_SING, EPS_SING = 0.002, 0.02
K_CLR = 2e-4
G_INF_SELF, G_INF_ENV, G_INF_LIM = 0.12, 0.12, 0.25
D_SAFE_SELF, D_SAFE_ENV = 0.03, 0.0
ALPHA_T, BETA_T = 20.0, 5.0
C_BASE_ACC = 0.05
B_LIN, RHO_MAX = 2.0, 25.0

K_MODES, K_BASE = 12, 4
A_BOUND_ARM = 1.5
A_BOUND_BASE_T = 0.15
A_BOUND_BASE_YAW = np.radians(20.0)
MU_SMOOTH_ARM, MU_SMOOTH_BASE, MU_AMP_BASE = 1e-4, 1e-2, 1e-1

N_LINK_SAMPLES = 8

N_SAMP, MAXITER = 161, 200
KP, KD, KI, DT_SIM, T_HOLD = 400.0, 40.0, 1500.0, 4e-3, 0.5
OFF_MAX, YAW_MAX = 0.20, np.radians(20.0)
G_INF_BASE_T, G_INF_BASE_YAW = 0.10, np.radians(10.0)
D_LIM = 0.90

# Shelf->table scenes: base footprint clearance (2-D, vs walls + sphere obstacles)
# and the hold at the shelf between the two reaches.  Per-scene base-envelope
# overrides live in scene['cfg'] so easy/medium/hard keep their constants.
R_BASE_SAFE, G_INF_BASE_CLR = 0.22, 0.10
T_DWELL = 0.75

WIN_W, WIN_ZLO, WIN_ZHI = 0.50, 0.22, 0.65
BOX = dict(x=(-1.8, 1.3), y=(-1.3, 1.3), z=(-0.2, 1.6))

SCENARIOS = [('easy', 11), ('medium', 22), ('hard', 33),
             ('shelf_easy', 101), ('shelf_medium', 102), ('shelf_hard', 103),
             ('house', 1)]


# =====================================================================
# 1. Inverse kinematics
# =====================================================================
def ik(p_kin, phi, P=ARM, return_D=False):
    rel = p_kin - P['base']
    q1 = np.arctan2(rel[1], rel[0])
    r_w = np.hypot(rel[0], rel[1]) - P['L4'] * np.cos(phi)
    h_w = rel[2] - P['L1'] - P['L4'] * np.sin(phi)
    L2, L3 = P['L2'], P['L3']
    D_raw = (r_w * r_w + h_w * h_w - L2 * L2 - L3 * L3) / (2 * L2 * L3)
    q3 = np.arccos(np.clip(D_raw, -1, 1))
    q2 = np.arctan2(h_w, r_w) - np.arctan2(L3 * np.sin(q3), L2 + L3 * np.cos(q3))
    q = np.array([q1, q2, q3, phi - q2 - q3])
    return (q, D_raw) if return_D else q


# =====================================================================
# 2. Dual quaternions
# =====================================================================
def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(a):
    return a * np.array([1.0, -1, -1, -1])


def dq_mul(A, B):
    return np.concatenate([qmul(A[..., :4], B[..., :4]),
                           qmul(A[..., :4], B[..., 4:]) + qmul(A[..., 4:], B[..., :4])], -1)


def dq_conj(A):
    return np.concatenate([qconj(A[..., :4]), qconj(A[..., 4:])], -1)


def dq_from_rt(r, p):
    t = np.concatenate([np.zeros(p.shape[:-1] + (1,)), p], -1)
    return np.concatenate([r, 0.5 * qmul(t, r)], -1)


def dq_trans(A):
    return 2.0 * qmul(A[..., 4:], qconj(A[..., :4]))[..., 1:]


def quat_zy(yaw, elev):
    qz = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    qy = np.stack([np.cos(elev / 2), 0 * yaw, -np.sin(elev / 2), 0 * yaw], -1)
    return qmul(qz, qy)


def fk_dq(Q, P):
    return dq_from_rt(quat_zy(Q[:, 0], Q[:, 1] + Q[:, 2] + Q[:, 3]), pts_batch(Q, P)[3])


def dq_log(E):
    E = E * np.where(E[..., :1] < 0, -1.0, 1.0)
    w, vec = E[..., 0], E[..., 1:4]
    s = np.linalg.norm(vec, axis=-1)
    th = 2 * np.arctan2(s, w)
    k = np.where(s > 1e-9, th / np.maximum(s, 1e-12), 2.0 / np.maximum(w, 1e-12))
    om = k[..., None] * vec
    t = dq_trans(E)
    thc = np.minimum(th, np.pi - 1e-3)
    c = np.where(th > 1e-4, 1 / thc ** 2 - (1 + np.cos(thc)) / (2 * thc * np.sin(thc)), 1 / 12 + th ** 2 / 720)
    omxt = np.cross(om, t)
    return np.concatenate([om, t - 0.5 * omxt + c[..., None] * np.cross(om, omxt)], -1)


# =====================================================================
# 3. Barriers, clearance, potential
# =====================================================================
def barrier(g, k, g_inf, g_min=0.01, b_lin=B_LIN):
    gc = np.clip(g, g_min, g_inf)
    u = 1.0 / gc - 1.0 / g_inf
    b0, b1, b2 = k * u * u, -2 * k * u / gc ** 2, k * (2 / gc ** 4 + 4 * u / gc ** 3)
    d = np.minimum(g - g_min, 0.0)
    v = b0 + b1 * d + 0.5 * b2 * d * d
    v = np.where(v <= b_lin, v, b_lin * (1.0 + np.log(np.maximum(v, 1e-30) / b_lin)))
    return np.where(g >= g_inf, 0.0, v)


def barrier_legacy(g, k, g_inf, g_min=0.01, B_MAX=2.0):
    gc = np.clip(g, g_min, g_inf)
    u = 1.0 / gc - 1.0 / g_inf
    return np.where(g >= g_inf, 0.0, np.minimum(k * u * u, B_MAX))


def seg_seg_dist_batch(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = np.sum(d1 * d1, -1), np.sum(d2 * d2, -1)
    f, c, b = np.sum(d2 * r, -1), np.sum(d1 * r, -1), np.sum(d1 * d2, -1)
    eps = 1e-12
    den = a * e - b * b
    s = np.where(den > eps, np.clip((b * f - c * e) / np.maximum(den, eps), 0, 1), 0.0)
    t = (b * s + f) / np.maximum(e, eps)
    s = np.where(t < 0, np.clip(-c / np.maximum(a, eps), 0, 1),
                 np.where(t > 1, np.clip((b - c) / np.maximum(a, eps), 0, 1), s))
    t = np.clip(t, 0, 1)
    return np.linalg.norm((p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None]), axis=-1)


SELF_PAIRS = [('L2', 'L4'), ('PED', 'L3'), ('PED', 'L4')]
RAD = dict(PED=R_PED, L2=R_LINK, L3=R_LINK, L4=R_LINK)


class SDFGrid:
    def __init__(self, occ_fn, res=RES, box=BOX):
        self.res = res
        self.rng = [np.arange(box[k][0], box[k][1] + 1e-9, res) for k in 'xyz']
        self.u0 = np.array([r[0] for r in self.rng])
        self.n = np.array([len(r) for r in self.rng])
        X, Y, Z = np.meshgrid(*self.rng, indexing='ij')
        self.XYZ = (X, Y, Z)
        O = occ_fn(X, Y, Z) | (Z < 0)
        self.sdf = distance_transform_edt(~O) * res - distance_transform_edt(O) * res

    def interp(self, Fld, P):
        f = (P - self.u0) / self.res
        i = np.clip(np.floor(f).astype(int), 0, self.n - 2)
        a = np.clip(f - i, 0.0, 1.0)
        i0, j0, k0 = i[..., 0], i[..., 1], i[..., 2]
        a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
        return ((1 - a0) * (1 - a1) * (1 - a2) * Fld[i0, j0, k0] + a0 * (1 - a1) * (1 - a2) * Fld[i0 + 1, j0, k0]
                + (1 - a0) * a1 * (1 - a2) * Fld[i0, j0 + 1, k0] + a0 * a1 * (1 - a2) * Fld[i0 + 1, j0 + 1, k0]
                + (1 - a0) * (1 - a1) * a2 * Fld[i0, j0, k0 + 1] + a0 * (1 - a1) * a2 * Fld[i0 + 1, j0, k0 + 1]
                + (1 - a0) * a1 * a2 * Fld[i0, j0 + 1, k0 + 1] + a0 * a1 * a2 * Fld[i0 + 1, j0 + 1, k0 + 1])

    def sample(self, P):
        return self.interp(self.sdf, P)


def clearance_gaps(Q, p_b, R_wb, SDF):
    """Self-collision gaps, environment gaps (dense link + pedestal sampling),
       and joint-limit margins. Gaps > 0 are safe."""
    pts = pts_batch(Q, ARM)
    sh = to_world(np.broadcast_to(pts[0], (len(Q), 3)), p_b, R_wb)
    el, wr, tcp = [to_world(p, p_b, R_wb) for p in pts[1:]]
    seg = dict(PED=(p_b, sh), L2=(sh, el), L3=(el, wr), L4=(wr, tcp))
    gs = np.array([seg_seg_dist_batch(*seg[a], *seg[b]) - RAD[a] - RAD[b] - D_SAFE_SELF
                   for a, b in SELF_PAIRS])
    ss = np.linspace(1.0 / N_LINK_SAMPLES, 1.0, N_LINK_SAMPLES)
    ge_list = []
    for nm in ('PED', 'L2', 'L3', 'L4'):
        a, b = seg[nm]
        r_use = RAD[nm]
        for s in ss:
            pt = a + s * (b - a)
            ge_list.append(SDF.sample(pt) - r_use - D_SAFE_ENV)
    ge = np.array(ge_list)
    gl = np.concatenate([(Q - Q_MIN).T, (Q_MAX - Q).T])
    return gs, ge, gl


def potentials(Q, ref_p, ref_phi, off, psi, a_b, SDF, scene=None, cfg=None):
    N = len(Q)
    cfg = cfg or {}
    off_max = cfg.get('off_max', OFF_MAX)
    yaw_max = cfg.get('yaw_max', YAW_MAX)
    g_inf_bt = cfg.get('g_inf_base_t', G_INF_BASE_T)
    g_inf_by = cfg.get('g_inf_base_yaw', G_INF_BASE_YAW)
    p_b = ARM['base'][None] + off
    R_wb = Rz_batch(psi)
    rel = np.einsum('nji,nj->ni', R_wb, ref_p - p_b)
    p_kin = ARM['base'][None] + rel
    XD = dq_from_rt(quat_zy(np.arctan2(rel[:, 1], rel[:, 0]), ref_phi), p_kin)
    xi = dq_log(dq_mul(dq_conj(XD), fk_dq(Q, ARM)))
    Vdh = 0.5 * (W_R * np.sum((0.5 * xi[:, :3]) ** 2, -1) + W_P * np.sum((0.5 * xi[:, 3:]) ** 2, -1))
    w = np.abs(np.linalg.det(task_jac_batch(Q, ARM)))
    Vs = K_SING / (w + EPS_SING)
    gs, ge, gl = clearance_gaps(Q, p_b, R_wb, SDF)
    gb = np.stack([off_max - np.linalg.norm(off[:, :2], axis=-1), yaw_max - np.abs(psi)])
    gclr = base_clearance(off, scene)
    Vf = (barrier(gs, K_CLR, G_INF_SELF).sum(0) + barrier(ge, K_CLR, G_INF_ENV).sum(0)
          + barrier(gl, K_CLR, G_INF_LIM).sum(0))
    if cfg.get('base_envelope', True):      # prescribed base travels far (house)
        Vf = Vf + barrier(gb[0], K_CLR, g_inf_bt) + barrier(gb[1], K_CLR, g_inf_by)
    if gclr is not None:
        Vf = Vf + barrier(gclr, K_CLR, G_INF_BASE_CLR)
    rho = np.clip(1.0 + ALPHA_T * Vs + BETA_T * Vf + C_BASE_ACC * np.sum(a_b[:, :2] ** 2, -1), 1.0, RHO_MAX)
    return dict(Vdh=Vdh, Vs=Vs, Vf=Vf, V=Vdh + Vs + Vf, rho=rho, w=w, xi=xi,
                gs=gs, ge=ge, gl=gl, gb=gb, gclr=gclr,
                tcp_w=to_world(pts_batch(Q, ARM)[3], p_b, R_wb))


# ---------------- base trajectory (pure functions) ----------------
def base_basis(tau, tau_f, K=K_BASE):
    """Base basis: ``K`` integer sine modes (vanish at s=0 and s=1) plus one
    smoothstep "settle" mode (0 at s=0, 1 at s=1, zero velocity at both ends).
    Returns ``K+1`` columns, so the base can end at a relocated pose (the
    sine-only basis is forced back to the origin at s=1)."""
    s = np.clip(np.atleast_1d(tau) / tau_f, 0.0, 1.0)
    m = np.arange(1, K + 1)
    B = np.sin(np.pi * np.outer(s, m))
    dB = (np.pi * m / tau_f) * np.cos(np.pi * np.outer(s, m))
    ddB = -(np.pi * m / tau_f) ** 2 * np.sin(np.pi * np.outer(s, m))
    sig = s * s * (3 - 2 * s)
    dsig = np.where((s > 0) & (s < 1), 6 * s * (1 - s), 0.0) / tau_f
    ddsig = np.where((s > 0) & (s < 1), 6 - 12 * s, 0.0) / tau_f ** 2
    return (np.column_stack([B, sig]), np.column_stack([dB, dsig]),
            np.column_stack([ddB, ddsig]))


def base_eval(Ab, tau, tau_f):
    B, dB, ddB = base_basis(tau, tau_f, Ab.shape[1] - 1)
    z = np.zeros(len(B))
    return dict(off=np.stack([B @ Ab[0], B @ Ab[1], z], -1), psi=B @ Ab[2],
                vel=np.stack([dB @ Ab[0], dB @ Ab[1], z], -1), psid=dB @ Ab[2],
                acc=np.stack([ddB @ Ab[0], ddB @ Ab[1], z], -1), psidd=ddB @ Ab[2])


# =====================================================================
# 4. MODEL CHECKS
# =====================================================================
def legacy_tau_from_base(q, p_arm_state, P):
    R_wb, a_b, psid, psidd = p_arm_state
    ld = link_data(q, P)
    a_loc = R_wb.T @ a_b
    tb = np.zeros(4)
    for m, p, Jv in zip(ld['m'], ld['p'], ld['Jv']):
        r = p - P['base']
        tb += m * Jv.T @ a_loc + psidd * m * Jv.T @ np.cross(r, EZ) - psid ** 2 * m * Jv.T @ (r * np.array([1, 1, 0.]))
    return tb


def lagrangian_world(q, qd, t, bt, P):
    psi, psid = bt['psi'](t), bt['psid'](t)
    vb = np.array([bt['vx'](t), bt['vy'](t), 0.0])
    R = Rz(psi)
    ld = link_data(q, P)
    T = 0.0
    U = 0.0
    p_b = P['base'] + np.array([bt['ox'](t), bt['oy'](t), 0.0])
    for m, p, Jv, Jw, Ri, I in zip(ld['m'], ld['p'], ld['Jv'], ld['Jw'][1:], ld['R'][1:], ld['I'][1:]):
        Rrel = R @ (p - P['base'])
        pw = p_b + Rrel
        vw = vb + psid * np.cross(EZ, Rrel) + R @ (Jv @ qd)
        ww = psid * EZ + R @ (Jw @ qd)
        T += 0.5 * m * vw @ vw + 0.5 * ww @ (R @ Ri @ I @ Ri.T @ R.T) @ ww
        U += m * P['g'] * pw[2]
    T += 0.5 * P['m1'] * vb @ vb
    w1 = (psid + qd[0]) * EZ
    T += 0.5 * w1 @ (R @ ld['R'][0] @ ld['I'][0] @ ld['R'][0].T @ R.T) @ w1
    return T - U


def verify_base_dynamics(P=ARM, verbose=True):
    bt = dict(ox=lambda t: 0.10 * np.sin(2 * t), oy=lambda t: 0.08 * (1 - np.cos(1.5 * t)),
              psi=lambda t: 0.3 * np.sin(1.2 * t),
              vx=lambda t: 0.20 * np.cos(2 * t), vy=lambda t: 0.12 * np.sin(1.5 * t),
              psid=lambda t: 0.36 * np.cos(1.2 * t),
              ax=lambda t: -0.40 * np.sin(2 * t), ay=lambda t: 0.18 * np.cos(1.5 * t),
              psidd=lambda t: -0.432 * np.sin(1.2 * t))
    rs = np.random.default_rng(3)
    q0 = rs.uniform(-0.6, 0.6, 4)
    qd0 = rs.uniform(-1, 1, 4)
    qdd0 = rs.uniform(-1, 1, 4)
    t0, h = 0.7, 1e-4
    q_t = lambda t: q0 + qd0 * (t - t0) + 0.5 * qdd0 * (t - t0) ** 2
    qd_t = lambda t: qd0 + qdd0 * (t - t0)

    def dLdqd(q, qd, t, e=1e-6):
        return np.array([(lagrangian_world(q, qd + e * np.eye(4)[j], t, bt, P) -
                          lagrangian_world(q, qd - e * np.eye(4)[j], t, bt, P)) / (2 * e) for j in range(4)])

    p_plus = dLdqd(q_t(t0 + h), qd_t(t0 + h), t0 + h)
    p_minus = dLdqd(q_t(t0 - h), qd_t(t0 - h), t0 - h)
    dLdq = np.array([(lagrangian_world(q0 + 1e-6 * np.eye(4)[j], qd0, t0, bt, P) -
                      lagrangian_world(q0 - 1e-6 * np.eye(4)[j], qd0, t0, bt, P)) / 2e-6 for j in range(4)])
    tau_EL = (p_plus - p_minus) / (2 * h) - dLdq
    bs = dict(psi=bt['psi'](t0), psid=bt['psid'](t0), psidd=bt['psidd'](t0),
              v=(bt['vx'](t0), bt['vy'](t0)), a=(bt['ax'](t0), bt['ay'](t0)))
    M, bias, g = joint_dynamics(q0, qd0, bs, P)
    tau_new = M @ qdd0 + bias + g
    M0 = mass_matrix(q0, P)
    dM = np.zeros((4, 4, 4))
    for i in range(4):
        dq = np.zeros(4)
        dq[i] = 1e-6
        dM[i] = (mass_matrix(q0 + dq, P) - mass_matrix(q0 - dq, P)) / 2e-6
    h0 = np.einsum('ikj,i,j->k', dM, qd0, qd0) - 0.5 * np.einsum('kij,i,j->k', dM, qd0, qd0)
    tau_old = M0 @ qdd0 + h0 + gravity(q0, P) + legacy_tau_from_base(
        q0, (Rz(bs['psi']), np.array([*bs['a'], 0.0]), bs['psid'], bs['psidd']), P)
    e_new, e_old = np.abs(tau_new - tau_EL).max(), np.abs(tau_old - tau_EL).max()
    if verbose:
        print(f"  base-coupling torque vs brute-force Euler-Lagrange: new model {e_new:.2e} Nm | "
              f"original formula {e_old:.2e} Nm (|tau| ~ {np.abs(tau_EL).max():.1f} Nm)")
        print(f"  M7[:4,:4] == mass_matrix                         : "
              f"{np.abs(mass7(q0, 0.4, P)[:4, :4] - M0).max():.1e}")
    return e_new, e_old


# =====================================================================
# 5. Scene generation
# =====================================================================
def goal_reachable(g):
    q, D = ik(g, PHI_GOAL, return_D=True)
    return abs(D) <= D_LIM and np.all(q > Q_MIN + 0.1) and np.all(q < Q_MAX - 0.1)


def generate_scene(seed, difficulty):
    if difficulty.startswith('shelf_'):
        from .bench_scene import load_bench_scene
        return load_bench_scene(difficulty, seed)
    if difficulty == 'house':
        from .aws_house import load_house_scene
        return load_house_scene(difficulty, seed)
    rng = np.random.default_rng(seed)
    cfg = {'easy': dict(n_obs=1, rr=(0.14, 0.20), lat=0.20, dlim=0.55),
           'medium': dict(n_obs=3, rr=(0.12, 0.18), lat=0.28, dlim=0.75),
           'hard': dict(n_obs=5, rr=(0.10, 0.16), lat=0.35, dlim=0.90)}[difficulty]
    goal = None
    for _ in range(5000):
        g = np.array([rng.uniform(-0.7, 0.3), rng.uniform(-0.8, 0.8), rng.uniform(0.28, 0.65)])
        q, D = ik(g, PHI_GOAL, return_D=True)
        if goal_reachable(g) and abs(D) <= cfg['dlim']:
            goal = g
            break
    assert goal is not None, "no reachable goal found"
    obstacles, tries = [], 0
    while len(obstacles) < cfg['n_obs'] and tries < 2000:
        tries += 1
        s = rng.uniform(0.25, 0.85)
        line = START + s * (goal - START)
        perp = np.cross(goal - START, EZ)
        perp /= np.linalg.norm(perp) + 1e-12
        cen = line + rng.uniform(-cfg['lat'], cfg['lat']) * perp + np.array([0, 0, rng.uniform(-0.15, 0.15)])
        cen[2] = max(cen[2], 0.2)
        r = rng.uniform(*cfg['rr'])
        if np.linalg.norm(cen - START) < r + 0.40 or np.linalg.norm(cen - goal) < r + 0.25:
            continue
        if np.linalg.norm((cen - ARM['base'])[:2]) < r + 0.45:
            continue
        if any(np.linalg.norm(cen - oc) < r + orr + 0.12 for oc, orr in obstacles):
            continue
        obstacles.append((cen, r))
    return dict(seed=seed, difficulty=difficulty, start=START.copy(), goal=goal, obstacles=obstacles)


def scene_occupancy(scene):
    walls = scene.get('walls') or []
    boxes = scene.get('boxes') or []
    occ2d = scene.get('occ2d')
    meta = scene.get('occ2d_meta')
    def occ(X, Y, Z):
        O = np.zeros_like(X, dtype=bool)
        for c, r in scene['obstacles']:
            O |= ((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) < r * r
        for x0, y0, x1, y1 in walls:
            O |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        for x0, y0, z0, x1, y1, z1 in boxes:
            O |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & (Z >= z0) & (Z <= z1)
        if occ2d is not None:
            res, gx0, gy1 = meta['res'], meta['x0'], meta['y1']
            nrows, ncols = occ2d.shape
            c = np.floor((X - gx0) / res).astype(int)
            r = np.floor((gy1 - Y) / res).astype(int)
            inb = (r >= 0) & (r < nrows) & (c >= 0) & (c < ncols)
            O |= ~inb                       # outside the crop = occupied
            rc = np.where(inb, r, 0)
            cc = np.where(inb, c, 0)
            O[inb] |= occ2d[rc[inb], cc[inb]]
        return O
    return occ


def base_clearance(off, scene, r_base=R_BASE_SAFE):
    """2-D clearance of the base footprint from walls and sphere obstacles.

    Returns ``dist - r_base`` per sample (gaps > 0 are safe).  Uses a 2-D
    distance so the SDF's z<0 ground layer does not flag the base on the floor.
    """
    if not scene:
        return None
    px, py = ARM['base'][0] + off[:, 0], ARM['base'][1] + off[:, 1]
    d = np.full(len(off), np.inf)
    for x0, y0, x1, y1 in (scene.get('walls') or []):
        dx = np.maximum(np.maximum(x0 - px, 0.0), px - x1)
        dy = np.maximum(np.maximum(y0 - py, 0.0), py - y1)
        d = np.minimum(d, np.hypot(dx, dy))
    for c, r in scene.get('obstacles', []):
        d = np.minimum(d, np.hypot(px - c[0], py - c[1]) - r)
    return d - r_base


# =====================================================================
# 6. FMM + DS reference
# =====================================================================
def plan_reference(scene):
    import skfmm  # lazy: only needed here
    SDF = SDFGrid(scene_occupancy(scene), res=scene.get('res', RES), box=scene.get('box', BOX))
    free = SDF.sdf > M_SAFE
    goal = scene['goal']
    X, Y, Z = SDF.XYZ
    d_g = np.sqrt((X - goal[0]) ** 2 + (Y - goal[1]) ** 2 + (Z - goal[2]) ** 2)
    U_ma = skfmm.travel_time(np.ma.MaskedArray(d_g - SEED_R, mask=~free), np.ones(X.shape), dx=RES)
    U_raw = np.where(free, np.ma.filled(U_ma, np.inf), np.inf)
    fin = np.isfinite(U_raw)
    U0 = np.where(fin, np.maximum(U_raw, 0.0), 0.0)
    Us = gaussian_filter(U0, SMOOTH) / np.maximum(gaussian_filter(fin.astype(float), SMOOTH), 1e-9)
    _, nearest = distance_transform_edt(~fin, return_indices=True)
    Uf = Us[tuple(nearest)]
    gU = np.stack(np.gradient(Uf, RES, RES, RES), -1)
    gUf = [gU[..., k] for k in range(3)]

    def f_ds(x, cbf=True):
        g = np.array([SDF.interp(c, x) for c in gUf])
        gn = np.linalg.norm(g)
        d = goal - x
        dg = np.linalg.norm(d)
        dirn = -g / gn if gn > 1e-3 else d / (dg + 1e-9)
        w = CART_W * max(0.0, 1.0 - dg / R_BLEND)
        r_s = 2.0 * SEED_R
        if dg < r_s:
            w = max(w, (1.0 - dg / r_s) ** 2)
        if w > 0:
            dirn = (1 - w) * dirn + w * d / max(dg, 1e-9)
        v = V_DS * min(1.0, dg / R_SLOW) * dirn
        if cbf:
            B = SDF.sample(x) - M_SAFE
            gB = np.array([(SDF.sample(x + RES * e) - SDF.sample(x - RES * e)) / (2 * RES) for e in np.eye(3)])
            if np.linalg.norm(gB) > 1e-6:
                viol = -(gB @ v + ALPHA_CBF * B)
                if viol > 0:
                    v = v + viol / max(1e-9, gB @ gB) * gB
        return v, dirn

    psi_g = np.arctan2(*(goal - ARM['base'])[[1, 0]])
    A_GOAL = np.array([np.cos(PHI_GOAL) * np.cos(psi_g), np.cos(PHI_GOAL) * np.sin(psi_g), np.sin(PHI_GOAL)])

    def a_desired(x, dirn):
        u = np.clip(np.linalg.norm(goal - x) / R_ORI, 0, 1)
        s = u * u * (3 - 2 * u)
        a = s * dirn / max(np.linalg.norm(dirn), 1e-9) + (1 - s) * A_GOAL
        return a / max(np.linalg.norm(a), 1e-9)

    x = scene['start'].copy()
    xs, ds = [x.copy()], []
    for it_ in range(int(30 / DT_REF)):
        v, dirn = f_ds(x)
        ds.append(dirn)
        x = x + DT_REF * v
        xs.append(x.copy())
        if np.linalg.norm(x - goal) < 0.01:
            break
    else:
        print("  *** WARNING: DS rollout hit the 30 s cap (stall) ***")
    ds.append(f_ds(x)[1])
    x_ref = np.array(xs)
    phi_ref = np.array([np.arcsin(np.clip(a_desired(p, d)[2], -1, 1)) for p, d in zip(x_ref, ds)])
    return dict(x_ref=x_ref, phi_ref=phi_ref, SDF=SDF, free=free, U=np.where(fin, U_raw, np.nan), f_ds=f_ds)


def plan_reference_multi(scene):
    """Two-phase DS reference for a multi-target scene: start -> targets[0]
    (dwell) -> targets[1].  Returns the same dict shape as ``plan_reference``
    with the concatenated ``x_ref``/``phi_ref``."""
    targets = scene['targets']
    ref_a = plan_reference(dict(scene, goal=targets[0]))
    ref_b = plan_reference(dict(scene, start=targets[0].copy(), goal=targets[1]))
    xa, fa = ref_a['x_ref'], ref_a['phi_ref']
    xb, fb = ref_b['x_ref'], ref_b['phi_ref']
    n_dwell = max(1, int(round(T_DWELL / DT_REF)))
    x_ref = np.concatenate([xa, np.repeat(xa[-1:], n_dwell, axis=0), xb,
                            np.repeat(xb[-1:], n_dwell, axis=0)], axis=0)
    phi_ref = np.concatenate([fa, np.repeat(fa[-1:], n_dwell), fb,
                              np.repeat(fb[-1:], n_dwell)], axis=0)
    return dict(x_ref=x_ref, phi_ref=phi_ref, SDF=ref_a['SDF'],
                free=ref_a['free'], U=ref_a['U'], f_ds=ref_a['f_ds'],
                n_phase_a=len(xa), n_dwell=n_dwell, n_phase_b=len(xb))


# =====================================================================
# 6b. Prescribed-base segmented local planning (`house`)
#
# The base follows a prescribed 2-D A* route; the arm is planned only in short
# local windows around each dwell (the robot's direct surroundings), holding the
# retract pose between.  The corridor SDF covers the base route +/- R_WIN.
# =====================================================================
def _local_ref(scene, phases, ret_q, tau, target, dw_a, dw_b):
    """Arm TCP reference over a single dwell: retracted outside [dw_a, dw_b] and
    reaching `target` in the middle (base-relative retract, world target)."""
    from .base_route import build_profile
    from .arm_model import tcp_pos
    tau = np.atleast_1d(np.asarray(tau, float))
    off, psi = build_profile(scene, phases, tau)
    ret_rel = tcp_pos(ret_q, ARM) - ARM['base']
    ret = (ARM['base'][None] + off) + np.einsum('nij,j->ni', Rz_batch(psi), ret_rel)
    t_dw = max(dw_b - dw_a, 1e-6)
    w = np.minimum(np.clip((tau - dw_a) / (0.30 * t_dw), 0, 1),
                   np.clip((dw_b - tau) / (0.30 * t_dw), 0, 1))
    w = w * w * (3 - 2 * w)
    return (1 - w[:, None]) * ret + w[:, None] * np.asarray(target, float)[None]


def _stitched_ref(scene, phases, ret_q, tau):
    """TCP reference over the whole route: retract everywhere, reach each target
    during its dwell."""
    from .base_route import build_profile
    from .arm_model import tcp_pos
    tau = np.asarray(tau, float)
    off, psi = build_profile(scene, phases, tau)
    ret_rel = tcp_pos(ret_q, ARM) - ARM['base']
    ret = (ARM['base'][None] + off) + np.einsum('nij,j->ni', Rz_batch(psi), ret_rel)
    x = ret.copy()
    t_a, t_dw, t_b, _ = phases
    for dw_a, tgt in ((t_a, scene['route']['targets'][0]),
                      (t_a + t_dw + t_b, scene['route']['targets'][1])):
        m = (tau >= dw_a) & (tau <= dw_a + t_dw)
        if m.any():
            x[m] = _local_ref(scene, phases, ret_q, tau[m], tgt, dw_a, dw_a + t_dw)
    return x, np.full(len(tau), PHI_GOAL)


def _optimize_window(scene, SDF, phases, ret_q, K_loc, t0, t1, dw_a, dw_b, target, verbose=False):
    """Arm-only optimisation in one short window [t0, t1] (global time).
    Sine-only basis => starts and ends exactly at `ret_q` (continuity)."""
    from .base_route import build_profile
    n = N_SAMP
    tau = np.linspace(t0, t1, n)
    Tw = max(t1 - t0, 1e-6)
    s = (tau - t0) / Tw
    modes = np.arange(1, K_loc + 1)
    B = np.sin(np.pi * np.outer(s, modes))
    wk = (modes * np.pi / Tw) ** 4
    wt = np.full(n, tau[1] - tau[0])
    wt[[0, -1]] *= 0.5
    off, psi = build_profile(scene, phases, tau)
    xr = _local_ref(scene, phases, ret_q, tau, target, dw_a, dw_b)
    fr = np.full(n, PHI_GOAL)
    acc = np.zeros((n, 3))

    def Q_of(A):
        A = np.asarray(A, float).reshape(4, K_loc)
        return ret_q[None, :] + B @ A.T

    def objective(A, detail=False):
        T = potentials(Q_of(A), xr, fr, off, psi, acc, SDF, scene=scene, cfg=scene.get('cfg', {}))
        J = trap(T['V'] * T['rho'], tau) + MU_SMOOTH_ARM * np.sum(wk * A ** 2)
        return (J, T) if detail else J

    def valgrad(A_flat):
        A = np.asarray(A_flat, float).reshape(4, K_loc)
        h = 1e-6
        Q = Q_of(A)
        Qs = [Q] + [Q + h * np.eye(4)[:, j][None, :] for j in range(4)]
        T = potentials(np.concatenate(Qs), np.tile(xr, (5, 1)), np.tile(fr, 5),
                       np.tile(off, (5, 1)), np.tile(psi, 5), np.tile(acc, (5, 1)),
                       SDF, scene=scene, cfg=scene.get('cfg', {}))
        I = (T['V'] * T['rho']).reshape(5, n)
        gA = ((I[1:] - I[0]) / h * wt) @ B + 2 * MU_SMOOTH_ARM * wk[None] * A
        return wt @ I[0] + MU_SMOOTH_ARM * np.sum(wk * A ** 2), gA.ravel()

    # init guess: DST of the joint-space reference (retract -> ik target -> retract)
    from scipy.fft import dst
    q_t = np.tile(ret_q, (n, 1))
    dmask = (tau >= dw_a) & (tau <= dw_b)
    if dmask.any():
        off_dw, psi_dw = build_profile(scene, phases, tau[dmask])
        rel = np.einsum('nji,nj->ni', Rz_batch(psi_dw),
                        np.asarray(target, float)[None] - (ARM['base'][None] + off_dw))
        p_kin = ARM['base'][None] + rel
        q_t[dmask] = np.array([ik(p, PHI_GOAL) for p in p_kin])
    A0 = (dst((q_t - ret_q), type=1, axis=0) / n)[:K_loc].T
    sol = minimize(valgrad, A0.ravel(), jac=True, method='L-BFGS-B',
                   bounds=[(-A_BOUND_ARM, A_BOUND_ARM)] * (4 * K_loc),
                   options=dict(maxiter=MAXITER, ftol=1e-10))
    A = sol.x.reshape(4, K_loc)
    Qw = Q_of(A)
    if verbose:
        T = objective(A, True)[1]
        i_mid = int(np.argmin(np.abs(tau - 0.5 * (dw_a + dw_b))))
        print(f"    window [{t0:5.1f},{t1:5.1f}]s: TCP reach {1e3 * np.linalg.norm(T['tcp_w'][i_mid] - xr[i_mid]):.1f} mm, "
              f"env {T['ge'].min():+.3f} self {T['gs'].min():+.3f} "
              f"joint {np.degrees(T['gl'].min()):+.1f}deg rho_max {T['rho'].max():.1f}",
              flush=True)
    return Qw, tau


def _replay_stitched(Q_d, tau_d, bd, T_d, T_real, T_END, ref_at, goal, verbose):
    """Computed-torque replay of a stitched plan (same math as run_scenario)."""
    TAU_F = float(tau_d[-1])
    splQ = CubicSpline(T_real, Q_d)
    splB = CubicSpline(T_real, np.stack([bd['off'][:, 0], bd['off'][:, 1], bd['psi']], -1))
    n_steps_full = int((T_END + T_HOLD) / DT_SIM)
    cap = int(os.environ.get('ARM4R_REPLAY_CAP', '0') or 0)
    n_steps = min(n_steps_full, cap) if cap > 0 else n_steps_full
    capped = n_steps < n_steps_full
    q = Q_d[0].copy()
    qd = splQ(0.0, 1).copy()
    t0 = time.perf_counter()
    if verbose:
        print(f"  replay: T_END={T_END:.1f}s (t_f={TAU_F:.1f}), {n_steps}"
              f"{'/' + str(n_steps_full) if capped else ''} steps; rho max {T_d['rho'].max():.1f}, "
              f"mean {T_d['rho'].mean():.1f}", flush=True)
    keys = ('T', 'q', 'qd', 'tcp', 'xd', 'p_b', 'psi', 'tv', 'tau', 'qr', 'tcp_plan')
    eint = np.zeros(4)
    L = {k: [] for k in keys}
    for k in range(n_steps):
        if verbose and k and k % 20000 == 0:
            print(f"    replay {100.0 * k / n_steps:5.1f}%  ({time.perf_counter() - t0:.0f}s)", flush=True)
        T = k * DT_SIM
        moving = T < T_END
        Tc = min(T, T_END)
        qr, qdr, qddr = splQ(Tc), (splQ(Tc, 1) if moving else np.zeros(4)), (splQ(Tc, 2) if moving else np.zeros(4))
        b0, b1, b2 = splB(Tc), (splB(Tc, 1) if moving else np.zeros(3)), (splB(Tc, 2) if moving else np.zeros(3))
        bs = dict(psi=b0[2], psid=b1[2], psidd=b2[2], v=(b1[0], b1[1]), a=(b2[0], b2[1]))
        M, bias, g = joint_dynamics(q, qd, bs, ARM_HAT)
        eint = np.clip(eint + DT_SIM * (qr - q), -0.2, 0.2)
        tau = np.clip(M @ (qddr + KD * (qdr - qd) + KP * (qr - q) + KI * eint) + bias + g, -TAU_MAX, TAU_MAX)
        tv = float(np.interp(Tc, T_real, tau_d))
        p_b = ARM['base'] + np.array([b0[0], b0[1], 0.0])
        for key, val in zip(keys, (T, q.copy(), qd.copy(),
                                   to_world(tcp_pos(q, ARM)[None], p_b[None], Rz(b0[2])[None])[0],
                                   ref_at(np.array([tv]))[0][0],
                                   p_b, b0[2], tv, tau, qr,
                                   np.array([np.interp(tv, tau_d, T_d['tcp_w'][:, c]) for c in range(3)]))):
            L[key].append(val)
        qdd = forward_dynamics(q, qd, tau, bs, ARM)
        qd = qd + DT_SIM * qdd
        q = q + DT_SIM * qd
    L = {k: np.array(v) for k, v in L.items()}
    t_exec = time.perf_counter() - t0
    e_x = 1e3 * np.linalg.norm(L['tcp'] - L['xd'], axis=1)
    e_q = np.degrees(np.abs(L['q'] - L['qr']))
    e_trk = 1e3 * np.linalg.norm(L['tcp'] - L['tcp_plan'], axis=1)
    e_plan = 1e3 * np.linalg.norm(T_d['tcp_w'] - ref_at(tau_d)[0], axis=1)
    if verbose:
        print(f"  plan deviates from the reference by max {e_plan.max():.1f} mm (mean {e_plan.mean():.1f})")
        iq = int(np.argmax(e_q.max(1)))
        b_i = splB(L['T'][iq])
        print(f"  worst |q-qr| {e_q[iq].max():.1f} deg @ T_real={L['T'][iq]:.2f}s; "
              f"qd0={np.degrees(splQ(0.0, 1)).round(2)} deg/s")
        print(f"    q={np.degrees(L['q'][iq]).round(1)} qr={np.degrees(L['qr'][iq]).round(1)} "
              f"tau={L['tau'][iq].round(0)}")
        print(f"    base off={b_i[:2].round(2)} psi={np.degrees(b_i[2]):.0f}d; "
              f"qd={L['qd'][iq].round(2)}")
        print(f"  execution: tracking err vs plan max {e_trk.max():.1f} mm, joint err max {e_q.max():.2f} deg, "
              f"final |x-goal| {1e3 * np.linalg.norm(L['tcp'][-1] - goal):.1f} mm, "
              f"max|tau| {np.abs(L['tau']).max(0).round(0)} Nm  ({t_exec:.1f} s sim)", flush=True)
        if capped:
            print(f"  (replay capped at {n_steps} steps via ARM4R_REPLAY_CAP; artifacts NOT exported)", flush=True)
    return dict(L=L, e_x=e_x, e_q=e_q, e_trk=e_trk, e_plan=e_plan, t_exec=t_exec, capped=capped)


def _run_scenario_prescribed(scene, out_dir=None, make_gifs=False, make_figures=False, verbose=True):
    tag = f"[{scene['difficulty']} seed={scene['seed']}]"
    t_all = time.perf_counter()
    if verbose:
        print(f"\n{'='*84}\n {tag}  goal={scene['goal'].round(2)}  (prescribed base, local arm)\n{'='*84}")
    cfg = scene.get('cfg', {})
    from .base_route import RET_Q as _RET_Q, route_lengths, build_profile
    ret_q = np.asarray(cfg.get('ret_q', _RET_Q), float)
    K_loc = int(cfg.get('k_modes', K_MODES))
    t_dw = float(scene.get('route', {}).get('t_dwell', T_DWELL))
    pad = float(cfg.get('window_pad', 1.0))
    r_win = float(cfg.get('window_radius', 2.5))
    res = scene.get('res', RES)
    t_a, t_b = route_lengths(scene)
    phases = (t_a, t_dw, t_b, t_dw)
    TAU_F = t_a + t_dw + t_b + t_dw

    tau_d = np.linspace(0.0, TAU_F, 2001)
    off_d, psi_d = build_profile(scene, phases, tau_d)
    x_ref, phi_ref = _stitched_ref(scene, phases, ret_q, tau_d)
    ref_at = lambda tau: (np.stack([np.interp(tau, tau_d, x_ref[:, k]) for k in range(3)], -1),
                          np.interp(tau, tau_d, phi_ref))

    px = ARM['base'][0] + off_d[:, 0]
    py = ARM['base'][1] + off_d[:, 1]
    sb = scene.get('box', BOX)
    box = dict(x=(max(px.min() - r_win, sb['x'][0]), min(px.max() + r_win, sb['x'][1])),
               y=(max(py.min() - r_win, sb['y'][0]), min(py.max() + r_win, sb['y'][1])),
               z=(0.0, 2.5))
    SDF = SDFGrid(scene_occupancy(scene), res=res, box=box)
    if verbose:
        print(f"  base: t_a={t_a:.2f}s t_b={t_b:.2f}s dwell={t_dw:.2f}s TAU_F={TAU_F:.2f}s "
              f"K_loc={K_loc} pad={pad}s r_win={r_win}m", flush=True)
        print(f"    targets {np.round(scene['route']['targets'], 3).tolist()}  colocs "
              f"{[tuple(np.round(c, 3)) for c in scene['route']['colocs']]}", flush=True)
        print(f"    ret_q={np.round(ret_q, 2).tolist()}  corridor box "
              f"x={tuple(np.round(box['x'], 1))} y={tuple(np.round(box['y'], 1))}", flush=True)

    Q_d = np.tile(ret_q, (len(tau_d), 1))
    windows = [(max(0.0, t_a - pad), t_a + t_dw + pad, t_a, t_a + t_dw, scene['route']['targets'][0]),
               (TAU_F - t_dw - pad, TAU_F + pad, TAU_F - t_dw, TAU_F, scene['route']['targets'][1])]
    for (t0, t1, dw_a, dw_b, tgt) in windows:
        Qw, tauw = _optimize_window(scene, SDF, phases, ret_q, K_loc, t0, t1, dw_a, dw_b, tgt, verbose=verbose)
        m = (tau_d >= tauw[0]) & (tau_d <= tauw[-1])
        for j in range(4):
            Q_d[m, j] = np.interp(tau_d[m], tauw, Qw[:, j])

    bd = dict(off=off_d, psi=psi_d, acc=np.zeros_like(off_d),
              vel=np.zeros_like(off_d), psid=np.zeros(len(tau_d)), psidd=np.zeros(len(tau_d)))
    T_d = potentials(Q_d, x_ref, phi_ref, off_d, psi_d, bd['acc'], SDF, scene=scene, cfg=cfg)
    T_real = np.concatenate([[0], np.cumsum(0.5 * (T_d['rho'][1:] + T_d['rho'][:-1]) * np.diff(tau_d))])
    T_END = T_real[-1]
    if verbose:
        for nm, td, g in (("shelf", t_a + 0.5 * t_dw, scene['route']['targets'][0]),
                          ("table", TAU_F - 0.5 * t_dw, scene['route']['targets'][1])):
            ii = int(np.argmin(np.abs(tau_d - td)))
            print(f"  reach@{nm} (tau={tau_d[ii]:.1f}s): {1e3 * np.linalg.norm(T_d['tcp_w'][ii] - g):.1f} mm",
                  flush=True)
        print(f"  plan gaps (>0 safe): self {T_d['gs'].min():+.3f}, env {T_d['ge'].min():+.3f}, "
              f"joint {np.degrees(T_d['gl'].min()):+.1f} deg; rho_max {T_d['rho'].max():.1f}", flush=True)
        imax = int(np.argmax(T_d['rho']))
        print(f"  rho max @tau={tau_d[imax]:.2f}s: Vs={T_d['Vs'][imax]:.1f} Vf={T_d['Vf'][imax]:.1f} "
              f"Vdh={T_d['Vdh'][imax]:.1f} gs={T_d['gs'][:, imax].min():+.3f} "
              f"ge={T_d['ge'][:, imax].min():+.3f} gl={np.degrees(T_d['gl'][:, imax].min()):+.1f}deg",
              flush=True)
        if T_d['ge'].min() < 0:
            j, i = np.unravel_index(int(np.argmin(T_d['ge'])), T_d['ge'].shape)
            nm = ('PED', 'L2', 'L3', 'L4')[j // N_LINK_SAMPLES]
            print(f"  env violation: {nm} {T_d['ge'][j, i]:+.3f} m @ tau={tau_d[i]:.2f}s "
                  f"base_off={np.round(off_d[i, :2], 2).tolist()} psi={np.degrees(psi_d[i]):.0f}d", flush=True)

    _sim = _replay_stitched(Q_d, tau_d, bd, T_d, T_real, T_END, ref_at, scene['goal'], verbose)
    R = dict(scene=scene, ref={}, x_ref=x_ref, phi_ref=phi_ref, TAU_F=TAU_F, goal=scene['goal'],
             SDF=SDF, Dpath=np.array([0.0]), A_ik=np.zeros((4, K_loc)), A_opt=None, Ab_opt=None,
             hist_J=np.zeros((1, 5)), J0=(0, 0, 0, 0, 0, T_d), J1=(0, 0, 0, 0, 0, T_d),
             tau_d=tau_d, Q_d=Q_d, bd=bd, T_d=T_d, T_real=T_real, T_END=T_END, L=_sim['L'],
             e_x=_sim['e_x'], e_q=_sim['e_q'], e_trk=_sim['e_trk'], e_plan=_sim['e_plan'],
             t_opt=0.0, t_total=time.perf_counter() - t_all, ramp=None, ref_at=ref_at,
             g_err=0.0, nit=0)
    if _sim['capped']:
        R['npz_path'] = None
        return R
    R['npz_path'] = export_plan(R, out_dir)
    if verbose:
        print(f"  saved plan -> {R['npz_path']}")
    if make_figures:
        try:
            save_figures(R, out_dir)
        except Exception as e:          # noqa: BLE001
            print(f"  (figures skipped: {e})")
    return R


# =====================================================================
# 7. One scenario
# =====================================================================
def run_scenario(scene, out_dir=None, make_gifs=False, make_figures=False, verbose=True):
    tag = f"[{scene['difficulty']} seed={scene['seed']}]"
    t_all = time.perf_counter()
    if verbose:
        print(f"\n{'='*84}\n {tag}  goal={scene['goal'].round(2)}  obstacles={len(scene['obstacles'])}\n{'='*84}")
    if scene.get('route') is not None:
        # prescribed-base scenes (house) use the segmented local planner
        return _run_scenario_prescribed(scene, out_dir, make_gifs, make_figures, verbose)
    prescribed = False
    cfg = scene.get('cfg', {})
    from .base_route import RET_Q as _RET_Q
    K_arm = int(cfg.get('k_modes', K_MODES))
    ret_q = np.asarray(cfg.get('ret_q', _RET_Q), float)
    if prescribed:
        # Prescribed base (2-D A* route): the arm reference is base-relative
        # (retract during transit, reach at each dwell) rather than a whole-house
        # TCP DS, which the arm could not track.
        from .base_route import route_lengths, build_arm_reference
        ref = {}
        SDF = SDFGrid(scene_occupancy(scene), res=scene.get('res', RES), box=scene.get('box', BOX))
        t_a, t_b = route_lengths(scene)
        t_dw = float(scene.get('route', {}).get('t_dwell', T_DWELL))
        phases = (t_a, t_dw, t_b, t_dw)
        TAU_F = t_a + t_dw + t_b + t_dw
        t_ref = np.linspace(0.0, TAU_F, 2001)
        x_ref, phi_ref = build_arm_reference(scene, phases, t_ref)
        if verbose:
            tgt = scene['route']['targets']
            print(f"  prescribed base: home->shelf t_a={t_a:.2f}s, "
                  f"shelf->table t_b={t_b:.2f}s, dwell={t_dw:.2f}s, "
                  f"TAU_F={TAU_F:.2f}s, K_MODES={K_arm}", flush=True)
            for j, (c, g) in enumerate(zip(scene['route']['colocs'], tgt)):
                r_xy = float(np.hypot(g[0] - c[0], g[1] - c[1]))
                print(f"    target{j} {tuple(np.round(g, 3))} from coloc "
                      f"{tuple(np.round(np.asarray(c), 3))}: horiz {r_xy:.3f} m "
                      f"(reach {ARM['L2'] + ARM['L3'] + ARM['L4']:.2f} m), "
                      f"reach z {g[2]:.2f}", flush=True)
            print(f"    retract pose ret_q={np.round(ret_q, 2).tolist()}", flush=True)
    else:
        ref = plan_reference_multi(scene) if scene.get('targets') else plan_reference(scene)
        x_ref, phi_ref, SDF = ref['x_ref'], ref['phi_ref'], ref['SDF']
        TAU_F = (len(x_ref) - 1) * DT_REF
        t_ref = np.arange(len(x_ref)) * DT_REF
    goal = scene['goal']
    ref_at = lambda tau: (np.stack([np.interp(tau, t_ref, x_ref[:, k]) for k in range(3)], -1),
                          np.interp(tau, t_ref, phi_ref))
    t_plan = time.perf_counter() - t_all

    if prescribed:
        Dpath = np.array([0.0])
    else:
        Dpath = np.array([ik(p, f, return_D=True)[1] for p, f in zip(x_ref[::5], phi_ref[::5])])
        if verbose:
            print(f"  reference: t_f={TAU_F:.2f} s, end err={np.linalg.norm(x_ref[-1]-goal):.3f} m, "
                  f"cos(q3) along path in [{Dpath.min():+.2f}, {Dpath.max():+.2f}] "
                  f"{'OK' if np.abs(Dpath).max() <= 1 else '*** UNREACHABLE ***'}")

    s_grid = np.linspace(0, 1, N_SAMP)
    tau_s = s_grid * TAU_F
    wt = np.full(N_SAMP, tau_s[1] - tau_s[0])
    wt[[0, -1]] *= 0.5
    modes = np.arange(1, K_arm + 1)
    Km = K_arm + 1
    Kp = K_BASE + 1
    bmodes = np.arange(1, K_BASE + 1)
    sig = s_grid ** 2 * (3 - 2 * s_grid)
    # arm basis: sine modes (vanish at s=0 and s=1) + one smoothstep settle mode,
    # so the arm is NOT pinned to ramp(1) (which is an infeasible IK config)
    B_arm = np.column_stack([np.sin(np.pi * np.outer(s_grid, modes)), sig])
    Bb, dBb, ddBb = base_basis(tau_s, TAU_F, K_BASE)
    wk_arm = np.concatenate([(modes * np.pi / TAU_F) ** 4, [0.0]])
    wk_base = np.concatenate([(bmodes * np.pi / TAU_F) ** 4, [0.0]])
    ref_p_s, ref_phi_s = ref_at(tau_s)
    if prescribed:
        q_start = ret_q.copy()
        q_goal = ret_q.copy()
    else:
        q_start = ik(scene['start'], phi_ref[0])
        q_goal = ik(x_ref[-1], phi_ref[-1])
    ramp = lambda s: q_start + np.outer(s, q_goal - q_start)

    # Prescribed-base mode (`house`): the base follows a 2-D A* route (see
    # base_route.py) instead of the Fourier basis, so only the arm is optimised.
    off_s = psi_s = acc_s = None
    if prescribed:
        from .base_route import build_profile
        off_s, psi_s = build_profile(scene, phases, tau_s)
        acc_s = np.zeros((N_SAMP, 3))

    N_D = 240
    s_d = np.arange(1, N_D + 1) / (N_D + 1)
    p_d, f_d = ref_at(s_d * TAU_F)
    if prescribed:
        # the init guess must be base-relative: the base traverses ~7 m, so the
        # world reference points are far outside the arm's workspace.  Mirror
        # `potentials`: p_kin = ARM.base + Rz(psi)^T (x_ref - p_b).  During
        # transit the reference is the retract pose, so seed the init directly
        # with ret_q there (avoids an ik-branch mismatch); use ik at the dwells.
        off_d0, psi_d0 = build_profile(scene, phases, s_d * TAU_F)
        p_b0 = ARM['base'][None] + off_d0
        rel0 = np.einsum('nji,nj->ni', Rz_batch(psi_d0), p_d - p_b0)
        p_ik_d = ARM['base'][None] + rel0
        q_ik_d = np.array([ik(p, f) for p, f in zip(p_ik_d, f_d)])
        s_dt = s_d * TAU_F
        transit = (s_dt <= t_a) | ((s_dt >= t_a + t_dw) & (s_dt <= t_a + t_dw + t_b))
        q_ik_d[transit] = ret_q
    else:
        q_ik_d = np.array([ik(p, f) for p, f in zip(p_d, f_d)])
    A_ik = (dst(q_ik_d - ramp(s_d), type=1, axis=0) / (N_D + 1))[:K_arm].T

    def unpack(x):
        if prescribed:
            return x.reshape(4, Km), None
        return x[:4 * Km].reshape(4, Km), x[4 * Km:].reshape(3, Kp)

    def pen(A, Ab):
        if prescribed:
            return MU_SMOOTH_ARM * np.sum(wk_arm[None] * A ** 2), 0.0, 0.0
        return (MU_SMOOTH_ARM * np.sum(wk_arm[None] * A ** 2), MU_SMOOTH_BASE * np.sum(wk_base[None] * Ab ** 2),
                MU_AMP_BASE * np.sum(Ab ** 2))

    def eval_terms(A, Ab):
        Q = ramp(s_grid) + B_arm @ A.T
        if prescribed:
            return potentials(Q, ref_p_s, ref_phi_s, off_s, psi_s, acc_s, SDF, scene=scene, cfg=cfg)
        off = np.stack([Bb @ Ab[0], Bb @ Ab[1], np.zeros(N_SAMP)], -1)
        psi = Bb @ Ab[2]
        acc = np.stack([ddBb @ Ab[0], ddBb @ Ab[1], np.zeros(N_SAMP)], -1)
        return potentials(Q, ref_p_s, ref_phi_s, off, psi, acc, SDF, scene=scene, cfg=cfg)

    def objective(x, detail=False):
        A, Ab = unpack(x)
        T = eval_terms(A, Ab)
        J_act = trap(T['V'] * T['rho'], tau_s)
        pa, pb, pc = pen(A, Ab)
        J = J_act + pa + pb + pc
        return (J, J_act, pa, pb, pc, T) if detail else J

    def value_and_grad(x, h=1e-6):
        A, Ab = unpack(x)
        N = N_SAMP
        Q = ramp(s_grid) + B_arm @ A.T
        if prescribed:
            nst = 5
            Qs = [Q]
            for j in range(4):
                Qj = Q.copy()
                Qj[:, j] += h
                Qs.append(Qj)
            Qa = np.concatenate(Qs)
            T = potentials(Qa, np.tile(ref_p_s, (nst, 1)), np.tile(ref_phi_s, nst),
                           np.tile(off_s, (nst, 1)), np.tile(psi_s, nst),
                           np.tile(acc_s, (nst, 1)), SDF, scene=scene, cfg=cfg)
            I = (T['V'] * T['rho']).reshape(nst, N)
            dI = (I[1:] - I[0]) / h
            gA = (dI[:4] * wt) @ B_arm + 2 * MU_SMOOTH_ARM * wk_arm[None] * A
            pa, _pb, _pc = pen(A, Ab)
            return wt @ I[0] + pa, gA.ravel()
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
        I = (T['V'] * T['rho']).reshape(10, N)
        dI = (I[1:] - I[0]) / h
        gA = (dI[:4] * wt) @ B_arm + 2 * MU_SMOOTH_ARM * wk_arm[None] * A
        gb = np.zeros((3, Kp))
        gb[0] = (dI[4] * wt) @ Bb + (dI[7] * wt) @ ddBb
        gb[1] = (dI[5] * wt) @ Bb + (dI[8] * wt) @ ddBb
        gb[2] = (dI[6] * wt) @ Bb
        gb += 2 * (MU_SMOOTH_BASE * wk_base[None] + MU_AMP_BASE) * Ab
        pa, pb, pc = pen(A, Ab)
        return wt @ I[0] + pa + pb + pc, np.concatenate([gA.ravel(), gb.ravel()])

    A_ik_ext = np.column_stack([A_ik, np.zeros(4)])   # + arm settle column
    if prescribed:
        x0 = A_ik_ext.ravel()
        base_bounds = []
        bounds = [(-A_BOUND_ARM, A_BOUND_ARM)] * (4 * Km)
    else:
        x0 = np.concatenate([A_ik_ext.ravel(), np.zeros(3 * Kp)])
        init_settle = cfg.get('init_settle')      # optional base end-pose guess
        if init_settle:
            for dof, val in enumerate(init_settle):
                x0[4 * Km + dof * Kp + K_BASE] = float(val)
        bt = cfg.get('a_bound_base_t', A_BOUND_BASE_T)
        byaw = cfg.get('a_bound_base_yaw', A_BOUND_BASE_YAW)
        off_max = cfg.get('off_max', OFF_MAX)
        yaw_max = cfg.get('yaw_max', YAW_MAX)
        fix = cfg.get('fix_settle') or [None, None, None]
        def _sb(dof, loose):
            f = fix[dof]
            return (float(f[0]), float(f[1])) if f is not None else loose
        base_bounds = ([(-bt, bt)] * K_BASE + [_sb(0, (-off_max, off_max))]
                       + [(-bt, bt)] * K_BASE + [_sb(1, (-off_max, off_max))]
                       + [(-byaw, byaw)] * K_BASE + [_sb(2, (-yaw_max, yaw_max))])
        bounds = [(-A_BOUND_ARM, A_BOUND_ARM)] * (4 * Km) + base_bounds
    xt = x0 + 0.01 * np.random.default_rng(0).standard_normal(x0.size)
    g_fd = np.array([(objective(xt + 1e-6 * e) - objective(xt - 1e-6 * e)) / 2e-6 for e in np.eye(x0.size)])
    g_st = value_and_grad(xt)[1]
    g_err = np.linalg.norm(g_st - g_fd) / np.linalg.norm(g_fd)

    hist = [x0.copy()]
    t0 = time.perf_counter()
    sol = minimize(value_and_grad, x0, jac=True, method='L-BFGS-B', bounds=bounds,
                   callback=lambda xk: hist.append(xk.copy()),
                   options=dict(maxiter=MAXITER, ftol=1e-10))
    t_opt = time.perf_counter() - t0
    A_opt, Ab_opt = unpack(sol.x)
    hist_J = np.array([[*objective(xk, True)[:5]] for xk in hist])
    J0 = objective(x0, True)
    J1 = objective(sol.x, True)
    at_bound = 0.0 if prescribed else np.mean(
        np.isclose(np.abs(sol.x[4 * Km:]), np.array([b[1] for b in base_bounds]), rtol=1e-3))
    if verbose:
        print(f"  structured-vs-FD gradient rel err {g_err:.1e};  solve {t_opt:.2f} s, {sol.nit} iters "
              f"  (plan+FMM {t_plan:.1f} s)")
        _bs = dict(off=off_s, psi=psi_s) if prescribed else base_eval(Ab_opt, tau_s, TAU_F)
        print(f"  J_act {J0[1]:.4f} -> {J1[1]:.4f};  base peak |dp| = "
              f"{1e3*np.max(np.linalg.norm(_bs['off'][:, :2], axis=1)):.0f} mm, "
              f"|yaw| = {np.degrees(np.max(np.abs(_bs['psi']))):.1f} deg, "
              f"coefficients at bound: {100*at_bound:.0f}%")
        print(f"  min gaps (IK init -> optimum): self {J0[5]['gs'].min():+.3f} -> {J1[5]['gs'].min():+.3f}, "
              f"env {J0[5]['ge'].min():+.3f} -> {J1[5]['ge'].min():+.3f}, "
              f"joint {np.degrees(J0[5]['gl'].min()):+.0f} -> {np.degrees(J1[5]['gl'].min()):+.0f} deg;  "
              f"rho max {J1[5]['rho'].max():.2f}")

    tau_d = np.linspace(0, TAU_F, 2001)
    sd = tau_d / TAU_F
    B_arm_d = np.column_stack([np.sin(np.pi * np.outer(sd, modes)), sd ** 2 * (3 - 2 * sd)])
    Q_d = ramp(sd) + B_arm_d @ A_opt.T
    if prescribed:
        off_d, psi_d = build_profile(scene, phases, tau_d)
        bd = dict(off=off_d, psi=psi_d, acc=np.zeros_like(off_d),
                  vel=np.zeros_like(off_d), psid=np.zeros(len(tau_d)), psidd=np.zeros(len(tau_d)))
    else:
        bd = base_eval(Ab_opt, tau_d, TAU_F)
    ref_p_d, ref_phi_d = ref_at(tau_d)
    T_d = potentials(Q_d, ref_p_d, ref_phi_d, bd['off'], bd['psi'], bd['acc'], SDF, scene=scene, cfg=cfg)
    T_real = np.concatenate([[0], np.cumsum(0.5 * (T_d['rho'][1:] + T_d['rho'][:-1]) * np.diff(tau_d))])
    T_END = T_real[-1]
    if verbose and prescribed:
        for nm, td, g in (("shelf", t_a + t_dw, scene['route']['targets'][0]),
                          ("table", TAU_F, scene['route']['targets'][1])):
            ii = int(np.argmin(np.abs(tau_d - td)))
            print(f"  planned reach@{nm} (tau={tau_d[ii]:.1f}s): "
                  f"{1e3*np.linalg.norm(T_d['tcp_w'][ii] - g):.1f} mm", flush=True)
        print(f"  plan gaps (>0 safe): self {T_d['gs'].min():+.3f}, env {T_d['ge'].min():+.3f}, "
              f"joint {np.degrees(T_d['gl'].min()):+.1f} deg;  rho_max {T_d['rho'].max():.1f}", flush=True)
        if T_d['ge'].min() < 0:
            j, i = np.unravel_index(int(np.argmin(T_d['ge'])), T_d['ge'].shape)
            nm = ('PED', 'L2', 'L3', 'L4')[j // N_LINK_SAMPLES]
            print(f"  env violation: {nm} gap {T_d['ge'][j, i]:+.3f} m @ tau={tau_d[i]:.2f}s "
                  f"[t_a={t_a:.1f} d1=[{t_a:.1f},{t_a + t_dw:.1f}] "
                  f"transit=[{t_a + t_dw:.1f},{t_a + t_dw + t_b:.1f}] "
                  f"d2=[{TAU_F - t_dw:.1f},{TAU_F:.1f}]]  "
                  f"base_off={np.round(bd['off'][i, :2], 2).tolist()} "
                  f"psi={np.degrees(bd['psi'][i]):.0f}d", flush=True)
        if T_d['gl'].min() < 0:
            jn, ii = np.unravel_index(int(np.argmin(T_d['gl'])), T_d['gl'].shape)
            print(f"  joint violation: joint {jn % 4} margin "
                  f"{np.degrees(T_d['gl'][jn, ii]):+.1f} deg @ tau={tau_d[ii]:.2f}s", flush=True)
    splQ = CubicSpline(T_real, Q_d)
    splB = CubicSpline(T_real, np.stack([bd['off'][:, 0], bd['off'][:, 1], bd['psi']], -1))

    n_steps_full = int((T_END + T_HOLD) / DT_SIM)
    cap = int(os.environ.get('ARM4R_REPLAY_CAP', '0') or 0)
    n_steps = min(n_steps_full, cap) if cap > 0 else n_steps_full
    capped = n_steps < n_steps_full
    q = Q_d[0].copy()
    qd = splQ(0.0, 1).copy()
    t0 = time.perf_counter()
    if verbose:
        print(f"  replay: T_END={T_END:.1f}s, {n_steps}"
              f"{'/' + str(n_steps_full) if capped else ''} steps @ DT_SIM={DT_SIM}; "
              f"rho max {T_d['rho'].max():.1f}, mean {T_d['rho'].mean():.1f} "
              f"(rho=1 -> {TAU_F:.1f}s)", flush=True)
    keys = ('T', 'q', 'qd', 'tcp', 'xd', 'p_b', 'psi', 'tv', 'tau', 'qr', 'tcp_plan')
    eint = np.zeros(4)
    L = {k: [] for k in keys}
    for k in range(n_steps):
        if verbose and k and k % 20000 == 0:
            print(f"    replay {100.0 * k / n_steps:5.1f}%  ({time.perf_counter() - t0:.0f}s)", flush=True)
        T = k * DT_SIM
        moving = T < T_END
        Tc = min(T, T_END)
        qr, qdr, qddr = splQ(Tc), (splQ(Tc, 1) if moving else np.zeros(4)), (splQ(Tc, 2) if moving else np.zeros(4))
        b0, b1, b2 = splB(Tc), (splB(Tc, 1) if moving else np.zeros(3)), (splB(Tc, 2) if moving else np.zeros(3))
        bs = dict(psi=b0[2], psid=b1[2], psidd=b2[2], v=(b1[0], b1[1]), a=(b2[0], b2[1]))
        M, bias, g = joint_dynamics(q, qd, bs, ARM_HAT)
        eint = np.clip(eint + DT_SIM * (qr - q), -0.2, 0.2)
        tau = np.clip(M @ (qddr + KD * (qdr - qd) + KP * (qr - q) + KI * eint) + bias + g, -TAU_MAX, TAU_MAX)
        tv = float(np.interp(Tc, T_real, tau_d))
        p_b = ARM['base'] + np.array([b0[0], b0[1], 0.0])
        for key, val in zip(keys, (T, q.copy(), qd.copy(),
                                   to_world(tcp_pos(q, ARM)[None], p_b[None], Rz(b0[2])[None])[0],
                                   ref_at(np.array([tv]))[0][0],
                                   p_b, b0[2], tv, tau, qr,
                                   np.array([np.interp(tv, tau_d, T_d['tcp_w'][:, c]) for c in range(3)]))):
            L[key].append(val)
        qdd = forward_dynamics(q, qd, tau, bs, ARM)
        qd = qd + DT_SIM * qdd
        q = q + DT_SIM * qd
    L = {k: np.array(v) for k, v in L.items()}
    t_exec = time.perf_counter() - t0
    e_x = 1e3 * np.linalg.norm(L['tcp'] - L['xd'], axis=1)
    e_q = np.degrees(np.abs(L['q'] - L['qr']))
    e_trk = 1e3 * np.linalg.norm(L['tcp'] - L['tcp_plan'], axis=1)
    e_plan = 1e3 * np.linalg.norm(T_d['tcp_w'] - ref_at(tau_d)[0], axis=1)
    if verbose:
        print(f"  plan deviates from the DS reference by max {e_plan.max():.1f} mm (mean {e_plan.mean():.1f})")
        print(f"  execution: T_end={T_END:.2f} s (t_f={TAU_F:.2f}), tracking err vs plan max {e_trk.max():.1f} mm, "
              f"joint err max {e_q.max():.2f} deg, final |x-goal| {1e3*np.linalg.norm(L['tcp'][-1]-goal):.1f} mm,  "
              f"max|tau| {np.abs(L['tau']).max(0).round(0)} Nm  ({t_exec:.1f} s sim)")

    R = dict(scene=scene, ref=ref, x_ref=x_ref, phi_ref=phi_ref, TAU_F=TAU_F, goal=goal, SDF=SDF, Dpath=Dpath,
             A_ik=A_ik, A_opt=A_opt, Ab_opt=Ab_opt, hist_J=hist_J, J0=J0, J1=J1, tau_d=tau_d, Q_d=Q_d, bd=bd, T_d=T_d,
             T_real=T_real, T_END=T_END, L=L, e_x=e_x, e_q=e_q, e_trk=e_trk, e_plan=e_plan,
             t_opt=t_opt, t_total=time.perf_counter() - t_all,
             ramp=ramp, ref_at=ref_at, g_err=g_err, nit=sol.nit)

    if capped:
        if verbose:
            print(f"  (replay capped at {n_steps} steps via ARM4R_REPLAY_CAP; "
                  f"artifacts NOT exported)", flush=True)
        R['npz_path'] = None
        return R
    R['npz_path'] = export_plan(R, out_dir)
    if verbose:
        print(f"  saved plan -> {R['npz_path']}")
    if make_figures:
        save_figures(R, out_dir)
    return R


def export_plan(R, out_dir=None):
    """Write everything the Gazebo runtime needs to replay the plan."""
    out_dir = out_dir or default_data_dir()
    os.makedirs(out_dir, exist_ok=True)
    scene = R['scene']
    obs = scene['obstacles']
    obs_centers = np.array([c for c, _ in obs], float) if obs else np.zeros((0, 3))
    obs_radii = np.array([r for _, r in obs], float) if obs else np.zeros((0,))
    path = os.path.join(out_dir, f"trajectory_{scene['difficulty']}.npz")
    np.savez(
        path,
        # time base (real time already integrates the rho time-dilation)
        T_real=R['T_real'], tau_d=R['tau_d'],
        # arm trajectory
        Q_d=R['Q_d'],
        # base plan (evaluated on the virtual grid, indexed by T_real)
        bd_off=R['bd']['off'][:, :2], bd_psi=R['bd']['psi'],
        bd_off_vel=R['bd']['vel'][:, :2], bd_psi_vel=R['bd']['psid'],
        # planned TCP world path for runtime validation
        tcp_w=R['T_d']['tcp_w'], x_ref=R['x_ref'], phi_ref=R['phi_ref'],
        # scene / spawn data
        obs_centers=obs_centers, obs_radii=obs_radii,
        obs_walls=np.array(scene.get('walls') or [], float).reshape(-1, 4),
        box=np.array([[c[0], c[1]] for c in (scene.get('box') or BOX).values()], float).reshape(-1),
        targets=np.array(scene.get('targets') or [], float).reshape(-1, 3),
        start=scene['start'], goal=scene['goal'], base=ARM['base'],
        q_start=R['Q_d'][0],
        tau_max=TAU_MAX,
        meta=np.array([scene['seed'], R['TAU_F'], R['T_END'], R['scene']['difficulty'] == 'hard'], dtype=float),
        **({'occ2d': scene['occ2d'].astype(np.uint8),
            'occ_meta': np.array([scene['occ2d_meta']['res'], scene['occ2d_meta']['x0'],
                                  scene['occ2d_meta']['y1'], scene['occ2d_meta']['nrows'],
                                  scene['occ2d_meta']['ncols']], float)}
           if scene.get('occ2d') is not None else {}),
    )
    # Gazebo preparation: aligned URDF, scenario world, trajectory CSV.
    urdf_path = export_gazebo_urdf(os.path.join(out_dir, 'arm4r_gazebo.urdf'))
    world_path = os.path.join(out_dir, f'gazebo_scene_{scene["difficulty"]}.world')
    if scene.get('route') is not None:
        # house: use the packaged AWS small_house.world (models via GAZEBO_MODEL_PATH)
        from .aws_house import _house_dir
        with open(os.path.join(_house_dir(), 'worlds', 'small_house.world')) as fsrc:
            with open(world_path, 'w') as fdst:
                fdst.write(fsrc.read())
    else:
        export_gazebo_world(obs_centers, obs_radii, world_path,
                            world_name=f'scenario_{scene["difficulty"]}',
                            walls=scene.get('walls'))
    export_gazebo_trajectory(R, os.path.join(out_dir, f'trajectory_{scene["difficulty"]}.csv'))
    # Mechanical dynamic model extracted from that URDF, for the solver.
    try:
        from .urdf_tools import model_from_urdf
        with open(os.path.join(out_dir, 'model.json'), 'w') as f:
            json.dump(model_from_urdf(urdf_path), f, indent=2)
    except Exception as e:          # noqa: BLE001
        print(f'  (model.json not written: {e})')
    return path


# =====================================================================
# 7b. Gazebo preparation: coordinate helpers + URDF / world / CSV export
# =====================================================================
def quat_wxyz_to_ros_xyzw(q_wxyz):
    """Internal (w, x, y, z) quaternion -> ROS/Gazebo (x, y, z, w)."""
    q = np.asarray(q_wxyz, float)
    return np.array([q[1], q[2], q[3], q[0]])


def quat_to_euler_rpy(q_wxyz):
    """(w, x, y, z) quaternion -> (roll, pitch, yaw)."""
    w, x, y, z = np.asarray(q_wxyz, float)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def build_gazebo_urdf(controllers_yaml='$(find arm4r_gazebo)/config/controllers.yaml'):
    """Gazebo-ready URDF.

        base_link (platform) --j0_yaw--> pedestal --j1--> upper_arm --j2--> forearm
                  --j3--> wrist --fixed--> tcp

    The platform is a mobile base driven by ``gazebo_ros_planar_move`` (/cmd_vel =
    forward/back + turn), which holds z/roll/pitch so the robot stays upright; the
    pedestal rotates with the shoulder yaw (matches arm_model).  Includes
    <ros2_control> (arm effort) and the controller plugin.
    """
    P = ARM
    r, r_link, r_ped = P['r'], R_LINK, R_PED
    L1, L2, L3, L4 = P['L1'], P['L2'], P['L3'], P['L4']
    m1, m2, m3, m4 = P['m1'], P['m2'], P['m3'], P['m4']
    bx, by = float(P['base'][0]), float(P['base'][1])
    I1x = m1 * (3 * r * r + L1 * L1) / 12.0
    I1z = 0.5 * m1 * r * r
    rod = lambda m, L: (0.5 * m * r * r, m * (3 * r * r + L * L) / 12.0)

    def link_rod(name, m, L, colour):
        ix, iy = rod(m, L)
        return (f'  <link name="{name}"><inertial><origin xyz="{L/2:.6f} 0 0"/>'
                f'<mass value="{m}"/><inertia ixx="{ix!r}" iyy="{iy!r}" izz="{iy!r}" '
                f'ixy="0" ixz="0" iyz="0"/></inertial>'
                f'<visual><origin xyz="{L/2:.6f} 0 0" rpy="0 1.5707963 0"/><geometry>'
                f'<cylinder radius="{r_link}" length="{L}"/></geometry>'
                f'<material name="{colour}"><color rgba="{colour_rgba(colour)}"/></material></visual>'
                f'<collision><origin xyz="{L/2:.6f} 0 0" rpy="0 1.5707963 0"/><geometry>'
                f'<cylinder radius="{r_link}" length="{L}"/></geometry></collision></link>')

    def rev(name, parent, child, origin, axis, i):
        return (f'  <joint name="{name}" type="revolute"><parent link="{parent}"/>'
                f'<child link="{child}"/><origin xyz="{origin}" rpy="0 0 0"/>'
                f'<axis xyz="{axis}"/><limit lower="{Q_MIN[i]:.9f}" upper="{Q_MAX[i]:.9f}" '
                f'effort="{TAU_MAX[i]:.1f}" velocity="3.0"/>'
                f'<dynamics damping="{P["b"][i]:.4f}" friction="0.0"/></joint>')

    m_platform, Ixy, Iz = 2000.0, 1000.0, 20000.0
    parts = [
        '<?xml version="1.0"?>',
        '<robot name="arm4r">',
        # ---- platform (mobile base root; planar_move drives x,y,yaw) ----
        f'  <link name="base_link"><inertial><origin xyz="0 0 0.05"/><mass value="{m_platform}"/>'
        f'<inertia ixx="{Ixy}" iyy="{Ixy}" izz="{Iz}" ixy="0" ixz="0" iyz="0"/></inertial>'
        '<visual><origin xyz="0 0 0.05"/><geometry><box size="0.30 0.30 0.10"/></geometry>'
        '<material name="grey"><color rgba="0.4 0.4 0.4 1"/></material></visual>'
        '<collision><origin xyz="0 0 0.05"/><geometry><box size="0.30 0.30 0.10"/></geometry>'
        '</collision></link>',
        # ---- column (pedestal) rotates with the shoulder yaw ----
        f'  <link name="pedestal"><inertial><origin xyz="0 0 {L1/2:.6f}"/><mass value="{m1}"/>'
        f'<inertia ixx="{I1x!r}" iyy="{I1x!r}" izz="{I1z!r}" ixy="0" ixz="0" iyz="0"/>'
        f'</inertial><visual><origin xyz="0 0 {L1/2:.6f}"/><geometry>'
        f'<cylinder radius="{r_ped}" length="{L1}"/></geometry>'
        f'<material name="grey"><color rgba="0.4 0.4 0.4 1"/></material></visual>'
        f'<collision><origin xyz="0 0 {L1/2:.6f}"/><geometry>'
        f'<cylinder radius="{r_ped}" length="{L1}"/></geometry></collision></link>',
        rev('j0_yaw', 'base_link', 'pedestal', '0 0 0', '0 0 1', 0),
        link_rod('upper_arm', m2, L2, 'blue'),
        rev('j1_shoulder_pitch', 'pedestal', 'upper_arm', f'0 0 {L1}', '0 -1 0', 1),
        link_rod('forearm', m3, L3, 'orange'),
        rev('j2_elbow', 'upper_arm', 'forearm', f'{L2} 0 0', '0 -1 0', 2),
        link_rod('wrist', m4, L4, 'green'),
        rev('j3_wrist', 'forearm', 'wrist', f'{L3} 0 0', '0 -1 0', 3),
        '  <link name="tcp"/>',
        f'  <joint name="wrist_to_tcp" type="fixed"><parent link="wrist"/><child link="tcp"/>'
        f'<origin xyz="{L4} 0 0" rpy="0 0 0"/></joint>',
        # ---- ros2_control: arm = effort ----
        '  <ros2_control name="Arm4RSystem" type="system"><hardware>'
        '<plugin>gazebo_ros2_control/GazeboSystem</plugin></hardware>',
    ]
    for aj in ('j0_yaw', 'j1_shoulder_pitch', 'j2_elbow', 'j3_wrist'):
        parts.append(f'    <joint name="{aj}"><command_interface name="effort"/>'
                     f'<command_interface name="position"/>'
                     f'<state_interface name="position"/><state_interface name="velocity"/>'
                     f'<state_interface name="effort"/></joint>')
    parts.append('  </ros2_control>')
    parts.append('  <gazebo><plugin name="planar_move" filename="libgazebo_ros_planar_move.so">'
                 '<ros><namespace>/</namespace><remapping>cmd_vel:=cmd_vel</remapping>'
                 '<remapping>odom:=odom</remapping></ros>'
                 '<odometry_frame>odom</odometry_frame>'
                 '<robot_base_frame>base_link</robot_base_frame></plugin></gazebo>')
    parts.append('  <gazebo><plugin filename="libgazebo_ros2_control.so" name="gazebo_ros2_control">'
                 f'<parameters>{controllers_yaml}</parameters></plugin></gazebo>')
    parts.append('</robot>')
    return '\n'.join(parts)


def colour_rgba(name):
    return {'blue': '0.2 0.5 0.9 1', 'orange': '0.9 0.5 0.2 1',
            'green': '0.2 0.8 0.3 1'}.get(name, '0.4 0.4 0.4 1')


def export_gazebo_urdf(path):
    with open(path, 'w') as f:
        f.write(build_gazebo_urdf())
    return path


def export_gazebo_world(obs_centers, obs_radii, path, world_name='default', walls=None):
    obs = []
    for i in range(len(obs_radii)):
        c = obs_centers[i]
        obs.append(
            f'    <model name="obs{i}">\n'
            f'      <static>true</static>\n'
            f'      <pose>{float(c[0]):.6f} {float(c[1]):.6f} {float(c[2]):.6f} 0 0 0</pose>\n'
            f'      <link name="l">\n'
            f'        <collision name="c"><geometry><sphere><radius>{float(obs_radii[i]):.6f}'
            f'</radius></sphere></geometry></collision>\n'
            f'        <visual name="v"><geometry><sphere><radius>{float(obs_radii[i]):.6f}'
            f'</radius></sphere></geometry><material><ambient>0.7 0.7 0.7 1</ambient></material>'
            f'</visual>\n      </link>\n    </model>')
    wall_h, wall_zc = 1.6, 0.8
    for i, (x0, y0, x1, y1) in enumerate(walls or []):
        sx, sy = float(x1 - x0), float(y1 - y0)
        cx, cy = float((x0 + x1) / 2), float((y0 + y1) / 2)
        obs.append(
            f'    <model name="wall{i}">\n'
            f'      <static>true</static>\n'
            f'      <pose>{cx:.6f} {cy:.6f} {wall_zc:.6f} 0 0 0</pose>\n'
            f'      <link name="l">\n'
            f'        <collision name="c"><geometry><box><size>{sx:.6f} {sy:.6f} {wall_h:.6f}'
            f'</size></box></geometry></collision>\n'
            f'        <visual name="v"><geometry><box><size>{sx:.6f} {sy:.6f} {wall_h:.6f}'
            f'</size></box></geometry><material><ambient>0.55 0.5 0.45 1</ambient></material>'
            f'</visual>\n      </link>\n    </model>')
    world = (
        '<?xml version="1.0" ?>\n'
        '<sdf version="1.6">\n'
        f'  <world name="{world_name}">\n'
        '    <include><uri>model://ground_plane</uri></include>\n'
        '    <include><uri>model://sun</uri></include>\n'
        '    <physics type="ode"><max_step_size>0.001</max_step_size>'
        '<real_time_factor>1.0</real_time_factor><real_time_update_rate>1000</real_time_update_rate>'
        '</physics>\n'
        + '\n'.join(obs) + '\n'
        '  </world>\n</sdf>\n')
    with open(path, 'w') as f:
        f.write(world)
    return path


def export_gazebo_trajectory(R, path):
    L = R['L']
    base = ARM['base']
    T = L['T']
    dx = L['p_b'][:, 0] - base[0]
    dy = L['p_b'][:, 1] - base[1]
    psi = L['psi']
    data = np.column_stack([T, dx, dy, psi, L['q'], L['qd'], L['tau']])
    header = ('time,base_x,base_y,base_yaw,q1,q2,q3,q4,'
              'qd1,qd2,qd3,qd4,tau1,tau2,tau3,tau4')
    np.savetxt(path, data, delimiter=',', fmt='%.6f', header=header, comments='')
    return path


# =====================================================================
# 8. Plot helpers (optional; off by default for headless runs)
# =====================================================================
def save_figures(R, out_dir):
    out_dir = out_dir or default_data_dir()
    figs = {
        f"{R['scene']['difficulty']}_debug": scenario_figure(R),
        f"{R['scene']['difficulty']}_potential": potential_figure(R),
        f"{R['scene']['difficulty']}_3d": scene3d_figure(R),
        f"{R['scene']['difficulty']}_collision": collision_figure(R),
    }
    for name, f in figs.items():
        f.savefig(os.path.join(out_dir, f"testbed_{name}.png"), dpi=75, bbox_inches='tight')
        plt.close(f)


def arm_world_chain(q, p_b, psi):
    R = Rz(psi)[None]
    pts = [ARM['base'], *joint_positions(q, ARM)]
    return np.array([to_world(p[None], p_b[None], R)[0] for p in pts])


def scenario_figure(R):
    s, L = R['scene'], R['L']
    tau_d = R['tau_d']
    T_d = R['T_d']
    fig, axs = plt.subplots(3, 4, figsize=(23, 15), layout='constrained')
    fig.suptitle(f"DEBUG - {s['difficulty']} (seed {s['seed']})", fontsize=13)
    reach = ARM['L2'] + ARM['L3'] + ARM['L4']
    snaps = np.linspace(0, len(L['q']) - 1, 7).astype(int)
    ax = axs[0, 0]
    for c, r in s['obstacles']:
        ax.add_patch(plt.Circle(c[:2], r, color='0.7'))
    ax.add_patch(plt.Circle(ARM['base'][:2], reach, fill=False, ls='--', color='k', alpha=.5))
    ax.plot(R['x_ref'][:, 0], R['x_ref'][:, 1], 'b--', lw=2, label='FMM-DS reference')
    ax.plot(L['tcp'][:, 0], L['tcp'][:, 1], 'r-', lw=2, label='executed TCP')
    ax.plot(L['p_b'][:, 0], L['p_b'][:, 1], 'k-', lw=1.5, label='base origin')
    for i in snaps:
        ch = arm_world_chain(L['q'][i], L['p_b'][i], L['psi'][i])
        ax.plot(ch[:, 0], ch[:, 1], '-', color='tab:orange', alpha=.35)
    ax.plot(*s['start'][:2], 'go', ms=8)
    ax.plot(*s['goal'][:2], 'k*', ms=15, mec='gold', mew=2)
    ax.set_xlim(-2.0, 1.2)
    ax.set_ylim(-1.5, 1.4)
    ax.set_aspect('equal')
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    ax.set_title(f"top view  plan dev {R['e_plan'].max():.0f} mm, tracking {R['e_trk'].max():.0f} mm", fontsize=10)
    ax = axs[0, 1]
    for c, r in s['obstacles']:
        ax.add_patch(plt.Circle((c[0], c[2]), r, color='0.7'))
    ax.plot(R['x_ref'][:, 0], R['x_ref'][:, 2], 'b--', lw=2)
    ax.plot(L['tcp'][:, 0], L['tcp'][:, 2], 'r-', lw=2)
    for i in snaps:
        ch = arm_world_chain(L['q'][i], L['p_b'][i], L['psi'][i])
        ax.plot(ch[:, 0], ch[:, 2], '-', color='tab:orange', alpha=.4)
    ax.axhline(0, color='k')
    ax.plot(s['start'][0], s['start'][2], 'go')
    ax.plot(s['goal'][0], s['goal'][2], 'k*', ms=15, mec='gold')
    ax.set_xlim(-2.0, 1.2)
    ax.set_ylim(-0.1, 1.5)
    ax.set_aspect('equal')
    ax.grid(alpha=.3)
    ax.set_title('side view (x-z)', fontsize=10)
    ax = axs[0, 2]
    ax.semilogy(tau_d, T_d['Vdh'] + 1e-9, label='V_DH')
    ax.semilogy(tau_d, T_d['Vs'], label='V_sing')
    ax.semilogy(tau_d, T_d['Vf'] + 1e-9, label='V_self+env+lim')
    ax.semilogy(tau_d, T_d['V'], 'k', lw=2, label='V total')
    ax.set_ylim(1e-8, None)
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title('potential terms (virtual time)', fontsize=10)
    ax = axs[0, 3]
    ax.plot(np.arange(len(R['Dpath'])) * 5 * DT_REF, R['Dpath'], 'b')
    ax.axhline(1, color='r')
    ax.axhline(-1, color='r')
    ax.set_title('IK feasibility: cos(q3) along reference', fontsize=10)
    ax.set_xlabel('virtual t [s]')
    ax.grid(alpha=.3)
    ax = axs[1, 0]
    ax.plot(tau_d, np.minimum(T_d['gs'].min(0), .5), label='min self gap')
    ax.plot(tau_d, np.minimum(T_d['ge'].min(0), .5), label='min env gap')
    ax.plot(tau_d, np.minimum(T_d['gl'].min(0), .5), label='min joint margin [rad]')
    ax.plot(tau_d, np.minimum(T_d['gb'].min(0), .5), label='base limit gap')
    ax.axhline(0, color='r')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title('clearance gaps (>0 safe)', fontsize=10)
    ax = axs[1, 1]
    ax.plot(tau_d, 1e3 * R['bd']['off'][:, 0], label='base x [mm]')
    ax.plot(tau_d, 1e3 * R['bd']['off'][:, 1], label='base y [mm]')
    ax.plot(tau_d, np.degrees(R['bd']['psi']), label='yaw [deg]')
    for v in (1e3 * A_BOUND_BASE_T, -1e3 * A_BOUND_BASE_T):
        ax.axhline(v, color='gray', ls=':')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title('base DOF', fontsize=10)
    ax = axs[1, 2]
    for j in range(4):
        ax.plot(tau_d, np.degrees(R['Q_d'][:, j]), label=f'q{j+1}')
    ax.set_title('joint angles', fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax = axs[1, 3]
    hj = R['hist_J']
    it = np.arange(len(hj))
    for k, nm in enumerate(('J total', 'J_act', 'smooth arm', 'smooth base', 'amp base')):
        ax.semilogy(it, hj[:, k] + 1e-12, label=nm)
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title(f"optimiser history ({R['nit']} iters, {R['t_opt']:.1f} s)", fontsize=10)
    ax = axs[2, 0]
    ax.plot(tau_d, T_d['rho'], label='rho')
    ax.plot(tau_d, 1 / T_d['rho'], label='tdot')
    ax.plot(tau_d, R['T_real'] / max(R['T_real'][-1], 1e-9), label='T(t)/T_end')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title(f"time dilation (rho max {T_d['rho'].max():.2f}, T_end/t_f = {R['T_END']/R['TAU_F']:.2f})", fontsize=10)
    ax = axs[2, 1]
    ax.plot(L['T'], R['e_trk'], label='TCP err vs plan [mm]')
    ax.plot(L['T'], R['e_x'], label='TCP err vs DS reference [mm]')
    ax.plot(L['T'], R['e_q'].max(1) * 10, label='max joint err [0.1 deg]')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title('execution tracking error', fontsize=10)
    ax.set_xlabel('real T [s]')
    ax = axs[2, 2]
    ax.plot(L['T'], L['tau'])
    ax.legend(['t1', 't2', 't3', 't4'], fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title('torques [Nm]', fontsize=10)
    ax.set_xlabel('real T [s]')
    ax = axs[2, 3]
    ax.plot(L['T'], L['tv'], label='virtual t(T)')
    ax.plot(L['T'], L['T'], 'k:', label='T')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax.set_title('virtual vs real time', fontsize=10)
    ax.set_xlabel('real T [s]')
    return fig


def potential_figure(R):
    s, L, T_d, ref, SDF = R['scene'], R['L'], R['T_d'], R['ref'], R['SDF']
    goal, tau_d = R['goal'], R['tau_d']
    fig, axs = plt.subplots(2, 4, figsize=(23, 11), layout='constrained')
    fig.suptitle(f"POTENTIAL FIELDS - {s['difficulty']} (seed {s['seed']})", fontsize=13)
    rng = SDF.rng
    U = ref['U']
    Umax = np.nanmax(U)

    def world_slice(ax, kind, idx, title, show='U'):
        if kind == 'top':
            F = (U[:, :, idx] if show == 'U' else SDF.sdf[:, :, idx])
            fr, a, b = ref['free'][:, :, idx], rng[0], rng[1]
            fixed = rng[2][idx]
        else:
            F = (U[:, idx, :] if show == 'U' else SDF.sdf[:, idx, :])
            fr, a, b = ref['free'][:, idx, :], rng[0], rng[2]
            fixed = rng[1][idx]
        ext = [a[0], a[-1], b[0], b[-1]]
        ax.imshow(np.where(fr, 0.0, 1.0).T, origin='lower', extent=ext, cmap='Greys', vmin=0, vmax=1.6)
        if show == 'U':
            im = ax.imshow(F.T, origin='lower', extent=ext, cmap='viridis', vmin=0, vmax=Umax)
            ax.contour(a, b, F.T, levels=np.linspace(0, Umax, 21), colors='w', linewidths=.4)
            sa, sb = a[::3], b[::3]
            u = np.zeros((len(sb), len(sa)))
            w = np.zeros_like(u)
            m = np.ones_like(u, bool)
            for ib, bv in enumerate(sb):
                for ia, av in enumerate(sa):
                    if not fr[ia * 3, ib * 3]:
                        continue
                    p = np.array([av, bv, fixed]) if kind == 'top' else np.array([av, fixed, bv])
                    vv = ref['f_ds'](p, cbf=False)[0]
                    u[ib, ia], w[ib, ia] = (vv[0], vv[1]) if kind == 'top' else (vv[0], vv[2])
                    m[ib, ia] = False
            ax.streamplot(sa, sb, np.ma.array(u, mask=m), np.ma.array(w, mask=m),
                          color='k', linewidth=.5, density=1.3, arrowsize=.6)
        else:
            im = ax.imshow(F.T, origin='lower', extent=ext, cmap='RdBu', vmin=-0.6, vmax=0.6)
            ax.contour(a, b, F.T, levels=[0, M_SAFE], colors=['k', 'm'], linewidths=1)
        i1, i2 = (0, 1) if kind == 'top' else (0, 2)
        ax.plot(R['x_ref'][:, i1], R['x_ref'][:, i2], 'b-', lw=2)
        ax.plot(L['tcp'][:, i1], L['tcp'][:, i2], 'r--', lw=1.8)
        ax.plot(s['start'][i1], s['start'][i2], 'go')
        ax.plot(goal[i1], goal[i2], 'r*', ms=14)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('x')
        ax.set_ylabel('y' if kind == 'top' else 'z')
        return im

    kg = int(np.argmin(np.abs(rng[2] - goal[2])))
    jg = int(np.argmin(np.abs(rng[1] - goal[1])))
    world_slice(axs[0, 0], 'top', kg, f"FMM potential U + DS streamlines, z={rng[2][kg]:.2f}")
    im = world_slice(axs[0, 1], 'side', jg, f"FMM potential U, y={rng[1][jg]:.2f}")
    fig.colorbar(im, ax=axs[0, 1], shrink=.8, label='U [m]')
    im = world_slice(axs[0, 2], 'top', kg, "signed distance (black 0, magenta M_SAFE)", show='sdf')
    fig.colorbar(im, ax=axs[0, 2], shrink=.8, label='sdf [m]')

    im_ = len(tau_d) // 2
    tm = tau_d[im_]
    Qm = R['Q_d'][im_]
    ref_p, ref_phi = R['ref_at'](np.array([tm]))
    off_m, psi_m = R['bd']['off'][im_:im_ + 1], R['bd']['psi'][im_:im_ + 1]
    g2 = np.radians(np.linspace(-100, 40, 100))
    g3 = np.radians(np.linspace(-150, 150, 130))
    Q2, Q3 = np.meshgrid(g2, g3, indexing='ij')
    n = Q2.size
    Qg = np.stack([np.full(n, Qm[0]), Q2.ravel(), Q3.ravel(), ref_phi[0] - Q2.ravel() - Q3.ravel()], -1)
    Tg = potentials(Qg, np.repeat(ref_p, n, 0), np.repeat(ref_phi, n), np.repeat(off_m, n, 0),
                    np.repeat(psi_m, n), np.zeros((n, 3)), SDF)
    sh = Q2.shape
    ext = [np.degrees(g2[0]), np.degrees(g2[-1]), np.degrees(g3[0]), np.degrees(g3[-1])]
    panels = [("log10 V_DH", np.log10(Tg['Vdh'].reshape(sh) + 1e-6), 'viridis'),
              ("V_sing (clipped)", np.clip(Tg['Vs'].reshape(sh), 0, np.percentile(Tg['Vs'], 98)), 'magma'),
              ("log10(1+V_self+env+lim)", np.log10(1 + Tg['Vf'].reshape(sh)), 'inferno'),
              ("time rate tdot=1/rho", 1 / Tg['rho'].reshape(sh), 'cividis')]
    for k, (ttl, D, cm) in enumerate(panels):
        ax = axs[1, k]
        im = ax.imshow(D.T, origin='lower', extent=ext, aspect='auto', cmap=cm)
        ax.plot(np.degrees(R['Q_d'][:, 1]), np.degrees(R['Q_d'][:, 2]), 'r-', lw=1.8)
        ax.plot(np.degrees(Qm[1]), np.degrees(Qm[2]), 'co')
        ax.set_title(f"C-space @ t={tm:.2f}s: {ttl}", fontsize=10)
        ax.set_xlabel('q2 [deg]')
        ax.set_ylabel('q3 [deg]')
        fig.colorbar(im, ax=ax, shrink=.8)
    ax = axs[0, 3]
    gx = np.linspace(-0.4, 0.4, 41)
    BX, BY = np.meshgrid(gx, gx, indexing='ij')
    n = BX.size
    offg = np.stack([BX.ravel(), BY.ravel(), np.zeros(n)], -1)
    Tb = potentials(np.tile(Qm, (n, 1)), np.repeat(ref_p, n, 0), np.repeat(ref_phi, n),
                    offg, np.full(n, psi_m[0]), np.zeros((n, 3)), SDF)
    im = ax.imshow(np.log10(Tb['V'].reshape(BX.shape) + 1e-6).T, origin='lower',
                   extent=[-400, 400, -400, 400], cmap='viridis')
    ax.plot(1e3 * R['bd']['off'][:, 0], 1e3 * R['bd']['off'][:, 1], 'r-', lw=2)
    ax.plot(1e3 * off_m[0, 0], 1e3 * off_m[0, 1], 'co')
    ax.set_title(f"base-offset landscape log10 V(dx,dy) @ t={tm:.2f}s", fontsize=10)
    ax.set_xlabel('dx [mm]')
    ax.set_ylabel('dy [mm]')
    fig.colorbar(im, ax=ax, shrink=.8)
    return fig


def scene3d_figure(R):
    s, L = R['scene'], R['L']
    fig = plt.figure(figsize=(17, 7.5), layout='constrained')
    fig.suptitle(f"3D solution - {s['difficulty']} (seed {s['seed']})", fontsize=12)
    snaps = np.linspace(0, len(L['q']) - 1, 8).astype(int)
    for k, (el, az) in enumerate(((24, -58), (70, -90))):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        ax.computed_zorder = False
        u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
        for c, r in s['obstacles']:
            ax.plot_surface(c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v),
                            c[2] + r * np.cos(v), color='0.55', alpha=.35, linewidth=0, zorder=1)
        ax.plot(R['x_ref'][:, 0], R['x_ref'][:, 1], R['x_ref'][:, 2], color='royalblue', lw=6, alpha=.5, zorder=4)
        ax.plot(L['tcp'][:, 0], L['tcp'][:, 1], L['tcp'][:, 2], color='crimson', lw=2, zorder=5)
        ax.plot(L['p_b'][:, 0], L['p_b'][:, 1], L['p_b'][:, 2], color='k', lw=2, zorder=5)
        cols = ('0.25', 'tab:blue', 'tab:orange', 'tab:green')
        for n_, i in enumerate(snaps):
            ch = arm_world_chain(L['q'][i], L['p_b'][i], L['psi'][i])
            a = .25 + .75 * (n_ + 1) / len(snaps)
            for j in range(4):
                ax.plot(*zip(ch[j], ch[j + 1]), color=cols[j], lw=4.5, alpha=a, zorder=6)
        ax.scatter(*s['start'], color='limegreen', s=60, zorder=8)
        ax.scatter(*s['goal'], color='gold', s=160, marker='*', edgecolor='k', zorder=8)
        ax.set_xlim(-2.0, 1.0)
        ax.set_ylim(-1.2, 1.2)
        ax.set_zlim(0, 1.3)
        ax.set_box_aspect((3, 2.4, 1.3))
        ax.view_init(elev=el, azim=az)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
    return fig


def collision_figure(R):
    s, L = R['scene'], R['L']
    ts = np.linspace(0, len(L['q']) - 1, 200).astype(int)
    gs_all, ge_all, gl_all = [], [], []
    for i in ts:
        gs, ge, gl = clearance_gaps(L['q'][i:i + 1], L['p_b'][i:i + 1],
                                    Rz_batch(np.array([L['psi'][i]])), R['SDF'])
        gs_all.append(gs[:, 0])
        ge_all.append(ge[:, 0])
        gl_all.append(gl[:, 0])
    gs_all = np.array(gs_all)
    ge_all = np.array(ge_all)
    gl_all = np.array(gl_all)
    T_ax = L['T'][ts]
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.5), layout='constrained')
    fig.suptitle(f"COLLISION REPORT - {s['difficulty']} (seed {s['seed']})   "
                 f"min self gap = {gs_all.min():+.3f} m   min env gap = {ge_all.min():+.3f} m   "
                 f"min joint margin = {np.degrees(gl_all.min()):+.1f} deg", fontsize=11)
    ax = axs[0]
    for k, (a, b) in enumerate(SELF_PAIRS):
        ax.plot(T_ax, gs_all[:, k], label=f'{a}-{b}')
    ax.axhline(D_SAFE_SELF, color='k', ls=':', label=f'D_safe = {D_SAFE_SELF}')
    ax.axhline(0, color='r')
    ax.set_xlabel('real T [s]')
    ax.set_ylabel('gap [m]')
    ax.set_title('self-collision gaps (>0 safe)')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax = axs[1]
    for k, nm in enumerate(('PED', 'L2', 'L3', 'L4')):
        sl = slice(k * N_LINK_SAMPLES, (k + 1) * N_LINK_SAMPLES)
        ax.plot(T_ax, ge_all[:, sl].min(1), label=nm)
    ax.axhline(0, color='r')
    ax.set_xlabel('real T [s]')
    ax.set_ylabel('gap [m]')
    ax.set_title('environment gaps per link (>0 safe)')
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    ax = axs[2]
    for j in range(4):
        ax.plot(T_ax, np.degrees(gl_all[:, j]), label=f'q{j+1} min')
        ax.plot(T_ax, np.degrees(gl_all[:, 4 + j]), ls=':', color=f'C{j}')
    ax.axhline(0, color='r')
    ax.set_xlabel('real T [s]')
    ax.set_ylabel('margin [deg]')
    ax.set_title('joint-limit margins (>0 safe)')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.3)
    return fig


def render_animation(prefix, difficulty, seed, obstacles, start, goal, x_ref,
                     q_traj, p_b, psi, T, tcp, target, err, out_dir,
                     fps=20, duration=None, extra_hud=None, walls=None, box=None,
                     occ2d=None, occ_meta=None):
    """Write ``<prefix>_<difficulty>_{top,3d}.gif`` in the shared style.

    ``x_ref`` is the planned reference (the "marked trajectory", always drawn);
    ``tcp`` is the executed/measured TCP; ``target`` is the planned TCP point to
    mark each frame; ``err`` is the TCP error [mm]; ``extra_hud(i)`` may add HUD
    lines.  This is the single renderer used for both the Python simulation and
    the Gazebo capture, guaranteeing identical layout/orientation.
    """
    out_dir = out_dir or default_data_dir()
    os.makedirs(out_dir, exist_ok=True)
    # Sample on a shared TIME grid (0 -> duration at ``fps``) so the Python and
    # Gazebo GIFs are frame-aligned (same frames, same timing).
    T = np.asarray(T, float)
    duration = float(duration) if duration is not None else float(T[-1])
    n_frames = max(2, int(round(duration * fps)) + 1)
    frames_t = np.arange(n_frames) / float(fps)         # exact 1/fps spacing
    # Keep exactly n_frames (allow repeats) so the GIF length is identical to the
    # Python one even if the recorded samples are coarser than 1/fps.
    fr = np.asarray(np.clip(np.searchsorted(T, frames_t), 0, len(T) - 1), dtype=int)
    print(f'  {prefix}_{difficulty}: {len(fr)} frames over {duration:.2f}s @ {fps} fps')
    reach = ARM['L2'] + ARM['L3'] + ARM['L4']

    def hud(i):
        lines = [f"real T  = {T[i]:5.2f} s"]
        if extra_hud is not None:
            lines += list(extra_hud(i))
        lines.append(f"TCP err = {err[i]:5.1f} mm")
        return "\n".join(lines)

    # ---------------- top view ----------------
    fig, ax = plt.subplots(figsize=(9.5, 7.0), layout='constrained')
    if occ2d is not None and occ_meta is not None:
        r_, x0_, y1_ = occ_meta['res'], occ_meta['x0'], occ_meta['y1']
        ext = [x0_, x0_ + occ2d.shape[1] * r_, y1_ - occ2d.shape[0] * r_, y1_]
        ax.imshow(np.where(occ2d, 0.15, 0.95), cmap='gray', vmin=0, vmax=1,
                  origin='upper', extent=ext, alpha=0.9, zorder=0)
    for (x0, y0, x1, y1) in (walls or []):
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color='0.5', alpha=.65, zorder=0))
    for c, r in obstacles:
        ax.add_patch(plt.Circle(c[:2], r, color='0.7', zorder=1))
    ax.add_patch(plt.Circle(ARM['base'][:2], reach, fill=False, ls='--', color='k', alpha=.35, zorder=1))
    ax.plot(x_ref[:, 0], x_ref[:, 1], 'b--', lw=1.6, label='plan $x_d$')
    trail_ln, = ax.plot([], [], 'r-', lw=2.2, label='executed TCP')
    tcp_pt, = ax.plot([], [], 'ro', ms=8, zorder=8)
    tgt_pt, = ax.plot([], [], 'o', mfc='none', mec='royalblue', mew=2, ms=9, zorder=8)
    base_pt, = ax.plot([], [], 'ks', ms=10, zorder=8)
    links = {}
    for nm, col in zip(('PED', 'L2', 'L3', 'L4'), ('0.25', 'tab:blue', 'tab:orange', 'tab:green')):
        links[nm], = ax.plot([], [], '-', color=col, lw=6, solid_capstyle='round', zorder=6)
    joints_ln, = ax.plot([], [], 'o', color='k', ms=4, zorder=7)
    ax.plot(start[0], start[1], 'go', ms=10, zorder=9)
    ax.plot(goal[0], goal[1], 'k*', ms=18, mec='gold', mew=2, zorder=9)
    if box is not None:
        ax.set_xlim(box['x'])
        ax.set_ylim(box['y'])
    else:
        ax.set_xlim(-2.0, 1.2)
        ax.set_ylim(-1.5, 1.4)
    ax.set_aspect('equal')
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='upper right')
    HUD = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=10, family='monospace', va='top',
                  bbox=dict(boxstyle='round,pad=0.4', fc='w', alpha=0.85))
    ax.set_title(f"top view - {difficulty} (seed {seed})")

    def upd_top(i):
        ch = arm_world_chain(q_traj[i], p_b[i], psi[i])
        for j, nm in enumerate(('PED', 'L2', 'L3', 'L4')):
            links[nm].set_data(ch[j:j + 2, 0], ch[j:j + 2, 1])
        joints_ln.set_data(ch[1:4, 0], ch[1:4, 1])
        base_pt.set_data([ch[0, 0]], [ch[0, 1]])
        tcp_pt.set_data([ch[4, 0]], [ch[4, 1]])
        tgt_pt.set_data([target[i, 0]], [target[i, 1]])
        tr = tcp[:i + 1]
        trail_ln.set_data(tr[:, 0], tr[:, 1])
        HUD.set_text(hud(i))
        return (links['PED'], links['L2'], links['L3'], links['L4'], joints_ln,
                trail_ln, tcp_pt, tgt_pt, base_pt, HUD)

    anim = FuncAnimation(fig, upd_top, frames=fr, blit=False)
    top_path = os.path.join(out_dir, f"{prefix}_{difficulty}_top.gif")
    anim.save(top_path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    print(f"  saved {top_path}")

    # ---------------- 3D ----------------
    fig3 = plt.figure(figsize=(10.5, 7.2), layout='constrained')
    ax3 = fig3.add_subplot(111, projection='3d')
    ax3.computed_zorder = False
    u, v = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
    for (x0, y0, x1, y1) in (walls or []):
        Xw, Yw = np.meshgrid(np.array([x0, x1]), np.array([y0, y1]))
        ax3.plot_surface(Xw, Yw, np.full_like(Xw, 0.02), color='0.6', alpha=.5,
                         linewidth=0, zorder=1)
    for c, r in obstacles:
        ax3.plot_surface(c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v),
                         c[2] + r * np.cos(v), color='0.6', alpha=.4, linewidth=0, zorder=1)
    ax3.plot(x_ref[:, 0], x_ref[:, 1], x_ref[:, 2],
             color='royalblue', lw=2.5, alpha=.5, zorder=4, label='plan $x_d$')
    trail3, = ax3.plot([], [], [], color='crimson', lw=2.2, zorder=5, label='executed TCP')
    tcp3, = ax3.plot([], [], [], 'o', color='crimson', ms=8, zorder=9)
    tgt3, = ax3.plot([], [], [], 'o', color='royalblue', ms=9, mfc='none', mew=2, zorder=9, label='$x_d(t)$')
    ax3.scatter(*start, color='limegreen', s=60, zorder=8, depthshade=False)
    ax3.scatter(*goal, color='gold', s=140, marker='*', edgecolor='k', zorder=8, depthshade=False)
    link3 = {}
    for nm, col in zip(('PED', 'L2', 'L3', 'L4'), ('0.25', 'tab:blue', 'tab:orange', 'tab:green')):
        link3[nm], = ax3.plot([], [], [], '-', color=col, lw=5, solid_capstyle='round', zorder=6)
    if box is not None:
        ax3.set_xlim(box['x'])
        ax3.set_ylim(box['y'])
        ax3.set_zlim(0, box['z'][1])
        ax3.set_box_aspect((box['x'][1] - box['x'][0], box['y'][1] - box['y'][0], box['z'][1]))
    else:
        ax3.set_xlim(-2.0, 1.2)
        ax3.set_ylim(-1.3, 1.3)
        ax3.set_zlim(0, 1.3)
        ax3.set_box_aspect((3, 2.4, 1.3))
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_zlabel('z')
    ax3.legend(fontsize=7, loc='upper right')
    HUD3 = ax3.text2D(0.02, 0.98, '', transform=ax3.transAxes, fontsize=9, family='monospace', va='top',
                      bbox=dict(boxstyle='round,pad=0.4', fc='w', alpha=0.85))
    ax3.set_title(f"3D - {difficulty} (seed {seed})")

    def upd_3d(i):
        ch = arm_world_chain(q_traj[i], p_b[i], psi[i])
        for j, nm in enumerate(('PED', 'L2', 'L3', 'L4')):
            link3[nm].set_data(ch[j:j + 2, 0], ch[j:j + 2, 1])
            link3[nm].set_3d_properties(ch[j:j + 2, 2])
        tr = tcp[:i + 1]
        trail3.set_data(tr[:, 0], tr[:, 1])
        trail3.set_3d_properties(tr[:, 2])
        tcp3.set_data([tcp[i, 0]], [tcp[i, 1]])
        tcp3.set_3d_properties([tcp[i, 2]])
        tgt3.set_data([target[i, 0]], [target[i, 1]])
        tgt3.set_3d_properties([target[i, 2]])
        HUD3.set_text(hud(i))
        az = -62 + 22 * i / max(len(fr) - 1, 1)
        ax3.view_init(elev=22, azim=az)
        return tuple(link3.values()) + (trail3, tcp3, tgt3, HUD3)

    anim3 = FuncAnimation(fig3, upd_3d, frames=fr, blit=False)
    path3 = os.path.join(out_dir, f"{prefix}_{difficulty}_3d.gif")
    anim3.save(path3, writer=PillowWriter(fps=fps), dpi=75)
    plt.close(fig3)
    print(f"  saved {path3}")


def animate_scenario(R, out_dir=None, fps=GIF_FPS, n_frames=140):
    """Python-simulation GIFs (top + 3D) via the shared renderer."""
    out_dir = out_dir or default_data_dir()
    s, L = R['scene'], R['L']
    rho_at_tau = R['T_d']['rho']

    def extra(i):
        rate = 1.0 / max(1e-9, np.interp(L['tv'][i], R['tau_d'], rho_at_tau))
        return [f"virtual = {L['tv'][i]:5.2f} s", f"clock   = {rate:4.2f}"]

    # Same metric as the Gazebo GIF: TCP error vs the plan (tcp_w).
    render_animation('testbed', s['difficulty'], s['seed'], s['obstacles'], s['start'], s['goal'],
                     R['x_ref'], L['q'], L['p_b'], L['psi'], L['T'], L['tcp'], L['xd'], R['e_trk'],
                     out_dir, fps=fps, duration=float(R['T_END']), extra_hud=extra,
                     walls=s.get('walls'), box=s.get('box'),
                     occ2d=s.get('occ2d'), occ_meta=s.get('occ2d_meta'))


# =====================================================================
# 11. Entry point
# =====================================================================
def _model_checks():
    print("=" * 84)
    print("MODEL CHECKS")
    print("=" * 84)
    verify_base_dynamics()
    rs = np.random.default_rng(1)
    qt = rs.uniform(-0.6, 0.6, 4)
    Jfd = np.column_stack([(tcp_pos(qt + e * 1e-6, ARM) - tcp_pos(qt - e * 1e-6, ARM)) / 2e-6 for e in np.eye(4)])
    print(f"  Jacobian vs FD {np.abs(tcp_jac(qt, ARM) - Jfd).max():.1e}; "
          f"barrier(g<=0) increasing: {bool(np.all(np.diff(barrier(np.linspace(0.02, -0.1, 50), K_CLR, G_INF_SELF)) > 0))}")


def run(scenarios, out_dir, make_gifs=False, make_figures=False, verbose=True):
    results = []
    for diff, seed in scenarios:
        R = run_scenario(generate_scene(seed, diff), out_dir=out_dir,
                         make_gifs=False, make_figures=make_figures, verbose=verbose)
        if make_gifs:
            animate_scenario(R, out_dir)
        results.append(R)
    if verbose and results:
        print("\n" + "=" * 96)
        print(f"{'scenario':<8} {'goal':>20} {'obst':>4} {'|dp|base':>9} {'yaw':>6} "
              f"{'plan dev':>9} {'track':>7} {'T_end':>7} {'t_f':>6} {'rho_max':>8} "
              f"{'minGap s/e':>13} {'solve':>7}")
        for R in results:
            g = R['J1'][5]
            bd = R['bd']
            print(f"{R['scene']['difficulty']:<8} {str(R['goal'].round(2)):>20} {len(R['scene']['obstacles']):>4} "
                  f"{1e3*np.max(np.linalg.norm(bd['off'], axis=1)):>7.0f}mm "
                  f"{np.degrees(np.max(np.abs(bd['psi']))):>5.1f}d "
                  f"{R['e_plan'].max():>7.1f}mm {R['e_trk'].max():>5.1f}mm "
                  f"{R['T_END']:>6.2f}s {R['TAU_F']:>5.2f}s {g['rho'].max():>8.2f} "
                  f"{g['gs'].min():>+6.3f}/{g['ge'].min():>+5.3f} {R['t_opt']:>6.1f}s")
        print("=" * 96)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline FMM+DS+Fourier planner.")
    parser.add_argument('--scenario', default='all',
                        choices=['easy', 'medium', 'hard', 'all',
                                 'shelf_easy', 'shelf_medium', 'shelf_hard', 'shelf_all',
                                 'house'])
    parser.add_argument('--seed', type=int, default=None, help='override the scenario seed')
    parser.add_argument('--out', default=None, help='output dir (default: package share/data)')
    parser.add_argument('--gifs', action='store_true', help='also render the animated GIFs')
    parser.add_argument('--figures', action='store_true', help='also save the debug PNG figures')
    parser.add_argument('--no-checks', action='store_true', help='skip the model self-checks')
    parser.add_argument('--no-show', action='store_true', help='never open interactive windows (default)')
    args = parser.parse_args(argv)

    if not args.no_checks:
        _model_checks()

    if args.scenario == 'shelf_all':
        seed = args.seed if args.seed is not None else 101
        scenarios = [(s, sd) for s, sd in SCENARIOS if s.startswith('shelf_')]
    elif args.scenario == 'all':
        scenarios = SCENARIOS
    else:
        seed = args.seed if args.seed is not None else dict(SCENARIOS)[args.scenario]
        scenarios = [(args.scenario, seed)]

    run(scenarios, out_dir=args.out, make_gifs=args.gifs, make_figures=args.figures)


if __name__ == '__main__':
    main()
