#!/usr/bin/env python3
"""Offline planner adapted for the SO-101 arm.

Reuses the full FMM + DS + Fourier trajectory optimization pipeline from
plan_offline.py with SO-101 dimensions and a tabletop workspace.

Usage::

    PYTHONPATH=ros2_ws/src/arm4r_gazebo python3 -m arm4r_gazebo.plan_so101 --scenario easy --gifs
"""

import arm4r_gazebo.so101_model as sm
import arm4r_gazebo.plan_offline as po
import arm4r_gazebo.arm_model as am
import numpy as np
import argparse
import os

# ---- Monkey-patch the planner to use SO-101 parameters ----
# plan_offline imports everything from arm_model at the top.
# We override the module-level names it uses.

_SO = sm.ARM
_SO_HAT = sm.ARM_HAT

po.ARM = _SO
po.ARM_HAT = _SO_HAT
po.R_LINK = sm.R_LINK      # 12mm — matches SO-101 link cross-section
po.R_PED = sm.R_PED        # 20mm — pedestal housing
po.Q_MIN = sm.Q_MIN
po.Q_MAX = sm.Q_MAX
po.TAU_MAX = sm.TAU_MAX
po.START = sm.START
po.EZ = sm.EZ

# Also patch the functions that plan_offline imported by name
po.Rz = sm.Rz
po.Ry = sm.Ry
po.Rz_batch = sm.Rz_batch
po.rotations = sm.rotations
po.joint_positions = sm.joint_positions
po._pt_pos_jac = sm._pt_pos_jac
po.tcp_jac = sm.tcp_jac
po.tcp_pos = sm.tcp_pos
po.J_PHI = sm.J_PHI
po.pts_batch = sm.pts_batch
po.task_jac_batch = sm.task_jac_batch
po.to_world = sm.to_world
po.link_data = sm.link_data
po.mass_matrix = sm.mass_matrix
po.gravity = sm.gravity
po.mass7 = sm.mass7
po.joint_dynamics = sm.joint_dynamics
po.forward_dynamics = sm.forward_dynamics
po.BS_ZERO = sm.BS_ZERO

# Fix ik() — the original uses q3 = +arccos(D) which often violates the
# SO-101's tight elbow limits.  Replace it with one that tries both
# elbow branches and picks the first within joint limits.
_orig_ik = po.ik


def _ik_so101(p_kin, phi, P=_SO, return_D=False):
    rel = p_kin - P['base']
    q1 = np.arctan2(rel[1], rel[0])
    r_w = np.hypot(rel[0], rel[1]) - P['L4'] * np.cos(phi)
    h_w = rel[2] - P['L1'] - P['L4'] * np.sin(phi)
    L2, L3 = P['L2'], P['L3']
    D = (r_w * r_w + h_w * h_w - L2 * L2 - L3 * L3) / (2 * L2 * L3)
    D_clipped = np.clip(D, -1, 1)
    best_q = None
    for sign in [-1, 1]:  # prefer elbow-down (negative q3) first
        q3 = sign * np.arccos(D_clipped)
        q2 = np.arctan2(h_w, r_w) - np.arctan2(L3 * np.sin(q3),
                                                  L2 + L3 * np.cos(q3))
        q = np.array([q1, q2, q3, phi - q2 - q3])
        if np.all(q >= sm.Q_MIN) and np.all(q <= sm.Q_MAX):
            return (q, D) if return_D else q
        if best_q is None:
            best_q = q
    # Fallback: return best even if out of limits (planner will handle it)
    return (best_q, D) if return_D else best_q


po.ik = _ik_so101

# ---- Workspace-aware FMM: bias DS to go AROUND obstacles, not OVER ----
# The SO-101 bends only in a vertical plane (yaw selects the plane, then
# 3 pitch joints work within it).  Lateral (Y) detours cost only shoulder
# pan rotation (±110°), but vertical detours strain all pitch joints.
# Penalty on the FMM speed makes vertical excursions "slow", so the
# DS reference prefers going around obstacles at the working height.
Z_PENALTY = 800.0   # higher = stronger lateral preference
_orig_plan_reference = po.plan_reference


def _plan_reference_so101(scene):
    """Wraps plan_reference with a height-biased FMM speed field."""
    import skfmm
    SDF = po.SDFGrid(po.scene_occupancy(scene),
                     res=scene.get('res', po.RES),
                     box=scene.get('box', po.BOX))
    free = SDF.sdf > po.M_SAFE
    goal = scene['goal']
    X, Y, Z = SDF.XYZ

    # Working height: average of start and goal Z
    z_work = 0.5 * (scene['start'][2] + goal[2])

    # Height-biased speed: fast at working height, slow above/below
    speed = 1.0 / (1.0 + Z_PENALTY * (Z - z_work) ** 2)
    speed = np.where(free, speed, 0.0)
    speed = np.maximum(speed, 1e-6)  # skfmm needs positive speed

    d_g = np.sqrt((X - goal[0]) ** 2 + (Y - goal[1]) ** 2 + (Z - goal[2]) ** 2)
    U_ma = skfmm.travel_time(
        np.ma.MaskedArray(d_g - po.SEED_R, mask=~free), speed, dx=po.RES)

    U_raw = np.where(free, np.ma.filled(U_ma, np.inf), np.inf)
    fin = np.isfinite(U_raw)
    U0 = np.where(fin, np.maximum(U_raw, 0.0), 0.0)
    from scipy.ndimage import gaussian_filter, distance_transform_edt
    Us = gaussian_filter(U0, po.SMOOTH) / np.maximum(
        gaussian_filter(fin.astype(float), po.SMOOTH), 1e-9)
    _, nearest = distance_transform_edt(~fin, return_indices=True)
    Uf = Us[tuple(nearest)]
    gU = np.stack(np.gradient(Uf, po.RES, po.RES, po.RES), -1)
    gUf = [gU[..., k] for k in range(3)]

    def f_ds(x, cbf=True):
        g = np.array([SDF.interp(c, x) for c in gUf])
        gn = np.linalg.norm(g)
        d = goal - x
        dg = np.linalg.norm(d)
        dirn = -g / gn if gn > 1e-3 else d / (dg + 1e-9)
        w = po.CART_W * max(0.0, 1.0 - dg / po.R_BLEND)
        r_s = 2.0 * po.SEED_R
        if dg < r_s:
            w = max(w, (1.0 - dg / r_s) ** 2)
        if w > 0:
            dirn = (1 - w) * dirn + w * d / max(dg, 1e-9)
        v = po.V_DS * min(1.0, dg / po.R_SLOW) * dirn
        if cbf:
            B = SDF.sample(x) - po.M_SAFE
            gB = np.array([(SDF.sample(x + po.RES * e) - SDF.sample(x - po.RES * e))
                           / (2 * po.RES) for e in np.eye(3)])
            if np.linalg.norm(gB) > 1e-6:
                viol = -(gB @ v + po.ALPHA_CBF * B)
                if viol > 0:
                    v = v + viol / max(1e-9, gB @ gB) * gB
        return v, dirn

    psi_g = np.arctan2(*(goal - sm.ARM['base'])[[1, 0]])
    A_GOAL = np.array([np.cos(po.PHI_GOAL) * np.cos(psi_g),
                       np.cos(po.PHI_GOAL) * np.sin(psi_g),
                       np.sin(po.PHI_GOAL)])

    def a_desired(x, dirn):
        u = np.clip(np.linalg.norm(goal - x) / po.R_ORI, 0, 1)
        s = u * u * (3 - 2 * u)
        a = s * dirn / max(np.linalg.norm(dirn), 1e-9) + (1 - s) * A_GOAL
        return a / max(np.linalg.norm(a), 1e-9)

    x = scene['start'].copy()
    xs, ds = [x.copy()], []
    for it_ in range(int(30 / po.DT_REF)):
        v, dirn = f_ds(x)
        ds.append(dirn)
        x = x + po.DT_REF * v
        xs.append(x.copy())
        if np.linalg.norm(x - goal) < 0.01:
            break
    else:
        print("  *** WARNING: DS rollout hit the 30 s cap (stall) ***")
    ds.append(f_ds(x)[1])
    x_ref = np.array(xs)
    phi_ref = np.array([np.arcsin(np.clip(a_desired(p, d)[2], -1, 1))
                        for p, d in zip(x_ref, ds)])
    return dict(x_ref=x_ref, phi_ref=phi_ref, SDF=SDF, free=free,
                U=np.where(fin, U_raw, np.nan), f_ds=f_ds)


po.plan_reference = _plan_reference_so101

# ---- Scale-dependent planner constants ----
# The SO-101 workspace is ~7x smaller than the original arm.
# Grid and clearance parameters need proportional adjustment.

SCALE = 0.146  # SO-101 / original arm reach ratio

po.RES = 0.008                      # grid resolution (was 0.05)
po.M_SAFE = 0.012                   # safe margin (was 0.07)
po.SEED_R = 1.5 * po.RES
po.V_DS = 0.08                      # DS velocity (was 0.6)
po.R_SLOW = 0.04                    # slow-down radius (was 0.30)
po.R_BLEND = 0.07                   # blend radius (was 0.50)
po.CART_W = 0.03                    # Cartesian weight (was 0.20)
po.R_ORI = 0.08                     # orientation blend radius (was 0.60)
po.PHI_GOAL = np.radians(-45.0)     # wrist-down approach — keeps all joints < 50% of limits
po.DT_REF = 0.01

po.G_INF_SELF = 0.015               # self-collision barrier (was 0.12)
po.G_INF_ENV = 0.015                # environment barrier (was 0.12)
po.G_INF_LIM = 0.10                 # joint limit barrier — STRONGER for tight SO-101 limits
po.D_SAFE_SELF = 0.003              # (was 0.03) — smaller arm, tighter clearance
po.D_SAFE_ENV = 0.0
po.D_LIM = 0.95                     # stricter limit margin

# Optimization weights
po.W_R = 1.0
po.W_P = 1.0 / 0.008 ** 2          # scale with resolution
po.K_CLR = 2e-4
po.ALPHA_T = 20.0
po.BETA_T = 5.0

# Base motion (tabletop = no base motion by default)
po.OFF_MAX = 0.0                    # no base translation
po.YAW_MAX = 0.0                    # no base yaw
po.B_LIN = 2.0
po.RHO_MAX = 10.0                   # was 25 — less extreme dilation
po.C_BASE_ACC = 0.0
po.A_BOUND_BASE_T = 0.0
po.A_BOUND_BASE_YAW = 0.0

# Fourier modes
po.K_MODES = 12
po.K_BASE = 0                       # no base DOF for tabletop
po.A_BOUND_ARM = 3.0                # more room for optimizer (was 1.5)

po.N_SAMP = 161
po.MAXITER = 200

# PID for computed-torque replay
po.KP = 400.0
po.KD = 40.0
po.KI = 1500.0
po.DT_SIM = 4e-3
po.T_HOLD = 0.5

# Workspace bounding box (tabletop, in front of arm)
po.BOX = dict(
    x=(-0.10, 0.35),
    y=(-0.30, 0.30),
    z=(-0.05, 0.45),
)

# Link collision samples
po.N_LINK_SAMPLES = 8


# ---- SO-101 tabletop scenarios ----
# Positions are chosen so that the analytical IK at PHI_GOAL = -55 deg
# produces joint configs within the SO-101's tight collision limits
# (shoulder ±100°, elbow ±96.8°, wrist ±95°).

def so101_scene(difficulty, seed):
    """Generate a tabletop scene for the SO-101."""
    rng = np.random.default_rng(seed)

    if difficulty == 'easy':
        # Lateral sweep at near-full extension, one obstacle in the arc
        # All joints stay within ~40% of limits throughout
        start = np.array([0.30, -0.06, 0.03])
        goal = np.array([0.30, 0.06, 0.03])
        obstacles = [
            (np.array([0.28, 0.0, 0.05]), 0.018),
        ]
    elif difficulty == 'medium':
        # Lateral sweep + height change, 3 obstacles
        start = np.array([0.30, -0.08, 0.03])
        goal = np.array([0.30, 0.04, 0.05])
        obstacles = [
            (np.array([0.28, -0.02, 0.04]), 0.018),
            (np.array([0.26, 0.02, 0.06]), 0.016),
            (np.array([0.30, 0.00, 0.08]), 0.015),
        ]
    elif difficulty == 'hard':
        # Wider sweep with 5 obstacles forming a corridor
        start = np.array([0.28, -0.10, 0.03])
        goal = np.array([0.28, 0.10, 0.05])
        obstacles = [
            (np.array([0.26, -0.04, 0.05]), 0.018),
            (np.array([0.30, -0.02, 0.06]), 0.016),
            (np.array([0.28, 0.02, 0.04]), 0.018),
            (np.array([0.26, 0.06, 0.06]), 0.015),
            (np.array([0.30, 0.04, 0.03]), 0.016),
        ]
    else:
        raise ValueError(f"Unknown difficulty: {difficulty}")

    return dict(
        start=start,
        goal=goal,
        obstacles=obstacles,
        box=po.BOX,
        seed=seed,
        difficulty=difficulty,
    )


# Override generate_scene so the planner uses our scenes
_orig_generate_scene = po.generate_scene


def generate_scene_so101(seed, difficulty):
    return so101_scene(difficulty, seed)


po.generate_scene = generate_scene_so101

SO101_SCENARIOS = [('easy', 11), ('medium', 22), ('hard', 33)]


def main():
    ap = argparse.ArgumentParser(description='SO-101 offline planner')
    ap.add_argument('--scenario', default='easy',
                    choices=['easy', 'medium', 'hard', 'all'])
    ap.add_argument('--gifs', action='store_true')
    ap.add_argument('--figures', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    out_dir = args.out or os.path.join(
        os.environ.get('ARM4R_DATA_DIR', 'output'), 'so101')
    os.makedirs(out_dir, exist_ok=True)

    if args.scenario == 'all':
        scenarios = SO101_SCENARIOS
    else:
        scenarios = [(args.scenario, dict(SO101_SCENARIOS)[args.scenario])]

    for diff, seed in scenarios:
        print("=" * 70)
        print(f" SO-101 [{diff} seed={seed}]")
        print("=" * 70)
        scene = so101_scene(diff, seed)
        try:
            po.run_scenario(scene, out_dir=out_dir,
                            make_gifs=args.gifs, make_figures=args.figures)
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    main()
