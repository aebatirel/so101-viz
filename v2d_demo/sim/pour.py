"""Pouring, learned from V2D episode 21 (Water_Can_Blue_Cup; episode 22 as a check): pick up a cup of beads (a
stand-in for a liquid or a granular product), pour it into a second cup, put the empty cup back.

What comes from the video (skill_pour.json): the tilt profile over time (shape and timing of tilt-up, hold and
tilt-back), the peak tilt, and how high the pouring lip is held above the receiving cup's rim (in cup radii).
Durations are slowed by TIME_SCALE for the small arm.

The robot's way of pouring is set by its 5-axis arm: the tool axis must stay in the vertical plane through the
base, and a horizontal side grasp is out of reach near the table. So the robot grasps the cup from above with the
jaws on its left and right sides (as in pick-and-place), and pours by pitching the wrist: the cup turns about the
jaws' closing axis and its mouth tips towards the robot. The receiving cup is placed between the robot and the
pour pose, and the plan keeps the pouring lip at a fixed point above it while the cup tilts ("pivot about the
lip"); for each tilt angle, the plane of the arm is solved so that the roll axis passes through the base axis.

Where the lip is held: the video's human held the spout 1.3 cup radii above the receiving cup's rim (ep21). The
beads here leave the lip at ~0.5 m/s once the cup is past horizontal and, from that height, flew over the target's
near rim (dev seeds 6000-6039: 5-9 of 40 spilled). The robot therefore holds the lip 2.5 cm above the rim and over
the far half of the target (0.6 radii out from its centre), so that the stream crosses the target (dev: 0 spilled).
The video's height is kept as an option (lip_clear=None).

Peak tilt: the human's can has a spout near its bottom and pours from 81 deg. A straight-walled cup keeps its
contents until its lip drops below its bottom (90 deg). peak='video' copies 81 deg; peak='geometry' (default)
tilts until the cup's wall slopes 10 deg down towards the lip (100 deg; the arm reaches about 100-105 deg at
most, and only with the lip 20-23 cm from the base). Both are measured.

Only scoring reads the simulator state (bead positions, cup poses), after the run.
"""
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .control import min_jerk, topdown_R
from .pick_place import HOME, SQUEEZE
from .scene import FIXED_FACE_X, PAD_HALF_H, PAD_Z, add_cameras, add_ring, base_spec, ring_mesh
from .tasks_common import circle_pts, clusters, draw_inset, load_skill, look, rim, start_sim, true_camera

FAILURES = ('perception', 'unreachable', 'grasp_miss', 'dropped_cup', 'knocked_target', 'spilled', 'not_poured')
METRICS = ('poured_frac', 'spilled_frac', 'left_frac', 'peak_tilt_deg')
ROI = (0.04, 0.40, -0.30, 0.22)
WALL, BEAD_R = 0.0025, 0.0035
CLEAR = 0.006                      # fixed pad this far outside the detected cup (calibration error)
TIME_SCALE = 2.0
FLOW_START = np.radians(40)        # below this tilt nothing pours: the lip only has to be over the target from here
TRACK_MAX = 0.006                  # m, gripper position error from the joint encoders that marks a bad grasp
V_CARRY = 0.08                     # m/s, average, for the part of the path where the cup is carried
LIFT = 0.025                       # cup bottom this far above the table while carried (raised over the target)
WALL_SLOPE = np.radians(10)        # peak='geometry': tilt to 90 deg + this (the arm reaches ~100-105 deg at most)


@dataclass
class PourScene:
    vessel_r: float = 0.023
    vessel_h: float = 0.065
    vessel_xy: tuple = (0.17, 0.06)
    target_r: float = 0.036
    target_h: float = 0.05
    target_xy: tuple = (0.17, -0.06)
    n_beads: int = 40
    bead_mass: float = 0.0004
    friction: float = 0.8
    vessel_rgba: tuple = (0.85, 0.85, 0.82, 1)
    target_rgba: tuple = (0.2, 0.4, 0.8, 1)
    cam_pos: tuple = (0.20, -0.30, 0.52)
    cam_target: tuple = (0.19, -0.03, 0.0)


def sample_scene(rng, cal_err=None):
    cp, ct = true_camera(rng, cal_err)
    for _ in range(200):
        rt, at = rng.uniform(0.19, 0.22), np.radians(rng.uniform(-30, 5))     # where the arm can tilt 100 deg
        txy = rt * np.array([np.cos(at), np.sin(at)])
        side = rng.choice([-1, 1])
        rv, av = rng.uniform(0.14, 0.18), at + side * rng.uniform(0.6, 0.8)
        vxy = rv * np.array([np.cos(av), np.sin(av)])
        if ROI[0] + 0.04 < vxy[0] < ROI[1] - 0.04 and ROI[2] + 0.04 < vxy[1] < ROI[3] - 0.04 and \
                np.linalg.norm(vxy - txy) > 0.09:
            break
    return PourScene(vessel_r=rng.uniform(0.021, 0.025), vessel_h=rng.uniform(0.06, 0.07), vessel_xy=tuple(vxy),
                     target_r=rng.uniform(0.033, 0.04), target_h=rng.uniform(0.042, 0.052), target_xy=tuple(txy),
                     n_beads=int(rng.integers(30, 46)), bead_mass=rng.uniform(0.0003, 0.0006),
                     friction=rng.uniform(0.6, 1.0),
                     vessel_rgba=tuple(rng.choice([(0.85, 0.85, 0.82, 1), (0.8, 0.25, 0.2, 1), (0.25, 0.6, 0.35, 1)])),
                     cam_pos=cp, cam_target=ct)


def bead_grid(r_in, n):
    """Starting bead centres inside a cup of inner radius r_in (hexagonal layers from the bottom)."""
    pts, z = [], WALL + BEAD_R + 0.0005
    step = 2 * BEAD_R + 0.0006
    k = 0
    while len(pts) < n:
        layer = []
        off = (k % 2) * step / 2
        for i in range(-6, 7):
            for j in range(-6, 7):
                x, y = (i + 0.5 * (j % 2)) * step + off, j * step * 0.866
                if np.hypot(x, y) < r_in - BEAD_R - 0.0008:
                    layer.append((x, y, z))
        pts += layer
        z += step
        k += 1
    return np.array(pts[:n])


def build(s: PourScene):
    spec = base_spec(center=(0.17, 0.0, 0.05))
    wb = spec.worldbody
    for name, r, h, xy, rgba, mass in (('vessel', s.vessel_r, s.vessel_h, s.vessel_xy, s.vessel_rgba, 0.045),
                                       ('target', s.target_r, s.target_h, s.target_xy, s.target_rgba, 0.12)):
        b = wb.add_body(name=name, pos=[xy[0], xy[1], 0])
        b.add_freejoint(name=name)
        b.explicitinertial = True
        b.mass = mass
        b.ipos = [0, 0, 0.4 * h]
        i_xx = mass * (3 * r ** 2 + h ** 2) / 12
        b.inertia = [i_xx, i_xx, mass * r ** 2 / 2]
        v, f = ring_mesh(r, h, WALL)
        spec.add_mesh(name=f'{name}_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
        b.add_geom(name=f'{name}_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'{name}_vis', contype=0, conaffinity=0,
                   group=1, rgba=list(rgba), density=0)
        add_ring(b, name, r, h, WALL, n_seg=28, friction=s.friction if name == 'vessel' else 0.8)
    P = bead_grid(s.vessel_r - WALL, s.n_beads)
    for i, p in enumerate(P):
        b = wb.add_body(name=f'bead{i}', pos=[s.vessel_xy[0] + p[0], s.vessel_xy[1] + p[1], p[2]])
        b.add_freejoint()
        b.explicitinertial = True
        b.ipos = [0, 0, 0]      # must be explicit: left unset, MjSpec put the centre of mass 5-10 cm from the sphere
        b.mass = s.bead_mass
        b.inertia = [0.4 * s.bead_mass * BEAD_R ** 2] * 3
        # frictionless (condim 1, and priority so that the bead's contact model wins): a liquid-like stand-in
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BEAD_R, 0, 0], rgba=[0.95, 0.6, 0.1, 1], group=1,
                   condim=1, priority=1, solref=[0.006, 1])
    add_cameras(spec, s.cam_pos, s.cam_target, 55.0, view_pos=(0.50, -0.42, 0.30), view_target=(0.15, -0.01, 0.06))
    return spec.compile()


# ---------------------------------------------------------------- geometry of the pour
def rot(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def grip_R(psi, theta, sc):
    """Gripper orientation: jaws closing along sc * (tangent of the arm plane at azimuth psi), cup tilted by theta
    about that axis with its mouth towards the base (a pure wrist pitch)."""
    t = np.array([-np.sin(psi), np.cos(psi), 0.0])
    return rot(t, -theta) @ topdown_R(np.arctan2(sc * t[1], sc * t[0]))


TCP_LOCAL = np.array([FIXED_FACE_X, 0.0, PAD_Z])        # the TCP site in the gripper body frame


def solve_psi(lip, theta, lip_local, sc, psi0):
    """Arm-plane azimuth psi such that, with the lip at `lip`, the roll axis lies in the vertical plane through the
    base axis (the SO-101's roll axis passes within 0.2 mm of it). Returns psi and the TCP position."""
    def f(psi):
        R = grip_R(psi, theta, sc)
        tcp = lip - R @ lip_local
        o = tcp - R @ TCP_LOCAL                          # gripper body origin, on the roll axis
        return o @ np.array([-np.sin(psi), np.cos(psi), 0.0]), tcp
    a, b = psi0 - 0.05, psi0 + 0.05
    fa, fb = f(a)[0], f(b)[0]
    for _ in range(30):
        if abs(fb - fa) < 1e-12:
            break
        c = b - fb * (b - a) / (fb - fa)
        a, fa = b, fb
        b, fb = c, f(c)[0]
        if abs(fb) < 1e-6:
            break
    return b, f(b)[1]


def seed_for(p):
    q = HOME.copy()
    q[:4] = [-np.arctan2(p[1], p[0]), -0.3, 0.6, 1.2]
    return q


def cup_points(tcp, R, lip_local, Hv, n=16, m=6):
    """World points on the cup's outside (bottom rim, walls), for a gripper pose (cup axis half the gap from the
    fixed pad)."""
    Rv = abs(lip_local[1])
    a = np.repeat(np.linspace(0, 2 * np.pi, n, endpoint=False), m)
    z = np.tile(np.linspace(lip_local[2] - Hv, lip_local[2], m), n)
    loc = np.c_[lip_local[0] + Rv * np.cos(a), Rv * np.sin(a), z]
    return tcp + loc @ R.T


class HandPoints:
    """Collision-geometry points of the wrist, gripper and moving jaw for a joint vector (forward kinematics on a
    scratch copy of the state): box corners and a subsample of mesh vertices."""

    def __init__(self, m, bodies=('wrist', 'gripper', 'moving_jaw_so101_v1'), per_mesh=60):
        self.m, self.d = m, mujoco.MjData(m)
        ids = [m.body(b).id for b in bodies]
        self.geoms = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in ids or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                h = m.geom_size[g]
                loc = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                loc = V[np.linspace(0, len(V) - 1, min(per_mesh, len(V))).astype(int)]
            else:
                continue
            self.geoms.append((g, loc))

    def __call__(self, q):
        self.d.qpos[:len(q)] = q
        mujoco.mj_kinematics(self.m, self.d)
        return np.vstack([self.d.geom_xpos[g] + loc @ self.d.geom_xmat[g].reshape(3, 3).T for g, loc in self.geoms])


def plan_pour(rb, q0, sc, lip_local, L0, L1, theta_fn, s_grid, Ht, Hv, ct=None, Rt=None, hand=None):
    """For each phase s: tilt theta(s); the lip moves from L0 (above the cup's start) to L1 (above the target) while
    the tilt rises to FLOW_START, stays at L1 while the cup can pour, and goes back to L0 as the cup comes upright.
    Wherever the cup or the hand (wrist, gripper, jaw) passes over the target (within its radius + 1.5 cm), the lip
    is raised so that they stay 8 mm above the target's rim. For each s the arm plane is solved, then IK. Returns
    [(s, tcp, psi, theta, q)] and the worst IK errors."""
    th = np.array([theta_fn(u) for u in s_grid])
    pour = th >= FLOW_START
    s_in = max(s_grid[np.argmax(pour)], 1e-3) if pour.any() else 0.5
    s_out = s_grid[len(pour) - 1 - np.argmax(pour[::-1])] if pour.any() else 0.5
    psi = np.arctan2(L0[1], L0[0])
    q = q0.copy()
    out, worst_p, worst_r = [], 0.0, 0.0
    for u, t in zip(s_grid, th):
        if u <= s_in:
            w = min_jerk(u / s_in)
        elif u <= s_out:
            w = 1.0
        else:
            w = 1.0 - min_jerk((u - s_out) / max(1.0 - s_out, 1e-3))
        lip = L0 + w * (L1 - L0)
        for _ in range(4):
            psi, tcp = solve_psi(lip, t, lip_local, sc, psi)
            R = grip_R(psi, t, sc)
            q, ep, er = rb.ik(tcp, R, q, iters=120)
            if ct is None:
                break
            B = cup_points(tcp, R, lip_local, Hv)
            if hand is not None:
                B = np.vstack([B, hand(q)])
            over = np.linalg.norm(B[:, :2] - ct, axis=1) < Rt + 0.015
            deficit = (Ht + 0.008 - B[over, 2]).max() if over.any() else 0.0
            if deficit <= 1e-4:
                break
            lip = lip + [0, 0, deficit + 0.001]
        worst_p, worst_r = max(worst_p, ep), max(worst_r, er)
        out.append((u, tcp, psi, t, q.copy()))
    return out, worst_p, worst_r


# ---------------------------------------------------------------- the trial
def run_pour_trial(seed, recorder=None, s=None, cal_err=None, skill=None, peak='geometry', max_retries=2,
                   lip_out=0.6, lip_clear=0.025, grip_friction=None, grip_torsion=0.01):
    """grip_friction: None keeps the original model, where the jaw pads' 1.0 acts at the grasp whatever the cup's
    friction (MuJoCo uses the larger of two geoms' coefficients). A (low, high) range draws one coefficient (from its
    own random stream, so the scene stays the same) for the cup and both pads, so that it is the one at the grasp.
    grip_torsion: with grip_friction, the torsional coefficient per unit of friction (m); 0 leaves only the contact
    points' spread to stop the cup turning in the jaws."""
    rng = np.random.default_rng(seed)
    sk = (skill or load_skill('pour'))['main']
    s = s or sample_scene(rng, cal_err)
    m = build(s)
    if grip_friction is not None:
        mu = float(np.random.default_rng([seed, 7]).uniform(*grip_friction))
        vb = m.body('vessel').id
        for g in range(m.ngeom):
            if (m.geom_bodyid[g] == vb and m.geom_contype[g]) or m.geom(g).name in ('pad_fixed', 'pad_moving'):
                m.geom_friction[g, :2] = [mu, grip_torsion * mu]
    d, rb, cam = start_sim(m, recorder)
    vid, tid = m.body('vessel').id, m.body('target').id
    bead_ids = [m.body(f'bead{i}').id for i in range(s.n_beads)]
    truth = lambda b: (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy())       # scoring only
    hand = HandPoints(m)
    log = dict(seed=seed, scene=asdict(s), events=[])
    result = dict(success=False, failure=None)
    if grip_friction is not None:
        result['grip_friction'] = round(mu, 3)
    rb.hold(0.6, jaw=HOME[5])                                                  # beads settle

    def done(failure):
        result['failure'] = failure
        return finish(rb, d, truth, vid, tid, bead_ids, s, log, result, recorder)

    theta_pk = np.radians(sk['tilt_deg_peak']) if peak == 'video' else np.pi / 2 + WALL_SLOPE
    result['peak_tilt_deg'] = round(float(np.degrees(theta_pk)), 1)
    prof_s, prof = np.array(sk['tilt_profile']['s']), np.array(sk['tilt_profile']['tilt_over_peak'])
    prof = np.clip((prof - prof[0]) / (prof.max() - prof[0]), 0, 1)           # 0 at the ends, 1 at the peak
    T_prof = (sk['frame_tilt_end'] - sk['frame_tilt_start']) / sk['fps'] * TIME_SCALE
    clear_over_r = np.mean([sk['lip_above_rim_m'] / sk['cup_radius_m']])
    # lip_out: where the lip is held, from the target's centre outwards (away from the base), in target radii; the
    # stream leaves the lip towards the base. lip_clear: lip height above the target's rim in m (None: the video's)

    for attempt in range(max_retries + 1):
        # 1. see both cups: the taller one holds the beads
        rgb, P = look(cam, d, rng, ROI)
        cups = []
        for cl in clusters(P):
            # a cup: open rim of plausible size, plausible height, not part of the arm (which rises near the base)
            if np.linalg.norm(cl[:, :2].mean(0)) < 0.09 or np.percentile(cl[:, 2], 98) > 0.12:
                continue
            c_ = rim(cl, rng, (0.015, 0.05))
            if c_ is not None and np.percentile(np.linalg.norm(cl[:, :2] - c_['center'], axis=1), 95) < c_['outer'] + 0.006:
                cups.append(c_)
        if len(cups) < 2:
            draw_inset(recorder, cam, rgb, texts=['two cups not found'])
            return done('perception')
        cups = sorted(cups, key=lambda c: c['height'], reverse=True)[:2]
        src, dst = cups
        tv, tt = truth(vid)[0], truth(tid)[0]
        log['events'].append(dict(t=rb.t, ev='detect', attempt=attempt, src=src['center'].round(4).tolist(), src_r=src['outer'],
                                  src_h=src['height'], dst=dst['center'].round(4).tolist(), dst_r=dst['outer'],
                                  dst_h=dst['height'], err_src_mm=float(np.linalg.norm(src['center'] - tv[:2]) * 1000),
                                  err_dst_mm=float(np.linalg.norm(dst['center'] - tt[:2]) * 1000)))
        draw_inset(recorder, cam, rgb, polys=[(circle_pts(src['center'], src['outer'], src['height']), (0, 255, 0), True),
                                              (circle_pts(dst['center'], dst['outer'], dst['height']), (255, 200, 0), True)],
                   texts=[f"cup with beads d={200 * src['outer']:.1f} cm", f"target d={200 * dst['outer']:.1f} cm"])
        c, Rv, Hv = src['center'], src['outer'], src['height']
        ct, Rt, Ht = dst['center'], dst['outer'], dst['height']

        # 2. the pour: lip held above the target, between its centre and its rim on the cup's side
        rt_hat = ct / np.linalg.norm(ct)
        L1 = np.r_[ct + lip_out * Rt * rt_hat, Ht + (clear_over_r * Rt if lip_clear is None else lip_clear)]
        z_g = max(0.5 * Hv, PAD_HALF_H + 0.006)                     # grasp at mid height (near the centre of mass)
        lift = LIFT                                                  # cup bottom above the table while carried
        s_grid = np.linspace(0, 1, 121)
        # peak='geometry': if the wrist cannot reach the full tilt at this spot, lower it in 2 deg steps (not below
        # 92 deg, where the cup is still past horizontal); peak='video' keeps the video's value
        peaks = [theta_pk] if peak == 'video' else [theta_pk - np.radians(k) for k in range(0, 9, 2)]
        best = None
        for sc, pk in [(sc_, pk_) for sc_ in ((1, -1) if attempt % 2 == 0 else (-1, 1)) for pk_ in peaks]:
            theta_fn = lambda u, pk=pk: pk * np.interp(u, prof_s, prof)
            az = np.arctan2(c[1], c[0]) + sc * np.pi / 2               # closing axis tangential
            cv = np.array([np.cos(az), np.sin(az)])
            g = np.r_[c - cv * (Rv + CLEAR), z_g]
            lip_local = np.array([Rv, sc * Rv, Hv - z_g])            # lip, from the TCP, in the gripper frame (planned)
            L0 = np.r_[c + Rv * (-c / np.linalg.norm(c)), Hv + lift]
            qg, eg, rg = rb.ik(g, topdown_R(az), seed_for(g))
            qpre, ep_, rp_ = rb.ik(g + [0, 0, Hv - z_g + PAD_HALF_H + 0.008], topdown_R(az), qg)
            qh = qg.copy()
            qh[5] = rb.q_for_gap(2 * Rv)                                # jaw closed on the cup
            plan, wp, wr = plan_pour(rb, qh, sc, lip_local, L0, L1, theta_fn, s_grid, Ht, Hv, ct, Rt, hand)
            ok = max(eg, ep_) < 0.003 and max(rg, rp_) < 0.05 and wp < 0.004 and wr < 0.06
            cost = (0 if ok else 10) + wp * 100 + wr
            if best is None or cost < best[0]:
                best = (cost, ok, sc, az, g, qg, qpre, lip_local, L0, wp, wr, pk, theta_fn)
            if ok:
                break
        _, ok, sc, az, g, qg, qpre, lip_local, L0, wp, wr, pk, theta_fn = best
        result['peak_tilt_deg'] = round(float(np.degrees(pk)), 1)
        log['events'].append(dict(t=rb.t, ev='plan', ok=ok, side=sc, peak_deg=result['peak_tilt_deg'],
                                  worst_ik_mm=round(wp * 1000, 1),
                                  worst_ik_deg=round(float(np.degrees(wr)), 1), lip=L1.round(4).tolist()))
        if not ok:
            return done('unreachable')

        # 3. grasp (centring close), lift
        Rg = topdown_R(az)
        gap_open = 2 * Rv + CLEAR + 0.02
        rb.move_joints(qpre, 1.6, jaw=rb.q_for_gap(gap_open))
        rb.move_line(g, Rg, 1.0)
        jc = rb.q_for_gap(2 * Rv - SQUEEZE)
        j0 = rb.q_des[5]
        cv = np.array([np.cos(az), np.sin(az)])
        g0, g = g.copy(), g + np.r_[cv * CLEAR, 0]
        rb.follow(lambda u: g0 + min_jerk(u) * (g - g0), lambda u: Rg, 0.5, jaw_fn=lambda u: j0 + min_jerk(u) * (jc - j0))
        rb.hold(0.3)
        rb.move_line(g + [0, 0, 0.015], Rg, 0.5)
        rb.hold(0.2)
        gap = rb.gap_now()
        # joint encoders: if the gripper is far from where it was sent, the cup is caught badly (gripped low or
        # tilted, still dragging on the table) - put it back and try again
        track = float(np.linalg.norm(rb.fk(rb.d.qpos[:6].copy())[0] - rb.fk(rb.q_des)[0]))
        log['events'].append(dict(t=rb.t, ev='grasp', attempt=attempt, gap=gap, expected=2 * Rv,
                                  track_err_mm=round(track * 1000, 1)))
        if gap > 2 * Rv - SQUEEZE + 0.0015 and track < TRACK_MAX:
            break
        if gap > 2 * Rv - SQUEEZE + 0.0015:                      # held, but badly: set it down first
            rb.move_line(g + [0, 0, 0.002], Rg, 0.5)
        rb.move_joints(rb.q_des, 0.3, jaw=rb.q_for_gap(gap_open))
        rb.move_line(rb.fk(rb.q_des)[0] + [0, 0, 0.04], Rg, 0.6, w_rot=0.08)
        rb.move_joints(HOME, 1.5, jaw=HOME[5])
        rb.hold(0.4)
        if attempt == max_retries:
            return done('grasp_miss')
    result['attempts'] = attempt + 1

    # in the hand: the cup touches the fixed pad, its axis one (detected) radius from it. (Not half the jaw gap:
    # the jaw encoder over-reads wide openings by ~4-5 mm, because the moving jaw turns as it opens.)
    lip_local = np.array([Rv, sc * Rv, Hv - z_g])
    p_now, _ = rb.fk(rb.q_des)
    L0 = p_now + Rg @ lip_local + [0, 0, lift - 0.015]
    rb.move_line(p_now + [0, 0, lift - 0.015], Rg, max(0.8, lift / 0.08), w_rot=0.25)

    # 4. pour: the video's tilt profile (up, hold, back), lip pivoting about the point above the target
    plan, wp, wr = plan_pour(rb, rb.q_des.copy(), sc, lip_local, L0, L1, theta_fn, s_grid, Ht, Hv, ct, Rt, hand)
    S = np.array([u for u, *_ in plan])
    TCP = np.array([p for _, p, *_ in plan])
    PSI = np.array([ps for _, _, ps, _, _ in plan])
    TH = np.array([t for *_, t, _ in plan])
    # time: the video's tilt profile, except that the carry to and from the target (which overlaps the first and
    # last 40 deg of the tilt) goes no faster than V_CARRY on average
    step = np.r_[0.0, np.linalg.norm(np.diff(TCP, axis=0), axis=1)]
    dt_vid = np.r_[0.0, np.diff(S)] * T_prof
    dt = np.where(TH < FLOW_START, np.maximum(dt_vid, step / V_CARRY), dt_vid)
    tau = np.cumsum(dt) / dt.sum()
    T_pour = float(dt.sum())
    warp = lambda u: np.interp(u, tau, S)
    p_fn = lambda u: np.array([np.interp(warp(u), S, TCP[:, k]) for k in range(3)])
    R_fn = lambda u: grip_R(np.interp(warp(u), S, PSI), np.interp(warp(u), S, TH), sc)
    _, worst = rb.follow(p_fn, R_fn, T_pour, w_rot=0.5)
    log['events'].append(dict(t=rb.t, ev='poured', worst_ik_mm=round(worst * 1000, 1), T=round(T_pour, 2),
                              T_video_scaled=round(T_prof, 2)))

    # 5. put the cup back where it was, release, go home
    p_now, R_now = rb.fk(rb.q_des)
    back = np.r_[c + (g[:2] - c), g[2] + lift]
    rb.move_line(back, Rg, 1.5, w_rot=0.25)
    rb.move_line(np.r_[back[:2], g[2] + 0.002], Rg, max(0.8, lift / 0.05))
    rb.hold(0.3)
    rb.move_joints(rb.q_des, 0.3, jaw=rb.q_for_gap(gap_open))
    rb.hold(0.2)
    rb.move_line(np.r_[back[:2], Hv + PAD_HALF_H + 0.02], Rg, 0.8, w_rot=0.08)
    rb.move_joints(HOME, 1.6, jaw=HOME[5])
    rb.hold(0.8)
    return done(None)


def finish(rb, d, truth, vid, tid, bead_ids, s, log, result, recorder):
    """Scoring: where the beads are (target / still in the cup / spilled), the cups' final poses."""
    pv, Rv = truth(vid)
    pt, Rt = truth(tid)
    def inside(p, c, R, r, h, rf=None):       # rf: the outer radius at the foot of a tapered cup (r: at the rim)
        loc = R.T @ (p - c)
        r_at = r if rf is None else rf + (r - rf) * min(max(loc[2] / h, 0.0), 1.0)
        return (np.linalg.norm(loc[:2]) < r_at - WALL) and (-0.002 < loc[2] < h + 0.004)
    B = [d.xpos[b] for b in bead_ids]
    n = len(B)
    n_t = sum(inside(p, pt, Rt, s.target_r, s.target_h, getattr(s, 'target_rf', None)) for p in B)
    n_v = sum(inside(p, pv, Rv, s.vessel_r, s.vessel_h, getattr(s, 'vessel_rf', None)) for p in B)
    tilt_v = float(np.degrees(np.arccos(np.clip(Rv[2, 2], -1, 1))))
    tilt_t = float(np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1))))
    result.update(poured_frac=round(n_t / n, 3), left_frac=round(n_v / n, 3), spilled_frac=round((n - n_t - n_v) / n, 3),
                  n_beads=n, cup_tilt_deg=round(tilt_v, 1), target_tilt_deg=round(tilt_t, 1),
                  target_shift_mm=round(float(np.linalg.norm(pt[:2] - np.array(s.target_xy)) * 1000), 1),
                  cup_back_err_mm=round(float(np.linalg.norm(pv[:2] - np.array(s.vessel_xy)) * 1000), 1),
                  sim_time_s=round(rb.t, 2))
    if result['failure'] is None:
        if tilt_t > 10 or result['target_shift_mm'] > 20:
            result['failure'] = 'knocked_target'
        elif tilt_v > 15 or pv[2] > 0.01:
            result['failure'] = 'dropped_cup'
        elif result['spilled_frac'] > 0.1:
            result['failure'] = 'spilled'
        elif result['poured_frac'] < 0.9:
            result['failure'] = 'not_poured'
        else:
            result['success'] = True
    result['log'] = log
    if recorder:
        recorder.end(result)
    return result
