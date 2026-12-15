"""End-to-end test of home/pour.py on the simulated rig (no hardware): the kit's own calibration with a scripted
person, then the pour program as the owner runs it, scored by the pour task's scorer.

Each trial draws a new rig (as test_in_sim.py: hidden joint offsets and direction flips, a webcam at a random place
with an unknown focal length, the folded rest pose) and a two-cup scene from the pour task's distribution
(sim/pour.py: the cup with 30-45 beads 4.2-5 cm across and 6-7 cm tall, 14-18 cm from the base; the target cup
6.6-8 cm across and 4.2-5.2 cm tall, 19-22 cm from the base, 35-45 deg round from the cup, the beads' mass and the
cup's friction drawn too). The cups are coloured with pour.py's defaults: the cup with the beads yellow, the target
red. The beads are sim/pour.py's (frictionless spheres, 7 mm across: a liquid-like stand-in). The person measures the
cups with a ruler (diameter and height, 1 mm each). It runs calibration step 1 (joint map) and step 3 (camera from 8
sticker touches, zeros refined), then pour.run() with --execute --yes --no-pause at half speed. The plan uses the
joint ranges of the owner's arm (results/owner_arm_2026-12-08/lerobot_calibration).

Scoring (sim.pour.finish, after the program; nothing in the pipeline reads the simulator's state): where the beads
are (in the target, still in the cup, spilled) and the cups' final poses. Success: at least 90 % poured, at most 10 %
spilled, the target not knocked (tilted over 10 deg or moved over 20 mm), the cup put back upright on the table.
Failure labels are sim/pour.py's (perception, unreachable, grasp_miss, dropped_cup, knocked_target, spilled,
not_poured), plus stopped (the executor's safety stop).

Usage:  MUJOCO_GL=egl python -m home.pour_sim --trials 20 --seed0 11000 [--servo fitted|none] [--workers 2] [--out DIR]
"""
import argparse
import json
import os
import sys
import time
import types

import mujoco
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home import pour as pour_prog  # noqa: E402
from home.kitrun import HoldingExecutor  # noqa: E402
from home.pourplan import CupSpec  # noqa: E402
from home.procedures import calibrate_camera_and_zeros, collect_touches, measure_joint_map  # noqa: E402
from home.simrig import COLOURS, SimRig  # noqa: E402
from sim import pour as simpour  # noqa: E402
from sim.scene import add_ring, ring_mesh  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER = os.path.join(ROOT, 'results', 'owner_arm_2026-12-08')
CUP_COLOUR, TARGET_COLOUR = 'yellow', 'red'          # pour.py's defaults (pourplan.default_cup / default_target)


def owner_limits():
    """The owner's arm's joint ranges (model radians), from its servo calibration and joint map."""
    from home import rimgrasp
    from home.rig import JointMap
    old = rimgrasp.LEROBOT_CAL
    try:
        rimgrasp.LEROBOT_CAL = os.path.join(OWNER, 'lerobot_calibration', '{}.json')
        return rimgrasp.real_limits(JointMap.load(os.path.join(OWNER, 'calib', 'joint_map.json')), 'my_follower')
    finally:
        rimgrasp.LEROBOT_CAL = old


SCENE = dict(into='cup', rice=False, beads=True, cup='sim')   # set by trial() (each worker process its own); into:
                         # cup, pot or none (cup_sim.py: the cup alone, or with the pot); cup: 'sim' (sim/pour.py's
                         # straight cups, drawn) or 'owner' (OWNER_CUP: the cup, and the target cup too)
OWNER_CUP = dict(rim_d=0.046, foot_d=0.032, height=0.055, foot=0.003, mass=0.010)
                         # the owner's cups (one model, yellow, teal x2 and hot pink: thin light plastic, wider at the
                         # mouth), from photos with a ruler (m, kg): outside across the rim and the foot, height, the
                         # foot ring under the floor, mass empty. The one place to correct them
OWNER_COLOURS = ('yellow', 'magenta')   # owner cup: the cup with the grains (yellow) and the target cup (hot pink:
                         # the finder's 'magenta'; teal is near the 'green' preset's hues, and the pot is green)
RGB = dict(COLOURS, magenta=(0.92, 0.10, 0.52))     # the render's colours (hot pink: hue ~165 of 180, as the preset)
RICE_R = 0.0022          # rice: grains 4.4 mm across (real ones are ~2 x 6 mm), with friction: it heaps (angle of repose
RICE_MU = 0.5            # ~20-25 deg here, real rice ~30-35) instead of flowing like the frictionless 7 mm beads
RICE_MASS = 4e-5         # kg a grain (a real grain is ~0.025 g; heavier is steadier here, and the cup is no heavier)
RICE_FILL = 0.35         # the small cup filled this far up (the owner's tapered cup: this share of what it holds)
OWNER_FILL = 1 / 3       # owner cup: rice to a third of what it holds
MIN_AZ_POT = -62         # deg: with the pot, the cup no further round to the right than this: beyond, 14-18 cm out,
                         # it is at the edge of the owner's webcam view or out of it (3 of 40 cup_sim scenes not found;
                         # 2 of 6 in the first rice run seen 8-10 mm off and knocked over by the jaw coming down)


def grain_grid(r_in, n, r, z0=0.0):
    """Starting centres of n grains of radius r inside a cup of inner radius r_in (hexagonal layers from the bottom);
    r_in may be a function of the height (a tapered cup); z0: the floor's underside above the table (a foot ring)."""
    pts, z = [], z0 + simpour.WALL + r + 0.0005
    step = 2 * r + 0.0005
    r_at = r_in if callable(r_in) else (lambda _z: r_in)
    while len(pts) < n:
        r_in = r_at(z)
        rows = np.arange(-r_in, r_in, step)
        for i, y in enumerate(rows):
            for x in np.arange(-r_in + (step / 2 if i % 2 else 0), r_in, step):
                if np.hypot(x, y) < r_in - r - 0.0008 and len(pts) < n:
                    pts.append((x, y, z))
        z += step * 0.9
    return np.array(pts)


def add_pot(spec, rng, xy, name='target'):
    """The owner's toy pot (lid.py's pot.json: 88 mm rim, 40 mm tall, handles 125 mm tip to tip), drawn a few mm
    either way, as lid_sim.py builds it."""
    from home.lid_sim import POT_RGB
    rim_d, pot_h, wall = rng.uniform(0.085, 0.091), rng.uniform(0.038, 0.042), 0.0025
    span = rng.uniform(0.120, 0.130)
    phi = rng.uniform(0, np.pi)
    pot = spec.worldbody.add_body(name=name, pos=[*xy, 0])
    pot.add_freejoint(name=name)
    pot.explicitinertial = True
    pot.mass = 0.15
    pot.ipos = [0, 0, 0.4 * pot_h]
    i_xx = 0.15 * (3 * (rim_d / 2) ** 2 + pot_h ** 2) / 12
    pot.inertia = [i_xx, i_xx, 0.15 * (rim_d / 2) ** 2 / 2]
    v, f = ring_mesh(rim_d / 2, pot_h, wall)
    spec.add_mesh(name=f'{name}_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    pot.add_geom(name=f'{name}_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'{name}_vis', contype=0,
                 conaffinity=0, group=1, rgba=[*POT_RGB, 1], density=0)
    add_ring(pot, name, rim_d / 2, pot_h, wall, n_seg=32, friction=0.6)
    reach = span / 2 - rim_d / 2
    for k, sgn in enumerate((1, -1)):
        c = sgn * (rim_d / 2 + reach / 2)
        pot.add_geom(name=f'handle{k}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[reach / 2, 0.009, 0.003],
                     pos=[c * np.cos(phi), c * np.sin(phi), pot_h - 0.008], euler=[0, 0, phi],
                     rgba=[*POT_RGB, 1], group=1)
    return dict(rim_d=rim_d, h=pot_h, wall=wall, span=span, phi=phi)


def owner_cup():
    """The owner's cup (OWNER_CUP): outer radius at the rim and the foot, height, foot ring, mass, the wall's lean."""
    c = OWNER_CUP
    r, rf, h = c['rim_d'] / 2, c['foot_d'] / 2, c['height']
    return r, rf, h, c['foot'], c['mass'], float(np.arctan2(r - rf, h))


def owner_r_in(z):
    """The owner's cup's inner radius (the sim's wall, simpour.WALL) at height z above the table."""
    r, rf, h, *_ = owner_cup()
    return rf + (r - rf) * float(np.clip(z / h, 0, 1)) - simpour.WALL


def owner_volume(n=200):
    """What the owner's cup holds (m^3, the sim's wall): from its floor to the rim."""
    r, rf, h, foot, *_ = owner_cup()
    z = np.linspace(foot + simpour.WALL, h, n)
    a = np.pi * np.array([owner_r_in(v) for v in z]) ** 2
    return float(np.sum((a[1:] + a[:-1]) / 2 * np.diff(z)))


def add_owner_cup(spec, name, xy, colour, friction):
    """The owner's cup as a body: a frustum of wall boxes (sim.scene.add_ring with its taper) standing on its own
    lower edge (the foot ring), the floor that far up; a revolved shell for the camera."""
    r, rf, h, foot, mass, taper = owner_cup()
    b = spec.worldbody.add_body(name=name, pos=[xy[0], xy[1], 0])
    b.add_freejoint(name=name)
    b.explicitinertial = True
    b.mass = mass
    b.ipos = [0, 0, 0.45 * h]
    rm = (r + rf) / 2
    i_xx = mass * (rm ** 2 / 2 + h ** 2 / 12)                      # a thin conical shell, roughly
    b.inertia = [i_xx, i_xx, mass * rm ** 2]
    w = simpour.WALL
    prof = [(rf, 0), (r, h), (r - w, h), (owner_r_in(foot + w), foot + w), (0, foot + w), (0, foot), (rf - w, foot),
            (rf - w, 0), (rf, 0)]
    m = trimesh.creation.revolve(np.array(prof), sections=48)
    spec.add_mesh(name=f'{name}_vis', uservert=np.asarray(m.vertices).ravel().tolist(),
                  userface=np.asarray(m.faces).ravel().tolist())
    b.add_geom(name=f'{name}_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'{name}_vis', contype=0,
               conaffinity=0, group=1, rgba=[*RGB[colour], 1], density=0)
    add_ring(b, name, r, h, w, n_seg=28, friction=friction, bottom=False, taper=taper)
    rfl = owner_r_in(foot + w / 2) + w - 0.0005
    b.add_geom(name=f'{name}_bottom', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[rfl, w / 2], pos=[0, 0, foot + w / 2],
               friction=[friction, 0.005, 0.0001], condim=4, group=3, rgba=[0.8, 0.8, 0.8, 1])
    return b


def pour_scene(spec, rng, clear):
    """SimRig scene hook: the cup with the beads (body 'object'), the target (body 'target': a cup, or with
    SCENE['into'] == 'pot' the owner's pot) and the beads (SCENE['rice']: rice-like grains), as sim/pour.py builds
    them (its geometry, masses, physics settings), the cups coloured yellow and red, the pot green."""
    pot = SCENE['into'] == 'pot'
    owner = SCENE.get('cup', 'sim') == 'owner'
    for _ in range(300):
        s = simpour.sample_scene(rng)
        if owner:                                             # the owner's cups instead of sim/pour.py's
            r_o, rf_o, h_o, *_ = owner_cup()
            s.vessel_r, s.vessel_h, s.vessel_rf = r_o, h_o, rf_o
            if not pot:
                s.target_r, s.target_h, s.target_rf = r_o, h_o, rf_o
        if pot:
            rt, at = rng.uniform(0.175, 0.205), np.radians(rng.uniform(-30, 5))
            s.target_xy = (rt * np.cos(at), rt * np.sin(at))
            s.target_r, s.target_h = 0.044, 0.040
            rv = rng.uniform(0.14, 0.18)
            av = at + rng.choice([-1, 1]) * np.radians(rng.uniform(38, 50))
            s.vessel_xy = (rv * np.cos(av), rv * np.sin(av))
            far = np.hypot(*(np.subtract(s.vessel_xy, s.target_xy))) > s.vessel_r + 0.0625 + 0.025
            seen = av > np.radians(MIN_AZ_POT)
            if far and seen and clear(np.asarray(s.vessel_xy), s.vessel_r) and clear(np.asarray(s.target_xy), 0.0625):
                break
        elif clear(np.asarray(s.vessel_xy), s.vessel_r) and clear(np.asarray(s.target_xy), s.target_r):
            break
    wb = spec.worldbody
    parts = (('object', s.vessel_r, s.vessel_h, s.vessel_xy, CUP_COLOUR, 0.045),) + (
        () if pot or SCENE['into'] == 'none' else (('target', s.target_r, s.target_h, s.target_xy, TARGET_COLOUR,
                                                    0.12),))
    for name, r, h, xy, col, mass in parts:
        if owner:
            add_owner_cup(spec, name, xy, OWNER_COLOURS[name == 'target'],
                          s.friction if name == 'object' else 0.8)
            continue
        b = wb.add_body(name=name, pos=[xy[0], xy[1], 0])
        b.add_freejoint(name=name)
        b.explicitinertial = True
        b.mass = mass
        b.ipos = [0, 0, 0.4 * h]
        i_xx = mass * (3 * r ** 2 + h ** 2) / 12
        b.inertia = [i_xx, i_xx, mass * r ** 2 / 2]
        v, f = ring_mesh(r, h, simpour.WALL)
        spec.add_mesh(name=f'{name}_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
        b.add_geom(name=f'{name}_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'{name}_vis', contype=0,
                   conaffinity=0, group=1, rgba=[*COLOURS[col], 1], density=0)
        add_ring(b, name, r, h, simpour.WALL, n_seg=28, friction=s.friction if name == 'object' else 0.8)
    if pot:
        s.pot = add_pot(spec, rng, s.target_xy)
        s.target_r, s.target_h = s.pot['rim_d'] / 2, s.pot['h']
    if not SCENE.get('beads', True):
        s.n_beads = 0
        P, r_g, kw, mass = np.zeros((0, 3)), simpour.BEAD_R, {}, 0.0
    elif SCENE['rice']:
        r_g = RICE_R
        if owner:
            n = int(OWNER_FILL * owner_volume() * 0.6 / (4 / 3 * np.pi * r_g ** 3))
            P = grain_grid(owner_r_in, n, r_g, z0=owner_cup()[3])
        else:
            r_in = s.vessel_r - simpour.WALL
            n = int(RICE_FILL * (s.vessel_h - simpour.WALL) * np.pi * r_in ** 2 * 0.6 / (4 / 3 * np.pi * r_g ** 3))
            P = grain_grid(r_in, n, r_g)
        s.n_beads = n
        kw = dict(condim=3, friction=[RICE_MU, 0.005, 0.0001], priority=1, solref=[0.006, 1])
        mass = RICE_MASS
    else:
        r_g = simpour.BEAD_R
        P = (grain_grid(owner_r_in, s.n_beads, r_g, z0=owner_cup()[3]) if owner else
             simpour.bead_grid(s.vessel_r - simpour.WALL, s.n_beads))
        kw = dict(condim=1, priority=1, solref=[0.006, 1])
        mass = s.bead_mass
    for i, p in enumerate(P):
        b = wb.add_body(name=f'bead{i}', pos=[s.vessel_xy[0] + p[0], s.vessel_xy[1] + p[1], p[2]])
        b.add_freejoint()
        b.explicitinertial = True
        b.ipos = [0, 0, 0]
        b.mass = mass
        b.inertia = [0.4 * mass * r_g ** 2] * 3
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r_g, 0, 0],
                   rgba=[0.95, 0.93, 0.85, 1] if SCENE['rice'] else [0.95, 0.6, 0.1, 1], group=1, **kw)
    R_t = (s.pot['span'] / 2) if pot else s.target_r
    cups = ((np.asarray(s.vessel_xy), s.vessel_r),) + (() if SCENE['into'] == 'none' else
                                                       ((np.asarray(s.target_xy), R_t),))
    sticker_ok = lambda xy: all(np.hypot(*(xy - c)) > r + 0.02 for c, r in cups)
    return dict(obj_xy=s.vessel_xy, dims=dict(height=s.vessel_h, width=2 * s.vessel_r, length=2 * s.vessel_r),
                shape='cylinder', colour=OWNER_COLOURS[0] if owner else CUP_COLOUR, mu_grip=1.0, sticker_ok=sticker_ok,
                pour_scene=s)


def measured_specs(s, rng):
    """What the owner would write into pour_cup.json and pour_target.json (or pot.json), with a ruler's errors (1 mm)."""
    from home.lidplan import PotSpec
    n = lambda sd: float(rng.normal(0, sd))
    owner = getattr(s, 'vessel_rf', None) is not None
    cs = CupSpec(colour=OWNER_COLOURS[0] if owner else CUP_COLOUR, diameter=2 * s.vessel_r + n(0.001),
                 height=s.vessel_h + n(0.001), foot_diameter=2 * s.vessel_rf + n(0.001) if owner else None,
                 name='cup with the beads' if not SCENE['rice'] else 'cup with the rice')
    if getattr(s, 'pot', None):
        ts = PotSpec(colour='green', rim_diameter=s.pot['rim_d'] + n(0.001), height=s.pot['h'] + n(0.001),
                     wall=s.pot['wall'], handle_span=s.pot['span'] + n(0.001), name='pot')
    else:
        ts = CupSpec(colour=OWNER_COLOURS[1] if owner else TARGET_COLOUR, diameter=2 * s.target_r + n(0.001),
                     height=s.target_h + n(0.001), foot_diameter=2 * s.target_rf + n(0.001) if owner else None,
                     name='target cup')
    return cs, ts


LABELS = dict(no_cups='perception', no_plan='unreachable', grasp_miss='grasp_miss', dropped='dropped_cup',
              stopped='stopped', done=None)


def trial(seed, servo='fitted', speed=0.5, save_dir=None, bus='raw_sync', camera='owner', pause=False, flow=True,
          into='cup', rice=False, trace=False, calib='good', cup='sim', video=None):
    """One pour. camera: 'owner' (the owner's webcam, far behind the base; the owner's folded rest) or 'random' (a
    random webcam and rest, as until 2026-12-13). calib: 'good' (as good as the owner's real calibration) or
    'stickers' (the kit's step 3 with 8 sticker touches). into: 'cup' or 'pot'. rice: rice-like grains. cup: 'sim'
    (sim/pour.py's straight cups) or 'owner' (OWNER_CUP, the target cup too). video: a directory for an MP4 of the
    run (home.simvideo: it only looks, so the run is the same)."""
    from home.lid_sim import OWNER_CAM, OWNER_REST
    from home.simstats import Tracer, good_calibration
    SCENE.update(into=into, rice=rice, cup=cup)
    kw = dict(cam_pose=OWNER_CAM, rest=OWNER_REST) if camera == 'owner' else {}
    rig = SimRig(seed, scene=pour_scene, servo=servo, bus=bus, **kw)
    t0 = time.time()
    quiet = lambda *a: None
    s = rig.scene_info['pour_scene']
    r = dict(seed=seed, into=into, rice=rice, cup=cup, n_beads=s.n_beads,
             scene={k: (np.round(v, 4).tolist() if isinstance(v, (tuple, list)) else v) for k, v in vars(s).items()
                    if k != 'pot'}, pot=getattr(s, 'pot', None),
             cam_pos=rig.cam_pos.round(3).tolist(), fovy=round(rig.fovy, 1), rest=rig.rest.round(3).tolist())
    tracer = rec = None
    try:
        arm = rig.arm
        bus_cfg, rig.bus = rig.bus, None                       # calibration: no bus cost (it changes nothing there)
        jm = measure_joint_map(arm, rig.user, say=quiet)
        if calib == 'good':
            jm, cam = good_calibration(rig, jm)
        else:
            Q, uv, _ = collect_touches(arm, rig.cam, rig.user, jm, 8)
            jm, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (rig.W, rig.H), None)
            r['focal_err_pct'] = round(100 * (cam.K[0, 0] / rig.Ktrue[0, 0] - 1), 1)
        r['zero_err_deg'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
        arm.torque(True)
        rig.clock.sleep_until(rig.clock.now() + 0.6)          # the beads settle (the arm holds still)
        rig.bus = bus_cfg
        q0 = jm.to_q(arm.read())
        cs, ts = measured_specs(s, rig.rng)
        r['specs'] = dict(cup=pour_prog.spec_dict(cs), target=pour_prog.spec_dict(ts))
        vid, tid = rig.m.body('object').id, rig.m.body('target').id
        bead_ids = [rig.m.body(f'bead{i}').id for i in range(s.n_beads)]
        seg_beads = r['beads_by_segment'] = {}
        seg_moved = r['target_moved_by_segment'] = {}
        t_xy0 = rig.d.xpos[tid][:2].copy()

        class BeadCount(HoldingExecutor):                     # diagnostics only: the program never sees this
            def run(self, Q, name, **k):
                try:
                    return super().run(Q, name, **k)
                finally:
                    pt = rig.d.xpos[tid]
                    seg_moved[name] = round(float(np.hypot(*(pt[:2] - t_xy0))) * 1000, 1)     # mm, the target so far
                    seg_beads[name] = int(sum(np.hypot(*(rig.d.xpos[b][:2] - pt[:2])) < s.target_r - simpour.WALL
                                              and rig.d.xpos[b][2] < s.target_h + 0.004 for b in bead_ids))
        tracer = Tracer(rig, bodies=('object',))
        if video:                                             # the camera rolls from here (it only looks)
            from home import simvideo
            tname = 'pot' if into == 'pot' else 'target'

            def live(rg):                                     # as BeadCount counts them
                pt = rg.d.xpos[tid]
                n_in = sum(np.hypot(*(rg.d.xpos[b][:2] - pt[:2])) < s.target_r - simpour.WALL
                           and rg.d.xpos[b][2] < pt[2] + s.target_h + 0.004 for b in bead_ids)
                return (f'sim truth: {n_in} of {len(bead_ids)} {"grains" if rice else "beads"} in the {tname}, '
                        f'{tname} moved {np.hypot(*(pt[:2] - t_xy0)) * 1000:.1f} mm')
            opt_s = ' '.join(x for x in ('--owner-cup' if cup == 'owner' else '', f'--into {into}' if into != 'cup' else '',
                                         '--rice' if rice else '', '--pause' if pause else '', '--no-flow' if not flow else '',
                                         f'--speed {speed}' if speed != 0.5 else '', f'--bus {bus}' if bus != 'raw_sync' else '',
                                         f'--calib {calib}' if calib != 'good' else '') if x)
            rec = simvideo.Recorder(rig, video, 'pour' + ('_owner' if cup == 'owner' else '') + ('_rice' if rice else '')
                                    + ('_pot' if into == 'pot' else '_cup'), 'pour', seed, opt_s,
                                    seg=lambda: tracer.seg, live=live, title=simvideo.TITLES['pour_pot' if into == 'pot'
                                                                                             else 'pour'])
        opts = dict(execute=True, yes=True, pause=pause, flow=flow, speed=speed, robot_id=None, limits=owner_limits(),
                    rice=rice,
                    executor=tracer.executor(BeadCount, arm, jm, rig.clock, rig.kin, speed=speed),
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = pour_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, cs, ts, q0, opts, say=rec.say if rec else quiet,
                            ask=lambda prompt: '')
        rig.clock.sleep_until(rig.clock.now() + 1.0)
        for key, true_xy in (('cup', s.vessel_xy), ('target', s.target_xy)):
            if key in log:
                r[f'{key}_err_mm'] = round(float(np.hypot(*(np.asarray(log[key]['center']) - true_xy))) * 1000, 1)
        r['program'] = {k: log.get(k) for k in ('result', 'plan', 'after', 'execution', 'cup_fit', 'target_fit')}
        result = dict(success=False, failure=LABELS.get(log['result'], log['result']), seed=seed)
        truth = lambda b: (rig.d.xpos[b].copy(), rig.d.xmat[b].reshape(3, 3).copy())       # scoring only
        simpour.finish(types.SimpleNamespace(t=rig.d.time), rig.d, truth, vid, tid, bead_ids, s, {}, result, None)
        result.pop('log', None)
        r.update(result)
    except Exception as e:                                      # a crash is a result too
        import traceback
        r.update(success=False, failure='crash', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-1500:])
    finally:
        rig.close()
    if tracer is not None:
        r['motion'] = tracer.summary(os.path.join(save_dir, f'trace_{seed}.npz') if trace and save_dir else None)
    r['wall_s'] = round(time.time() - t0, 1)
    if rec is not None:
        rec.finish(r)
    return r


def main():
    from home.simstats import median_motion, print_line
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed0', type=int, default=11000)
    ap.add_argument('--servo', default='fitted', help='fitted (the owner\'s arm), none (ideal servos), or a fit JSON')
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--bus', default='raw_sync', help='raw_sync (the arm today), raw_serial or none (instant)')
    ap.add_argument('--camera', default='owner', help="owner (the owner's webcam and rest) or random")
    ap.add_argument('--calib', default='good', help="good (as the owner's real calibration) or stickers")
    ap.add_argument('--into', default='cup', choices=('cup', 'pot'))
    ap.add_argument('--rice', action='store_true', help='rice-like grains (small, with friction) instead of beads')
    ap.add_argument('--owner-cup', action='store_true',
                    help="the owner's cups (OWNER_CUP: tapered, light; the target cup too) instead of sim/pour.py's")
    ap.add_argument('--pause', action='store_true', help='stop above the target as on the real arm (answered at once)')
    ap.add_argument('--no-flow', action='store_true', help='every move from rest to rest (as until 2026-12-13)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--trace', action='store_true', help='save the hand path of each trial (needs --out)')
    ap.add_argument('--video', default=None, metavar='DIR', help='an MP4 of each trial there (home.simvideo)')
    a = ap.parse_args()
    servo = None if a.servo == 'none' else a.servo
    bus = None if a.bus == 'none' else a.bus
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.trials))
    args = [(sd, servo, a.speed, a.out, bus, a.camera, a.pause, not a.no_flow, a.into, a.rice, a.trace, a.calib,
             'owner' if a.owner_cup else 'sim', a.video) for sd in seeds]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = pool.starmap(trial, args)
    else:
        res = [trial(*x) for x in args]
    for r in res:
        pl = (r.get('program') or {}).get('plan') or {}
        print_line(r, f'poured {r.get("poured_frac")} spilled {r.get("spilled_frac")} left {r.get("left_frac")} '
                      f'(of {r.get("n_beads")}) | peak {pl.get("peak_deg")} lean {pl.get("lean_deg")} | cup err '
                      f'{r.get("cup_err_mm")} target err {r.get("target_err_mm")} back {r.get("cup_back_err_mm")} mm')
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=sum(r['success'] for r in res), failures=fails, servo=a.servo,
                   speed=a.speed, bus=a.bus, camera=a.camera, calib=a.calib, into=a.into, rice=a.rice,
                   flow=not a.no_flow, pause=a.pause, seeds=[seeds[0], seeds[-1]], median=median_motion(res),
                   **(dict(cup='owner') if a.owner_cup else {}))
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
