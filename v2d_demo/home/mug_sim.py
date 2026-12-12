"""End-to-end test of home/mugbasket.py on the simulated rig (no hardware): the kit's own calibration with a scripted
person, then the mug program as the owner runs it, scored by the mug task's scorer (sim/mug.py).

Each trial draws a new rig (as test_in_sim.py: hidden joint offsets and direction flips, a webcam at a random place
with an unknown focal length, the folded rest pose) and a mug-and-basket scene from the mug task's distribution
(sim/mug.py, which is sim/pick_place.py's: a mug with a handle, radius 19-26 mm, height 55-70 mm, 20-80 g, friction
0.5-1.1, 12-21 cm from the base at an azimuth of -40 to +20 deg, any handle direction; a basket with a 12 x 12 cm
inside and 3 cm walls at (2, 18.5) cm). Drawn again until the mug is clear of the folded arm. The mug is yellow and
the basket green, the program's defaults (the owner's tray colour; a yellow toy mug). The person measures with a
ruler: the mug (1 mm; height 0.5 mm), its handle (1 mm), the basket's heights (1 mm) and wall (0.5 mm). It runs
calibration step 1 (joint map) and step 3 (camera from 8 sticker touches, zeros refined), then mugbasket.run() with
--execute --yes --no-pause at half speed.

Scoring (sim.mug.finish, after the program; nothing in the pipeline reads the simulator's state): the mug's bottom
centre inside the basket's inside, tilted under 20 deg, its handle within 20 deg of +x. Labels: the program's
(perception, unreachable, grasp_miss, dropped, stopped) or the scorer's (dropped, outside_basket, tipped, handle).

Usage:  MUJOCO_GL=egl python -m home.mug_sim --trials 20 --seed0 10000 [--servo fitted|none] [--workers 2] [--out DIR]
"""
import argparse
import json
import os
import sys
import time
import types

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import mug as simmug  # noqa: E402
from sim.pick_place import wrap  # noqa: E402
from sim.scene import cup_mesh, handle_box  # noqa: E402

MUG_RGBA = (0.95, 0.80, 0.10, 1)       # a yellow toy mug (finder 'yellow')
BASKET_RGBA = (0.30, 0.70, 0.40, 1)    # a green basket, like the owner's tray (finder 'green')
BASKET_T = 0.006                       # sim/scene.py's basket: 6 mm walls, a 4 mm floor
BASKET_FLOOR = 0.004
NOSLIP = 5                             # as plate_sim.py (sim/rack.py): no soft-contact creep of the pinch. Without
                                       # it the mug slid down through the jaws and dropped during the 20-40 s hold of
                                       # the home kit's half-speed runs (dev seeds 10001-10003: the jaw closed onto
                                       # its target with no slip on a real pinch to explain it); the full
                                       # simulation's quicker mug task (sim/scene.py) does not set it


def handle_geometry(c):
    """The handle of sim/scene.py's cup, as the owner would measure it: how far it sticks out beyond the body, its
    bottom and top above the table, and its thickness (m)."""
    hr = 0.3 * c.height
    out = 1.2 * hr + 0.0035
    dz = np.sqrt(hr ** 2 - (0.2 * hr) ** 2)                # where the C meets the wall
    return dict(out=out, low=0.5 * c.height - dz - 0.0035, high=0.5 * c.height + dz + 0.0035, thick=0.007)


def mug_scene(spec, rng, clear):
    """SimRig scene hook: the mug (body 'object') and the basket, as sim/scene.py builds them for the mug task (its
    geometry and physics), coloured as the program's defaults."""
    for _ in range(200):
        s = simmug.sample_scene(rng)
        reach = s.cup.radius + handle_geometry(s.cup)['out']
        if clear(np.asarray(s.cup_xy), reach):
            break
    s.cup.rgba = MUG_RGBA
    if NOSLIP:
        spec.option.noslip_iterations = NOSLIP
    wb = spec.worldbody
    # basket: floor + four walls (sim/scene.build)
    bx, by = s.basket_xy
    ix, iy = s.basket_inner
    t, h = BASKET_T, s.basket_wall_h
    bas = wb.add_body(name='basket', pos=[bx, by, 0])
    brgba = list(BASKET_RGBA)
    bas.add_geom(name='basket_floor', type=mujoco.mjtGeom.mjGEOM_BOX, size=[ix / 2 + t, iy / 2 + t, 0.002],
                 pos=[0, 0, 0.002], rgba=brgba)
    for k, (px, py, sx, sy) in enumerate([(ix / 2 + t / 2, 0, t / 2, iy / 2 + t), (-ix / 2 - t / 2, 0, t / 2, iy / 2 + t),
                                          (0, iy / 2 + t / 2, ix / 2, t / 2), (0, -iy / 2 - t / 2, ix / 2, t / 2)]):
        bas.add_geom(name=f'basket_wall{k}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, h / 2],
                     pos=[px, py, h / 2], rgba=brgba)
    # cup: free body, cylinder + handle collision, hollow visual mesh (sim/scene.build)
    c = s.cup
    cup = wb.add_body(name='object', pos=[s.cup_xy[0], s.cup_xy[1], 0.0],
                      quat=[np.cos(s.cup_yaw / 2), 0, 0, np.sin(s.cup_yaw / 2)])
    cup.add_freejoint(name='object')
    cup.explicitinertial = True
    cup.mass = c.mass
    cup.ipos = [0, 0, 0.4 * c.height]
    ixx = c.mass * (3 * c.radius ** 2 + c.height ** 2) / 12
    cup.inertia = [ixx, ixx, c.mass * c.radius ** 2 / 2]
    v, f = cup_mesh(c)
    spec.add_mesh(name='cup_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    cup.add_geom(name='cup_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='cup_vis', contype=0, conaffinity=0,
                 group=1, rgba=list(c.rgba), density=0)
    cup.add_geom(name='cup_body', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c.radius, c.height / 2],
                 pos=[0, 0, c.height / 2], friction=[c.friction, 0.005, 0.0001], condim=4, group=3, rgba=[1, 0, 0, 0.3])
    hp, hs = handle_box(c)
    cup.add_geom(name='cup_handle', type=mujoco.mjtGeom.mjGEOM_BOX, size=list(hs), pos=list(hp),
                 friction=[c.friction, 0.005, 0.0001], group=3, rgba=[1, 0, 0, 0.3])
    lo = np.array([bx - ix / 2 - t, by - iy / 2 - t]) - 0.03
    hi = np.array([bx + ix / 2 + t, by + iy / 2 + t]) + 0.03
    sticker_ok = lambda xy: (not (lo[0] < xy[0] < hi[0] and lo[1] < xy[1] < hi[1])
                             and np.hypot(*(xy - np.asarray(s.cup_xy))) > reach + 0.02)
    return dict(obj_xy=s.cup_xy, dims=dict(height=c.height, width=2 * c.radius, length=2 * c.radius), shape='mug',
                colour='yellow', mu_grip=max(c.friction, 1.0), sticker_ok=sticker_ok, mug_scene=s)


def measured_specs(s, rng, shape='box'):
    """What the owner would write into mug.json and basket.json, with a ruler's errors."""
    from home.mugplan import BasketSpec, MugSpec
    c = s.cup
    n = lambda sd: float(rng.normal(0, sd))
    hg = handle_geometry(c)
    D = 2 * c.radius + n(0.001)
    ms = MugSpec(colour='yellow', diameter=D, height=c.height + n(0.0005), foot_diameter=D,
                 handle_out=hg['out'] + n(0.001), handle_low=hg['low'] + n(0.001), handle_high=hg['high'] + n(0.001),
                 handle_thick=hg['thick'] + n(0.0005))
    ix, iy = s.basket_inner
    bs = BasketSpec(colour='green', shape=shape, rim_height=s.basket_wall_h + n(0.001), floor=BASKET_FLOOR + n(0.0005),
                    wall=BASKET_T + n(0.0005), inside_x=ix + n(0.001), inside_y=iy + n(0.001), margin=0.010,
                    name='basket')
    return ms, bs


LABELS = dict(no_mug='perception', no_basket='perception', no_plan='unreachable', grasp_miss='grasp_miss',
              dropped='dropped', stopped='stopped', put_back='unreachable', done=None)


def trial(seed, servo='fitted', speed=0.5, save_dir=None, shape='box'):
    from home import mug as mug_prog
    from home.executor import Executor
    from home.procedures import calibrate_camera_and_zeros, collect_touches, measure_joint_map
    from home.simrig import SimRig
    rig = SimRig(seed, scene=mug_scene, servo=servo)
    t0 = time.time()
    quiet = lambda *a: None
    s = rig.scene_info['mug_scene']
    r = dict(seed=seed, scene=dict(cup_xy=np.round(s.cup_xy, 4).tolist(), cup_yaw_deg=round(float(np.degrees(s.cup_yaw)), 1),
                                   R=round(s.cup.radius, 4), H=round(s.cup.height, 4), mass=round(s.cup.mass, 3),
                                   friction=round(s.cup.friction, 2)),
             cam_pos=rig.cam_pos.round(3).tolist(), fovy=round(rig.fovy, 1), rest=rig.rest.round(3).tolist())
    try:
        arm = rig.arm
        jm = measure_joint_map(arm, rig.user, say=quiet)
        Q, uv, _ = collect_touches(arm, rig.cam, rig.user, jm, 8)
        jm, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (rig.W, rig.H), None)
        r['zero_err_deg'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
        r['focal_err_pct'] = round(100 * (cam.K[0, 0] / rig.Ktrue[0, 0] - 1), 1)
        arm.torque(True)
        q0 = jm.to_q(arm.read())
        ms, bs = measured_specs(s, rig.rng, shape)
        r['specs'] = dict(mug=mug_prog.spec_dict(ms), basket=mug_prog.spec_dict(bs))
        trace = r['mug_trace'] = []

        class TracingExecutor(Executor):                       # diagnostics only: the program never sees this
            def run(self, Q, name):
                try:
                    return super().run(Q, name)
                finally:
                    P, Rm = rig.object_pose()
                    Rt = rig.d.site('tcp').xmat.reshape(3, 3)
                    rel = np.arctan2(Rm[1, 0], Rm[0, 0]) - np.arctan2(Rt[1, 0], Rt[0, 0])
                    trace.append(dict(seg=name, t=round(rig.d.time, 2), pos=np.round(P, 4).tolist(),
                                      handle_rel_deg=round(float(np.degrees(wrap(rel))), 1),
                                      handle_deg=round(float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))), 1),
                                      tilt_deg=round(float(np.degrees(np.arccos(np.clip(Rm[2, 2], -1, 1)))), 1),
                                      gap_mm=round(rig.kin.gap(rig.d.qpos[5]) * 1000, 1)))
        opts = dict(execute=True, yes=True, pause=False, speed=speed, robot_id=None, limits=None,
                    executor=TracingExecutor(arm, jm, rig.clock, rig.kin, speed=speed),
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = mug_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, ms, bs, q0, opts, say=quiet)
        rig.clock.sleep_until(rig.clock.now() + 1.0)
        # diagnostics (read after the run): how well the program saw the mug, its handle and the basket
        if 'mug' in log:
            r['mug_err_mm'] = round(float(np.hypot(*(np.asarray(log['mug']['center']) - s.cup_xy))) * 1000, 1)
        if log.get('handle'):
            h = log['handle']
            r['handle_seen'] = dict(hidden=h['hidden'], hyps_deg=h['hyps_deg'],
                                    err_deg=[round(float(np.degrees(abs(wrap(np.radians(d) - s.cup_yaw)))), 1)
                                             for d in h['hyps_deg']])
        if log.get('basket'):
            r['basket_err_mm'] = round(float(np.hypot(*(np.asarray(log['basket']['center']) - s.basket_xy))) * 1000, 1)
        r['program'] = {k: log.get(k) for k in ('result', 'plan', 'after', 'execution', 'mug_fit', 'mug', 'handle',
                                                'basket', 'reasons')}
        result = dict(success=False, failure=LABELS.get(log['result'], log['result']), seed=seed)
        simmug.finish(types.SimpleNamespace(t=rig.d.time), rig.d, lambda _: rig.object_pose(), None, s, {}, result,
                      None)
        result.pop('log', None)
        r.update(result)
    except Exception as e:                                      # a crash is a result too
        import traceback
        r.update(success=False, failure='crash', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-1500:])
    finally:
        rig.close()
    r['wall_s'] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed0', type=int, default=10000)
    ap.add_argument('--servo', default='fitted', help='fitted (the owner\'s arm), none (ideal servos), or a fit JSON')
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--shape', default='box', choices=['box', 'any'], help='how the program fits the basket')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    servo = None if a.servo == 'none' else a.servo
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.trials))
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = pool.starmap(trial, [(sd, servo, a.speed, a.out, a.shape) for sd in seeds])
    else:
        res = [trial(sd, servo, a.speed, a.out, a.shape) for sd in seeds]
    for r in res:
        ex = (r.get('program') or {}).get('execution') or {}
        print(r['seed'], 'OK  ' if r['success'] else f'FAIL {r["failure"]}', 'place', r.get('place_err_mm'),
              'handle', r.get('handle_err_deg'), 'tilt', r.get('tilt_deg'), 'seen', r.get('handle_seen'),
              'choice', ex.get('handle_choice'), (r.get('program') or {}).get('reasons'), r.get('error', ''),
              f'{r["wall_s"]} s', flush=True)
    n_ok = sum(r['success'] for r in res)
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=n_ok, failures=fails, servo=a.servo, speed=a.speed, shape=a.shape,
                   seeds=[seeds[0], seeds[-1]])
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
