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


def pour_scene(spec, rng, clear):
    """SimRig scene hook: the cup with the beads (body 'object'), the target cup and the beads, as sim/pour.py builds
    them (its geometry, masses, physics settings), coloured yellow and red."""
    for _ in range(100):
        s = simpour.sample_scene(rng)
        if clear(np.asarray(s.vessel_xy), s.vessel_r) and clear(np.asarray(s.target_xy), s.target_r):
            break
    wb = spec.worldbody
    for name, r, h, xy, col, mass in (('object', s.vessel_r, s.vessel_h, s.vessel_xy, CUP_COLOUR, 0.045),
                                      ('target', s.target_r, s.target_h, s.target_xy, TARGET_COLOUR, 0.12)):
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
    P = simpour.bead_grid(s.vessel_r - simpour.WALL, s.n_beads)
    for i, p in enumerate(P):
        b = wb.add_body(name=f'bead{i}', pos=[s.vessel_xy[0] + p[0], s.vessel_xy[1] + p[1], p[2]])
        b.add_freejoint()
        b.explicitinertial = True
        b.ipos = [0, 0, 0]
        b.mass = s.bead_mass
        b.inertia = [0.4 * s.bead_mass * simpour.BEAD_R ** 2] * 3
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[simpour.BEAD_R, 0, 0], rgba=[0.95, 0.6, 0.1, 1], group=1,
                   condim=1, priority=1, solref=[0.006, 1])
    cups = ((np.asarray(s.vessel_xy), s.vessel_r), (np.asarray(s.target_xy), s.target_r))
    sticker_ok = lambda xy: all(np.hypot(*(xy - c)) > r + 0.02 for c, r in cups)
    return dict(obj_xy=s.vessel_xy, dims=dict(height=s.vessel_h, width=2 * s.vessel_r, length=2 * s.vessel_r),
                shape='cylinder', colour=CUP_COLOUR, mu_grip=1.0, sticker_ok=sticker_ok, pour_scene=s)


def measured_specs(s, rng):
    """What the owner would write into pour_cup.json and pour_target.json, with a ruler's errors (1 mm)."""
    n = lambda sd: float(rng.normal(0, sd))
    cs = CupSpec(colour=CUP_COLOUR, diameter=2 * s.vessel_r + n(0.001), height=s.vessel_h + n(0.001),
                 name='cup with the beads')
    ts = CupSpec(colour=TARGET_COLOUR, diameter=2 * s.target_r + n(0.001), height=s.target_h + n(0.001),
                 name='target cup')
    return cs, ts


LABELS = dict(no_cups='perception', no_plan='unreachable', grasp_miss='grasp_miss', dropped='dropped_cup',
              stopped='stopped', done=None)


def trial(seed, servo='fitted', speed=0.5, save_dir=None):
    rig = SimRig(seed, scene=pour_scene, servo=servo)
    t0 = time.time()
    quiet = lambda *a: None
    s = rig.scene_info['pour_scene']
    r = dict(seed=seed, scene={k: (np.round(v, 4).tolist() if isinstance(v, (tuple, list)) else v)
                               for k, v in vars(s).items()},
             cam_pos=rig.cam_pos.round(3).tolist(), fovy=round(rig.fovy, 1), rest=rig.rest.round(3).tolist())
    try:
        arm = rig.arm
        jm = measure_joint_map(arm, rig.user, say=quiet)
        Q, uv, _ = collect_touches(arm, rig.cam, rig.user, jm, 8)
        jm, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (rig.W, rig.H), None)
        r['zero_err_deg'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
        r['focal_err_pct'] = round(100 * (cam.K[0, 0] / rig.Ktrue[0, 0] - 1), 1)
        arm.torque(True)
        rig.clock.sleep_until(rig.clock.now() + 0.6)          # the beads settle (the arm holds still)
        q0 = jm.to_q(arm.read())
        cs, ts = measured_specs(s, rig.rng)
        r['specs'] = dict(cup=pour_prog.spec_dict(cs), target=pour_prog.spec_dict(ts))
        vid, tid = rig.m.body('object').id, rig.m.body('target').id
        bead_ids = [rig.m.body(f'bead{i}').id for i in range(s.n_beads)]
        trace = r['trace'] = []

        class TracingExecutor(HoldingExecutor):               # diagnostics only: the program never sees this
            def run(self, Q, name):
                try:
                    return super().run(Q, name)
                finally:
                    Rv = rig.d.xmat[vid].reshape(3, 3)
                    pt = rig.d.xpos[tid]
                    n_t = sum(np.hypot(*(rig.d.xpos[b][:2] - pt[:2])) < s.target_r - simpour.WALL
                              and rig.d.xpos[b][2] < s.target_h + 0.004 for b in bead_ids)
                    trace.append(dict(seg=name, t=round(rig.d.time, 2),
                                      cup_tilt=round(float(np.degrees(np.arccos(np.clip(Rv[2, 2], -1, 1)))), 1),
                                      cup_z_mm=round(float(rig.d.xpos[vid][2]) * 1000, 1), beads_in_target=int(n_t),
                                      gap_mm=round(rig.kin.gap(rig.d.qpos[5]) * 1000, 1)))
        opts = dict(execute=True, yes=True, pause=False, speed=speed, robot_id=None, limits=owner_limits(),
                    executor=TracingExecutor(arm, jm, rig.clock, rig.kin, speed=speed),
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = pour_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, cs, ts, q0, opts, say=quiet)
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
    r['wall_s'] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed0', type=int, default=11000)
    ap.add_argument('--servo', default='fitted', help='fitted (the owner\'s arm), none (ideal servos), or a fit JSON')
    ap.add_argument('--speed', type=float, default=0.5)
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
            res = pool.starmap(trial, [(sd, servo, a.speed, a.out) for sd in seeds])
    else:
        res = [trial(sd, servo, a.speed, a.out) for sd in seeds]
    for r in res:
        pl = (r.get('program') or {}).get('plan') or {}
        print(r['seed'], 'OK  ' if r['success'] else f'FAIL {r["failure"]}',
              f'poured {r.get("poured_frac")} spilled {r.get("spilled_frac")} left {r.get("left_frac")}',
              f'peak {pl.get("peak_deg")}', f'cup err {r.get("cup_err_mm")} target err {r.get("target_err_mm")} mm',
              f'back {r.get("cup_back_err_mm")} mm', pl.get('reason') or '', r.get('error', ''), f'{r["wall_s"]} s',
              flush=True)
    n_ok = sum(r['success'] for r in res)
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=n_ok, failures=fails, servo=a.servo, speed=a.speed,
                   seeds=[seeds[0], seeds[-1]])
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
