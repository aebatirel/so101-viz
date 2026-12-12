"""End-to-end test of home/lid.py on the simulated rig (no hardware): the kit's own calibration with a scripted
person, then the lid program as the owner runs it (off, aside, back on), scored by the lid task's scorer.

Each trial draws a new rig (as test_in_sim.py: hidden joint offsets and direction flips, a webcam at a random place
with an unknown focal length, the folded rest pose) and a pot-and-lid scene from the lid task's distribution
(sim/lid.py sample_scene: pot 8.4-10.8 cm across and 3.5-5 cm tall, 15-20 cm from the base between 35 deg right and
5 deg left, the lid 50-140 g with a knob 18-26 mm across and 15-22 mm tall, sitting up to 2.4 mm off centre in its
3 mm of play, friction 0.5-1.0), built as sim/lid.py builds it (the same bodies, masses, collision shapes and the
flange's 20 deg lead-in). Pot, lid and knob are all yellow (the home kit's default colour for them; the owner's toys
are one colour). The person measures with a ruler: diameters to 1 mm, heights and the knob to 0.5 mm. It runs
calibration step 1 (joint map) and step 3 (camera from 8 sticker touches, zeros refined), then lid.run() with
--execute --yes --no-pause at half speed.

Scoring (sim.lid.finish, after the program; nothing in the pipeline reads the simulator's state): the lid seated on
the pot (its underside within 2 mm of the rim, centred within 4.5 mm, tilted under 3 deg), the pot moved at most
1 cm; failures labelled as in sim/lid.py (perception, unreachable, grasp_miss, dropped, not_removed, not_seated,
pot_moved), plus 'stopped' (the program stopped the arm) and 'crash'.

--variant split runs ./lid --off and then ./lid --on (with the record --off leaves); --variant camera runs --off and
then --on without that record (the lid and the pot found by the camera alone). The default is the full run.

Usage:  MUJOCO_GL=egl python -m home.lid_sim --trials 20 --seed0 9000 [--servo fitted|none] [--workers 2] [--out DIR]
                                             [--variant both|split|camera]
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
from home import lid as lid_prog  # noqa: E402
from home.kitrun import HoldingExecutor  # noqa: E402
from home.lidplan import LidSpec, PotSpec, spec_dict  # noqa: E402
from home.procedures import calibrate_camera_and_zeros, collect_touches, measure_joint_map  # noqa: E402
from home.simrig import COLOURS, SimRig  # noqa: E402
from sim import lid as simlid  # noqa: E402
from sim.scene import add_ring, ring_mesh  # noqa: E402

COLOUR = 'yellow'                                   # lidplan's default for both
RGBA = (*COLOURS[COLOUR], 1.0)


def add_pot_and_lid(spec, s):
    """The pot and the lid of sim/lid.py build() (same bodies, inertias, collision shapes, friction), the lid named
    'object' (the rig's object), all in RGBA. The flange is drawn too (sim/lid.py draws it in its hidden collision
    group only): a real lid's flange shows under its edge."""
    wb = spec.worldbody
    pot = wb.add_body(name='pot', pos=[s.pot_xy[0], s.pot_xy[1], 0])
    pot.add_freejoint(name='pot')
    pot.explicitinertial = True
    pot.mass = 0.6
    pot.ipos = [0, 0, 0.35 * s.pot_h]
    i_xx = 0.6 * (3 * s.pot_r ** 2 + s.pot_h ** 2) / 12
    pot.inertia = [i_xx, i_xx, 0.6 * s.pot_r ** 2 / 2]
    v, f = ring_mesh(s.pot_r, s.pot_h, simlid.POT_WALL)
    spec.add_mesh(name='pot_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    pot.add_geom(name='pot_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='pot_vis', contype=0, conaffinity=0, group=1,
                 rgba=list(RGBA), density=0)
    add_ring(pot, 'pot', s.pot_r, s.pot_h, simlid.POT_WALL, n_seg=32, friction=0.6)

    lid = wb.add_body(name='object', pos=[s.pot_xy[0] + s.lid_off[0], s.pot_xy[1] + s.lid_off[1], s.pot_h + 0.0005])
    lid.add_freejoint(name='object')
    lid.explicitinertial = True
    lid.mass = s.lid_mass
    R = s.pot_r + simlid.OVERHANG
    lid.ipos = [0, 0, simlid.LID_T]
    lid.inertia = [s.lid_mass * R ** 2 / 4, s.lid_mass * R ** 2 / 4, s.lid_mass * R ** 2 / 2]
    fr = [s.friction, 0.005, 0.0001]
    lid.add_geom(name='lid_plate', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[R, simlid.LID_T / 2],
                 pos=[0, 0, simlid.LID_T / 2], rgba=list(RGBA), group=1, friction=[0.6, 0.005, 0.0001], condim=4)
    r_sk = s.pot_r - simlid.POT_WALL - simlid.SKIRT_GAP
    add_ring(lid, 'skirt', r_sk, simlid.SKIRT_H, 0.002, z0=-simlid.SKIRT_H, n_seg=24, bottom=False, friction=0.5,
             taper=simlid.SKIRT_TAPER)
    v, f = ring_mesh(r_sk, simlid.SKIRT_H, 0.002, bottom=False)
    spec.add_mesh(name='skirt_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    lid.add_geom(name='skirt_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='skirt_vis', pos=[0, 0, -simlid.SKIRT_H],
                 contype=0, conaffinity=0, group=1, rgba=list(RGBA), density=0)
    lid.add_geom(name='knob', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[s.knob_r, s.knob_h / 2],
                 pos=[0, 0, simlid.LID_T + s.knob_h / 2], rgba=list(RGBA), group=1, friction=fr, condim=4)


def lid_scene(spec, rng, clear):
    """SimRig scene hook: a scene from sim/lid.py's distribution, clear of the folded arm."""
    for _ in range(100):
        s = simlid.sample_scene(rng)
        if clear(np.asarray(s.pot_xy), s.pot_r + simlid.OVERHANG):
            break
    s.pot_rgba = s.lid_rgba = RGBA
    add_pot_and_lid(spec, s)
    R = s.pot_r + simlid.OVERHANG
    sticker_ok = lambda xy: np.hypot(*(xy - np.asarray(s.pot_xy))) > R + 0.02
    return dict(obj_xy=s.pot_xy, dims=dict(height=s.pot_h + simlid.LID_T + s.knob_h, width=2 * R, length=2 * R),
                shape='lid', colour=COLOUR, mu_grip=1.0, sticker_ok=sticker_ok, lid_scene=s)


def measured_specs(s, rng):
    """What the owner would write into lid.json and pot.json, with a ruler's errors."""
    n = lambda sd: float(rng.normal(0, sd))
    pot = PotSpec(colour=COLOUR, diameter=2 * s.pot_r + n(0.001), height=s.pot_h + n(0.0005))
    lid = LidSpec(colour=COLOUR, diameter=2 * (s.pot_r + simlid.OVERHANG) + n(0.001),
                  thickness=simlid.LID_T + n(0.0005), rest_height=simlid.SKIRT_H + simlid.LID_T + n(0.0005),
                  knob_diameter=2 * s.knob_r + n(0.0005), knob_height=s.knob_h + n(0.0005),
                  flange_diameter=2 * (s.pot_r - simlid.POT_WALL - simlid.SKIRT_GAP) + n(0.001))
    return lid, pot


LABELS = dict(no_lid='perception', not_found='perception', lost_lid='perception', lost_pot='perception',
              no_plan='unreachable', no_plan_on='unreachable', grasp_miss='grasp_miss', dropped='dropped',
              not_removed='not_removed', stopped='stopped', done=None)


def trial(seed, servo='fitted', speed=0.5, save_dir=None, variant='both'):
    rig = SimRig(seed, scene=lid_scene, servo=servo)
    t0 = time.time()
    quiet = lambda *a: None
    s = rig.scene_info['lid_scene']
    r = dict(seed=seed, scene={k: (np.round(v, 4).tolist() if isinstance(v, (tuple, np.ndarray)) else
                                   (round(v, 4) if isinstance(v, float) else v))
                               for k, v in vars(s).items() if k not in ('cam_pos', 'cam_target', 'pot_rgba', 'lid_rgba')},
             cam_pos=rig.cam_pos.round(3).tolist(), fovy=round(rig.fovy, 1), rest=rig.rest.round(3).tolist())
    lid_id, pot_id = rig.m.body('object').id, rig.m.body('pot').id
    truth = lambda b: (rig.d.xpos[b].copy(), rig.d.xmat[b].reshape(3, 3).copy())     # scoring and diagnostics only
    try:
        arm = rig.arm
        jm = measure_joint_map(arm, rig.user, say=quiet)
        Q, uv, _ = collect_touches(arm, rig.cam, rig.user, jm, 8)
        jm, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (rig.W, rig.H), None)
        r['zero_err_deg'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
        r['focal_err_pct'] = round(100 * (cam.K[0, 0] / rig.Ktrue[0, 0] - 1), 1)
        arm.torque(True)
        q0 = jm.to_q(arm.read())
        lid, pot = measured_specs(s, rig.rng)
        r['specs'] = dict(lid=spec_dict(lid), pot=spec_dict(pot))
        trace = r['trace'] = []
        snaps = {}

        class TracingExecutor(HoldingExecutor):                # diagnostics only: the program never sees this
            def run(self, Q, name):
                try:
                    return super().run(Q, name)
                finally:
                    lp, lR = truth(lid_id)
                    pp, _ = truth(pot_id)
                    if name == 'release' and 'aside' not in snaps:
                        snaps['aside'] = lp.copy()
                    trace.append(dict(seg=name, t=round(rig.d.time, 2), lid=np.round(lp, 4).tolist(),
                                      pot=np.round(pp, 4).tolist(),
                                      lid_tilt=round(float(np.degrees(np.arccos(np.clip(lR[2, 2], -1, 1)))), 1),
                                      tcp=np.round(rig.d.site('tcp').xpos, 4).tolist(),
                                      gap_mm=round(rig.kin.gap(rig.d.qpos[5]) * 1000, 1)))
        states = []
        opts = dict(mode='both' if variant == 'both' else 'off', execute=True, yes=True, pause=False, speed=speed,
                    robot_id=None, limits=None, executor=TracingExecutor(arm, jm, rig.clock, rig.kin, speed=speed),
                    save_state=states.append,
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = lid_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, lid, pot, q0, opts, say=quiet)
        if variant != 'both':
            r['program_off'] = {k: log.get(k) for k in ('result', 'found', 'plan', 'look_aside', 'execution')}
            if log['result'] == 'off_done':                     # then ./lid --on, from the rest pose it came back to
                spot = (log.get('plan') or {}).get('spot')
                opts.update(mode='on', state=states[-1] if variant == 'split' else None,
                            executor=TracingExecutor(arm, jm, rig.clock, rig.kin, speed=speed),
                            preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}_on.jpg'))
                log = lid_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, lid, pot, jm.to_q(arm.read()), opts,
                                   say=quiet)
                log.setdefault('plan', {})['spot'] = spot
        rig.clock.sleep_until(rig.clock.now() + 1.0)
        lp0 = np.asarray(s.pot_xy) + np.asarray(s.lid_off)
        if log.get('found') and 'center' in log['found']:
            r['lid_seen_err_mm'] = round(float(np.hypot(*(np.asarray(log['found']['center']) - lp0))) * 1000, 1)
        r['program'] = {k: log.get(k) for k in ('result', 'found', 'plan', 'look_aside', 'put_back', 'plan_on_again',
                                                'after', 'execution', 'plan_s')}
        result = dict(success=False, failure=LABELS.get(log['result'], log['result']), seed=seed)
        spot = (log.get('plan') or {}).get('spot')
        if spot is not None and 'aside' in snaps:
            snaps['aside_target'] = np.asarray(spot, float)
        elif 'aside' in snaps:
            snaps.pop('aside')
        simlid.finish(types.SimpleNamespace(t=rig.d.time), rig.d, truth, lid_id, pot_id, s, snaps, {}, result, None)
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
    ap.add_argument('--seed0', type=int, default=9000)
    ap.add_argument('--servo', default='fitted', help='fitted (the owner\'s arm), none (ideal servos), or a fit JSON')
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--variant', default='both', choices=['both', 'split', 'camera'])
    a = ap.parse_args()
    servo = None if a.servo == 'none' else a.servo
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.trials))
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = pool.starmap(trial, [(sd, servo, a.speed, a.out, a.variant) for sd in seeds])
    else:
        res = [trial(sd, servo, a.speed, a.out, a.variant) for sd in seeds]
    for r in res:
        pr = r.get('program') or {}
        print(r['seed'], 'OK  ' if r['success'] else f'FAIL {r["failure"]}', f'seat {r.get("seat_offset_mm")} mm',
              f'dz {r.get("seat_dz_mm")}', f'tilt {r.get("seat_tilt_deg")}', f'pot {r.get("pot_shift_mm")}',
              f'aside {r.get("aside_err_mm")}', f'seen {r.get("lid_seen_err_mm")}', pr.get('result'),
              ((pr.get('plan') or {}).get('reason') or '')[:120], r.get('error', ''), f'{r["wall_s"]} s', flush=True)
    n_ok = sum(r['success'] for r in res)
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=n_ok, failures=fails, servo=a.servo, speed=a.speed,
                   seeds=[seeds[0], seeds[-1]], variant=a.variant)
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
