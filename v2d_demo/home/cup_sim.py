"""End-to-end test of home/cup.py (pick the cup up, put it down elsewhere) on the simulated rig: the owner's webcam and
folded rest, the servo model fitted to the owner's arm, the bus as it is today, a calibration as good as the owner's
real one, then cup.run() as the owner runs it, scored from the simulator's true state.

The scene is pour_sim.py's cup (4.2-5 cm across, 6-7 cm tall, 14-18 cm from the base; --owner-cup: the owner's
cup, pour_sim.OWNER_CUP: tapered, 46 mm across the rim, 32 at the foot, 55 mm tall, 10 g), empty, or with rice-like
grains (--rice), alone or with the owner's pot on the table (--with-pot: the destination and the path must keep clear
of it). The destination is drawn where cupplan.WHERE says it may go (draw_dest): 13-21 cm from the base, up to 60 deg
either side, not where the folded arm rests, 8 cm or more from the cup and clear of the pot.

Success: the cup stands upright (under 10 deg) on the table within 15 mm of the destination, the gripper open and
away; with grains, at most 5 % of them out of the cup; the pot not knocked (moved under 10 mm).

Usage:  python -m home.cup_sim --trials 8 --workers 8 [--rice] [--with-pot] [--owner-cup] [--no-flow]
                                [--no-center] [--out DIR --trace] [--video DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home import cup as cup_prog  # noqa: E402
from home import pour_sim  # noqa: E402
from home.kitrun import HoldingExecutor  # noqa: E402
from home.procedures import measure_joint_map  # noqa: E402
from home.simrig import SimRig  # noqa: E402
from home.simstats import Tracer, good_calibration, median_motion, print_line  # noqa: E402

LABELS = dict(no_cup='perception', no_plan='unreachable', grasp_miss='grasp_miss', dropped='dropped_cup',
              stopped='stopped', done=None)


def draw_dest(rng, c, pot_xy=None, pot_r=0.0, cup_r=0.025):
    """Where the owner might ask the cup to go, inside what cupplan.WHERE allows: 13-21 cm from the base, up to 60 deg
    either side, 8 cm or more from where the cup stands, not where the folded arm rests (the cup's wall at least
    REST_GAP + 1 cm from the folded hand, lid_sim.OWNER_REST), and clear of the pot (its handles' circle and 5.5 cm)."""
    from home.cupplan import REST_GAP
    from home.lid_sim import OWNER_REST
    from home.rig import Kin
    X = Kin().cloud_world(np.asarray(OWNER_REST, float))
    X = X[X[:, 2] < 0.08, :2]
    for _ in range(500):
        r, a = rng.uniform(0.13, 0.21), np.radians(rng.uniform(-60, 60))
        d = np.array([r * np.cos(a), r * np.sin(a)])
        if np.hypot(*(d - c)) < 0.08 or np.linalg.norm(X - d, axis=1).min() < cup_r + REST_GAP + 0.01:
            continue
        if pot_xy is not None and np.hypot(*(d - pot_xy)) < pot_r + 0.025 + 0.03:
            continue
        return d
    return None


def trial(seed, servo='fitted', speed=0.5, save_dir=None, bus='raw_sync', flow=True, rice=False, with_pot=False,
          trace=False, center=True, owner_cup=False, video=None):
    from home.lid_sim import OWNER_CAM, OWNER_REST
    pour_sim.SCENE.update(into='pot' if with_pot else 'none', rice=rice, beads=rice,
                          cup='owner' if owner_cup else 'sim')
    rig = SimRig(seed, scene=pour_sim.pour_scene, servo=servo, bus=bus, cam_pose=OWNER_CAM, rest=OWNER_REST)
    t0 = time.time()
    quiet = lambda *a: None
    s = rig.scene_info['pour_scene']
    c_true = np.asarray(s.vessel_xy, float)
    pot_xy = np.asarray(s.target_xy, float) if with_pot else None
    dest = draw_dest(np.random.default_rng(seed + 7), c_true, pot_xy, s.pot['span'] / 2 if with_pot else 0.0,
                     s.vessel_r)
    r = dict(seed=seed, rice=rice, with_pot=with_pot, owner_cup=owner_cup, n_beads=s.n_beads,
             cup_xy=c_true.round(4).tolist(), dest=None if dest is None else dest.round(4).tolist())
    tracer = rec = None
    try:
        arm = rig.arm
        bus_cfg, rig.bus = rig.bus, None
        jm = measure_joint_map(arm, rig.user, say=quiet)
        jm, cam = good_calibration(rig, jm)
        arm.torque(True)
        rig.clock.sleep_until(rig.clock.now() + 0.6)
        rig.bus = bus_cfg
        q0 = jm.to_q(arm.read())
        cs, ts = pour_sim.measured_specs(s, rig.rng)
        pot = ts if with_pot else None
        vid = rig.m.body('object').id
        bead_ids = [rig.m.body(f'bead{i}').id for i in range(s.n_beads)]
        pot_id = rig.m.body('target').id if with_pot else None
        tracer = Tracer(rig, bodies=('object',))
        if video:                                             # the camera rolls from here (it only looks)
            from home import simvideo

            def live(rg):
                p, R = rg.d.xpos[vid], rg.d.xmat[vid].reshape(3, 3)
                t = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
                pm = f', pot moved {np.hypot(*(rg.d.xpos[pot_id][:2] - pot_xy)) * 1000:.1f} mm' if with_pot else ''
                return f'sim truth: cup {np.hypot(*(p[:2] - dest)) * 1000:.0f} mm from the destination, tilt {t:.0f} deg' + pm
            opt_s = ' '.join(x for x in ('--owner-cup' if owner_cup else '', '--with-pot' if with_pot else '',
                                         '--rice' if rice else '', '--no-center' if not center else '',
                                         '--no-flow' if not flow else '', f'--speed {speed}' if speed != 0.5 else '',
                                         f'--bus {bus}' if bus != 'raw_sync' else '') if x)
            rec = simvideo.Recorder(rig, video, 'cup' + ('_owner' if owner_cup else '') + ('_pot' if with_pot else '')
                                    + ('_rice' if rice else '') + ('_nocenter' if not center else '')
                                    + ('_noflow' if not flow else ''), 'cup', seed, opt_s, seg=lambda: tracer.seg,
                                    live=live if dest is not None else None)
        opts = dict(execute=True, yes=True, flow=flow, center=center, speed=speed, robot_id=None,
                    limits=pour_sim.owner_limits(),
                    executor=tracer.executor(HoldingExecutor, arm, jm, rig.clock, rig.kin, speed=speed),
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = cup_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, cs, dest, q0, opts,
                           say=rec.say if rec else quiet, ask=lambda p: '', pot=pot)
        rig.clock.sleep_until(rig.clock.now() + 1.0)
        if 'cup' in log:
            r['cup_err_mm'] = round(float(np.hypot(*(np.asarray(log['cup']['center']) - c_true))) * 1000, 1)
        r['program'] = {k: log.get(k) for k in ('result', 'plan', 'after', 'execution', 'cup_fit', 'pot')}
        pv, Rv = rig.d.xpos[vid].copy(), rig.d.xmat[vid].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(Rv[2, 2], -1, 1))))
        off = float(np.hypot(*(pv[:2] - dest)))
        inside = lambda p: np.linalg.norm((Rv.T @ (p - pv))[:2]) < s.vessel_r and -0.002 < (Rv.T @ (p - pv))[2] < \
            s.vessel_h + 0.004
        out_frac = (1 - sum(inside(rig.d.xpos[b]) for b in bead_ids) / len(bead_ids)) if bead_ids else 0.0
        pot_moved = float(np.hypot(*(rig.d.xpos[pot_id][:2] - pot_xy))) if with_pot else 0.0
        r.update(cup_tilt_deg=round(tilt, 1), off_dest_mm=round(off * 1000, 1), cup_z_mm=round(pv[2] * 1000, 1),
                 spilled_frac=round(out_frac, 3), pot_moved_mm=round(pot_moved * 1000, 1))
        fail = LABELS.get(log['result'], log['result'])
        if fail is None:
            fail = ('knocked_pot' if pot_moved > 0.010 else 'not_upright' if tilt > 10 or pv[2] > 0.005 else
                    'off_target' if off > 0.015 else 'spilled' if out_frac > 0.05 else None)
        r.update(success=fail is None, failure=fail)
    except Exception as e:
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=8)
    ap.add_argument('--seed0', type=int, default=14000)
    ap.add_argument('--servo', default='fitted')
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--bus', default='raw_sync')
    ap.add_argument('--rice', action='store_true', help='the cup holds rice-like grains')
    ap.add_argument('--with-pot', action='store_true', help="the owner's pot on the table, to keep clear of")
    ap.add_argument('--no-flow', action='store_true')
    ap.add_argument('--no-center', action='store_true', help='the plain grasp, without centring the cup first')
    ap.add_argument('--owner-cup', action='store_true', help="the owner's cup (pour_sim.OWNER_CUP: tapered, light)")
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--trace', action='store_true')
    ap.add_argument('--video', default=None, metavar='DIR', help='an MP4 of each trial there (home.simvideo)')
    a = ap.parse_args()
    servo = None if a.servo == 'none' else a.servo
    bus = None if a.bus == 'none' else a.bus
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.trials))
    args = [(sd, servo, a.speed, a.out, bus, not a.no_flow, a.rice, a.with_pot, a.trace, not a.no_center, a.owner_cup,
             a.video) for sd in seeds]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = pool.starmap(trial, args)
    else:
        res = [trial(*x) for x in args]
    for r in res:
        print_line(r, f'off {r.get("off_dest_mm")} mm tilt {r.get("cup_tilt_deg")} spilled {r.get("spilled_frac")} '
                      f'pot moved {r.get("pot_moved_mm")} | cup err {r.get("cup_err_mm")} | move '
                      f'{((r.get("program") or {}).get("plan") or {}).get("move_cm")} cm')
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=sum(r['success'] for r in res), failures=fails, rice=a.rice,
                   with_pot=a.with_pot, owner_cup=a.owner_cup, flow=not a.no_flow, center=not a.no_center,
                   seeds=[seeds[0], seeds[-1]], median=median_motion(res))
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
