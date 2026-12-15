"""End-to-end test of home/plate.py on the simulated rig (no hardware): the kit's own calibration with a scripted
person, then the plate program as the owner runs it, scored by the rack task's scorer.

Each trial draws a new rig (as test_in_sim.py: hidden joint offsets and direction flips, a webcam at a random place
with an unknown focal length, the folded rest pose) and a plate-and-rack scene from the rack task's distribution
(sim/rack.py: plate 9.5-12 cm with a 1.2-1.8 cm deep well, a rack of 3-4 slots whose row points at the base within
3 degrees and 6 mm, up to 2 plates already standing in the farthest slots). The plates are magenta, the rack teal,
as the owner's toys. The person measures with a ruler: the plate (1 mm; height 0.5 mm), the slot's position (2 mm
each way), the rack's heights (1 mm). It runs calibration step 1 (joint map) and step 3 (camera from 8 sticker
touches, zeros refined), then plate.run() with --execute --yes --no-pause at half speed.

Scoring (sim.rack.finish, after the program; nothing in the pipeline reads the simulator's state): the plate stands
in the slot that was free, its lowest point within 8 mm of the rack floor, its face within 30 degrees of vertical,
the standing plates still in their slots.

Usage:  MUJOCO_GL=egl python -m home.plate_sim --trials 20 --seed0 3000 [--servo fitted|none] [--out DIR]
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
from home import plate as plate_prog  # noqa: E402
from home.kitrun import HoldingExecutor  # noqa: E402
from home.lid_sim import OWNER_CAM, OWNER_REST  # noqa: E402
from home.pour_sim import owner_limits  # noqa: E402
from home.simstats import Tracer, median_motion, print_line  # noqa: E402
from home.plateplan import PlateSpec, RackSpec  # noqa: E402
from home.procedures import calibrate_camera_and_zeros, collect_touches, measure_joint_map  # noqa: E402
from home.simrig import SimRig  # noqa: E402
from sim import rack as simrack  # noqa: E402


def rack_scene(spec, rng, clear):
    """SimRig scene hook: the plate (body 'object') flat on the table and the rack with its standing plates, as
    sim/rack.py builds them (its geometry, physics settings and colours)."""
    spec.option.noslip_iterations = 5                    # as sim/rack.py: no soft-contact creep of the pinch
    for _ in range(100):
        s = simrack.sample_scene(rng)
        if clear(np.asarray(s.plate_xy), s.plate.R):
            break
    p = s.plate
    wb = spec.worldbody
    simrack.add_plate(spec, wb, 'object', p, (s.plate_xy[0], s.plate_xy[1], 0.0002), (1, 0, 0, 0))
    o, u, v = s.row()
    yaw = float(np.arctan2(u[1], u[0]))
    rack = wb.add_body(name='rack', pos=[o[0], o[1], 0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=list(simrack.RACK_RGBA), group=1, condim=4,
              friction=[0.6, 0.005, 0.0001])
    f = s.fins_u()
    u0, u1 = f[0] - simrack.END_MARGIN, f[-1] + simrack.END_MARGIN
    w, WT, FZ = s.inner_w / 2, simrack.WALL_T, simrack.FLOOR_Z
    rack.add_geom(name='rack_floor', size=[(u1 - u0) / 2 + WT, w + WT, FZ / 2], pos=[(u0 + u1) / 2, 0, FZ / 2], **kw)
    for k, side in enumerate((-1, 1)):
        rack.add_geom(name=f'rack_side{k}', size=[(u1 - u0) / 2 + WT, WT / 2, s.wall_z / 2],
                      pos=[(u0 + u1) / 2, side * (w + WT / 2), s.wall_z / 2], **kw)
        rack.add_geom(name=f'rack_end{k}', size=[WT / 2, w, s.wall_z / 2],
                      pos=[(u0 if side < 0 else u1) + side * WT / 2, 0, s.wall_z / 2], **kw)
    for k, fu in enumerate(f):
        rack.add_geom(name=f'rack_fin{k}', size=[simrack.FIN_T / 2, w, s.fin_h / 2], pos=[fu, 0, FZ + s.fin_h / 2],
                      **kw)
    cs = s.slot_centres()
    for i in range(s.n_pre):
        k = s.n_slots - 1 - i
        q = simrack.upright_quat(u, s.pre_lean[i])
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, q)
        Rm = Rm.reshape(3, 3)
        pos = np.zeros(3)
        pos[:2] = cs[k] - (Rm @ np.array([-p.R, 0, p.h / 2]))[:2]
        pos[2] = FZ + 0.001 - (Rm @ np.array([-p.R, 0, p.h - simrack.T_PLATE / 2]))[2]
        simrack.add_plate(spec, wb, f'pre{i}', p, pos, q, rgba=(0.7, 0.15, 0.6, 1))
    corners = simrack.rack_corners(s)
    lo, hi = corners.min(0) - 0.03, corners.max(0) + 0.03
    sticker_ok = lambda xy: (not (lo[0] < xy[0] < hi[0] and lo[1] < xy[1] < hi[1])
                             and np.hypot(*(xy - np.asarray(s.plate_xy))) > p.R + 0.02)
    return dict(obj_xy=s.plate_xy, dims=dict(height=p.h, width=p.D, length=p.D), shape='plate', colour='magenta',
                mu_grip=1.0, sticker_ok=sticker_ok, rack_scene=s)


def measured_specs(s, rng):
    """What the owner would write into plate.json and rack.json, with a ruler's errors."""
    p = s.plate
    n = lambda sd: float(rng.normal(0, sd))
    ps = PlateSpec(colour='magenta', diameter=p.D + n(0.001), height=p.h + n(0.0005),
                   foot_diameter=2 * p.r_floor + n(0.002), brim=p.R - p.r_well + n(0.001), hook=0.003)
    free = s.n_slots - 1 - s.n_pre                                  # the farthest free slot
    slot = s.slot_centres()[free] + rng.normal(0, 0.002, 2)
    az = np.arctan2(slot[1], slot[0])
    u = np.array([np.cos(az), np.sin(az)])
    along = simrack.rack_corners(s) @ u
    top = s.wall_z if s.n_pre == 0 else max(s.wall_z, simrack.FLOOR_Z + p.D)
    rs = RackSpec(slot_x=float(slot[0]), slot_y=float(slot[1]), floor=simrack.FLOOR_Z + n(0.001),
                  fin_top=simrack.FLOOR_Z + s.fin_h + n(0.001), wall_top=s.wall_z + n(0.001), top=top + 0.002 + n(0.001),
                  slot_gap=s.pitch - simrack.FIN_T + n(0.001), near=float(along.min()) + n(0.002),
                  far=float(along.max()) + n(0.002), width=s.inner_w + 2 * simrack.WALL_T + n(0.002))
    return ps, rs, free


LABELS = dict(no_plate='perception', no_plan='unreachable', grasp_miss='grasp_miss', dropped='dropped',
              stopped='stopped', landed_high='landed_high', done=None)


def trial(seed, servo='fitted', speed=0.5, save_dir=None, bus='raw_sync', camera='owner', pause=False, flow=True,
          lift_err_deg=0.0, trace=False):
    """lift_err_deg: an error left in the shoulder lift's zero after calibration (the hand ~4 mm too high or low per
    degree near the table): what the touch on the table is for."""
    owner = camera == 'owner'
    rig = SimRig(seed, scene=rack_scene, servo=servo, bus=bus, cam_pose=OWNER_CAM if owner else None,
                 rest=OWNER_REST if owner else None)
    t0 = time.time()
    quiet = lambda *a: None
    s = rig.scene_info['rack_scene']
    r = dict(seed=seed, scene=simrack.scene_info(s), cam_pos=rig.cam_pos.round(3).tolist(), fovy=round(rig.fovy, 1),
             rest=rig.rest.round(3).tolist())
    tracer = None
    try:
        arm = rig.arm
        bus_cfg, rig.bus = rig.bus, None                       # calibration: no bus cost (it changes nothing there)
        jm = measure_joint_map(arm, rig.user, say=quiet)
        Q, uv, _ = collect_touches(arm, rig.cam, rig.user, jm, 8)
        jm, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (rig.W, rig.H), None)
        if lift_err_deg:
            jm.zero_deg[1] += lift_err_deg
        r['zero_err_deg'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
        r['focal_err_pct'] = round(100 * (cam.K[0, 0] / rig.Ktrue[0, 0] - 1), 1)
        arm.torque(True)
        rig.clock.sleep_until(rig.clock.now() + 0.6)
        rig.bus = bus_cfg
        q0 = jm.to_q(arm.read())
        tracer = Tracer(rig)
        ps, rs, free = measured_specs(s, rig.rng)
        r['slot_free'] = free
        r['specs'] = dict(plate=plate_prog.spec_dict(ps), rack=plate_prog.spec_dict(rs))
        trace = r['plate_trace'] = []

        def after_run(name):
                    P, Rm = rig.object_pose()
                    st = simrack.plate_state(s, P, Rm)
                    f = s.fins_u()
                    trace.append(dict(seg=name, t=round(rig.d.time, 2), centre=np.round(st['centre'], 4).tolist(),
                                      d_along_mm=round((st['cu'] - (f[free] + f[free + 1]) / 2) * 1000, 1),
                                      d_across_mm=round(st['cv'] * 1000, 1),
                                      tcp_along_mm=round(((rig.d.site('tcp').xpos[:2] - s.row()[0]) @ s.row()[1]
                                                          - (f[free] + f[free + 1]) / 2) * 1000, 1),
                                      tcp_z_mm=round(rig.d.site('tcp').xpos[2] * 1000, 1),
                                      lean=round(st['lean'], 1), low_mm=round(st['low'] * 1000, 1),
                                      gap_mm=round(rig.kin.gap(rig.d.qpos[5]) * 1000, 1)))

        class PlateTrace(HoldingExecutor):                   # diagnostics only: the program never sees this
            def run(self, Q, name, **k):
                try:
                    return super().run(Q, name, **k)
                finally:
                    after_run(name)
        opts = dict(execute=True, yes=True, pause=pause, flow=flow, speed=speed, robot_id=None,
                    limits=owner_limits() if owner else None,
                    executor=tracer.executor(PlateTrace, arm, jm, rig.clock, rig.kin, speed=speed),
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = plate_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, ps, rs, q0, opts, say=quiet,
                             ask=lambda prompt: '')              # the pause: Enter at once (no keyboard in a worker)
        rig.clock.sleep_until(rig.clock.now() + 1.0)
        tp, _ = rig.object_pose()
        if 'plate' in log:
            r['plate_err_mm'] = round(float(np.hypot(*(np.asarray(log['plate']['center']) - s.plate_xy))) * 1000, 1)
        pl = log.get('plan') or {}
        if pl.get('loc') and pl.get('R_insert'):
            u_row = s.row()[1]
            off = np.array(pl['R_insert']) @ np.array(pl['loc'])
            r['plan_plate_from_tcp_mm'] = dict(along=round(float(off[:2] @ u_row) * 1000, 1), z=round(float(off[2]) * 1000, 1))
        r['program'] = {k: log.get(k) for k in ('result', 'plan', 'after', 'rack_colour_seen', 'execution', 'plate_fit', 'rack_fit', 'plate', 'rack_used')}
        result = dict(success=False, failure=LABELS.get(log['result'], log['result']), seed=seed)

        def truth(name):
            b = rig.m.body('object' if name == 'plate' else name).id
            return rig.d.xpos[b].copy(), rig.d.xmat[b].reshape(3, 3).copy()
        simrack.finish(types.SimpleNamespace(t=rig.d.time), rig.d, truth, s, {}, result, None)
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
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed0', type=int, default=3000)
    ap.add_argument('--servo', default='fitted', help='fitted (the owner\'s arm), none (ideal servos), or a fit JSON')
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--bus', default='raw_sync', help='raw_sync (the arm today), raw_serial or none (instant)')
    ap.add_argument('--camera', default='owner', help="owner (placed like the owner's webcam) or random")
    ap.add_argument('--pause', action='store_true', help='stop above the slot as on the real arm (answered at once)')
    ap.add_argument('--no-flow', action='store_true', help='every move from rest to rest (as until 2026-12-13)')
    ap.add_argument('--lift-err', type=float, default=0.0, help="error left in the shoulder lift's zero, degrees")
    ap.add_argument('--trace', action='store_true', help='save the hand path of each trial (needs --out)')
    a = ap.parse_args()
    servo = None if a.servo == 'none' else a.servo
    bus = None if a.bus == 'none' else a.bus
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.trials))
    args = [(sd, servo, a.speed, a.out, bus, a.camera, a.pause, not a.no_flow, a.lift_err, a.trace) for sd in seeds]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = pool.starmap(trial, args)
    else:
        res = [trial(*x) for x in args]
    for r in res:
        ex = (r.get('program') or {}).get('execution') or {}
        print_line(r, f'slot {r.get("slot")} lean {r.get("lean_deg")} bottom {r.get("bottom_mm")} plate err '
                      f'{r.get("plate_err_mm")} touch {ex.get("touch_mm")}')
    n_ok = sum(r['success'] for r in res)
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=n_ok, failures=fails, servo=a.servo, speed=a.speed, bus=a.bus,
                   flow=not a.no_flow, pause=a.pause, lift_err_deg=a.lift_err, seeds=[seeds[0], seeds[-1]],
                   median=median_motion(res))
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
