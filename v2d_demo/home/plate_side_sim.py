"""End-to-end test of home/plate.py's side pinch on the simulated rig (no hardware): the owner's toy plate and dish
rack (home_calib/plate.json and rack.json of 2026-12-13), the kit's own calibration with a scripted person, then the
plate program as the owner runs it.

The scene is shaped like the owner's:
  - the plate: a dish with a thin rim sheet overhanging a hollow body (sim/rack.py's plate: brim, tapered well wall,
    flat floor) of the owner's size (10.3 cm across, 1.5 cm tall, the rim 17 mm over the body), drawn per trial
    within a few mm, pink, lying flat 30-35 cm from the base, to the robot's right;
  - the rack: white, its dividers pointing at the base (rack.json "slots": "along"): a floor, walls round it and
    fins along the slot direction, the free slot 27-31 cm out, its line within a few degrees of the radial;
  - the table dark (the owner's black cloth), the webcam placed like the owner's, the folded rest pose with the palm
    on the shoulder, the servo model fitted to the owner's arm, the servos read in one go (sync read).
The person measures the plate and the rack with a ruler (1-2 mm, the slot's direction 1 deg).

Options for the things the program must cope with: --lift-err (the shoulder lift's zero off after calibration: the
hand too high or low near the table; what the touch on the table is for), --pause, --no-flow.

Scoring (after the program, from the simulator's true state; nothing in the pipeline reads it): the plate stands in
the slot: its face within 30 deg of vertical, its centre within the slot's gap (plus the dish's own depth) across the
dividers and between the rack's ends along them, its lowest point within 15 mm of the rack's floor, and out of the
jaws.

Usage:  python -m home.plate_side_sim --trials 8 --workers 4 [--lift-err 1.5] [--pause] [--out DIR --trace]
            [--video DIR]
"""
import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home import plate as plate_prog  # noqa: E402
from home.kitrun import HoldingExecutor  # noqa: E402
from home.lid_sim import OWNER_CAM, OWNER_REST  # noqa: E402
from home.plateplan import PlateSpec, RackSpec  # noqa: E402
from home.pour_sim import owner_limits  # noqa: E402
from home.procedures import calibrate_camera_and_zeros, collect_touches, measure_joint_map  # noqa: E402
from home.simrig import SimRig  # noqa: E402
from home.simstats import Tracer, good_calibration, grip_zero, median_motion, print_line  # noqa: E402
from sim import rack as simrack  # noqa: E402

PLATE_RGB = (0.95, 0.56, 0.62)      # the owner's toy plate: pink
RACK_RGB = (0.90, 0.90, 0.92)       # the owner's dish rack: white
FIN_T = 0.003


OWNER = dict(on=False)      # trial(owner=True): the owner's rack and plate as measured (home_calib/), not drawn


def owner_layout(rng):
    """The owner's rack.json and plate.json as they are (each length within a ruler's 1 mm), the plate where the owner
    puts it (drawn as in draw_layout)."""
    import json
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'home_calib')
    rk, pl = (json.load(open(os.path.join(here, f))) for f in ('rack.json', 'plate.json'))
    n = lambda: float(rng.normal(0, 0.001))
    slot = np.array([rk['slot_x'] + n(), rk['slot_y'] + n()])
    az = np.radians(rk['slot_az_deg'] + rng.normal(0, 1.0))
    u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
    a0 = float(slot @ u)
    r_near = float(np.hypot(rk['slot_x'], rk['slot_y']))
    return dict(slot=slot, az=az, u=u, v=v, b0=float(slot @ v), near=a0 - (r_near - rk['near']),
                far=a0 + (rk['far'] - r_near), left=rk['left'], right=rk['right'], floor=rk['floor'] + n(),
                fin_top=rk['fin_top'] + n(), wall_top=rk['wall_top'] + n(), gap=rk['slot_gap'] + 0.5 * n()), pl


def draw_layout(rng):
    """The owner's 2026-12-13 layout (home_calib/rack.json, test_plate_real.SIDE_*), moved about a little."""
    if OWNER['on']:
        lay, pl = owner_layout(rng)
        D, h, overhang = pl['diameter'] + 0.5 * float(rng.normal(0, 0.001)), pl['height'], pl['overhang']
        r_floor = pl['foot_diameter'] / 2
        r_well = D / 2 - overhang
        taper = float(np.arctan2(max(r_well - r_floor, 0.001), h - simrack.T_PLATE))
        lay['plate'] = simrack.PlateSpec(D=D, h=h, r_floor=r_floor, taper=taper, mass=rng.uniform(0.02, 0.035),
                                         friction=rng.uniform(0.5, 0.8))
        r_p, a_p = rng.uniform(0.30, 0.345), rng.uniform(-0.85, -0.65)
        lay['plate_xy'] = r_p * np.array([np.cos(a_p), np.sin(a_p)])
        return lay
    r_slot, a_slot = rng.uniform(0.275, 0.31), rng.uniform(-0.02, 0.12)
    slot = r_slot * np.array([np.cos(a_slot), np.sin(a_slot)])
    az = a_slot + np.radians(rng.uniform(-3, 3))            # the dividers' direction: near the radial
    u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
    a0 = float(slot @ u)
    lay = dict(slot=slot, az=az, u=u, v=v, b0=float(slot @ v),
               near=a0 - rng.uniform(0.085, 0.10), far=a0 + rng.uniform(0.19, 0.22),
               left=rng.uniform(0.10, 0.19), right=rng.uniform(0.07, 0.12),
               floor=rng.uniform(0.012, 0.016), fin_top=rng.uniform(0.045, 0.052), wall_top=rng.uniform(0.055, 0.062),
               gap=rng.uniform(0.0135, 0.016))
    D = rng.uniform(0.100, 0.106)
    h = rng.uniform(0.014, 0.016)
    overhang = rng.uniform(0.0155, 0.0185)
    r_floor = rng.uniform(0.029, 0.032)
    r_well = D / 2 - overhang
    taper = float(np.arctan2(max(r_well - r_floor, 0.001), h - simrack.T_PLATE))
    lay['plate'] = simrack.PlateSpec(D=D, h=h, r_floor=r_floor, taper=taper, mass=rng.uniform(0.02, 0.035),
                                     friction=rng.uniform(0.5, 0.8))
    r_p, a_p = rng.uniform(0.30, 0.345), rng.uniform(-0.85, -0.65)
    lay['plate_xy'] = r_p * np.array([np.cos(a_p), np.sin(a_p)])
    return lay


_TIP = []


def fingertip_vertices():
    """The fixed jaw's finger from the gripper's own mesh (the part below z = -0.071 in the gripper's frame, on the
    fixed jaw's side), in the gripper body's frame."""
    if not _TIP:
        from home.rig import Kin
        k = Kin()
        m = k.m
        g6 = m.body('gripper').id
        V = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == g6 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 2:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                Rq = np.zeros(9)
                mujoco.mju_quat2Mat(Rq, m.geom_quat[g])
                V.append(v @ Rq.reshape(3, 3).T + m.geom_pos[g])
        V = np.vstack(V)
        _TIP.append(V[(V[:, 2] < -0.071) & (V[:, 0] < -0.0075)])
    return _TIP[0]


def real_fingertip(spec):
    """Swap the fixed jaw's collision box (sim/scene.py FIXED_PAD: 9 x 16 mm right to the tip) for the convex hull of
    the real finger, which tapers to ~5 x 6 mm at its end. With the jaw's outer face down, as in the side pinch, the
    box's corner reaches 4.6 mm below the real tip: the touch on the table came that much early and the jaw slid in
    over the rim instead of under it. The planner models the finger by the mesh, as it is on the real arm."""
    g = next(g for g in spec.body('gripper').geoms if g.name == 'pad_fixed')
    g.contype, g.conaffinity = 0, 0
    spec.add_mesh(name='fixed_tip', uservert=fingertip_vertices().ravel().tolist())
    spec.body('gripper').add_geom(name='fixed_tip', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='fixed_tip', group=3,
                                  condim=4, friction=[1.0, 0.01, 0.0001], rgba=[0.15, 0.15, 0.15, 1],
                                  solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])


def side_scene(spec, rng, clear):
    """SimRig scene hook: the plate (body 'object') flat on the table, the rack with its dividers along the slot."""
    spec.option.noslip_iterations = 5                    # as sim/rack.py: no soft-contact creep of the pinch
    real_fingertip(spec)
    for t in spec.textures:
        if t.name == 'grid':
            t.rgb1, t.rgb2 = [0.06, 0.06, 0.07], [0.08, 0.08, 0.09]
    for _ in range(100):
        lay = draw_layout(rng)
        if clear(lay['plate_xy'], lay['plate'].R):
            break
    p = lay['plate']
    wb = spec.worldbody
    simrack.add_plate(spec, wb, 'object', p, (lay['plate_xy'][0], lay['plate_xy'][1], 0.0002), (1, 0, 0, 0),
                      rgba=(*PLATE_RGB, 1))
    u, az = lay['u'], lay['az']
    a_n, a_f, b0 = lay['near'], lay['far'], lay['b0']
    b_r, b_l = b0 - lay['right'], b0 + lay['left']
    origin = u * (a_n + a_f) / 2 + lay['v'] * (b_r + b_l) / 2
    rack = wb.add_body(name='rack', pos=[origin[0], origin[1], 0], quat=[np.cos(az / 2), 0, 0, np.sin(az / 2)])
    kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[*RACK_RGB, 1], group=1, condim=4, friction=[0.6, 0.005, 0.0001])
    L, W = a_f - a_n, b_l - b_r
    fz, wt, WT = lay['floor'], lay['wall_top'], 0.004
    rack.add_geom(name='rack_floor', size=[L / 2, W / 2, fz / 2], pos=[0, 0, fz / 2], **kw)
    for k, s_ in enumerate((-1, 1)):
        rack.add_geom(name=f'rack_side{k}', size=[L / 2, WT / 2, wt / 2], pos=[0, s_ * (W / 2 - WT / 2), wt / 2], **kw)
        rack.add_geom(name=f'rack_end{k}', size=[WT / 2, W / 2, wt / 2], pos=[s_ * (L / 2 - WT / 2), 0, wt / 2], **kw)
    # fins along the dividers' direction, the free slot's gap centred on its line, the rest at the same pitch
    pitch = lay['gap'] + FIN_T
    b_slot = b0 - (b_r + b_l) / 2                        # the slot's line in the rack's frame (across)
    fh = lay['fin_top'] - fz
    k = 0
    for side in (-1, 1):
        b = b_slot + side * (lay['gap'] / 2 + FIN_T / 2)
        while -W / 2 + WT < b < W / 2 - WT:
            rack.add_geom(name=f'rack_fin{k}', size=[L / 2 - WT, FIN_T / 2, fh / 2], pos=[0, b, fz + fh / 2], **kw)
            k += 1
            b += side * pitch
    corners = np.array([u * a + lay['v'] * b for a, b in ((a_n, b_r), (a_f, b_r), (a_f, b_l), (a_n, b_l))])
    lo, hi = corners.min(0) - 0.03, corners.max(0) + 0.03
    sticker_ok = lambda xy: (not (lo[0] < xy[0] < hi[0] and lo[1] < xy[1] < hi[1])
                             and np.hypot(*(xy - lay['plate_xy'])) > p.R + 0.02)
    return dict(obj_xy=lay['plate_xy'], dims=dict(height=p.h, width=p.D, length=p.D), shape='plate', colour='pink',
                mu_grip=1.0, sticker_ok=sticker_ok, layout=lay)


def measured_specs(lay, rng):
    """What the owner would write into plate.json and rack.json, with a ruler's errors."""
    p = lay['plate']
    n = lambda sd: float(rng.normal(0, sd))
    ps = PlateSpec(colour='pink', diameter=p.D + n(0.001), height=p.h + n(0.0005), foot_diameter=2 * p.r_floor + n(0.002),
                   brim=0.02, hook=0.007, sheet=simrack.T_PLATE + n(0.0003), overhang=p.R - p.r_well + n(0.001))
    slot = lay['slot'] + rng.normal(0, 0.002, 2)
    rs = RackSpec(slot_x=float(slot[0]), slot_y=float(slot[1]), colour='white', floor=lay['floor'] + n(0.001),
                  fin_top=lay['fin_top'] + n(0.001), wall_top=lay['wall_top'] + n(0.001),
                  top=lay['wall_top'] + 0.008 + n(0.001), slot_gap=lay['gap'] + n(0.0005),
                  near=lay['near'] + n(0.002), far=lay['far'] + n(0.002), width=lay['left'] + lay['right'] + n(0.002),
                  slots='along', slot_az_deg=float(np.degrees(lay['az'])) + n(1.0),
                  left=lay['left'] + n(0.002), right=lay['right'] + n(0.002), side_roll_deg=-90)
    return ps, rs


def score(rig, lay):
    """Does the plate stand in the slot? From the simulator's true state."""
    b = rig.m.body('object').id
    c, Rm = rig.d.xpos[b].copy(), rig.d.xmat[b].reshape(3, 3).copy()
    p = lay['plate']
    ax = Rm[:, 2]                                         # the plate's axis (its face's normal)
    ring = np.array([c + Rm @ [p.R * np.cos(t), p.R * np.sin(t), p.h] for t in np.linspace(0, 2 * np.pi, 72)])
    low = float(ring[:, 2].min())
    mid = c + Rm @ [0, 0, p.h / 2]
    a = float(mid[:2] @ lay['u'])
    across = float(mid[:2] @ lay['v'] - lay['b0'])
    tilt = float(np.degrees(np.arcsin(min(1.0, abs(ax[2])))))   # 0: standing (axis level), 90: lying flat
    gap = rig.kin.gap(rig.d.qpos[5])
    jaw_x = rig.d.site('tcp').xpos.copy()
    held = np.linalg.norm(jaw_x - mid) < p.R + 0.01 and gap < 0.006
    out = dict(plate_tilt_from_vertical_deg=round(tilt, 1), plate_low_over_floor_mm=round((low - lay['floor']) * 1000, 1),
               across_mm=round(across * 1000, 1), along_from_near_mm=round((a - lay['near']) * 1000, 1))
    standing = tilt < 30
    in_slot = abs(across) < lay['gap'] / 2 + p.h + 0.003 and lay['near'] < a < lay['far']
    down = low - lay['floor'] < 0.015
    out['failure'] = (None if standing and in_slot and down and not held else
                      'still_held' if held else 'not_standing' if not standing else
                      'not_in_slot' if not in_slot else 'not_down')
    return out


LABELS = dict(no_plate='perception', no_plan='unreachable', grasp_miss='grasp_miss', dropped='dropped',
              stopped='stopped', landed_high='landed_high', cancelled='cancelled', done=None)


def trial(seed, servo='fitted', speed=0.5, save_dir=None, bus='raw_sync', pause=False, flow=True, lift_err_deg=0.0,
          trace=False, calib='good', rim_at=None, owner=False, video=None):
    """calib: 'good' (as good as the owner's real calibration: simstats.good_calibration) or 'stickers' (the kit's
    own step 3 with 8 sticker touches, scripted). rim_at: sideplan.RIM_AT for this trial (m), to compare. video: a
    directory for an MP4 of the run (home.simvideo: it only looks, so the run is the same)."""
    if rim_at is not None:
        from home import sideplan
        sideplan.RIM_AT = rim_at
    OWNER['on'] = owner
    rig = SimRig(seed, scene=side_scene, servo=servo, bus=bus, cam_pose=OWNER_CAM, rest=OWNER_REST)
    t0 = time.time()
    quiet = lambda *a: None
    lay = rig.scene_info['layout']
    r = dict(seed=seed, lift_err_deg=lift_err_deg,
             layout=dict(slot=np.round(lay['slot'], 4).tolist(), az_deg=round(float(np.degrees(lay['az'])), 1),
                         plate_xy=np.round(lay['plate_xy'], 4).tolist(), D=round(lay['plate'].D, 4),
                         gap=round(lay['gap'], 4)))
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
        if lift_err_deg:
            jm.zero_deg[1] += lift_err_deg
        r['zero_err_deg'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
        arm.torque(True)
        rig.clock.sleep_until(rig.clock.now() + 0.6)
        r['gripper_empty_pct'] = round(grip_zero(rig, jm), 2)     # as the owner ran home.grip_zero
        rig.bus = bus_cfg
        q0 = jm.to_q(arm.read())
        ps, rs = measured_specs(lay, rig.rng)
        r['specs'] = dict(plate=plate_prog.spec_dict(ps), rack=plate_prog.spec_dict(rs))
        tracer = Tracer(rig, bodies=('object',))
        if video:                                             # the camera rolls from here (it only looks)
            from home import simvideo
            pid = rig.m.body('object').id

            def live(rg):
                ax = rg.d.xmat[pid].reshape(3, 3)[:, 2]
                return (f'sim truth: plate face {np.degrees(np.arcsin(min(1.0, abs(ax[2])))):.0f} deg from vertical, '
                        f'its centre {rg.d.xpos[pid][2] * 1000:.0f} mm up')
            opt_s = ' '.join(x for x in ('--owner' if owner else '', '--pause' if pause else '',
                                         '--no-flow' if not flow else '', f'--lift-err {lift_err_deg}' if lift_err_deg
                                         else '', f'--speed {speed}' if speed != 0.5 else '',
                                         f'--bus {bus}' if bus != 'raw_sync' else '',
                                         f'--calib {calib}' if calib != 'good' else '') if x)
            rec = simvideo.Recorder(rig, video, 'plate' + ('_owner' if owner else '') + ('_pause' if pause else '')
                                    + ('_noflow' if not flow else ''), 'plate', seed, opt_s, seg=lambda: tracer.seg,
                                    live=live)
        opts = dict(execute=True, yes=True, pause=pause, flow=flow, speed=speed, robot_id=None, limits=owner_limits(),
                    executor=tracer.executor(HoldingExecutor, arm, jm, rig.clock, rig.kin, speed=speed),
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = plate_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, ps, rs, q0, opts,
                             say=rec.say if rec else quiet, ask=lambda prompt: '')              # the pause: Enter at once (no keyboard in a worker)
        rig.clock.sleep_until(rig.clock.now() + 1.0)
        if 'plate' in log:
            r['plate_err_mm'] = round(float(np.hypot(*(np.asarray(log['plate']['center']) - lay['plate_xy']))) * 1000, 1)
        r['program'] = {k: log.get(k) for k in ('result', 'plan', 'execution', 'plate_fit', 'rack_fit', 'rack_used')}
        sc = score(rig, lay)
        r.update(sc)
        failure = LABELS.get(log['result'], log['result'])
        if failure is None:
            failure = sc['failure']
        r.update(success=failure is None, failure=failure)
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=8)
    ap.add_argument('--seed0', type=int, default=52000)
    ap.add_argument('--servo', default='fitted', help="fitted (the owner's arm), none (ideal servos), or a fit JSON")
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--bus', default='raw_sync', help='raw_sync (the arm today), raw_serial or none (instant)')
    ap.add_argument('--pause', action='store_true', help='stop above the slot as on the real arm (answered at once)')
    ap.add_argument('--no-flow', action='store_true', help='every move from rest to rest (as until 2026-12-13)')
    ap.add_argument('--lift-err', type=float, default=0.0, help="error left in the shoulder lift's zero, degrees")
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--trace', action='store_true', help='save the hand path of each trial (needs --out)')
    ap.add_argument('--owner', action='store_true', help="the owner's rack.json and plate.json as measured")
    ap.add_argument('--rim-at', type=float, default=None, help="sideplan.RIM_AT in mm (to compare)")
    ap.add_argument('--calib', default='good', help="good (as the owner's real calibration) or stickers (the kit's step 3)")
    ap.add_argument('--video', default=None, metavar='DIR', help='an MP4 of each trial there (home.simvideo)')
    a = ap.parse_args()
    servo = None if a.servo == 'none' else a.servo
    bus = None if a.bus == 'none' else a.bus
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.trials))
    args = [(sd, servo, a.speed, a.out, bus, a.pause, not a.no_flow, a.lift_err, a.trace, a.calib,
             None if a.rim_at is None else a.rim_at / 1000, a.owner, a.video) for sd in seeds]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = pool.starmap(trial, args)
    else:
        res = [trial(*x) for x in args]
    for r in res:
        ex = (r.get('program') or {}).get('execution') or {}
        print_line(r, f'tilt {r.get("plate_tilt_from_vertical_deg")} low {r.get("plate_low_over_floor_mm")} across '
                      f'{r.get("across_mm")} | plate err {r.get("plate_err_mm")} touch {ex.get("touch_mm")}')
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=sum(r['success'] for r in res), failures=fails, servo=a.servo,
                   speed=a.speed, bus=a.bus, owner=a.owner, flow=not a.no_flow, pause=a.pause, lift_err_deg=a.lift_err, calib=a.calib,
                   seeds=[seeds[0], seeds[-1]], median=median_motion(res))
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
