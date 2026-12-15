"""End-to-end test of home/lid.py on the simulated rig (no hardware): the kit's own calibration with a scripted
person, then the lid program as the owner runs it, scored on where the lid ends up and on how smoothly the hand moved.

The scene is shaped like the owner's (2026-12-13): a white lid that is a dome on a flat flange, with a rounded knob
in the middle, lying on the table; a pale green pot with two handles, its rim a little narrower than the lid's
flange, so the lid rests on the rim by its flange (no lip: it sits flat only if it is put on within a few mm of
centred). The table is dark, like the owner's black cloth. Sizes, places, masses and friction are drawn per trial.

What makes it realistic for the problems seen on the real arm:
  - bus: the servo bus takes time (simrig.BUSES). 'raw_serial' is how every real run went until 2026-12-13: six
    one-at-a-time reads, 6 control ticks a second; 'raw_sync' is one sync read for all six.
  - the servo model fitted to the owner's arm (servo='fitted': speed and acceleration caps, lag, stick-slip).
  - height errors: the joint zeros come from the kit's calibration (a few mm at the hand), and height_err adds an
    error to the lid's measured height (the owner's run 1 closed the jaws ~1 cm above the knob).

Scoring (after the program; nothing in the pipeline reads the simulator's state): the lid seated on the pot (flat
within 3 deg, its flange on the rim within 2 mm, the pot moved under 10 mm). Smoothness, from the true hand
position every 10 ms: control ticks per second, how many times the hand came to rest between start and end
(stops), how many times its speed dipped below 60 % of the surrounding peak without stopping (judder), and the
duration against the plan's.

Usage:  python -m home.lid_sim --trials 10 --seed0 41000 [--bus raw_serial|raw_sync|none] [--servo fitted|none]
            [--height-err 10] [--workers 4] [--out DIR] [--trace] [--video DIR]
"""
import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home import lid as lid_prog  # noqa: E402
from home.kitrun import HoldingExecutor  # noqa: E402
from home.lidplan import LidSpec, PotSpec  # noqa: E402
from home.pour_sim import owner_limits  # noqa: E402
from home.procedures import calibrate_camera_and_zeros, collect_touches, measure_joint_map  # noqa: E402
from home.simrig import SimRig  # noqa: E402
from home.simstats import SAMPLE_DT, motion_stats  # noqa: E402,F401
from sim.scene import add_ring, ring_mesh  # noqa: E402

POT_RGB, LID_RGB = (0.52, 0.78, 0.50), (0.95, 0.95, 0.96)
FLANGE_T = 0.002          # the lid's flat flange, 2 mm thick; the dome stands on it
# the owner's webcam (home_calib/camera.json, 2026-12-13): high behind the base, looking forward and down
OWNER_CAM = dict(pos=(-0.149, -0.031, 0.587), target=(0.308, -0.08, 0.0), fovy=30.9, jitter=0.03)
OWNER_REST = (-0.128, -1.684, 1.498, 1.434, 1.558, -0.172)    # home_calib/rest_pose.json (model radians)


def dome_mesh(a, h, p=3.0, n_ring=14, n_seg=40):
    """A full dome (base radius a at z = 0, top at z = h) as a closed convex mesh: the profile (r/a)^p + (z/h)^p = 1
    (p = 2 an ellipse; 3 is fuller, steep near the flange and flat on top, as pot lids are)."""
    V = [[0, 0, h]]
    for r in np.linspace(a / n_ring, a, n_ring):
        z = h * max(0.0, 1 - (r / a) ** p) ** (1 / p)
        V += [[r * np.cos(ph), r * np.sin(ph), z] for ph in np.linspace(0, 2 * np.pi, n_seg, endpoint=False)]
    V += [[a * np.cos(ph), a * np.sin(ph), 0.0] for ph in np.linspace(0, 2 * np.pi, n_seg, endpoint=False)]
    m = trimesh.Trimesh(np.array(V)).convex_hull
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def lid_scene(spec, rng, clear):
    """SimRig scene hook: the lid (body 'object', on the table) and the pot (body 'pot'), shaped like the owner's;
    the table darkened."""
    for t in spec.textures:
        if t.name == 'grid':
            t.rgb1, t.rgb2 = [0.06, 0.06, 0.07], [0.08, 0.08, 0.09]
    D = rng.uniform(0.080, 0.092)                            # the lid's flange
    top = rng.uniform(0.020, 0.028)                          # the dome's top (the knob's foot) above the table
    kd, kh = rng.uniform(0.012, 0.016), rng.uniform(0.010, 0.014)
    rim_d = D - rng.uniform(0.001, 0.004)                    # the pot's rim, outside: a little narrower than the lid
    wall, pot_h = 0.0025, rng.uniform(0.035, 0.048)
    span = rim_d + 2 * rng.uniform(0.014, 0.022)
    R_out = span / 2
    for _ in range(500):
        pr, pa = rng.uniform(0.192, 0.212), np.radians(rng.uniform(-15, 15))   # (nearer, the folded arm hides it
                                                                              # from a webcam behind the base)
        pot_xy = np.array([pr * np.cos(pa), pr * np.sin(pa)])
        lr, la = rng.uniform(0.16, 0.23), np.radians(rng.choice([-1, 1]) * rng.uniform(25, 60))
        lid_xy = np.array([lr * np.cos(la), lr * np.sin(la)])
        if np.hypot(*(lid_xy - pot_xy)) > R_out + D / 2 + 0.02 and clear(pot_xy, R_out) and clear(lid_xy, D / 2):
            break
    phi = rng.uniform(0, np.pi)                              # the handles' direction
    wb = spec.worldbody
    # ---- the pot ----
    pot = wb.add_body(name='pot', pos=[*pot_xy, 0])
    pot.add_freejoint(name='pot')
    pot.explicitinertial = True
    pot.mass = 0.15
    pot.ipos = [0, 0, 0.4 * pot_h]
    i_xx = 0.15 * (3 * (rim_d / 2) ** 2 + pot_h ** 2) / 12
    pot.inertia = [i_xx, i_xx, 0.15 * (rim_d / 2) ** 2 / 2]
    v, f = ring_mesh(rim_d / 2, pot_h, wall)
    spec.add_mesh(name='pot_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    pot.add_geom(name='pot_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='pot_vis', contype=0, conaffinity=0,
                 group=1, rgba=[*POT_RGB, 1], density=0)
    add_ring(pot, 'pot', rim_d / 2, pot_h, wall, n_seg=32, friction=0.6)
    reach = R_out - rim_d / 2
    for k, sgn in enumerate((1, -1)):
        c = sgn * (rim_d / 2 + reach / 2)
        pot.add_geom(name=f'handle{k}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[reach / 2, 0.009, 0.003],
                     pos=[c * np.cos(phi), c * np.sin(phi), pot_h - 0.008], euler=[0, 0, phi], rgba=[*POT_RGB, 1],
                     group=1)
    # ---- the lid ----
    lid = wb.add_body(name='object', pos=[*lid_xy, 0.0003])
    lid.add_freejoint(name='object')
    mass = rng.uniform(0.03, 0.06)
    lid.explicitinertial = True
    lid.mass = mass
    lid.ipos = [0, 0, 0.35 * top]
    lid.inertia = [mass * (D / 2) ** 2 / 4, mass * (D / 2) ** 2 / 4, mass * (D / 2) ** 2 / 2]
    mu = rng.uniform(0.5, 0.9)
    fr = [mu, 0.005, 0.0001]
    lid.add_geom(name='flange', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[D / 2, FLANGE_T / 2], pos=[0, 0, FLANGE_T / 2],
                 rgba=[*LID_RGB, 1], group=1, friction=fr, condim=4, density=0)
    dome_p = rng.uniform(2.2, 4.0)        # the dome's shape varies (the finder assumes 3: a real lid is neither)
    v, f = dome_mesh(D / 2 - 0.004, top - FLANGE_T, p=dome_p)
    spec.add_mesh(name='dome', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    lid.add_geom(name='dome', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='dome', pos=[0, 0, FLANGE_T],
                 rgba=[*LID_RGB, 1], group=1, friction=fr, condim=4, density=0)
    kr = kd / 2
    lid.add_geom(name='knob', type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[kr, 0, 0],
                 fromto=[0, 0, top - 0.5 * kr, 0, 0, top + kh - kr], rgba=[*LID_RGB, 1], group=1, friction=fr,
                 condim=4, density=0)
    things = ((pot_xy, R_out), (lid_xy, D / 2))
    sticker_ok = lambda xy: all(np.hypot(*(xy - c)) > r + 0.02 for c, r in things)
    truth = dict(lid_d=D, top=top, dome_p=dome_p, knob_d=kd, knob_h=kh, rim_d=rim_d, wall=wall, pot_h=pot_h, span=span,
                 pot_xy=pot_xy.tolist(), lid_xy=lid_xy.tolist(), phi=phi, lid_mass=mass, mu=mu)
    return dict(obj_xy=lid_xy, dims=dict(height=top, width=D, length=D), shape='cylinder', colour='white',
                mu_grip=max(mu, 1.0), sticker_ok=sticker_ok, lid_truth=truth)


def measured_specs(tr, rng, height_err=0.0):
    """What the owner would write into lid.json and pot.json: a ruler's errors (1 mm), and height_err (m) on the
    lid's height (both on the table and on the pot: the flange rests on either)."""
    n = lambda sd: float(rng.normal(0, sd))
    top = tr['top'] + n(0.001) + height_err
    lid = LidSpec(colour='white', diameter=tr['lid_d'] + n(0.001), top=top, top_on_pot=top,
                  knob_diameter=tr['knob_d'] + n(0.0007), knob_height=tr['knob_h'] + n(0.001))
    pot = PotSpec(colour='green', rim_diameter=tr['rim_d'] + n(0.001), height=tr['pot_h'] + n(0.001),
                  wall=tr['wall'], handle_span=tr['span'] + n(0.002))
    return lid, pot


# ------------------------------------------------------------------------------------------------ one trial
LABELS = dict(not_found='perception', no_plan='unreachable', grasp_miss='grasp_miss', dropped='dropped',
              stopped='stopped', cancelled='cancelled', landed_on_knob='landed_on_knob', done=None)


def trial(seed, servo='fitted', speed=0.5, bus='raw_serial', height_err=0.0, save_dir=None, trace=False,
          pause=False, camera='owner', flow=True, video=None):
    """video: a directory for an MP4 of the run (home.simvideo: it only looks, so the run is the same)."""
    owner = camera == 'owner'
    rig = SimRig(seed, scene=lid_scene, servo=servo, bus=bus, cam_pose=OWNER_CAM if owner else None,
                 rest=OWNER_REST if owner else None)
    t0 = time.time()
    quiet = lambda *a: None
    tr = rig.scene_info['lid_truth']
    r = dict(seed=seed, bus=bus, height_err_mm=round(height_err * 1000, 1),
             scene={k: (np.round(v, 4).tolist() if isinstance(v, (tuple, list, np.ndarray)) else round(v, 4))
                    for k, v in tr.items()},
             cam_pos=rig.cam_pos.round(3).tolist(), fovy=round(rig.fovy, 1))
    samples, exlog = [], []
    rec = None
    try:
        arm = rig.arm
        bus_cfg, rig.bus = rig.bus, None                       # calibration: no bus cost (it changes nothing there)
        jm = measure_joint_map(arm, rig.user, say=quiet)
        Q, uv, _ = collect_touches(arm, rig.cam, rig.user, jm, 8)
        jm, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (rig.W, rig.H), None)
        r['zero_err_deg'] = (np.array(jm.zero_deg) - rig.truth.zero_deg).round(2).tolist()
        arm.torque(True)
        rig.clock.sleep_until(rig.clock.now() + 0.6)
        rig.bus = bus_cfg
        q0 = jm.to_q(arm.read())
        lid, pot = measured_specs(tr, rig.rng, height_err)
        r['specs'] = dict(lid=lid_prog.spec_dict(lid), pot=lid_prog.spec_dict(pot))
        lid_id, pot_id = rig.m.body('object').id, rig.m.body('pot').id
        seg = ['']
        nxt = [rig.d.time]

        def sample(rg):
            if rg.d.time >= nxt[0]:
                nxt[0] += SAMPLE_DT
                samples.append((rg.d.time, rg.d.qpos[:6].copy(), seg[0], np.r_[rg.d.xpos[lid_id], rg.d.xmat[lid_id]]))
        rig.on_step.append(sample)
        ticks = r['ticks'] = {}

        class TracingExecutor(HoldingExecutor):               # diagnostics only: the program never sees this
            def run(self, Q, name, until=None, watch_from=0):
                seg[0] = name
                n0, t_0 = len(self.log), rig.d.time
                reached = None
                try:
                    reached = super().run(Q, name, until=until, watch_from=watch_from)
                    return reached
                finally:
                    # planned time: up to where the run stopped, if it stopped at a touch
                    k = ticks.setdefault(name, [0, 0.0, 0.0])
                    k[0] += len(self.log) - n0
                    k[1] = round(k[1] + rig.d.time - t_0, 2)
                    k[2] = round(k[2] + (len(Q) if reached is None else reached) * 0.01 / self.speed, 2)
                    exlog.extend((t_0 + e['t'], name, e['q_des'], e['q']) for e in self.log[n0:])
        if video:                                             # the camera rolls from here (it only looks)
            from home import simvideo
            pot_xy0 = np.asarray(tr['pot_xy'])

            def live(rg):
                lp, pp = rg.d.xpos[lid_id], rg.d.xpos[pot_id]
                t = np.degrees(np.arccos(np.clip(rg.d.xmat[lid_id][8], -1, 1)))
                return (f'sim truth: lid {np.hypot(*(lp[:2] - pp[:2])) * 1000:.0f} mm from the pot\'s centre, tilt '
                        f'{t:.0f} deg, pot moved {np.hypot(*(pp[:2] - pot_xy0)) * 1000:.1f} mm')
            opt_s = ' '.join(x for x in (f'--bus {bus}', '--pause' if pause else '', '--no-flow' if not flow else '',
                                         f'--height-err {height_err * 1000:g}' if height_err else '',
                                         f'--speed {speed}' if speed != 0.5 else '',
                                         f'--camera {camera}' if camera != 'owner' else '') if x)
            rec = simvideo.Recorder(rig, video, f'lid_{bus}' + ('_pause' if pause else '') + ('_noflow' if not flow
                                                                                           else ''),
                                    'lid', seed, opt_s, seg=lambda: seg[0], live=live)
        opts = dict(execute=True, yes=True, pause=pause, flow=flow, speed=speed, robot_id=None, limits=owner_limits(),
                    executor=TracingExecutor(arm, jm, rig.clock, rig.kin, speed=speed),
                    preview=None if save_dir is None else os.path.join(save_dir, f'preview_{seed}.jpg'))
        log = lid_prog.run(arm, rig.cam, rig.clock, cam, jm, rig.kin, lid, pot, q0, opts,
                           say=rec.say if rec else quiet, ask=lambda prompt: '')            # the pause: Enter at once (no keyboard in a worker)
        rig.clock.sleep_until(rig.clock.now() + 1.0)
        for key, true_xy in (('pot', tr['pot_xy']), ('lid', tr['lid_xy'])):
            if key in log:
                r[f'{key}_err_mm'] = round(float(np.hypot(*(np.asarray(log[key]['center']) - true_xy))) * 1000, 1)
                r[f'{key}_err_xy_mm'] = ((np.asarray(log[key]['center']) - true_xy) * 1000).round(1).tolist()
        r['program'] = {k: log.get(k) for k in ('result', 'plan', 'after', 'execution', 'pot_fit', 'lid_fit')}
        # ---- scoring (the simulator's true state) ----
        lp, lR = rig.d.xpos[lid_id].copy(), rig.d.xmat[lid_id].reshape(3, 3)
        pp = rig.d.xpos[pot_id].copy()
        r['pot_true'] = pp.tolist()
        tilt = float(np.degrees(np.arccos(np.clip(lR[2, 2], -1, 1))))
        off = float(np.hypot(*(lp[:2] - pp[:2])))
        dz = float(lp[2] - (pp[2] + tr['pot_h']))
        moved = float(np.hypot(*(pp[:2] - np.asarray(tr['pot_xy']))))
        r.update(seat_offset_mm=round(off * 1000, 1), seat_tilt_deg=round(tilt, 1), seat_dz_mm=round(dz * 1000, 1),
                 pot_moved_mm=round(moved * 1000, 1))
        failure = LABELS.get(log['result'], log['result'])
        if failure is None:
            if tilt < 3 and abs(dz) < 0.002 and off < tr['lid_d'] / 2 - (tr['rim_d'] / 2 - tr['wall']) + 0.0005:
                failure = 'pot_moved' if moved > 0.01 else None
            else:
                failure = 'not_seated'
        r.update(success=failure is None, failure=failure)
    except Exception as e:                                      # a crash is a result too
        import traceback
        r.update(success=False, failure='crash', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-1500:])
    finally:
        rig.close()
    if samples:
        from home.rig import Kin
        kin = Kin()
        t = np.array([s[0] for s in samples])
        P = np.array([kin.tcp(s[1])[0] for s in samples])
        r['motion'] = motion_stats(t, P)
        tk = r.get('ticks') or {}
        n, dur = sum(v[0] for v in tk.values()), sum(v[1] for v in tk.values())
        planned = sum(v[2] for v in tk.values())
        r['motion'].update(loop_hz=round(n / dur, 1) if dur else None, run_s=round(dur, 1),
                           planned_s=round(planned, 1), slowdown=round(dur / planned, 2) if planned else None)
        if trace and save_dir:
            ex = dict(ex_t=np.array([e[0] for e in exlog]), ex_seg=np.array([e[1] for e in exlog]),
                      ex_qdes=np.array([e[2] for e in exlog]), ex_q=np.array([e[3] for e in exlog])) if exlog else {}
            np.savez_compressed(os.path.join(save_dir, f'trace_{seed}.npz'), t=t, P=P,
                                seg=np.array([s[2] for s in samples]), q=np.array([s[1] for s in samples]),
                                lid=np.array([s[3] for s in samples]), pot=np.asarray(r.get('pot_true', [0, 0, 0])), **ex)
    r['wall_s'] = round(time.time() - t0, 1)
    if rec is not None:
        rec.finish(r)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed0', type=int, default=41000)
    ap.add_argument('--servo', default='fitted', help="fitted (the owner's arm), none (ideal servos), or a fit JSON")
    ap.add_argument('--bus', default='raw_serial', help='raw_serial, raw_sync or none (instant)')
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--height-err', type=float, default=0.0, help="error on the lid's measured height, mm")
    ap.add_argument('--pause', action='store_true', help='stop above the pot as on the real arm (answered at once)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--trace', action='store_true', help='save the hand path of each trial (needs --out)')
    ap.add_argument('--camera', default='owner', help="owner (placed like the owner's webcam) or random")
    ap.add_argument('--no-flow', action='store_true', help='every move from rest to rest (as until 2026-12-13)')
    ap.add_argument('--video', default=None, metavar='DIR', help='an MP4 of each trial there (home.simvideo)')
    a = ap.parse_args()
    servo = None if a.servo == 'none' else a.servo
    bus = None if a.bus == 'none' else a.bus
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.trials))
    args = [(sd, servo, a.speed, bus, a.height_err / 1000, a.out, a.trace, a.pause, a.camera, not a.no_flow, a.video)
            for sd in seeds]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            res = pool.starmap(trial, args)
    else:
        res = [trial(*x) for x in args]
    for r in res:
        m = r.get('motion') or {}
        print(r['seed'], 'OK  ' if r['success'] else f'FAIL {r["failure"]}',
              f'seat off {r.get("seat_offset_mm")} mm tilt {r.get("seat_tilt_deg")} dz {r.get("seat_dz_mm")}',
              f'| {m.get("loop_hz")} Hz, {m.get("stops")} stops, judder {m.get("judder")} ({m.get("judder_per_s")}/s),'
              f' run {m.get("run_s")} s vs plan {m.get("planned_s")} s',
              ((r.get('program') or {}).get('plan') or {}).get('reason') or '',
              ((r.get('program') or {}).get('execution') or {}).get('reason') or '', r.get('error', ''),
              f'{r["wall_s"]} s', flush=True)
    ok = [r for r in res if r.get('motion')]
    agg = lambda k: round(float(np.median([r['motion'][k] for r in ok if r['motion'].get(k) is not None])), 2) \
        if ok else None
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(trials=len(res), successes=sum(r['success'] for r in res), failures=fails, servo=a.servo,
                   bus=a.bus, speed=a.speed, height_err_mm=a.height_err, seeds=[seeds[0], seeds[-1]],
                   median=dict(loop_hz=agg('loop_hz'), stops=agg('stops'), judder_per_s=agg('judder_per_s'),
                               slowdown=agg('slowdown'), run_s=agg('run_s')))
    print(json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, trials=res), open(os.path.join(a.out, 'trials.json'), 'w'), indent=1,
                  default=lambda o: np.asarray(o).tolist())


if __name__ == '__main__':
    main()
