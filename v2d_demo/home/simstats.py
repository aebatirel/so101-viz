"""How smoothly a simulated run moved, the same way for every task (lid_sim, plate_sim, pour_sim, cup_sim).

Tracer samples the simulator's true hand position every SAMPLE_DT and wraps the program's executor so that it knows
which segment runs and how many control ticks it sent. Its summary: control ticks per second, the run's time against
the plan's, stops (the hand at rest between two moving stretches) and judder (dips of the speed that are not stops).

    tr = Tracer(rig)
    opts['executor'] = tr.executor(HoldingExecutor, arm, jm, rig.clock, rig.kin, speed=speed)
    ... run the program ...
    r['motion'] = tr.summary(trace_path)      # after rig.close() is fine: it needs only what it sampled
"""
import numpy as np

SAMPLE_DT = 0.01          # the true hand position is kept every 10 ms


def motion_stats(t, P, moving=0.010, rest=0.002):
    """From the hand's positions P (n x 3, every SAMPLE_DT): stops (the hand at rest, under `rest` m/s for 50 ms or
    more, between two moving stretches, over `moving` m/s), judder (dips of the speed under 60 % of the peak within
    +-0.4 s that are not stops, while that peak is over 15 mm/s), and the hand's speed profile."""
    t, P = np.asarray(t), np.asarray(P)
    v = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1) / np.diff(t)]
    v = np.convolve(v, np.ones(3) / 3, mode='same')
    is_moving, is_rest = v > moving, v < rest
    stops, seen_move, run = [], False, 0
    for i in range(len(v)):
        if is_moving[i]:
            if run >= int(0.05 / SAMPLE_DT) and seen_move:
                stops.append(float(t[i - run]))
            seen_move, run = True, 0
        elif is_rest[i] and seen_move:
            run += 1
    w = int(0.4 / SAMPLE_DT)
    dips = []
    for i in range(1, len(v) - 1):
        if v[i] <= v[i - 1] and v[i] < v[i + 1] and v[i] >= rest:
            peak = v[max(0, i - w):i + w + 1].max()
            if peak > 0.015 and v[i] < 0.6 * peak and (not dips or t[i] - dips[-1] > 0.05):
                dips.append(float(t[i]))
    on = np.flatnonzero(is_moving)
    span = float(t[on[-1]] - t[on[0]]) if len(on) else 0.0
    return dict(stops=len(stops), stop_t=[round(x, 2) for x in stops], judder=len(dips),
                judder_per_s=round(len(dips) / span, 2) if span else None, moving_s=round(span, 1),
                peak_mm_s=round(float(v.max()) * 1000, 0))


class Tracer:
    def __init__(self, rig, bodies=()):
        self.rig, self.samples, self.exlog, self.ticks = rig, [], [], {}
        self.seg = ''
        self.nxt = rig.d.time
        self.ids = [rig.m.body(b).id for b in bodies]
        rig.on_step.append(self._sample)

    def _sample(self, rg):
        if rg.d.time >= self.nxt:
            self.nxt += SAMPLE_DT
            self.samples.append((rg.d.time, rg.d.qpos[:6].copy(), self.seg,
                                 np.concatenate([np.r_[rg.d.xpos[i], rg.d.xmat[i]] for i in self.ids])
                                 if self.ids else np.zeros(0)))

    def executor(self, base, *args, **kw):
        tr, rig = self, self.rig

        class TracingExecutor(base):                           # diagnostics only: the program never sees this
            def run(self, Q, name, **k):
                tr.seg = name
                n0, t_0 = len(self.log), rig.d.time
                reached = None
                try:
                    reached = super().run(Q, name, **k)
                    return reached
                finally:
                    # planned time: up to where the run stopped, if it stopped at a touch
                    t = tr.ticks.setdefault(name, [0, 0.0, 0.0])
                    t[0] += len(self.log) - n0
                    t[1] = round(t[1] + rig.d.time - t_0, 2)
                    t[2] = round(t[2] + (len(Q) if reached is None else reached)
                                 * 0.01 / self.speed, 2)
                    tr.exlog.extend((t_0 + e['t'], name, e['q_des'], e['q']) for e in self.log[n0:])
        return TracingExecutor(*args, **kw)

    def summary(self, trace_path=None):
        if not self.samples:
            return None
        from home.rig import Kin
        kin = Kin()
        t = np.array([s[0] for s in self.samples])
        P = np.array([kin.tcp(s[1])[0] for s in self.samples])
        m = motion_stats(t, P)
        n, dur = sum(v[0] for v in self.ticks.values()), sum(v[1] for v in self.ticks.values())
        planned = sum(v[2] for v in self.ticks.values())
        m.update(loop_hz=round(n / dur, 1) if dur else None, run_s=round(dur, 1), planned_s=round(planned, 1),
                 slowdown=round(dur / planned, 2) if planned else None)
        if trace_path:
            ex = self.exlog
            extra = dict(ex_t=np.array([e[0] for e in ex]), ex_seg=np.array([e[1] for e in ex]),
                         ex_qdes=np.array([e[2] for e in ex]), ex_q=np.array([e[3] for e in ex])) if ex else {}
            np.savez_compressed(trace_path, t=t, P=P, seg=np.array([s[2] for s in self.samples]),
                                q=np.array([s[1] for s in self.samples]),
                                obj=np.array([s[3] for s in self.samples]), **extra)
        return m


def print_line(r, extra=''):
    m = r.get('motion') or {}
    prog = r.get('program') or {}
    print(r['seed'], 'OK  ' if r['success'] else f'FAIL {r["failure"]}', extra,
          f'| {m.get("loop_hz")} Hz, {m.get("stops")} stops, judder {m.get("judder")} ({m.get("judder_per_s")}/s),'
          f' run {m.get("run_s")} s vs plan {m.get("planned_s")} s',
          (prog.get('plan') or {}).get('reason') or '', (prog.get('execution') or {}).get('reason') or '',
          r.get('error', ''), f'{r.get("wall_s")} s', flush=True)


def median_motion(res):
    ok = [r for r in res if r.get('motion')]
    agg = lambda k: round(float(np.median([r['motion'][k] for r in ok if r['motion'].get(k) is not None])), 2) \
        if ok else None
    return dict(loop_hz=agg('loop_hz'), stops=agg('stops'), judder_per_s=agg('judder_per_s'), slowdown=agg('slowdown'),
                run_s=agg('run_s'))


def good_calibration(rig, jm, rot_deg=0.25, pos_mm=3.0, zero_deg=0.3, focal_pct=0.5):
    """A calibration as good as the owner's real one (2026-12-13: the camera from 14 arm poses, ~3 mm on the table;
    the printed marker should do as well), instead of the simulated kit's 8 sticker touches, which with the owner's
    narrow, far webcam leave the far side of the table 1-4 cm off. jm: the kit's measured joint map (its signs and
    gripper readings are kept); its zeros become the true ones plus zero_deg (deg, sd) of error. The camera: the true
    one turned by rot_deg (sd, about each axis), moved pos_mm (sd, each way), its focal length focal_pct (sd) off."""
    from scipy.spatial.transform import Rotation
    from home.vision import CamModel
    rig.user.ask('rest', 'Fold the arm back to its rest position, out of the camera view.')   # as step 3 ends
    rng = np.random.default_rng(int(rig.rng.integers(1 << 31)))
    jm.zero_deg = (np.asarray(rig.truth.zero_deg) + rng.normal(0, zero_deg, len(rig.truth.zero_deg))).tolist()
    dR = Rotation.from_rotvec(np.radians(rng.normal(0, rot_deg, 3))).as_matrix()
    R = dR @ rig.Rcv
    centre = -rig.Rcv.T @ rig.tcv + rng.normal(0, pos_mm / 1000, 3)
    K = rig.Ktrue.copy()
    K[0, 0] = K[1, 1] = K[0, 0] * (1 + rng.normal(0, focal_pct / 100))
    cam = CamModel(K=K, dist=np.zeros(5), R=R, t=-R @ centre, size=(rig.W, rig.H),
                   info=dict(source='simstats.good_calibration'))
    return jm, cam


def grip_zero(rig, jm, q_target=None, say=None):
    """What home.grip_zero does on the real arm: close the gripper past closed on nothing, read where it stops (%),
    and keep it in jm.notes['gripper_empty_pct'] (and gripper_contact_pct), as joint_map.json has them. A simulated
    arm reads its gripper with its own offset, so the owner's numbers do not apply to it."""
    from home.sideplan import pinch_q
    arm = rig.arm
    q = jm.to_q(arm.read())
    q_t = pinch_q() if q_target is None else q_target
    for k in range(1, 31):                                 # over 1.5 s
        qq = q.copy()
        qq[5] = q[5] + (q_t - q[5]) * k / 30
        arm.send(jm.to_action(qq))
        rig.clock.sleep_until(rig.clock.now() + 0.05)
    rig.clock.sleep_until(rig.clock.now() + 1.0)
    pct = float(np.median([float(arm.read()['gripper.pos']) for _ in range(5)]))
    if jm.grip_open < jm.grip_closed:                     # as plate.grip_state_side reads it
        pct = 100.0 - pct
    jm.notes = dict(jm.notes or {}, gripper_empty_pct=round(pct, 2), gripper_contact_pct=round(pct, 2))
    for k in range(1, 31):
        qq = q.copy()
        qq[5] = q_t + (q[5] - q_t) * k / 30
        arm.send(jm.to_action(qq))
        rig.clock.sleep_until(rig.clock.now() + 0.05)
    rig.clock.sleep_until(rig.clock.now() + 0.5)
    return pct
