"""Test harness for the task programs in this folder: builds the same random scenes as the original tasks
(sim/<task>.py: sample_scene, build), runs the program on a Robot from the action library, and scores the result
with the original scoring (sim/<task>.py: finish). Only this harness reads the simulator's object state: for
scoring, and to add detection errors to the log (diagnostics, after the program has used its own measurement).

    python -m sim.run_trials --task pour_lib --n 100 --seed0 16000 --workers 4 --out <dir>
"""
import importlib
import signal
from dataclasses import asdict

import mujoco
import numpy as np

from actions import Robot, load_skill
from sim.pick_place import HOME
from sim.tasks_common import start_sim

SETTLE = dict(pour=0.6, lid=0.3, slot=0.3, mug=0.3, rack=0.8)   # s, before the program starts (the beads,
                                                               # the plates already in the rack settle)


def _err_mm(a, b):
    return float(np.linalg.norm(np.asarray(a) - b[:2]) * 1000)


def run_trial(task, seed, recorder=None, s=None, cal_err=None, skill=None, grip_friction=None, grip_torsion=0.01,
              program=None, strict=False, time_limit=None, wall_limit=None, diagnostics=True, api='v1', **opts):
    """program: path of a program file to run instead of programs/<task>.py (it gets a Robot proxy exposing only
    the documented API). strict: lid only, the lid must also have been set down on the table clear of the pot at the
    program's 'aside' checkpoint (otherwise a program that never lifts the lid would pass). time_limit: s of
    simulated time for the program. wall_limit: s of real time for the program (stops endless loops that never move
    the arm). diagnostics=False: no ground truth is added to the log (for logs shown to a program's writer).
    api='v2': the program gets actions2.Robot2 around that robot (the same API with forgiving inputs; v1 programs
    and runs are unchanged)."""
    with_diagnostics = diagnostics
    sim_task = importlib.import_module(f'sim.{task}')
    program_path = program
    program = load_program(program_path) if program_path else importlib.import_module(f'programs.{task}')
    rng = np.random.default_rng(seed)
    sk = (skill or load_skill(task))['main']
    s = s or sim_task.sample_scene(rng, cal_err)
    m = sim_task.build(s)
    result = dict(success=False, failure=None)
    if grip_friction is not None:                 # pour only: one friction coefficient at the grasp (see sim/pour.py)
        mu = float(np.random.default_rng([seed, 7]).uniform(*grip_friction))
        vb = m.body('vessel').id
        for g in range(m.ngeom):
            if (m.geom_bodyid[g] == vb and m.geom_contype[g]) or m.geom(g).name in ('pad_fixed', 'pad_moving'):
                m.geom_friction[g, :2] = [mu, grip_torsion * mu]
        result['grip_friction'] = round(mu, 3)
    d, rb, cam = start_sim(m, recorder)
    truth = lambda name: (d.xpos[m.body(name).id].copy(), d.xmat[m.body(name).id].reshape(3, 3).copy())
    log = dict(seed=seed, scene=asdict(s), events=[])
    snaps = {}
    seen = {}                                     # the program's own last measurements, for the offsets below

    def diagnostics(ev, kw):                      # ground truth, for the log only
        if task == 'pour' and ev == 'detect':
            return dict(err_src_mm=_err_mm(kw['src'], truth('vessel')[0]), err_dst_mm=_err_mm(kw['dst'], truth('target')[0]))
        if task == 'lid' and ev == 'detect_lid':
            return dict(err_knob_mm=_err_mm(kw['knob'], truth('lid')[0]))
        if task == 'lid' and ev == 'detect_open_pot':
            return dict(err_rim_mm=_err_mm(kw['rim_c'], truth('pot')[0]))
        if task == 'rack' and ev == 'detect':
            pp, Rp = truth('plate')
            c = pp + Rp[:, 2] * s.plate.h / 2
            out = dict(err_plate_mm=round(_err_mm(kw['plate'], c), 1),
                       err_radius_mm=round(abs(float(kw['radius']) - s.plate.R) * 1000, 1))
            if kw.get('slots') is not None and len(kw['slots']):
                true_c = s.slot_centres()
                out['err_slots_mm'] = [round(min(_err_mm(c_, np.r_[t, 0]) for t in true_c), 1) for c_ in kw['slots']]
                out['n_slots_true'] = s.n_slots
                out['free_true'] = list(range(s.n_slots - s.n_pre))
            return out
        if task == 'rack' and ev in ('pick', 'check_holding', 'step'):   # the plate's true tilt and height
            pp, Rp = truth('plate')
            out = dict(plate_tilt_deg=round(float(np.degrees(np.arccos(np.clip(abs(Rp[2, 2]), 0, 1)))), 1),
                       plate_z_mm=round(float(pp[2]) * 1000, 1))
            if ev == 'pick':                                   # where the pads are in the plate's frame
                for g in ('pad_fixed', 'pad_moving'):
                    loc = Rp.T @ (d.geom_xpos[m.geom(g).id] - pp)
                    out[g + '_rz_mm'] = [round(float(np.hypot(*loc[:2])) * 1000, 1), round(float(loc[2]) * 1000, 1)]
                bn = lambda g: m.body(m.geom_bodyid[g]).name
                out['contacts'] = sorted({f'{bn(c.geom1)}/{m.geom(c.geom1).name}-{bn(c.geom2)}/{m.geom(c.geom2).name}'
                                          for c in d.contact[:d.ncon]
                                          if 'plate' in (bn(c.geom1), bn(c.geom2)) and 'table' not in
                                          (m.geom(c.geom1).name, m.geom(c.geom2).name, bn(c.geom1), bn(c.geom2))})
            return out
        if task == 'slot' and ev == 'detect':
            seen['a_axis'] = np.asarray(kw['a_axis']).copy()
            (pa, Ra), (pb, _) = truth('board_a'), truth('board_b')
            return dict(err_slot_mm=round(_err_mm(kw['a_slot'], pa), 1), err_b_mm=round(_err_mm(kw['b_center'], pb), 1),
                        err_a_angle_deg=round(float(np.degrees(np.arccos(min(1, abs(kw['a_axis'] @ Ra[:2, 0]))))), 1))
        out = {}
        if task == 'slot' and ev == 'aligned':        # true offsets along the measured A axis and along B (as sim/slot.py)
            pa, pb = truth('board_a')[0], truth('board_b')[0]
            out = dict(true_off_before_mm=round(float((pb[:2] - pa[:2]) @ seen['a_axis'] * 1000), 2),
                       true_off_n_before_mm=round(float((pb[:2] - pa[:2]) @ kw['along_b'] * 1000), 2))
        if task == 'slot' and ev in SLOT_PHASES:      # B's true crossing error against A and its angle in the gripper
            (_, Ra), (_, Rb) = truth('board_a'), truth('board_b')
            _, Rg = rb.fk(d.qpos[:6].copy())
            out.update(b_cross_deg=round(_cross_signed(Ra[:2, 0], Rb[:2, 0]), 2),
                       b_in_hand_deg=round(_fold90(Rg[:2, 1], Rb[:2, 0]), 2),
                       b_tilt_deg=round(float(np.degrees(np.arccos(min(1.0, abs(Rb[2, 2]))))), 2),
                       b_pitch_deg=round(float(np.degrees(np.arcsin(np.clip(Rb[2, 0], -1, 1)))), 2),   # length axis slope
                       b_lean_deg=round(float(np.degrees(np.arcsin(np.clip(Rb[2, 1], -1, 1)))), 2))    # across its faces
        return out or None

    def checkpoint(name, kw):
        if task == 'lid' and name == 'aside':
            snaps['aside'] = truth('lid')[0].copy()
            snaps['aside_pot'] = truth('pot')[0].copy()
            snaps['aside_target'] = np.asarray(kw.get('target', snaps['aside'][:2])).copy()

    def safe_diagnostics(ev, kw):                 # an event with the same name but other values is not an error
        try:
            return diagnostics(ev, kw)
        except (KeyError, TypeError, ValueError, IndexError):
            return None

    r = Robot(rb, cam, d, rng, recorder=recorder, events=log['events'], report=result,
              on_event=safe_diagnostics if with_diagnostics else None, on_checkpoint=checkpoint)
    r.time_limit = None if time_limit is None else SETTLE[task] + time_limit
    rb.hold(SETTLE[task], jaw=HOME[5])
    if wall_limit:
        signal.signal(signal.SIGALRM, _wall_limit_hit)
        signal.setitimer(signal.ITIMER_REAL, wall_limit)
    try:
        rp = PublicRobot(r) if program_path else r
        if api == 'v2':
            from actions2 import Robot2
            rp = Robot2(rp)
        result['failure'] = program.run(rp, sk, **opts)
    except WallLimit:
        result['failure'] = 'wall_limit'
    except TimeoutError as e:                     # the simulated-time budget (actions/robot.py)
        if time_limit is None:
            raise
        result['failure'], result['error'] = 'time_limit', repr(e)
    finally:
        if wall_limit:
            signal.setitimer(signal.ITIMER_REAL, 0)
    if result['failure'] is not None:
        result['failure'] = str(result['failure'])[:40]
    ids = {n: m.body(n).id for n in ('vessel', 'target', 'lid', 'pot', 'board_a', 'board_b', 'cup') if _has(m, n)}
    tr = lambda b: (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy())
    if task == 'pour':
        beads = [m.body(f'bead{i}').id for i in range(s.n_beads)]
        return sim_task.finish(rb, d, tr, ids['vessel'], ids['target'], beads, s, log, result, recorder)
    if task == 'mug':
        return sim_task.finish(rb, d, tr, ids['cup'], s, log, result, recorder)
    if task == 'rack':
        return sim_task.finish(rb, d, truth, s, log, result, recorder)
    if task == 'lid':
        out = sim_task.finish(rb, d, tr, ids['lid'], ids['pot'], s, snaps, log, result, recorder)
        if strict and out['success']:
            a = snaps.get('aside')
            clear = a is not None and np.linalg.norm(a[:2] - snaps['aside_pot'][:2]) > 2 * s.pot_r + 0.006
            if not (clear and out.get('aside_on_table')):
                out['success'], out['failure'] = False, 'not_removed'
        return out
    return sim_task.finish(rb, d, tr, ids['board_a'], ids['board_b'], s, log, result, recorder)


SLOT_PHASES = ('grasp', 'aligned', 'descended', 'relaxed', 'opened', 'stepped_off', 'lifted', 'verified', 'corrected')


def _cross_signed(a, b):
    """Signed deviation (deg) of horizontal direction b from perpendicular to a; 0 = square."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = a[0] * b[1] - a[1] * b[0]
    if c < 0:
        b, c = -b, -c
    return float(np.degrees(np.arctan2(a @ b, c)))


def _fold90(g, b):
    """Signed angle (deg) from direction g to the line along b, folded to [-90, 90)."""
    g, b = g / np.linalg.norm(g), b / np.linalg.norm(b)
    ang = float(np.degrees(np.arctan2(g[0] * b[1] - g[1] * b[0], g @ b)))
    return (ang + 90) % 180 - 90


class WallLimit(BaseException):
    """The program ran past its real-time limit (BaseException, so a program's `except Exception` cannot catch it)."""


def _wall_limit_hit(signum, frame):
    raise WallLimit('the program ran past its real-time limit')


# the Robot API as documented in actions/API.md; nothing else (r.events, for one, holds the harness's diagnostics)
API_NAMES = frozenset("""
    look show camera_sees rng t q tcp tcp_measured tracking_error gap jaw fk ik seed reach hand_points
    move_joints move_line follow follow_points lift hold open home grasp back_off release servo_effort relax
    descend_compliant insert log report checkpoint""".split())


class PublicRobot:
    """The Robot as a generated program sees it: the documented API only, read-only."""
    __slots__ = ('_r',)

    def __init__(self, r):
        object.__setattr__(self, '_r', r)

    def __getattr__(self, name):
        if name not in API_NAMES:
            raise AttributeError(f'r.{name}: not part of the robot API (see API.md)')
        return getattr(object.__getattribute__(self, '_r'), name)

    def __setattr__(self, name, value):
        raise AttributeError('the robot API is read-only')


def load_program(path):
    import importlib.util
    import os
    name = 'generated_' + os.path.splitext(os.path.basename(path))[0].replace('-', '_').replace('.', '_')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
