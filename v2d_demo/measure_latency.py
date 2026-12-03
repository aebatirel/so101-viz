#!/usr/bin/env python3
"""How long the robot-side computation takes per control step, per camera look and per plan, on this CPU.

Runs whole trials of each task and times everything the controller computes between two control ticks (IK, the
learned motion, perception, planning), excluding what a real robot would not run: the physics steps (mj_step) and
the simulated camera render. The control loop runs at 100 Hz (10 ms per step). Single process, one core.

Not measured (no hardware here): camera capture and transfer, servo-bus reads and writes, operating-system jitter.

Usage: MUJOCO_GL=egl python measure_latency.py --seeds 5 --out results/latency.json
"""
import argparse
import json
import os
import platform
import time

import mujoco
import numpy as np

from sim import control, perception

T = dict(step=0.0, render=0.0)
_mj_step = mujoco.mj_step


def timed_step(m, d):
    t0 = time.perf_counter()
    _mj_step(m, d)
    T['step'] += time.perf_counter() - t0


_render = perception.Camera.render


def timed_render(self, *a, **k):
    t0 = time.perf_counter()
    out = _render(self, *a, **k)
    T['render'] += time.perf_counter() - t0
    T['renders'] = T.get('renders', 0) + 1
    return out


PERC = dict(t=0.0, depth=0)


def perc_timed(fn):
    """Time perception functions (point cloud and detection), counting nested calls once."""
    def f(*a, **k):
        PERC['depth'] += 1
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            PERC['depth'] -= 1
            if PERC['depth'] == 0:
                PERC['t'] += time.perf_counter() - t0
    return f


def wrap_perception():
    import sim.lid, sim.pick_place, sim.pour, sim.slot, sim.tasks_common as tc
    perception.Camera.backproject = perc_timed(perception.Camera.backproject)
    sim.pick_place.detect_cup = perc_timed(sim.pick_place.detect_cup)
    sim.lid.detect_lid = perc_timed(sim.lid.detect_lid)
    sim.slot.detect_boards = perc_timed(sim.slot.detect_boards)
    for mod in (sim.pour, sim.lid, sim.slot, tc):
        for name in ('clusters', 'rim', 'top_disc', 'principal_axis', 'ransac_circle', 'table_heights'):
            if hasattr(mod, name):
                setattr(mod, name, perc_timed(getattr(mod, name)))


class TickTimer:
    """Wraps Robot.tick: the time spent outside tick (controller computation) between two ticks, minus renders."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_exit, self.r0, self.n_r0, self.p0 = None, 0.0, 0, 0.0
        self.iv = []                    # (compute between ticks without renders, of which perception, camera looked)

    def wrap(self, tick):
        def f(rb, *a, **k):
            now = time.perf_counter()
            if self.last_exit is not None:
                dt = now - self.last_exit - (T['render'] - self.r0)
                self.iv.append((dt, PERC['t'] - self.p0, T.get('renders', 0) > self.n_r0))
            out = tick(rb, *a, **k)
            self.last_exit, self.r0, self.n_r0, self.p0 = time.perf_counter(), T['render'], T.get('renders', 0), PERC['t']
            return out
        return f


def run(task, seed):
    if task == 'pick_place':
        from sim.pick_place import run_trial
        return run_trial(seed, carry='learned')
    mod = __import__(f'sim.{task}', fromlist=['x'])
    return getattr(mod, f'run_{task}_trial')(seed)


def stats(x):
    x = np.asarray(x) * 1000
    return dict(n=int(len(x)), median_ms=round(float(np.median(x)), 3), p99_ms=round(float(np.percentile(x, 99)), 3),
                max_ms=round(float(x.max()), 2)) if len(x) else dict(n=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', default='results/latency.json')
    a = ap.parse_args()
    mujoco.mj_step = timed_step
    perception.Camera.render = timed_render
    wrap_perception()
    tt = TickTimer()
    control.Robot.tick = tt.wrap(control.Robot.tick)
    seeds = dict(pick_place=8000, pour=16000, lid=15100, slot=17000)
    res = dict(cpu=platform.processor() or platform.machine(), python=platform.python_version(), control_hz=100,
               note='controller computation between ticks, excluding physics (mj_step) and the simulated camera render',
               tasks={})
    for task, s0 in seeds.items():
        ctrl, looks, plans, sim_t, comp = [], [], [], 0.0, 0.0
        for seed in range(s0, s0 + a.seeds):
            tt.reset()
            T.update(step=0.0, render=0.0, renders=0)
            PERC.update(t=0.0, depth=0)
            t0 = time.perf_counter()
            r = run(task, seed)
            wall = time.perf_counter() - t0
            # a step with a camera look: perception (point cloud + detection) and any planning right after it;
            # a step over 10 ms without a look is planning (the arm holds its pose meanwhile)
            for dt, pt, looked in tt.iv:
                if looked:
                    looks.append(pt)
                    if dt - pt > 0.010:
                        plans.append(dt - pt)
                elif dt > 0.010:
                    plans.append(dt)
                else:
                    ctrl.append(dt)
            sim_t += r['sim_time_s']
            comp += wall - T['step'] - T['render']
            print(task, seed, r['success'], f"sim {r['sim_time_s']:.1f} s, robot-side compute {wall - T['step'] - T['render']:.2f} s", flush=True)
        res['tasks'][task] = dict(
            seeds=[s0, s0 + a.seeds - 1], control_step=stats(ctrl),
            control_steps_over_10ms=int(np.sum(np.asarray(ctrl) > 0.010)),
            camera_look=stats(looks), planning_pause=stats(plans),
            compute_over_sim_time=round(comp / sim_t, 3))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
