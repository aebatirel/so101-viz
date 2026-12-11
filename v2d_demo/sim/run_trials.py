"""Randomised trials: success rate, failure categories, placement precision.

Usage: python -m sim.run_trials --n 100 --out results/static [--task static|conveyor|lid|pour|slot|lid_lib|pour_lib|slot_lib]
       [--workers 4]
       [--videos 0,1,2] [--carry planner|learned|copy] [--demo demo.json] [--opt key=value ...]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .pick_place import FAILURES, load_demo, run_trial

CFG = {}
NEW_TASKS = {'lid': ('lid', 'run_lid_trial'), 'pour': ('pour', 'run_pour_trial'), 'slot': ('slot', 'run_slot_trial')}
# the same tasks as programs on the action library (programs/<task>.py, scored by the same sim/<task>.finish)
LIB_TASKS = {f'{t}_lib': t for t in NEW_TASKS}
LIB_TASKS['mug_lib'] = 'mug'      # held-out task for library v2: programs only (sim/mug.py)
LIB_TASKS['rack_lib'] = 'rack'    # plate into a dish rack (December 2026): programs only (sim/rack.py)


def task_module(name):
    import importlib
    t = LIB_TASKS.get(name, name)
    return importlib.import_module(f'.{NEW_TASKS[t][0] if t in NEW_TASKS else t}', __package__)


def one(args):
    seed, out, video = args
    t = time.time()
    rec = None
    if video:
        from .video import Recorder
        rec = Recorder(os.path.join(out, f'trial_{seed:03d}.mp4'), title=f'trial {seed}')
    kw = {k: v for k, v in CFG.items() if k not in ('task', 'demo_path')}
    if CFG.get('demo_path'):
        kw['demo'] = load_demo(CFG['demo_path'])
    try:
        if CFG.get('task') in LIB_TASKS:
            from programs.harness import run_trial as run_program
            r = run_program(LIB_TASKS[CFG['task']], seed, recorder=rec, **kw)
        elif CFG.get('task') in NEW_TASKS:
            r = getattr(task_module(CFG['task']), NEW_TASKS[CFG['task']][1])(seed, recorder=rec, **kw)
        elif CFG.get('task') == 'conveyor':
            from .conveyor import run_conveyor_trial
            r = run_conveyor_trial(seed, recorder=rec, **kw)
        else:
            r = run_trial(seed, recorder=rec, **kw)
    except Exception as e:                       # report crashes as failures, never hide them
        import traceback
        r = dict(success=False, failure='crash', error=repr(e), traceback=traceback.format_exc()[-2000:], log={})
    r['seed'], r['wall_s'] = seed, round(time.time() - t, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed0', type=int, default=1000)
    ap.add_argument('--out', default='results/static')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--videos', default='', help='comma-separated seeds to render')
    ap.add_argument('--video_failures', action='store_true', help='re-run failed seeds with video')
    ap.add_argument('--cal_pos_mm', type=float, default=None, help='camera position calibration error (1 sigma)')
    ap.add_argument('--cal_target_mm', type=float, default=None, help='camera aim-point error (1 sigma)')
    ap.add_argument('--max_retries', type=int, default=None, help='default: 2 static, 1 conveyor')
    ap.add_argument('--task', choices=('static', 'conveyor') + tuple(NEW_TASKS) + tuple(LIB_TASKS), default='static')
    ap.add_argument('--opt', nargs='*', default=[], help='extra keyword options for the new tasks, key=value (JSON value)')
    ap.add_argument('--carry', choices=('planner', 'learned', 'copy'), default='planner',
                    help="static task: Roman's planner, the motion learned from the video, or the copied human path")
    ap.add_argument('--demo', default=None, help='demonstration file (default demo_ep11.json)')
    a = ap.parse_args()
    CFG['task'] = a.task
    if a.carry != 'planner':
        assert a.task == 'static', '--carry is implemented for the static task'
        CFG['carry'] = a.carry
    if a.demo:
        CFG['demo_path'] = os.path.abspath(a.demo)
    if a.max_retries is not None:
        CFG['max_retries'] = a.max_retries
    if a.cal_pos_mm is not None:
        CFG['cal_err'] = dict(pos_mm=a.cal_pos_mm, target_mm=a.cal_target_mm)
    for kv in a.opt:
        k, v = kv.split('=', 1)
        CFG[k] = json.loads(v)
    os.makedirs(a.out, exist_ok=True)
    vids = {int(v) for v in a.videos.split(',') if v}
    jobs = [(a.seed0 + i, a.out, (a.seed0 + i) in vids) for i in range(a.n)]
    t0 = time.time()
    with Pool(a.workers) as p, open(os.path.join(a.out, 'trials.jsonl'), 'w') as f:
        res = []
        for r in p.imap_unordered(one, jobs):
            res.append(r)
            f.write(json.dumps(r, default=str) + '\n')
            f.flush()
            if a.task in NEW_TASKS or a.task in LIB_TASKS:
                print(f"seed {r['seed']}: {'OK' if r['success'] else r['failure']}  "
                      + ' '.join(f'{k} {r.get(k)}' for k in task_module(a.task).METRICS), flush=True)
                continue
            print(f"seed {r['seed']}: {'OK' if r['success'] else r['failure']}"
                  + (f"  place {r.get('place_err_mm')} mm handle {r.get('handle_err_deg')} deg" if 'place_err_mm' in r else ''),
                  flush=True)
    if a.video_failures:
        fails = [(r['seed'], a.out, True) for r in res if not r['success']]
        with Pool(a.workers) as p:
            p.map(one, fails)
    if a.task in NEW_TASKS or a.task in LIB_TASKS:
        summarise_new(a, res, t0)
        return
    ok = [r for r in res if r['success']]
    pe = np.array([r['place_err_mm'] for r in ok]) if ok else np.zeros(0)
    he = np.array([r['handle_err_deg'] for r in ok]) if ok else np.zeros(0)
    k = len(ok)
    n = len(res)
    # Wilson 95% interval for the success rate
    z = 1.96
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    summ = dict(n=n, successes=k, success_rate=round(k / n, 4), wilson95=[round(centre - half, 4), round(centre + half, 4)],
                failures={c: sum(r['failure'] == c for r in res) for c in FAILURES + ('crash',)},
                place_err_mm=dict(median=float(np.median(pe)) if k else None, p95=float(np.percentile(pe, 95)) if k else None,
                                  max=float(pe.max()) if k else None),
                handle_err_deg=dict(median=float(np.median(he)) if k else None, p95=float(np.percentile(he, 95)) if k else None,
                                    max=float(he.max()) if k else None),
                detect_center_err_mm=dict(median=float(np.median([e['err_center_mm'] for r in res for e in r.get('log', {}).get('events', []) if e.get('ev') in ('detect', 'track')] or [np.nan]))),
                sim_time_s_median=float(np.median([r['sim_time_s'] for r in res if 'sim_time_s' in r])),
                retries_used=sum(r.get('attempts', 1) > 1 for r in res),
                wall_s_total=round(time.time() - t0, 1), workers=a.workers, config=dict(CFG, seed0=a.seed0))
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))


def summarise_new(a, res, t0):
    from .tasks_common import wilson
    mod = task_module(a.task)
    ok = [r for r in res if r['success']]
    k, n = len(ok), len(res)
    stats = lambda vals: dict(median=float(np.median(vals)), p95=float(np.percentile(vals, 95)), max=float(np.max(vals))) \
        if len(vals) else None
    summ = dict(task=a.task, n=n, successes=k, success_rate=round(k / n, 4), wilson95=wilson(k, n),
                failures={c: sum(r['failure'] == c for r in res)
                          for c in mod.FAILURES + ('crash',) + tuple(sorted({str(r['failure']) for r in res if not r['success']}
                                                                            - set(mod.FAILURES) - {'crash'}))},
                metrics_successes={m: stats([r[m] for r in ok if r.get(m) is not None]) for m in mod.METRICS},
                metrics_all={m: stats([r[m] for r in res if r.get(m) is not None]) for m in mod.METRICS},
                sim_time_s_median=float(np.median([r['sim_time_s'] for r in res if 'sim_time_s' in r] or [np.nan])),
                wall_s_total=round(time.time() - t0, 1), workers=a.workers, config=dict(CFG, seed0=a.seed0))
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
