# Your job

You are writing a task program for a SO-101 robot arm (a small 5-axis hobby arm with a parallel gripper), in a
physics simulation of a table-top scene. The program is one Python module that defines:

```python
def run(r, sk, **options):
    ...
    return None            # task done; or return a short failure label (a string, see the task)
```

- `r` is the robot: the arm with joint encoders, the gripper and one fixed, calibrated depth camera.
- `sk` is a dict of numbers measured from one video of a person doing the task (fields listed in the task
  description). You may use them or not.
- **API_v2.md** below documents the library you build on: finders for parts in the camera's points, grasp planning,
  pick with retries, moving and putting down a held part by its own reference point, and `watch` tools (steps,
  sensor checks) that make your runs easy to debug. Use the library's skills for the generic parts and write the
  task-specific parts yourself. That document and the task description are the whole interface.

## Rules (checked before and while your program runs)

1. Imports: only `numpy`, `math`, `itertools`, `functools`, `collections`, `typing`, `dataclasses`, and
   `from actions2 import ...` (or `from actions2 import *`). Nothing else.
2. The program knows the scene only through `r.look()`, the encoders and the robot's own geometry. Fixed facts about
   the parts given in the task description may be constants in your code. Never try to read the simulator.
3. Only the documented robot API: no attribute names starting with `_`, no `getattr`/`setattr`, `eval`, `exec`,
   `open`, file or OS access, no introspection (frames, globals, `__dict__`).
4. Time limits per scene: 60 s of simulated time (a motion call that would pass it raises `TimeoutError`), and 180 s
   of real computing time. A typical good program needs 15-30 s of simulated time.
5. Return `None` when you believe the task is done, or a failure label when you give up. Any label you return
   counts as a failure. After `None`, the scorer judges the scene from the simulator.

## How you work: test, then submit

Each scene is randomised (positions, sizes, orientations, masses, friction, the camera's calibration error). Every
reply you send contains a complete program and one action:

- `ACTION: TEST` runs it on 3 practice scenes, always the same 3. For each scene you get back:
  - success or the failure label, and the scorer's measurements;
  - the traceback, if it crashed;
  - a trace of your run, made from what your program logged: `step(...)` phases with the robot's sensors at each
    phase's end, the library skills' own events (grasps, moves, put-downs, warnings) and your own `r.log(...)`
    events.
  You have **10 tests**. Use them to find and fix problems before you submit.
- `ACTION: SUBMIT` runs it on 20 development scenes. You get back:
  - the number of successes and the failure labels;
  - tracebacks of crashes;
  - for up to 3 failed scenes, the scorer's measurements and the trace of your run.
  You have **5 submissions**.

Log what you would want to see when debugging: wrap the phases of your program in `with step(r, 'name') as s:` and
call `s.fail(label)` where a phase fails. The trace comes only from your program's logs and the robot's own sensors.
It never shows the simulator's true positions.

The session ends after 5 submissions, after a submission that succeeds on all 20 development scenes, or after 15
replies in total. Your best submission on the development scenes (the later one on ties) is then scored once on 100
new scenes that you never see. Tests are not scored. If you have not submitted at all, nothing is scored.

## Your reply

Reply with the complete program in a single ```python code block (the whole module, not a diff), and a line
`ACTION: TEST` or `ACTION: SUBMIT` after the block. A reply without an action line is treated as `ACTION: SUBMIT`.
Short reasoning outside the block is fine. Do not ask questions; make reasonable engineering choices and state them
in comments.
