# Your job

You are writing a task program for a SO-101 robot arm (a small 5-axis hobby arm with a parallel gripper), in a
physics simulation of a table-top scene. The program is one Python module that defines:

```python
def run(r, sk, **options):
    ...
    return None            # task done; or return a short failure label (a string, see the task)
```

- `r` is the robot: the arm with joint encoders, the gripper and one fixed, calibrated depth camera. Its interface,
  and the helper functions you may import, are documented in **API.md** below. That is the whole interface.
- `sk` is a dict of numbers measured from one video of a person doing the task (fields listed in the task
  description). You may use them or not.
- The task description follows API.md.

## Rules (checked before and while your program runs)

1. Imports: only `numpy`, `math`, `itertools`, `functools`, `collections`, `typing`, `dataclasses`, and
   `from actions import ...` (or `from actions import *`). Nothing else.
2. The program knows the scene only through `r.look()`, the encoders and the robot's own geometry. Fixed facts about
   the parts given in the task description may be constants in your code. Never try to read the simulator.
3. Only the documented robot API: no attribute names starting with `_`, no `getattr`/`setattr`, `eval`, `exec`,
   `open`, file or OS access, no introspection (frames, globals, `__dict__`).
4. Time limits per scene: 60 s of simulated time (a motion call that would pass it raises `TimeoutError`), and 180 s
   of real computing time. A typical good program needs 15-30 s of simulated time.
5. Return `None` when you believe the task is done, or a failure label when you give up. Any label you return
   counts as a failure. After `None`, the scorer judges the scene from the simulator.

## How it is evaluated

- Each scene is randomised (positions, sizes, orientations, masses, friction, the camera's calibration error).
- After each version you send, it runs on the same 20 development scenes. You get back:
  - the number of successes;
  - the failure labels;
  - tracebacks of crashes;
  - for up to 3 failed scenes, the scorer's measurements and the events your program logged with `r.log(...)`.

  Log what you would want to see when debugging.
- You have up to 5 versions. The best version on the development scenes (the later one on ties) is then scored once
  on 100 new scenes that you never see.

## Your reply

Reply with the complete program in a single ```python code block (the whole module, not a diff). Short reasoning
outside the block is fine. Do not ask questions; make reasonable engineering choices and state them in comments.
