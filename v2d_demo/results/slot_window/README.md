# Slot: the second look's search window without ground truth (2026-12-08)

**Background.** The original slot task (`sim/slot.py`) looks again with board B held above board A and measures B
against A's slot. It selected B's points within 0.6 x B's TRUE length, read from the scene: a ground-truth leak,
found while rewriting the task on the action library (`results/library/README.md`). The library program first used
0.6 x B's measured length (`window='length'`). That window cut off B's far end when B hung 5-8 mm out along its
length (7 of the 100 published seeds 17000-17099). The along-B offset was then under-measured by up to 3.4 mm, against
at most 0.9 mm with the true length. All 7 seeds still succeeded.

**Fix.** `window='far_end'`: half B's measured length, plus the largest along-B offset the program accepts (12 mm,
`SHIFT_N_MAX`), plus 6 mm. It reaches past B's far end wherever an offset would be accepted. It uses no ground truth.

**Hypothesis and test.** The fix restores the true-length window's measurement. It would be falsified if, on dev
seeds, the error on the cut-off seeds did not return to about 1 mm, or if success, accuracy or any other seed got
worse. Development used seeds 7500-7699: 7500-7599 were slot's dev seeds, 7600-7699 were unused. Then one
confirmation run on a new fresh range, 17100-17199, never used before.

## Commands

From `v2d_demo/` (cloud-session CPU, 4 workers, no cost):

```bash
# dev (code 9fac21b)
MUJOCO_GL=egl python -m sim.run_trials --task slot_lib --n 200 --seed0 7500 --workers 4 --opt 'window="length"'  --out results/slot_window/dev_7500_length
MUJOCO_GL=egl python -m sim.run_trials --task slot_lib --n 200 --seed0 7500 --workers 4 --opt 'window="far_end"' --out results/slot_window/dev_7500_far_end
MUJOCO_GL=egl python results/library/leak_check.py --n 200 --seed0 7500 --workers 4 --out results/slot_window/dev_7500_true_length
# fresh confirmation, once (code 4de795e, far_end the default)
MUJOCO_GL=egl python -m sim.run_trials --task slot_lib --n 100 --seed0 17100 --workers 4 --out results/slot_window/fresh_17100_far_end
MUJOCO_GL=egl python -m sim.run_trials --task slot_lib --n 100 --seed0 17100 --workers 4 --opt 'window="length"' --out results/slot_window/fresh_17100_length
MUJOCO_GL=egl python results/library/leak_check.py --n 100 --seed0 17100 --workers 4 --out results/slot_window/fresh_17100_true_length
MUJOCO_GL=egl python -m sim.run_trials --task slot_lib --n 100 --seed0 17000 --workers 4 --out results/slot_window/published_17000_far_end
# comparison (diagnostic: reads the logged ground truth after the runs)
python results/slot_window/compare_windows.py <reference run> <run> [...]
```

`leak_check.py` runs the program with the window put back to the true length (the leak). It is a reference for
measurement only, not a way to run the task.

## Dev result (seeds 7500-7699)

| window | success | failures | along-B error, abs: median / p95 / max |
|---|---|---|---|
| true length (reference, leaks) | 198/200 | 7560, 7685 twisted | 0.55 / 1.56 / 3.02 mm |
| `length` (0.6 x measured) | 198/200 | same | 0.55 / 1.64 / 3.02 mm |
| `far_end` | 198/200 | same | 0.55 / 1.56 / 3.02 mm |

- **Where the windows differ:** 4 seeds only. The along-B error in mm, for the true length, `length` and `far_end`:
  - 7528: -0.75, -1.64, -0.75
  - 7585: +0.92, -0.21, +0.92
  - 7647: +0.05, -0.21, +0.05
  - 7652: +0.94, +0.61, +0.94
- **`far_end` against the reference:** it equals the true-length reference on all 200 seeds, results and logs, so the
  hypothesis is not falsified.
- **One seed got worse:** on 7585, `far_end` (and the true length) measure +0.92 mm against -0.21 mm for `length`.
  There, cutting off the far end happened to cancel an opposite bias. The shared 3.02 mm maximum is seed 7569, where
  all three windows select the same points.
- **Decision:** `far_end` became the default (4de795e).

## Fresh confirmation, run once (seeds 17100-17199, never used before; code 4de795e)

| window | success | failures | along-B error, abs: median / p95 / max |
|---|---|---|---|
| true length (reference, leaks) | 96/100 | 17112, 17152, 17162 twisted; 17130 jammed | 0.52 / 1.79 / 4.65 mm |
| `length` | 96/100 | same | 0.52 / 1.80 / 4.65 mm |
| **`far_end`** (default) | **96/100** | same | 0.52 / 1.79 / 4.65 mm |

- **Where the windows differ:** 8 of 100 seeds. The along-B error is -0.79 to +1.07 mm with `far_end`, -3.57 to
  -0.15 mm with `length` (always under-measured) and -0.79 to +1.07 mm with the true length.
- **`far_end` against the true length:** identical on 6 of the 8 seeds. On the other 2, B hung out so far (8-10 mm)
  that even the true-length window cut off a few of its far-end points, while `far_end` kept them:
  - 17172: +0.92 mm with the true length, +0.97 mm with `far_end`;
  - 17198: -0.55 and +0.78 mm, and the final slot offset 0.4 and 0.9 mm, both successes.
- **The 4 failures** are the same with every window. The 4.65 mm maximum is a seed where all windows select the
  same points. So the window affects measurement only, as expected.
- **Verdict:** the hypothesis held. `far_end` measures as well as the leaking true-length window, without ground
  truth.

**`far_end` on the published seeds 17000-17099:** 99/100 (17046, perception), the same as the original.
- Along-B error: median 0.40, p95 1.44, max 2.06 mm, the same as the original's true-length window. The `length`
  window had a max of 3.44 mm.
- Results equal the original's on 98 seeds. On the other 2, the wider window saw more of B's far end:
  - 17073: along-B error -0.71 mm with the original, +0.38 mm with `far_end`;
  - 17095: +0.09 and +0.34 mm.

**A new measurement of slot itself.** This second fresh range scored 96/100 (Wilson 95 % 0.902-0.984), against
99/100 on 17000-17099.
- The failures are 3 twisted and 1 jammed, with every window. Twisted means seated, but turned 6-8 degrees in the
  slots' play; the limit is 5. Dev seeds 7560 and 7685 fail the same way.
- The true-length run is the original program apart from the window, so the original `sim/slot.py` would very likely
  score 96/100 here too.
- Over both fresh ranges: **195/200 (Wilson 95 % 0.943-0.989)**. That is a better estimate of the slot task than
  99/100 alone. The twisted failures are a separate issue, not studied here.

## Limits

- Few seeds are affected: 4 of 200 dev seeds and 7 of 100 published ones. None of them failed with any window. The
  joint's 1 mm clearance, its 3 mm lead-ins and the admittance on the way down absorb a few mm of along-B error. So
  this fix removes a measurement error. It is not expected to change the success rate.
- Simulation only.
