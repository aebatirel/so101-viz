# Action library: the three tasks rewritten as short programs (2026-12-08)

**Question (owner):** can the section-5 tasks be written as short programs on a shared action library, the kind an
LLM could write? This is the first step: build the library, rewrite pour, lid and slot on it, and check that nothing
changed.

## What was built

- `actions/`: the library. `Robot` (sensing, encoder state, kinematics, motion, grasp and release, contact,
  reporting), perception functions, geometry and the video helpers. `actions/API.md` is the reference a program
  writer (person or LLM) reads.
- `programs/pour.py`, `programs/lid.py`, `programs/slot.py`: each task as one `run(r, sk, **options)` that returns a
  failure label or None. A program never reads the simulator's object state: it knows the scene only through
  `r.look()`, the joint encoders and the robot's own geometry.
- `programs/harness.py`: builds the same random scenes as the original tasks, runs a program and scores it with the
  original scoring. Only the harness reads ground truth: for scoring, and to add detection errors to the log through
  a hook (after the program has used its own measurement).
- `sim/run_trials.py`: new task names `pour_lib`, `lid_lib`, `slot_lib`.

The originals (`sim/pour.py`, `sim/lid.py`, `sim/slot.py`) are unchanged and still run.

## Check: same seeds, same results

The library and the programs keep the originals' random-number call order and floating-point operation order, so
each seed can be compared for exact equality. Today's reruns of the originals match the published runs on every
seed, logs included.

Commands (cloud-session CPU, 4 cores, 4 workers, no cost; code a81d425):

```bash
MUJOCO_GL=egl python -m sim.run_trials --task pour --n 100 --seed0 16000 --workers 4 --out results/library/original_pour_16000
MUJOCO_GL=egl python -m sim.run_trials --task lid  --n 100 --seed0 15100 --workers 4 --out results/library/original_lid_15100
MUJOCO_GL=egl python -m sim.run_trials --task slot --n 100 --seed0 17000 --workers 4 --out results/library/original_slot_17000
MUJOCO_GL=egl python -m sim.run_trials --task pour_lib --n 100 --seed0 16000 --workers 4 --out results/library/library_pour_16000
MUJOCO_GL=egl python -m sim.run_trials --task lid_lib  --n 100 --seed0 15100 --workers 4 --out results/library/library_lid_15100
MUJOCO_GL=egl python -m sim.run_trials --task slot_lib --n 100 --seed0 17000 --workers 4 --out results/library/library_slot_17000
MUJOCO_GL=egl python -m sim.run_trials --task slot_lib --n 100 --seed0 17000 --workers 4 --out results/library/library_slot_17000_v2   # harness diagnostic fixed (9b73c1e)
```

| task (seeds) | original (rerun today) | library program | per-seed results identical | logs identical |
|---|---|---|---|---|
| pour (16000-16099) | 100/100 | **100/100** | 100 of 100 | 100 of 100 |
| lid (15100-15199) | 98/100 (15155 unreachable, 15189 not seated) | **98/100**, same two seeds | 100 of 100 | 100 of 100 |
| slot (17000-17099) | 99/100 (17046 perception) | **99/100**, same seed | 95 of 100 | 93 of 100 (see below) |

Accuracy is unchanged: pour poured 1.0 and spilled 0 on every seed. Lid seat offset: median 2.0 mm, max 2.9 mm, in
both versions. Slot: crossing error median 0.6 degrees and max 2.3 degrees in both; slot offset median 0.8 mm
(original) and 0.7 mm (library), max 1.1 mm in both. Each run took 1.5-3 minutes of wall time.

For pour and lid the programs are exact: every seed gives the same result and the same log, to the last digit.
Slot differs on 7 seeds, all because of the leak fix below. In the slot comparison of logs, two fields that the
program now logs for the harness are ignored: the measured A axis at `detect` and the B direction at `aligned`.

**Harness diagnostic fixed after the first slot run.** The harness first computed the log-only diagnostic
`true_off_before_mm` along the true A axis. The original computes it along the measured axis, which can point the
other way, so the sign differed. It has no effect on the robot. The harness now uses the measured axis, and slot was
run again with it: `library_slot_17000_v2/` (99/100; results identical to the first run on all 100 seeds; against the original, logs now differ only on the 7 leak seeds, with that field included). The table's slot row is the first run (`library_slot_17000/`)
with that one field ignored.

## Size

Code lines exclude blank lines, comments and docstrings (counted with Python's tokenizer).

| | original task file | of which the policy and trial loop | program on the library |
|---|---|---|---|
| pour | 360 | 253 | 152 |
| lid | 323 | 241 | 172 |
| slot | 402 | 286 | 166 |

- "Policy and trial loop" is the original file minus the scene (scene dataclass, `sample_scene`, `build`) and
  scoring (`finish`). The programs are 29-42 % shorter. The shared trial loop now lives in `programs/harness.py`
  (64 lines).
- The programs are 10.2-11.7 k characters, about 4.5-5.3 k tokens at the 2.2-2.3 characters per token measured for
  this code earlier today.
- Logging, video overlays and reporting take only 13-22 lines per program. Most of a program is task logic that
  stays task-specific: pour's tilt planner (`solve_psi`, `plan_pour`: 46 lines), slot's board detection and choice
  of grasp and approach (`detect_boards`, `plan_options`: 59 lines), lid's knob grasp with its retry (50 lines),
  and in each `run` the order of steps, checks and retries (89-96 lines).
- The library's own code is 274 lines (`robot.py` 220). It also re-exports existing code from `sim/control.py` and
  `sim/tasks_common.py`, about 500 lines in all.
- `actions/API.md` is 9.5 k characters: an estimated 2.5-4 k tokens (not counted with a tokenizer; prose runs nearer
  4 characters per token, code nearer 2.3).

My guesses before building were programs of 60-120 lines and a library of 800-1,200 lines. The programs came out
longer and the library smaller than guessed: the task-specific planning did not move into the library, because
each piece is used by one task only.

## A ground-truth leak found and fixed

While rewriting slot I found that the original's second look used the true board length (`0.6 * s.L`, from the
scene) to select the points of board B. The program uses the measured length instead (`0.6 * B['length']`).

- **Effect.** The windows differ on 7 of 100 seeds (17005, 17019, 17042, 17066, 17073, 17089, 17095); 5 of them end
  with slightly different accuracy (slot offset and crossing error within ±0.5 mm and ±0.6 degrees); all 7 still
  succeed. In each of the 7, B hung 5-8 mm off along its own length. The first look measured B a little short, so
  the narrower window cut off B's far end and the along-B offset was under-measured. The error of that measurement
  (measured minus true) on these seeds was -3.4 to +0.4 mm, against -0.7 to +0.9 mm with the true length. Over all
  99 seeds that reach the second look: median 0.24 mm in both, largest 3.4 mm (library) against 2.1 mm (original).
  The joint's 1 mm clearance per side and its 3 mm lead-ins, with the admittance on the way down, absorbed it.
- **Attribution check** (`leak_check.py`, output `leak_check_slot_17000/`): the program with only that window put
  back to the true length. It reproduces the original on all 100 seeds, results and logs (ignoring the two added
  fields). So the leak fix accounts for every difference, and the rest of the slot program is exact.

  ```bash
  MUJOCO_GL=egl python results/library/leak_check.py --n 100 --seed0 17000 --workers 4 --out results/library/leak_check_slot_17000
  ```
- **Improvement, done (2026-12-08, `results/slot_window/README.md`):** the window is now sized from B's far end:
  half the measured length + 12 mm + 6 mm (`window='far_end'`, the default since 4de795e). On dev seeds it matched
  the true-length window on all 200 seeds. On a new fresh range, 17100-17199, all windows scored 96/100 with the same
  failures, and its along-B error stayed within about 1 mm. On the published seeds it scores 99/100 with the
  original's accuracy. The runs above used `window='length'` (a81d425-9815bc7).

## Limits

- This shows the library can express the three tasks without loss. It does not show that an LLM can write such
  programs: that is the next test, and it needs an API key and the owner's go-ahead for its cost.
- Simulation only, with the original grip model (jaw pads at friction 1.0, torsion 0.01).
