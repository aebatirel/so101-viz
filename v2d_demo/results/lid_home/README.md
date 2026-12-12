# Lid off and on, home kit, simulated trials

These are trials of `home/lid.py` (the webcam and SO-101 version) in the home kit's simulated rig
(`home/lid_sim.py`):
- the fitted model of the owner's servos (`--servo fitted`), at speed 0.5;
- a simulated webcam at a random place with calibration errors (the kit's own calibration, steps 1 and 3, done by a
  scripted person first);
- the lid task's scenes (`sim/lid.py` sample_scene: pots 8.4–10.8 cm across and 3.5–5 cm tall, 15–20 cm from the
  base, lids of 50–140 g sitting up to 2.4 mm off centre, knobs 18–26 mm across and 15–22 mm tall), built as
  `sim/lid.py` builds them, all yellow (pot, lid and knob);
- the ruler's errors on every measurement (diameters 1 mm, heights and the knob 0.5 mm).

Success is `sim/lid.py`'s scorer (`finish`): the lid seated on the pot (its underside within 2 mm of the rim, its
centre within 4.5 mm of the pot's, tilted under 3°) and the pot moved at most 1 cm. Failure labels are
`sim/lid.py`'s, plus `stopped` and `crash`. The program never reads the simulator's state; the lid and pot poses
in `trials.json` are read only by the scorer and the diagnostics (`trace`).

All runs used this container's CPU (2 workers), at no cost.

## Scored once on fresh seeds (untuned)

```
cd so101-viz/v2d_demo
MUJOCO_GL=egl python -m home.lid_sim --trials 100 --seed0 29000 --servo fitted --workers 2 --out <dir>
```

Code at commit 8069c96 (run from 6c07dde, which adds only logs). **99/100 lids back on.**

| Failure | n | Seed | What happened |
|---|---|---|---|
| not_seated | 1 | 29018 | Setting the lid down to the left or right of the pot could not be planned (the arm could not follow the removal path within 5 mm), and turned left towards the robot is where the arm rests, so the lid went down turned right towards the robot (`right_in`, 14 cm from the base). It stayed there: letting go moved it 0.9 mm. But the camera, at the far side of the table looking back at the robot, saw it 7.3 mm across the jaws' line from where the arm had left it. That is over the 6 mm window, so the program went by the camera instead of the arm's record, and the camera was the one that was off. The knob was taken 7 mm off the pads' middle and the lid came down 7 mm off the seat: on the rim, tilted 6.7°. The last look still said "back on the pot": it tells a lid from no lid, not a seated lid from one resting on the rim. |

Other numbers from the same run:
- 98 lids were put back from the arm's record ("the pot as the arm left it, the lid as the arm left it"). 2 went by
  the camera: 29018 (failed, above) and 29025 (camera reading −6.0 mm along, −5.5 across; succeeded).
- Seated lids: median 1.5 mm from the pot's centre, 95th percentile 2.8, max 2.9 (the flange has 3 mm of play).
- Letting go moved the lid 1.5 mm on average (max 9.1). The first grasp pushed the pot at most 5.8 mm.
- The camera's reading of where the lid lay beside the pot, against where the arm had let go of it: −6.0 to +3.0 mm
  along the jaws, −7.3 to +4.5 mm across. The windows for trusting the arm's record (−5 to +18 along, ±6 across) are
  no wider than that noise: two false "moved" readings, one of which failed.
- The lid went down to the robot's left of the pot in 98 runs; in 29003 (left and right: a joint jump in the
  plan) turned left towards the robot, and in 29018 turned right towards it.
- The last look agreed with the scorer in 98 runs; it said "on" for 29018 and "not on" for one seated lid.
- The path's rise was scaled down (`rise_scale` below 1) in every removal (0.2–0.8) and in 27 of the replacements.
- Each run took 67 s of simulated time at half speed (median); 14 s of wall time per trial.

What I would change next, not done because these seeds are spent: trust the arm's record unless the camera sees the
lid moved by more than the pads can take (8 mm across), since the camera's error beside the pot is as large as the
present window. This has not been tried on any seeds.

Files: `fresh_29000/trials.json` (every trial: scene, program log, the lid and pot after each segment, score),
`fresh_29000/fresh_29000.log` (the printout), and the three pictures of 29018 at half size
(`preview_29018.jpg`: the first look and the plan; `_aside.jpg`: the look between the parts; `_after.jpg`: the lid on
the rim).

## Fake-arm test of the real path

```
cd so101-viz/v2d_demo
python -m home.test_lid_real
```

Code at 8069c96: **14/14 scenarios pass** (`test_lid_real.log`). The real program from `lid.main()` down, over a fake
servo bus and a fake Chrome webcam tab (`home/mockarm.py`), with the owner's 2026-12-08 calibration: `--check`,
`--dry`, `--colour`, cancel at the prompt, the whole run with corrections at the pause, Ctrl-C at the pause then
`--rest` (refused while holding, Ctrl-C during it, then home), Ctrl-C mid-move, a missed grasp, `--off` then `--on`
(with the record, and by the camera alone), `--on` with the lid still on, a blue pot with a yellow lid, not at rest,
missing files. The first version failed the Ctrl-C-at-the-pause scenario: `auto.at_rest_pose` took the hand held
low over the pot for rest and `--rest` switched the motors off there (fixed in fc1ce2b with lid.py's own test).

## Development (seeds 9000–9019)

Every command was `MUJOCO_GL=egl python -m home.lid_sim --trials 20 --seed0 9000 --workers 2 [--variant V] --out <dir>`
(fitted servos, speed 0.5). The logs are in `dev/`.

| Run | Code | Variant | Lid back on | Notes |
|---|---|---|---|---|
| (one trial, seed 9000) | working tree before 2e4f937 | both | 1/1 | smoke test; not kept |
| `dev1.log` | 2e4f937 | both | 19/20 | 9004: no_lid (perception). The arm's shadow darkened the lid's top, and the "is the lid on?" band test refused the pot |
| `band_data.log` | 2e4f937 + the band logging, band test off | both | 20/20 | data for that test: lid on 0.29–0.95 at the first look, 0.09–0.92 at the last; lid off 0–0.21. Too weak to stop a run: it now only words messages (7bedb41) |
| `dev2_both.log` | 7bedb41 | both | 20/20 | |
| `dev2_split.log` | 7bedb41 (later edits touched only `main()` and the tests) | split (`--off`, then `--on` with the record) | 20/20 | |
| `dev2_camera.log` | fc1ce2b, perhaps with d69c29b's `--on` overlap check (started between the two) | camera (`--off`, then `--on` without the record) | 18/20 | 9001, 9015: no_plan (unreachable). Letting go dragged the lid 11–14 mm out; from there the replacement path was out of reach. Stopped at rest, lid off |
| `dev3.log`, `dev3_trials.json` | 8069c96 | both | 20/20 | gentle release (ease the jaw just off the knob, step back, rise, then open): the drag when letting go fell from 0.3–25 mm (mean 15) to 0.3–4 mm (mean 1.4); seated lids 0.6–2.9 mm from the pot's centre (mean 1.7; was 2.6) |
| `dev3_split.log` | 8069c96 | split | 20/20 | |
| `dev3_camera.log` | 8069c96 | camera | 20/20 | |

The fresh seeds were run once, with the code of `dev3`.

What the dev runs showed, beyond the scores:
- Near the base the arm cannot hold the gripper straight down as high as the video lifts the lid: the wrist sits on
  its stop (the model's range less the kit's 3.5° margin). The planner lowers the path's rise in steps (`rise_scale`
  in the logs: 0.2–1.0) and always keeps the flange 5 mm over the rim. The full simulation (`sim/lid.py`) plans
  without the margin and did not need this.
- The lid goes back where the arm took it from, in the arm's own joint angles; all 20 dev runs of the whole task did
  so ("the pot as the arm left it, the lid as the arm left it"). The camera's estimate of where the lid lay beside
  the pot agreed with the arm's to within 5 mm along the jaws and 3.2 mm across.
- `aside_err_mm` (the lid's true resting place against the spot the program chose) is mostly the calibration's
  turn of the arm's frame about the pan axis (a few degrees of pan zero error is 1–2 cm at 20 cm), not a placing
  error: the program works in the arm's frame throughout.
