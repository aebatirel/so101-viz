# The owner's SO-101 bowl runs, 8 December 2026 (real arm)

The owner ran these with the home kit plus their own additions (now in `v2d_demo/home/`: `auto.py`, the 8 new files
it uses, and the windowed stall check in `executor.py`). The command was `v2d_demo/bowl`.

**In git:**
- `runs/<time>/rec.json`: commands and encoder readings at 30 Hz, phases, frame times;
- `runs/<time>/camera.json` and `joint_map.json`: the calibration each run used;
- `runs/<time>_auto.json`: one log per start, including dry runs and refusals;
- `calib/`: the calibration files from `home_calib/`;
- `lerobot_calibration/my_follower.json`: the servo calibration.

**Not in git:** the webcam frames and the three videos per run (webcam, sim, overlay), the check pictures and the
working files. They stay in the owner's bundle `so101_bowl_data_2026-12-09.zip`.

**Used by:**
- `results/servo_fit/`: the simulated servo model and the wiggle;
- `home/replay_real.py`, `home/fit_servo.py` and `home/wiggle_eval.py`, with `--runs-dir results/owner_arm_2026-12-08/runs`.

The owner's README from the bundle follows unchanged. Its paths refer to the bundle: `home_calib/` there, `runs/`
and `calib/` here.

---

## SO-101 bowl runs, 8-9 Dec 2026

The SO-101 arm finds a bowl with the webcam and moves it between the table and the green flower tray.
No LLM in the loop: colour finding, a planner and a joint controller. Started with `./bowl`.

## What's in here

- `home_calib/runs/<time>/`: one folder for each recorded run
  - `webcam.mp4`: what the webcam saw
  - `sim.mp4`: the same motion in the simulator
  - `overlay.mp4`: the simulated arm drawn over the webcam picture
  - `frames/`: every webcam frame as a JPEG (the videos are made from these)
  - `rec.json`: joint angles over time
  - `camera.json`, `joint_map.json`: the calibration that run used
  - `selfcal_check.jpg`: the camera check before the move
- `home_calib/runs/<time>_auto.json`: a log for every start, including dry runs and refusals. It holds what the camera saw, the plan and its checks, the gripper readings, the result, and how far the bowl ended up from the planned spot (`after.err_mm`).
- `home_calib/*.json`: calibration
  - `camera.json`: the webcam's position and lens
  - `joint_map.json`: servo ticks to joint angles
  - `rest_pose.json`: the rest pose
  - `bowl*.json`: bowl sizes
  - `target.json`: the tray's colour
- `home_calib/*.jpg`: check pictures. `auto_preview.jpg` is the last look before a run.
- `code/`: the programs. `home/` is the Python and `bowl` is the command. They run from inside the so101-viz repo (`v2d_demo/`), not on their own.
- `code/lerobot_calibration/my_follower.json`: the servo calibration.
- `working_files/`: test pictures and scratch scripts from building it: colour masks, grip and carry-height plots, camera captures, a simulated run.

## The runs where the arm moved

Speed is a fraction of full speed. "Off" is how far the bowl ended up from the planned spot, as the camera measured it afterwards.

| Run | Bowl | Move | Speed | Result |
|---|---|---|---|---|
| 20261208_212213 | blue | table → tray | 0.5 | done, 16 mm off (no video yet) |
| 20261208_213903 | blue | table → tray | 0.5 | done, 11 mm off |
| 20261208_215926 | blue | table → tray | 0.5 | done, 49 mm off, still well inside the tray |
| 20261208_224421 | blue | tray → table | 0.5 | missed the grasp and stopped |
| 20261208_224859 | blue | table → tray | 0.5 | done, 9 mm off |
| 20261208_225243 | blue | tray → table | 0.5 | done, 9 mm off |
| 20261208_225933 | blue | table → tray | 0.8 | done, 12 mm off |
| 20261208_230038 | blue | table → tray | 0.8 | stopped on the way in: a joint ran 15° behind and the safety check halted it (check fixed afterwards) |
| 20261208_230745 | blue | table → tray | 0.8 | done, 13 mm off, with the firmer grip |
| 20261208_233458 | orange | tray → table | 0.8 | done. The last look said 66 mm off, but the bowl was set down right (about 6 mm); the colour preset was widened afterwards |
| 20261208_233617 | purple | table → tray | 0.8 | done, 9.5 mm off |

## Things learned

- **Grip:** the gripper's squeeze is set by the servo's P gain, not its torque limit. Raising P from 32 to 64 for the carry took the load from about 45 % to about 61 %.
- **Speed:** at speed 0.8 the servos trail the plan by about 0.25 s. The stall check now compares against the last 0.35 s of the path, not the instant target.
- **Carrying limit:** the arm can carry a bowl at most about 9.5 cm up, so it can't pass over another bowl. The planner keeps other bowls clear, or refuses.
- **Picking a bowl:** plain `./bowl` looks for every known bowl colour (blue, orange, purple). A patch that matches a bowl's outline less than 60 % doesn't count; real bowls match 87-97 %.
