# Home kit: simulated trials

Results for `v2d_demo/home/` (see `../../home/README.md`). Everything ran on CPU in a cloud container. Each trial
is a new random scene: object, camera, joint-map errors and the scripted person's imprecision.

| File | What |
|---|---|
| `final_trials_estimated_lens.jsonl`, `final_trials_known_lens.jsonl` | final run: seeds 200-299, code so101-viz 53fc3eb, one JSON line per trial |
| `final_summary.json` | summary of the final run (`python -m home.summarize_trials`) |
| `lerobot_loop_trials.jsonl` | seeds 500-504 through LeRobot 0.7.0's `SO101Follower` with a simulated serial bus (`home/test_lerobot.py`): 5/5 |
| `kinect1_trials.jsonl`, `kinect1_summary.json` | same seeds, focal length estimated, a Kinect v1 colour camera (640x480, 48.6° vertical field of view) placed like the webcam (0.53-0.84 m from the workspace): 93/100 (`--camera kinect1`) |
| `kinect1_far_trials.jsonl`, `kinect1_far_summary.json` | the same Kinect placed 0.72-0.99 m away, as its depth sensor would need: 92/100 (`--camera kinect1_far`) |
| `narrow_trials.jsonl`, `narrow_summary.json` | same seeds, focal length estimated, a basic narrow webcam (1280x720, 30° vertical, about 55° diagonal) placed 0.50-0.83 m from the workspace and 0.45-0.70 m up: 94/100 (`--camera narrow`, code so101-viz 3d3c188) |
| `random_mu_trials.jsonl`, `random_pla_trials.jsonl`, `printed_pla_trials.jsonl`, `friction_summary.json` | same seeds, focal length estimated, friction set at the jaws too (`--objects random_mu`, `random_pla`, `printed_pla`; code so101-viz 4ebb1ed): random objects at 0.6-1.0 93/100, at 0.15-0.4 77/100, the printable set (`home/printables`) at 0.15-0.4 99/100. In every earlier run the jaw pads' 1.0 acted at the grasp, whatever the object's friction (MuJoCo uses the larger coefficient) |
| `b2_before_fixes_summary.json` | same seeds, the version before the wrist-zero fit, joint-limit margin, width refusal and turned-box check: 93/100 and 94/100 |
| `b3_partial_summary.json` | an intermediate version (6° limit margin, no turned-box check), stopped after 68 of 100 seeds: 60/68 and 62/68 |

To reproduce, run from `v2d_demo`, with `MUJOCO_GL=egl` on a headless machine:

```bash
python -m home.test_in_sim --trials 100 --seed0 200 --lens estimated --out <dir>
```

```bash
python -m home.test_in_sim --trials 100 --seed0 200 --lens true --out <dir>
```

```bash
python -m home.summarize_trials <dir>/trials_estimated.jsonl <dir>/trials_true.jsonl
```

Success means all of the following:
- the run ended normally;
- the object stands within 20 mm of the target;
- the object is tilted less than 15°.

Scoring reads the simulator's true object pose. The kit itself never sees it.
