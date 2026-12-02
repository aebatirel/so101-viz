# Pouring: development runs (seeds 6000-6039) and fresh test

All runs: `MUJOCO_GL=egl python -m sim.run_trials --task pour --n 40 --seed0 6000 --workers 3|4 --out results/pour/<dir> [--opt ...]`,
cloud-session container CPU, no cost. Dev runs a-i used working-tree states between commits f237494 and the pour
commit; each row says what the code did. The final code is the pour commit (see git log); its defaults equal run i.

| run | code state / options | success | failures |
|---|---|---|---|
| a | first version (arm detected as a cup; lip 0.3 R out, video height) | 25/40 | 10 perception, 3 spilled, 2 unreachable |
| b | cup-shaped clusters only, outer rim radius | 31/40 | 5 spilled, 3 unreachable, 1 knocked target |
| c | b + lip 0.6 R out | 34/40 | 3 unreachable, 2 spilled, 1 knocked |
| d | b + lip 2 cm above rim | 30/40 | 5 not poured (peak capped at 92 deg), 3 unreachable, 1 spilled, 1 knocked |
| e | b + lip 0.6 R out, 2.5 cm above rim | 35/40 | 3 unreachable, 1 spilled, 1 knocked |
| f | e + carry low (2.5 cm), raise only over the target (bottom-rim check) | 25/40 | 10 knocked target, 5 spilled |
| g | f + whole-cup check, 121 steps, carry <= 8 cm/s | 37/40 | 3 knocked (gripper hit the rim) |
| h | g + hand (wrist, gripper, jaw) in the check | 39/40 | 1 knocked (bad grasp: cup gripped 13 mm low, 7 deg tilted) |
| i | h + encoder check after the lift (retry if the gripper is > 6 mm off), cup axis from the detected radius | 40/40 | - |
| j_video_peak | i with the video's 81 deg peak | 0/40 | 40 not poured (the beads stay in a straight cup below 90 deg) |

## Fresh test (seeds 16000-16099, never used in development)

`MUJOCO_GL=egl python -m sim.run_trials --task pour --n 100 --seed0 16000 --workers 4 --out results/pour/fresh_16000`,
code at commit a344293 (default options, identical to dev run i), cloud-session container CPU, wall time 113.6 s, no cost.

| run | success | Wilson 95% | failures | notes |
|---|---|---|---|---|
| fresh_16000 | 100/100 | [0.963, 1.000] | - | poured fraction median 1.0, spilled max 0, peak tilt median 98 deg (max 100); no grasp retries; mean simulated time 20.7 s |
