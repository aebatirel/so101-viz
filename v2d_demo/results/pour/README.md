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

## Grip check (2026-12-08): friction and torsion at the jaws

The fresh test above ran with the jaw pads' friction at 1.0 for every cup: MuJoCo uses the larger of two geoms'
coefficients, so the cup's drawn 0.6-1.0 never acted at the grasp. The pour also turns the cup about the jaws'
closing axis. Only the torsional friction at the two pad contacts stops the cup from turning in the grip. That
coefficient was 0.01 m, a modelling choice nobody measured.

The new option `grip_friction=[lo,hi]` gives one coefficient μ (drawn from its own random stream, so the scene is
unchanged) to the cup and both pads. `grip_torsion` sets the torsional coefficient per unit μ:
- 0.01 is the original value;
- 0.0033 corresponds to a circular contact patch of about 5 mm radius, (2/3)·a;
- 0 leaves only the spread of the contact points.

Seeds 16000-16099, the same scenes as the fresh test. Command:
`MUJOCO_GL=egl python -m sim.run_trials --task pour --n 100 --seed0 16000 --workers 4 --out results/pour/fresh_16000_<name> --opt "grip_friction=[lo,hi]" "grip_torsion=t"`.
Cloud-session CPU, about 2 minutes per batch, no cost. Code: this commit; without the options the code reproduces
seed 16000.

| μ at the grasp | torsion per μ | success | failures |
|---|---|---|---|
| 1.0 (original model) | 0.01 | 100/100 | - |
| 0.6-1.0 | 0.01 | 99/100 | 1 dropped cup |
| 0.6-1.0 | 0.0033 | 73/100 | 25 not poured, 2 knocked target |
| 0.6-1.0 | 0 | 56/100 | 27 not poured, 16 knocked target, 1 dropped |
| 0.15-0.4 (PLA on PLA) | 0.01 | 98/100 | 2 not poured |
| 0.15-0.4 | 0.0033 | 73/100 | 27 not poured |
| 0.15-0.4 | 0 | 53/100 | 35 not poured, 11 knocked target, 1 dropped |

**Mechanism**, measured on seeds 16001 and 16004 at μ 0.15-0.4. During the pour, the cup turned in the jaws by up
to 2-3° at torsion 0.01, 9-10° at 0.0033 and 17-18° at 0. Its maximum tilt then fell from 95-97° to 81-92°. A straight
cup only empties past about 90°.

**Conclusion.** The pour's result depends mainly on the unmeasured torsional grip, hardly on μ. The 100/100 holds
only if the real grip resists turning about as well as a ~15 mm-radius contact patch. Hard printed pads on a cup
probably don't (estimate, not measured).

**Untested hypotheses for a fix:**
- turn the wrist 90° so that the pour axis is not the jaws' closing axis, and the pads hold the cup by normal force;
- soft, wide pads (TPU, rubber).

Falsifying test on hardware: grip a cup filled with rice and tilt it to 100° about the jaw axis; measure how far
it turns in the grip.
