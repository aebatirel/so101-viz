# Pouring beads into another cup, home kit, simulated trials

These are trials of `home/pour.py` (the webcam and SO-101 version of the pour) in the home kit's simulated rig
(`home/pour_sim.py`):
- the fitted model of the owner's servos (`--servo fitted`), at speed 0.5;
- the kit's own calibration done by a scripted person (joint map, camera from 8 sticker touches), so the webcam has
  calibration errors (pan zero a few degrees, focal length up to about 20 %);
- two cups and 30–45 beads drawn from the pour task's distribution (`sim/pour.py`): the cup with the beads 4.2–5 cm
  across and 6–7 cm tall, 14–18 cm from the base; the target 6.6–8 cm across and 4.2–5.2 cm tall, 19–22 cm from the
  base, 35–45° round from the cup; bead mass and cup friction drawn too. The cups are yellow (beads) and red (target),
  `pour.py`'s defaults. Their sizes go to the program with 1 mm ruler errors;
- the plan uses the joint ranges of the owner's arm (`results/owner_arm_2026-12-08/lerobot_calibration`).

The program runs with `--execute --yes --no-pause` (no correction at the pause above the target). It never reads the
simulator's state. The scorer (`sim/pour.py`'s `finish`, unchanged) reads it after the run: success means at least
90 % of the beads in the target, at most 10 % spilled, the target not tilted over 10° or moved over 20 mm, and the cup
put back upright on the table. Failure labels are `sim/pour.py`'s, plus `stopped` (the executor's safety stop) and
`crash`.

All runs used this container's CPU (2 workers), at no cost.

## Scored once on fresh seeds (untuned)

```
cd so101-viz/v2d_demo
MUJOCO_GL=egl python -m home.pour_sim --trials 100 --seed0 31000 --servo fitted --workers 2 --out <dir>
```

Code at commit 46bcdc1, run once, 18 minutes. **90/100 poured.**

| Failure | n | Seeds | What happened |
|---|---|---|---|
| perception | 5 | 31004, 31026, 31029, 31034, 31091 | The yellow cup was not recognised: its outline matched the yellow pixels 28–42 % (the limit is 60 %), or the blob was too small (31091). The arm did not move. In all five the webcam stood on the robot's left (y 0.36–0.43 m) and saw the cup's shaded side. The simulated yellow turns olive in shade and falls outside the `yellow` preset, so only the lit half of the cup counted (`preview_31004.jpg` shows the fitted outline in the right place). |
| unreachable | 4 | 31038, 31042, 31077, 31098 | The plan was refused before moving. In 3, the hand or the cup would have passed 4–5 mm over the target's rim while tilting back (the check needs 5 mm). In 31038, letting go of the cup (which stood 11.2 cm from the target), the moving jaw opening to 68 mm would have passed 4.4 mm outside the target's wall, 15 mm below its rim (the check wants 5 mm; found by replanning at the positions the camera saw). The arm did not move. |
| not_poured | 1 | 31089 | 88 % poured, 12 % left in the cup (the limit is 90 %). The peak tilt was 94°, the most the arm could reach there. |

So 9 runs stopped safely before the arm moved, and 1 poured short. No beads were spilled in any run. No cup was
knocked over or dropped. Every cup was put back upright, 2.2 mm (median) and at most 6.9 mm from where it stood.
The target was nudged at most 7.3 mm (seed 31024, a success).

Other numbers from the 91 runs that moved (`fresh_31000/trials.json`):

| | Median | p90 | Max |
|---|---|---|---|
| Cup with the beads found, error (mm) | 4.5 | 9.0 | 12.9 |
| Target cup found, error (mm) | 5.2 | 11.1 | 18.0 |
| Peak tilt planned (deg; range 92–100) | 96 | | 100 |
| Jaw gap read after closing, minus the cup's width (mm; range 3.2–9.3) | 5.5 | | 9.3 |

The jaw reading ran up to 9.3 mm over the cup's width. The grip check refuses anything more than 10 mm over, so on
a real arm a wide cup could be refused as "stopped wider than the cup". That number needs checking on the real arm.

Files:
- `fresh_31000/trials.json`: every trial's scene, calibration errors, program log (plan, checks, grip readings),
  a per-segment trace (cup tilt, beads in the target) and score.
- `fresh_31000/fresh_31000.log`: the run's printout.
- `preview_<seed>.jpg` at half size: 31004 and 31091 (perception), 31038 and 31077 (refused), 31089 (and `_after`,
  poured short).

## Development (seeds 11000–11019)

Each run: `MUJOCO_GL=egl python -m home.pour_sim --trials 20 --seed0 11000 --servo fitted --workers 2 --out <dir>`
from `v2d_demo/`. Logs and `trials.json` files are in `dev/`.

| Run | Commit | Success | Failures | What changed after it |
|---|---|---|---|---|
| dev1 | 78b6685 | 12/20 | 7 dropped_cup (11005, 11007, 11013, 11014, 11016–11018), 1 not_poured (11011: 40 % poured) | see below |
| dev2 | 1a77314 | 20/20 | – | |
| dev3 | eb4c222 | 20/20 | – | the same outcome per seed as dev2 (only `pour.py`'s `main()` had changed) |

The fresh run's commit, 46bcdc1, differs from eb4c222 in the code the simulation runs only by the preview picture's
legend.

What dev1 showed, and the fixes in 1a77314:
- **dropped_cup (7):** every bead was poured, then the empty cup was knocked over on the way back to rest. All 7
  started from the folded-down rest pose. The planned "ready" pose in front of the robot (13 cm out, 13 cm up,
  gripper straight down) is out of the wrist's reach, so the plan fell back to a single joint move between the rest
  pose and the pose above the cup. That move swung the jaws 2–15 mm down through the cup's top (on the way in it only
  grazed it). Fix: the joint moves now end 3 cm above the pre-grasp pose with the gripper allowed to lean, through
  the same pose with the upper arm tilted back 20°, with straight lines from there to the cup. The jaws open only
  once the hand is up (opened low in front of the base, the moving jaw swung over a cup standing nearby, seed
  11016). A new plan check requires the hand to stay 4 mm above the cup's top whenever it is not holding it.
- **not_poured (1):** seed 11011 could only plan a 92° peak. The cup turned 4.3° in the jaws during the pour and stayed
  below horizontal. Two fixes:
  - The wrist flex may now use its calibrated range less the 3.5° margin (±94° on the owner's arm) instead of the
    model's ±95° less the margin (±91.5°). That gives 2.5° more tilt; dev peaks went from 92–98° to 92–100°.
  - The hold squeeze went from 8 to 16 mm inside the gap the jaws closed to. The jaw reading over-reads a 4.6 cm cup
    by about 6 mm, so 8 mm was only about 2 mm past the wall. On 11011 the cup's lag behind the gripper went from 4.3°
    to 1.0°; on 11004 from 2.8° to 2.6°. Fully closed gave the same as 16 mm.
- Also in the planner before dev1 (from planning the dev scenes, no simulation): the pour is slowed where a joint
  would exceed 100°/s at full speed (holding the lip still while the cup turns needs fast counter-turns of the elbow
  and wrist: up to 250°/s on the video's timing), and it eases to rest at the pause above the target.

Diagnostic runs on dev seeds, not kept as files (scratch scripts that ran `pour_sim.trial` with a probe on the
executor; working tree between 78b6685 and 1a77314, with the wrist flex already widened):
- seed 11011 traced per tick (cup tilt, gripper tilt, beads in the target): the gripper reached 92.3°, the cup 88.9°
  (it turned in the jaws), 5 of 45 beads poured;
- `GRIP_SQUEEZE` 8 mm, 16 mm and fully closed on seeds 11011 and 11004:

| Squeeze | 11011: cup lag, result | 11004: cup lag, result |
|---|---|---|
| 8 mm | 4.3°, not poured (0 %) | 2.8°, poured |
| 16 mm (kept) | 1.0°, poured | 2.6°, poured |
| fully closed | 1.0°, poured | 2.6°, poured |

## Fake-arm test of the real path

`python -m home.test_pour_real` (from `v2d_demo/`): 13/13 scenarios pass at 46bcdc1. It runs `pour.main()` with the
real `rawarm.RawArm` over `home/mockarm.py`'s fake servo bus, the real `BrowserCam` fed JPEGs, and the owner's
2026-12-08 calibration. The scenarios: check, dry, colours, defaults, cancel, full (with a correction at the pause),
Ctrl-C mid-tilt then `--rest`, Ctrl-D at the pause, grasp miss, the cup slipping out in the lift, a target too close
to pour into, not at rest, missing files.
