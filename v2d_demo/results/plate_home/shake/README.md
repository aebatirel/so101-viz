# Does the arm's shake matter for the plate program? (2026-12-12, simulation only)

**Question (owner):** "for the rack policy did we think about the shaking?"

**Answer from these runs:**
- In simulation, no. Changing the servo model from ideal (no shake), to the fitted model of the owner's arm (slow
  stick-slip wiggle), to the model that also has the 5 Hz shoulder-pan buzz moves the score by at most one plate in
  100.
- The failures that repeat in every model are structural, not shake:
  - 5 refusals: the hand would come down onto the rack's near wall;
  - 1 grasp miss.
- The rest (2–4 per run) are borderline placements that flip between models: a plate lean near the 30° limit, or
  a plate that tips into the next slot.
- The measured shake at the gripper is about 0.5 mm, against a slot about 25–30 mm wide. The +5.6 mm along-row
  bias (see `../README.md`) matters far more.

| servo model | what it reproduces | dev 3000–3019 | fresh 23000–23099 |
|---|---|---|---|
| `none` (ideal position servos) | no lag, no wiggle | – | 91/100 |
| `fitted` (fit v2, scored run in `../fresh_23000/`) | lag, speed caps, slow stick-slip wiggle (0.45 mm vs 0.54 mm real) | 18/20 | 90/100 |
| `pan_buzz` (fit v3c) | the above plus the 5 Hz pan resonance (`../../servo_fit/README.md`) | 17/20 | 91/100 |

Failures per run:
- **fitted, fresh:**
  - unreachable 23029, 23051, 23066, 23067, 23091;
  - grasp_miss 23031;
  - not_in_slot 23016, 23043, 23071;
  - tilted 23048 (30.9°).
- **pan_buzz, fresh:**
  - the same unreachable and grasp_miss seeds;
  - not_in_slot 23016, 23043, 23071;
  - 23048 is OK.
- **none, fresh:**
  - the same unreachable and grasp_miss seeds;
  - not_in_slot 23015;
  - tilted 23039 (30.4°) and 23043 (31.0°);
  - 23016 and 23071 are OK.
- **pan_buzz, dev:**
  - the same two failures as fitted (3014 unreachable, 3019 shared_slot);
  - plus 3002 not_in_slot. With fitted, 3002 was OK at 28.9° lean, against a 30° limit.

Not covered by the simulator, so still open on the real arm:
- gear backlash letting the plate swing or turn in the jaws;
- shake that grows with a heavier real plate.

The program pauses above the slot. If the plate visibly shakes or turns in the jaws there, stop with Ctrl-C and
run `./plate --rest` rather than inserting.

Runs:
- Code: so101-viz commit 55c7b88. Machine: cloud container, CPU only, $0. Run from `v2d_demo/`.
- Commands:
  - `MUJOCO_GL=egl python3 -m home.plate_sim --trials 20 --seed0 3000 --servo pan_buzz --workers 2 --out <scratch>`
    → `dev_panbuzz.log`
  - `MUJOCO_GL=egl python3 -m home.plate_sim --trials 100 --seed0 23000 --servo pan_buzz --workers 2 --out <scratch>`
    → `fresh_panbuzz.log`
  - `MUJOCO_GL=egl python3 -m home.plate_sim --trials 100 --seed0 23000 --servo none --workers 2 --out <scratch>`
    → `fresh_ideal.log`
- The first attempt of the `none` run was stopped by the session's 30-minute background limit before printing
  anything. It was rerun unchanged.
- No code was changed for or after these runs, so the fresh seeds were not used for tuning.
