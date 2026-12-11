# Plate into a dish rack, home kit, simulated trials

These are trials of `home/plate.py` (the webcam and SO-101 version) in the home kit's simulated rig (`home/plate_sim.py`):
- the fitted model of the owner's servos, at speed 0.5;
- a simulated webcam with calibration errors (pan zero up to about 6°, focal length up to about 20%);
- random plates (diameter 95–120 mm), racks (3–4 slots, 28–35 mm pitch) with 0–2 plates already standing in them,
  and random rack and plate positions.

Success means the plate stands in the target slot, its bottom on the floor, leaning at most 30°, alone in the slot.
The program never reads the simulator's state. The plate and rack poses in `trials.json` are read only by the
scorer and the diagnostics.

All runs used this container's CPU, at no cost.

## Scored once on fresh seeds (untuned)

```
cd so101-viz/v2d_demo
MUJOCO_GL=egl python -m home.plate_sim --trials 100 --seed0 23000 --workers 4 --out <dir>
```

Code at commit 3c91d4c. **90/100 placed.**

| Failure | n | Seeds | What happened |
|---|---|---|---|
| unreachable | 5 | 23029, 23051, 23066, 23067, 23091 | The plan was refused before moving: letting go, the wrist would come down onto the rack's near wall (small plates in near slots). The arm did not move. |
| grasp_miss | 1 | 23031 | The jaws closed past the brim's width (slipped off it). The program opened, backed off and stopped. |
| not_in_slot | 3 | 23016, 23043, 23071 | The plate caught on the far divider 23–28 mm above the floor and fell over (lean 24–59°). In 23016 the plate had also slid in the jaws (gap 13 mm on an 18.5 mm brim). |
| tilted | 1 | 23048 | Placed, leaning 30.9°: just over the 30° limit. |

So 6 runs stopped safely and 4 placed the plate wrongly.

Diagnostic (read after the run, from the simulator): where the plate hung relative to the slot's centre, along the
row, at the end of the move above the slot. Positive means further from the robot.

| | n | Mean | SD | p90 | Max |
|---|---|---|---|---|---|
| Plate along the row | 94 | +5.6 mm | 2.9 | 8.8 | 19.8 |
| from the arm, calibration and ruler (TCP vs plan) | 94 | +2.9 | 2.1 | 5.3 | 8.1 |
| from the plate in the jaws (vs planned) | 94 | +2.8 | 2.0 | 4.8 | 15.3 |

The development run shows the same bias (dev6: +7.1 mm mean; +3.3 from the arm, +3.8 in the jaws). The four
wrong placements all hung 8.6–20 mm beyond the centre. On the real arm this is what the pause above the slot is
for: look from the side and type a negative "along" correction, e.g. `-5,0`.

Files:
- `fresh_23000/trials.json` holds every trial: scene, program log, plate trace by segment, and score.
- `fresh_23000/fresh_23000.log` is the run's printout.
- `preview_<seed>.jpg` and `_after.jpg` show the four wrong placements, half size.

## Development (seeds 3000-3019)

The logs are in `dev/`. `dev6_trials.json` is the run of the scored code. The full diagnosis is in the work log in
v2d-track3 (`docs/work-log.md`, 2026-12-11).

| Run | Change | Placed |
|---|---|---|
| dev3 | first complete version | 13/20 |
| dev4, dev4b | eased grip after the check; rack turn and shift fitted by the camera; rack and arm ignored in the plate's fit | 15/20 |
| dev5 | rack turn only (the shift fit was off by up to 13 mm) | 15/20 |
| tilt0 (= adaptive 0, 3, 6, 10° lean) | | 15/20 |
| tilt3 (fixed 3°) | | 11/20 |
| tilt5 (fixed 5°) | | 16/20 |
| dev6 | lean tried at 5, then 7.5, then 10° (scored code) | 18/20 |
| dev7_sq6, dev7_sq4 | grip held 6 or 4 mm inside the closed gap instead of 8 | 18/20, 16/20 (8 kept) |
