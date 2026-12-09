# Task: pour

Pick up a cup full of beads (a stand-in for a liquid or a granular product), pour the beads into a second cup, and
put the empty cup back down upright on the table.

## Scene (randomised each time)

- **Source cup (holds the beads):**
  - straight-walled, radius 21-25 mm (to the wall's middle), height 60-70 mm, wall 2.5 mm;
  - it stands on the table 14-18 cm from the arm's base axis;
  - it holds 30-45 beads of radius 3.5 mm, 0.3-0.6 g each, filling about the lower third.
- **Target cup:**
  - radius 33-40 mm, height 42-52 mm;
  - it stands 19-22 cm from the base axis, at an azimuth between -30 and +5 degrees.
  - The source cup is 0.6-0.8 rad of azimuth to one side of it, chosen at random.
  - The cups are at least 9 cm apart (centre to centre).
- **Physics:** friction coefficient 0.6-1.0 (cups and gripper pads). Cup colours vary. Both cups are free to move.
- **Camera:** looks down at the workspace from a fixed pose. Its calibration error is a few mm.

## Scoring (after `run` returns)

**Success** needs all of:
- at least 90 % of the beads inside the target cup;
- at most 10 % of the beads elsewhere (spilled), the rest left in the source cup;
- the target cup not knocked: tilted at most 10°, moved at most 20 mm;
- the source cup standing upright on the table: tilt at most 15°, bottom at most 1 cm above the table.

**Failure labels:**

| Label | Meaning |
|---|---|
| `perception` | you return it |
| `unreachable` | you return it |
| `grasp_miss` | you return it |
| `dropped_cup` | the scorer finds the source cup not upright on the table |
| `knocked_target` | the scorer finds the target cup tilted or moved |
| `spilled` | the scorer finds more than 10 % of the beads elsewhere |
| `not_poured` | the scorer finds less than 90 % of the beads in the target cup |
| `crash` | your program raised an exception |

A label you return is kept as the failure.

**Measurements reported:**
- `poured_frac`, `spilled_frac`, `left_frac`;
- `peak_tilt_deg`, the source cup's largest tilt;
- `target_shift_mm`.

## The video's numbers (`sk`)

The person poured from a watering can (spout near its bottom) into a cup.
- `tilt_deg_peak`: the can's largest tilt, degrees (81.2).
- `tilt_profile`: the tilt over the pour, as a fraction of the peak.
  - `s`: normalised time, 0..1.
  - `tilt_over_peak`: values at those times.
- `frame_tilt_start`, `frame_tilt_end`, `frame_peak`, `fps`: when the tilt started, ended and peaked (frames).
- `phases_s`: durations of tilt-up, hold and tilt-back, s.
- `tilt_deg_series`: the tilt per frame.
- `lip_above_rim_m`: height of the spout above the receiving cup's rim at the pour, m.
- `lip_from_cup_axis_m`: the spout's horizontal distance from the receiving cup's axis, m. Also as
  `lip_from_cup_axis_over_cup_radius`, a multiple of the receiving cup's radius.
- `cup_radius_m`, `cup_height_m`: the receiving cup in the video.
