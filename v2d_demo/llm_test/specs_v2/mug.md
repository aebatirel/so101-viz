# Task: mug into the basket, handle to +x

Pick up a mug standing on the table and put it into a basket, standing upright, with its handle pointing in the +x
direction (away from the arm's base along x).

## Scene (randomised each time)

- **Mug:**
  - a straight-walled open mug: outer radius 19-26 mm, height 55-70 mm, wall 2.5 mm, mass 20-80 g;
  - a C-shaped handle on its side, at mid-height: it reaches 1.2 x 0.3 x height + 3.5 mm (23-29 mm) beyond the
    outer wall and is 8 mm thick; its direction (the handle's azimuth about the mug's axis) is anywhere in 360°;
  - one of a few plain colours;
  - it stands upright 12-21 cm from the arm's base axis, at an azimuth between -40 and +20 degrees;
  - it is free to move on the table.
- **Basket:** fixed in place in every scene.
  - Its inside is 12 x 12 cm, centred at x = 0.02, y = 0.185 (m), sides along x and y.
  - The floor is 4 mm thick. The walls are 3 cm high and 6 mm thick.
- **Physics:** friction coefficient 0.5-1.1.
- **Camera:** looks down at the workspace from a fixed pose. Its calibration error is a few mm.

## Scoring (after `run` returns)

**Success** needs all of:
- the mug's bottom centre inside the basket's inside (and lower than 3 cm, i.e. on the floor);
- the mug tilted less than 20° from upright;
- the handle within 20° of the +x direction.

**Failure labels:**

| Label | Meaning |
|---|---|
| `perception` | you return it |
| `unreachable` | you return it |
| `grasp_miss` | you return it |
| `dropped` | the mug is not over the basket at all (or you return it) |
| `outside_basket` | the mug is over the basket's outline but not inside it (e.g. on a wall) |
| `tipped` | inside, but tilted 20° or more |
| `handle` | inside and upright, but the handle is more than 20° from +x |
| `crash` | your program raised an exception |

A label you return is kept as the failure.

**Measurements reported:**
- `place_err_mm`: the mug's bottom centre from the basket's centre (xy);
- `handle_err_deg`: the handle's direction from +x;
- `tilt_deg`;
- `sim_time_s`.

## The video's numbers (`sk`)

A person picked up a cup and put it into another, taller cup (a different task, but the same kind of motion).
Lengths are in metres for the person's cups; ratios are over the picked cup's height H.
- `cup_height_m` (H, 0.174), `cup_diameter_m` (D), `container_height_m`.
- `grasp_height_on_cup_over_H`: the height of the hand's grasp on the cup (1.07: at the rim, from above).
- `lift_peak_over_H`: the highest the cup's bottom rose. `lift_clearance_over_container_rim_over_H`: the cup's
  bottom above the container's rim at the highest point. `horizontal_progress_at_peak`: how far along the way to
  the container the cup was at that moment (0 to 1).
- `place_offset_xy_over_D`: where the cup ended relative to the container's centre, in cup diameters.
- `descent_speed_mps_last_5cm`: the cup's speed over its last 5 cm down.
- `phases_s`: durations of reach, close, lift and carry, lower, and the wait before releasing.
- `frames_events`, `fps`: frame numbers of the approach start and end, grasp, lift, peak, set down, release, end.
- `carry_path`: the cup's bottom from the lift to the set-down, every 2nd frame.
  - Its frame: origin at the cup's start, x towards the container (1 = at the container), z up.
  - `s` is normalised time. `progress` is along x, `side_over_H` across it and `rise_over_H` up, in H.
