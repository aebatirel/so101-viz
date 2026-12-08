# Task: lid off, lid on

Take the lid off a pot by its knob, set the lid down on the table beside the pot, then pick it up again and put it
back on the pot.

## Scene (randomised each time)

- **Pot:**
  - a straight-walled pot, radius 42-54 mm (outer), height 35-50 mm, wall 3 mm, open at the top, mass 0.6 kg;
  - it stands 15-20 cm from the arm's base axis, at an azimuth between -35 and +5 degrees;
  - it is free to move on the table.
- **Lid:** a flat plate, 4 mm thick, overhanging the pot's outer wall by 3 mm.
  - Under the plate, a skirt 8 mm deep fits inside the pot with a 3 mm radial gap to the wall. The skirt leans 20°
    inward, giving a 2.9 mm lead-in.
  - On top, a cylindrical knob at the centre, radius 9-13 mm, height 15-22 mm, dark grey.
  - Lid mass 50-140 g. At the start, the lid sits on the pot, off centre by up to 2.4 mm within the skirt's play.
- **Physics:** friction coefficient 0.5-1.0.
- **Camera:** looks down at the workspace from a fixed pose. Its calibration error is a few mm.

## Required checkpoint

When the lid has been set down on the table and released, before you pick it up again, call
`r.checkpoint('aside', target=xy)`. Here `xy` is where you meant to put the lid's centre (2 numbers, metres). The
scorer records the lid's position at that moment.

## Scoring (after `run` returns)

**Success** needs all of:
- **at the 'aside' checkpoint:**
  - the lid rested on the table: the plate's underside at most 12 mm above the table, i.e. standing on its skirt;
  - its centre was more than 2 x pot radius + 6 mm from the pot's centre;
- **at the end:**
  - the lid seated on the pot: height within 2 mm of fully seated, centre within 4.5 mm of the pot's axis, tilt
    under 3°;
  - the pot moved at most 10 mm.

**Failure labels:**

| Label | Meaning |
|---|---|
| `perception` | you return it |
| `unreachable` | you return it |
| `grasp_miss` | you return it |
| `dropped` | the lid ended low, away from the pot |
| `not_removed` | no valid 'aside' checkpoint |
| `not_seated` | the lid is not seated at the end |
| `pot_moved` | the pot moved more than 10 mm |
| `crash` | your program raised an exception |

A label you return is kept as the failure.

**Measurements reported:**
- `seat_offset_mm`, `seat_tilt_deg`;
- `aside_err_mm`, from your target to where the lid was at the checkpoint;
- `pot_shift_mm`.

## The video's numbers (`sk`)

A person took the lid off a cooking pot, set it aside, and put it back. Lengths are in metres, for the person's pot.
- `pot_diameter_m` (0.19), `lid_height_m`.
- `aside_distance_m`: how far from the pot's centre the lid was set down. Also as `aside_distance_over_pot_d`, in pot
  diameters.
- `lift_before_sideways_m`: rise before moving sideways. `lift_max_m`: the highest rise.
- `remove_s`, `replace_s`: durations of taking the lid off and putting it back.
- `hover_above_seat_m`, `hover_offset_m`: the lid's height above, and horizontal offset from, its seat just before
  it went down.
- `final_descent_s`, `final_descent_speed_mps`: the last descent onto the pot.
- `seated_offset_m`, `rest_offset_m`: offsets of the lid when seated, and when at rest on the table.
- `lid_on_table_rise_m`: height of the lid on the table relative to its seat (negative = below).
- `frames_events`, `fps`: frame numbers of lift, sideways start, over the aside spot, set down, re-pick, over the pot,
  seated.
- `paths`: the lid's path shape.
  - `s`: normalised time.
  - `remove` and `replace`: each has `progress` (horizontal progress, 0 to 1) and `rise` (height relative to the
    seat, m).
