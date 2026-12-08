# Task: slot assembly

Two flat boards with half-height slots slide into each other crosswise, the way a flat-pack plant stand goes
together. Pick board B, turn it across board A, and lower it onto A so that both slots fully engage.

## Parts (both boards the same size in a given scene)

- **Board size:** height H 38-45 mm, length 1.6-1.8 x H, thickness 7 mm. Board B weighs 8-20 g.
- **The slots:**
  - each board has one slot at the middle of its length;
  - 9 mm wide (1 mm clearance per side for the other board), H/2 deep;
  - a 3 mm, 45° lead-in at the slot's mouth.
  - **Board A's slot opens at its top edge. Board B's slot opens at its bottom edge.**
- **Assembled:** B's slot slides down over A's solid lower half while A's slot takes B's solid upper half. Seated, B's
  bottom edge is on the table and the boards cross at 90°.

## Scene (randomised each time)

- **Board A:**
  - stands upright in a fixture: blocks at both ends of A, on both faces;
  - it cannot move or tip, and only its top part is free to the slot;
  - it is 15-19 cm from the arm's base axis, at an azimuth between -30 and +5 degrees;
  - any orientation about the vertical.
- **Board B:**
  - stands upright, slot down, in a holder: 8 mm high walls on both faces, 1.5 mm play;
  - it is 14-18 cm from the base axis, 0.55-0.8 rad of azimuth to one side of A (chosen at random);
  - any orientation about the vertical.
  - Lift B straight up out of the holder.
- **Physics:** friction coefficient 0.5-0.9.
- **Camera:** looks down at the workspace from a fixed pose. Its calibration error is a few mm. Seen from above, each
  board is a thin straight top edge; A's top edge has a gap (its slot).

## Scoring (after `run` returns)

**Success** needs all of:
- B seated: its bottom edge at most 2.5 mm above the table;
- B upright: tilt under 5°;
- the slots engaged: B's slot within 6 mm of A's slot;
- the crossing angle within 5° of 90°.

**Failure labels:**

| Label | Meaning |
|---|---|
| `perception` | you return it |
| `unreachable` | you return it |
| `grasp_miss` | you return it |
| `dropped` | not engaged, B low |
| `jammed` | engaged but not down |
| `twisted` | seated and engaged, but the crossing is 5-20° off |
| `not_seated` | any other end state |
| `crash` | your program raised an exception |

A label you return is kept as the failure.

**Measurements reported:**
- `seat_height_mm`, B's bottom above the table;
- `cross_err_deg`;
- `b_tilt_deg`;
- `slot_err_mm`.

## The video's numbers (`sk`)

A person assembled a plant stand from two boards, 0.229 m long and 0.133 m high (3x the robot's boards). Lengths are
in metres, for the person's boards.
- `board_length_m`, `board_width_m`: the person's board length and height.
- `crossing_angle_deg`: the measured crossing angle (88.3).
- `align_height_above_seat_m`: how high above its seat B was held, lined up, before going down. Also as
  `align_height_over_board_width`, in board heights.
- `align_offset_m`, `max_offset_during_descent_m`: horizontal offsets while lining up and going down.
- `descent_s`: duration of the final descent. `last_5cm_s`: duration of its last 5 cm.
- `descent_profile`: the descent's shape.
  - `s`: normalised time.
  - `h_over_h0`: height above the seat as a fraction of the starting height.
- `b_tilt_at_seat_deg`: B's tilt from horizontal when seated (it stands upright: 87.8).
- `frames_events`, `fps`: frames of A upright, B lifted, aligned above, seated.
