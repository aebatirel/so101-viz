## Lid off and on (`./lid`, not yet run on a real arm)

This is the pot-with-lid task from the V2D videos, put on the home kit. In episode 2 a person takes the lid off a
pot by its knob, sets it down beside the pot, then picks it up again and puts it back on. `skill_lid.json` has what
the arm copies, scaled by the pot's size (your pot's diameter over the video's 19 cm):
- the lid is set down 1.31 pot diameters from the pot's centre (13 cm for a 10 cm pot);
- the shape of the removal and replacement paths: up about 3 cm, sideways, down; and back;
- the hover just above the pot (13 mm for a 10 cm pot) and the slow last descent (10 mm/s at the default half
  speed).

`home/lid.py` does that with the SO-101 and the webcam:
1. It finds the pot with its lid by colour and fits their outline. The knob is the lid's centre.
2. It chooses where the lid goes down: on free table to the robot's left of the pot, else its right, else turned
   towards the robot. It plans the whole task and checks it before anything moves.
3. It grasps the knob across, the fixed jaw on the robot's side. It checks the jaw gap, lifts 1.5 cm, checks again.
4. It lifts the lid off along the video's path, sets it down beside the pot, lets go and goes back to rest.
5. It looks again: the pot should be open and the lid where it was put.
6. It picks the lid up again where the arm let go of it, carries it over the pot and stops just above it to ask.
7. It lowers the lid at the video's speed, lets go, goes back to rest and goes limp. It looks again and reports.

The lid goes back where the arm took it from, in the arm's own joint angles, so the camera's and the calibration's
errors are the same both ways and cancel. If the camera sees that the pot or the lid has moved in between, it goes by
where it sees them instead.

It has been run in simulation only (numbers below). Watch the first runs with a hand on the power switch.

**Set-up:**
- **Where the pot goes.** With its lid on, 15–20 cm from the base, from straight ahead to about 35° to the robot's
  right (the range tested). Your webcam sits behind the robot, so straight ahead the folded arm hides the pot from
  it: put it a few cm to one side and check the preview.
- **Room for the lid.** Leave free table on both sides of the pot (seen from the robot), out to about 1.3 pot
  diameters from its centre plus the lid's radius: about 18 cm for a 10 cm pot. The lid never goes down where the
  folded arm rests, nor where the webcam sees something else.
- **Colours.** The default is yellow for both, which none of your bowls, the tray, the plates or the rack use. Set
  your toys' colour with `./lid --colour NAME` (or `--colour LID,POT` when they differ). The names are the presets in
  `finder.COLOURS`: blue, green, red, orange, yellow, purple, magenta, teal. Red and orange overlap, so avoid red with
  the orange bowl in view. Keep other things of the lid's colour out of view. The knob should be the lid's colour or
  darker.
- **Handles.** The program treats the pot as round; pots with handles were not tested. Try `./lid --dry` first and
  turn the handles away from where the lid goes down.

**Measure once, in metres** (the first run writes both files with defaults to `home_calib/`; edit them):

| `lid.json` | |
|---|---|
| `diameter` | across the lid, at its edge |
| `thickness` | on the pot: the lid's top at its edge above the pot's rim |
| `rest_height` | lying on the table the right way up: the lid's top at its edge above the table |
| `knob_diameter` | across the knob |
| `knob_height` | the knob's top above the lid's top next to it |
| `dome` | the lid's top next to the knob above its top at the edge (0 for a flat lid) |
| `flange_diameter` | across the ring under the lid that goes inside the pot (optional, 0: 85 % of the diameter; only used to draw the lid) |

| `pot.json` | |
|---|---|
| `diameter` | across the rim, outside |
| `height` | the rim's top above the table |

**Run it** (from `v2d_demo/`, after the kit's calibration steps 1 and 3):

```
./lid --check            # set-up check: packages, files, USB port, servos (read only), webcam; nothing moves
./lid --colour yellow    # the lid's and the pot's colour ("red,blue" for lid and pot), saved; then a dry run
./lid --dry              # look and plan only: home_calib/lid_preview.jpg shows the pot, the lid's spot and the path
./lid --off              # only take the lid off and set it down beside the pot; then back to rest, motors off
./lid --on               # only put it back on
./lid                    # the whole task: off, set down, back on; asks yes first, at half speed
./lid --rest             # after a stop partway: slowly back to rest, then motors off (take the lid out first)
```

`./lid` runs `~/Documents/Code/lerobot/.venv/bin/python`; for another Python, `KIT_PY=/path/to/python ./lid`. The USB
port and the other options are those of `./plate` (`--port`, `--speed`, `--no-pause`; `python -m home.lid --help`).

During a run:
- **After each grasp.** It checks the jaw gap against the knob's diameter. On nothing, or on something wider, it
  opens and backs off. After the 1.5 cm lift it checks again: if the jaws closed further, the lid slipped out.
- **Between the two parts.** The arm goes back to rest and the webcam looks. `home_calib/lid_preview_aside.jpg`
  shows the open pot (green) and the lid (blue). If the lid is not where it was put down, or still on the pot, it
  stops there, at rest.
- **Just above the pot.** It stops and asks. Look from the side, level with the rim: the lid's flange should be right
  over the pot's opening, the gap even all round.
  - Press Enter to lower it.
  - Or type a correction in mm, `along,across`, e.g. `3,-2`. Along the line from the robot through the pot, away from
    the robot is +; across, to the robot's left is +. The arm moves there and asks again (at most 20 mm in all).
- **At the end.** It lets go, goes back to rest and goes limp. It looks again and says whether the lid is back on the
  pot and the spot beside it is empty.

Every run is logged to `home_calib/runs/<time>_lid.json`, with the pictures `lid_preview.jpg`,
`lid_preview_aside.jpg` and `lid_preview_after.jpg`.

`--off` leaves `home_calib/lid_state.json`: where the arm took the lid from and where it set it down. `--on` uses it
for the pot if the camera sees it within 1 cm of where it was, and for the lid if the camera sees it within 6 mm
across the jaws' line and 5 mm towards the fixed jaw (up to 18 mm the other way is fine: the grasp pushes it back).
Whichever has moved more is taken from the camera instead, corrected by how far the camera and the arm disagreed at
the pot when the lid came off. Without the file, `--on` finds the open pot and the lid by the camera alone. A
recalibration (a new `joint_map.json`) makes the file void.

**If you stop it.** Ctrl-C at any point (the prompts included) stops the arm where it is. The motors stay on and the
jaws keep squeezing the knob, so the lid does not drop. Then:
1. Hold the lid and pull it out of the jaws. The gripper softens a few seconds after a stop. If the hand is low over
   the pot, slide the pot out from under it too.
2. `./lid --rest`: the arm goes slowly back to the rest pose and the motors switch off. It refuses while the jaws
   still hold something.
3. If `--rest` says the way back would dip toward the table, hold the arm and guide it to rest by hand, then switch
   the power off.
4. If the lid was already set down beside the pot, `./lid --on` can put it back later.

The power switch is the last resort: everything goes limp and the arm falls, so hold it first.

`./lid` only starts with the arm folded at rest: low, with the upper arm leaning back on its stop. The kit's own test
(`auto.at_rest_pose`) only asks that the arm be low, which a hand held just above the pot also is; `./lid --rest`
uses the stricter test too, so it never switches the motors off there.

### First run on the real arm: checklist

From `v2d_demo/` on the Mac, in this order:

1. `git pull` (branch `claude/sharp-hawking-6an1uy`).
2. `./lid --check`. Every line should say `[ok]`. It reads the servos but does not switch them on. It needs the
   "robot webcam" tab open in Chrome, the arm folded at rest and the pot in view.
3. Optional, no arm needed, about two minutes: `~/Documents/Code/lerobot/.venv/bin/python -m home.test_lid_real`.
   It runs the whole program on a fake arm and webcam with your calibration from 2026-12-08. All 14 lines should say
   `PASS`.
4. `./lid --colour NAME` with your toys' colour. Measure the lid and the pot with a ruler into
   `home_calib/lid.json` and `pot.json` (see the tables above).
5. Put the pot with its lid on as in the set-up. `./lid --dry`, then open `home_calib/lid_preview.jpg` and check:
   - the green outline sits on the pot with its lid;
   - the cyan circle (where the lid goes down) is on free table;
   - the magenta lines are the hand's paths.
   A warning that the band above the rim does not look lid-coloured is harmless when the lid is on (a shadow does
   it); if the lid is off, use `--on`.
6. Start with half the task: `./lid --off`, then type `yes`. Keep one hand free for Ctrl-C. Watch for:
   - **approach the knob:** the open jaws come straight down across the knob, the fixed jaw (the one that does not
     move) on the robot's side, and stop with the fingertips about 4 mm above the lid. Ctrl-C if a fingertip comes
     down on the knob's top or presses on the lid.
   - **grasp the knob:** the jaws close and the fixed jaw slides 8 mm in to the knob. The lid may shift a mm or two on
     the pot.
   - **lifting a little / lifting it off:** the lid comes up level, moves sideways and goes down beside the pot.
     Ctrl-C if it tilts or swings in the jaws, or if its flange catches the pot's rim (the pot would tip or slide).
   - **let go:** the jaw eases off the knob, the hand steps back, rises and opens. The lid should stay flat where it
     was put down.
   Then check `home_calib/lid_preview_aside.jpg`.
7. `./lid --on`, then `yes`. It should say "the pot as the arm left it, the lid as the arm left it". If it says "the
   lid moved ... as seen" although nobody touched it, it is going by the camera, which misread the lid's place in
   the one failed simulation: be ready to correct at the pause, or Ctrl-C and put the lid back by hand. At the pause
   above the pot, look from the side. In simulation no correction was needed; on the real arm, gear backlash and sag
   (which the simulation does not model) may leave the lid a few mm off. If it is off, type a correction, look
   again, then press Enter. Ctrl-C if the lid lands on the rim and tilts, or if the pot slides.
8. Then the whole task: `./lid` (off, set down, back on, with the pause).
9. Keep `home_calib/runs/<time>_lid.json` and the three preview pictures; they show what happened.

If the grasp check says the jaws "stopped wide" or "closed further than the knob is wide" while the knob is clearly
held, the gripper's gap reading is off for this knob: the log has `gap_mm` against `knob_mm`. Send the log rather
than changing the numbers.

**What was tested** (simulation: the home kit's simulated rig with the fitted model of your servos, a webcam with
calibration errors, the lid task's scenes from `sim/lid.py`: pots 8.4–10.8 cm across and 3.5–5 cm tall, lids of
50–140 g, knobs 18–26 mm across and 15–22 mm tall, all one colour; `python -m home.lid_sim`):

| | Seeds | Lid back on | Failures |
|---|---|---|---|
| Development, the whole task | 9000–9019 | 20/20 | |
| Development, `--off` then `--on` | 9000–9019 | 20/20 | |
| Development, `--off`, then `--on` by the camera alone | 9000–9019 | 20/20 | |
| Scored once, untuned, the whole task | 29000–29099 | **99/100** | 1 lid came down on the rim, tilted (29018: the camera misread where the lid lay beside the pot by 7 mm, and the program trusted it over the arm's record) |

The real-arm path (servo bus, webcam tab, prompts, Ctrl-C, `--rest`, `--off`/`--on`, a blue pot with a yellow lid)
was run end to end on a fake arm and webcam with your 2026-12-08 calibration: `python -m home.test_lid_real`, 14/14
scenarios. That checks the program's plumbing, not the servos, the grip or the colours.

Details and logs: `results/lid_home/`. The same task with the depth camera in the full simulation
(`programs/v2/lid.py`) put the lid back 98/100 on fresh seeds.

Known limits:
- The simulated webcam is never behind the robot as yours is, and the simulation has no gear backlash. The pause
  above the pot is where to correct what that leaves.
- Near the base the arm cannot hold the gripper straight down as high as the video lifts the lid. There the path's
  rise is scaled down (to as little as a fifth), always keeping the lid's flange 5 mm over the rim.
- Only round pots and lids with a knob on top were tested: no handles, no loop handle, no domed lid (`dome` is
  measured but untested), no lid with an outer lip instead of a flange.
- Whether the lid is on the pot is judged by the colour of a thin band above the rim. Shadows (the arm's) fool it, so
  it only words messages; the grasp check catches a lid that is not there.
- The last look tells a lid from no lid, not a seated lid from one resting tilted on the rim (it said "back on the
  pot" for the failed fresh run). Look at the pot yourself.
- In the fresh run, the camera's reading of where the lid lay beside the pot was off by up to 7 mm. When it reads
  more than 6 mm across, the program goes by the camera instead of the arm's record; that caused the one failure.
- The colour must be one of the presets; a new one needs an entry in `finder.COLOURS`.
