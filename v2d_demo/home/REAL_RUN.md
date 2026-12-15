# Run sheet: the four skills on the real arm

Lid on the pot, plate into the rack, rice into the pot, cup pick-and-place. Everything is run from `v2d_demo/` in
a terminal. The details behind each step are in [`README.md`](README.md) ("The kitchen programs" and below).

None of the four has done its task on the real arm yet (the lid closed above its knob; the plate was lifted but
did not end up standing in the slot). Today's changes (one blended motion, the touch feeling, the marker page, the
colours in any light) were tested only in simulation and on a fake arm. Go slowly, watch, and keep a hand free for
**Ctrl-C**.

`PY` below is the LeRobot venv's Python, the one the launchers use:

```
cd ~/Documents/Code/so101-viz/v2d_demo
PY=~/Documents/Code/lerobot/.venv/bin/python
```

## 0. Before you start

- The arm clamped, folded at its rest pose, its power on a switch within reach. The webcam on its mount, not bumped
  since the calibration. The black cloth flat. A lamp on the webcam's side, no glare on the objects.
- Chrome open with the "robot webcam" tab (the programs open it if it is missing; allow the camera).
- Nothing on the table but the page and the objects of the skill you run. Keep other things of the objects'
  colours out of view.
- Optional, no arm needed (each about a minute; every line should say `PASS`):
  `$PY -m home.test_lid_real`, `$PY -m home.test_plate_real`, `$PY -m home.test_pour_real`, `$PY -m home.test_cup_real`.

## 1. The marker page (once)

1. `$PY -m home.marker --print` (the PDF is already in `results/marker_page.pdf`). Print it on A4 at **100 %
   ("actual size")**, not "fit to page". Matte paper if you have it.
2. Measure the ruler at the top of the page with a real ruler: it must be **100 mm** between the end ticks. Write
   down what you read (e.g. 99.5). A millimetre or two is fine; far off: print again at actual size.
3. Lay it flat, printed side up, all four edges taped. Put it **more than 36 cm from the robot's base**, where no
   object goes, near the middle of the webcam's picture, wholly in view with some table around it, no lamp
   reflection on it.
4. Check the webcam's calibration first: `./lid --dry`, then open `home_calib/lid_preview.jpg`. The arm drawn at rest
   must sit on the real arm, and the outlines on the pot and the lid. If not, fix that first (the camera
   calibration).
5. Register it: `$PY -m home.marker --register --ruler-mm 99.5` (your ruler's reading). It should report the square
   near 35 mm and print **no warnings**. Look at `home_calib/marker_seen.jpg`: the board found.
6. `$PY -m home.marker --check` reads the webcam only and prints what a program would get.

Register again if the page moves. At each program's start you may then read:
- nothing about the webcam: it has not moved;
- `the webcam moved (marker, ...): followed it`: fine, it uses the new position;
- `marker: ...; checking the webcam the old way`: the page was not seen well (covered, dark). Clear it;
- `the marker page moved, not the webcam`: put the page back, or register it again.

## 2. Set-up checks and dry runs (nothing moves)

```
./lid --check
./plate --check
./pour --into pot --rice --check
./cup --check
```

Every line should say `[ok]`. `--check` reads the servos without switching them on, and looks at the webcam. If the
USB port is missing it lists the ports there are: pass the follower's with `--port` (not the leader arm's).

Then a dry run for the skill you are about to do, every time the table changes. It looks and plans, and writes the
plan drawn on the webcam picture; nothing moves:

| Dry run | Picture | Check |
|---|---|---|
| `./lid --dry` | `home_calib/lid_preview.jpg` | outlines on the pot and the lid; the path |
| `./plate --dry` | `home_calib/plate_preview.jpg` | the outline on the plate; the rack's box on the rack; the slot over the empty gap |
| `./pour --into pot --rice --dry` | `home_calib/pour_preview.jpg` | the outlines on the cup and the pot; the red cross (where the lip pours from) over the pot |
| `./cup --to X,Y --dry` | `home_calib/cup_preview.jpg` | the outline on the cup; the destination where you want it |

If it says `no plan: ...`, do what it says (usually: move an object) and dry-run again.

## 3. The skills, one at a time

Each: `./<prog>` → it looks, plans and asks → type `yes`. It runs at half speed. The messages name each stage.

### Lid on the pot: `./lid` (add `--record` to film it)

- Set-up: the pot 16-21 cm from the base; the lid flat, right side up, 15-25 cm from the base, its edge 3 cm or
  more from the pot's handles.
- **approach, then feel for the lid:** it slows over the knob and stops where it touches. It prints `touched the lid
  +N mm from where planned`. A few mm is normal. Over 15 mm it backs off (`landed_on_knob`).
- **grasp the knob:** the jaws close on the knob. Ctrl-C if a jaw comes down on the dome away from the knob.
- **pause above the pot:** look from the side, level with the rim. `home_calib/lid_pause.jpg` shows where the lid
  should hover (green) over the pot (orange). Enter lowers it; or type `along,across` in mm (along: away from the
  robot +; across: to its left +), e.g. `-5,0`. Corrections add up. If it says `cannot put it there (... past its
  planning range ...)`, try a smaller correction: near a joint's limit even a few mm can be refused.
- **lower:** it feels for the rim and lets go there. Ctrl-C if the lid catches a handle.

### Plate into the rack: `./plate` (add `--record` to film it). The least proven skill

- Set-up: the white rack with its dividers pointing at the base; the slot in `rack.json`
  (`./plate --slot-cm X,Y` to change it, then `./plate --save-rack-outline` once it is right); the pink plate flat,
  well side up, about 30-35 cm from the base to the robot's right.
- **approach, then feel for the table:** the fixed jaw comes down in front of the plate's near edge and touches the
  table. Ctrl-C if it is coming down on the plate.
- **slide under the rim and pinch it:** one jaw under the rim, one on top. It prints `holding the rim (gripper at
  N %)`. If it says `closed on nothing`, it lets go and backs off by itself.
- **lifting it and standing it on edge / carry:** watch the plate in the jaws. Does it hang down or turn? (The
  simulation lets it sag 9-15°; the real sag is unknown.) Ctrl-C if it slides out or swings toward the rack.
- **pause above the slot:** look from the side, level with the rack: the rim should be over the middle of the gap
  between two dividers. `home_calib/plate_pause.jpg` is what the webcam saw. Enter, or `along,across` in mm (along
  the slot away from the robot +; across to its left +).
- **into the slot:** it feels for where the plate lands. Not deep enough: it backs up and tries half a slot to each
  side, then lets go where it went deepest. If it says `it landed on the dividers every time`, it holds the plate:
  take it out of the jaws, check the slot, `./plate --rest`.

### Rice into the pot: `./pour --into pot --rice`

- `--rice` takes the cup leaning 10-15° in the jaws and tips it to 104-110°, holding the peak 4 s. (Beads into a
  cup: plain `./pour`.)
- Where: the pot's centre 17.5-20.5 cm from the base, between 30° right of straight ahead and 5° left; the cup
  14-18 cm from the base, 38-50° round from the pot (either side), at least 11 cm from the pot's centre, and no more
  than 62° to the right. Otherwise the plan refuses and says where to put them.
- The cup: the first `--dry` writes `home_calib/pour_cup.json` with defaults (yellow, 4.6 cm across, 6.5 cm tall).
  For the owner's tapered yellow cup, set `"diameter": 0.046, "height": 0.055, "foot_diameter": 0.032,
  "wall": 0.0025` (README, "The owner's cup"); another cup: measure it, at most 6.0 cm across the rim. The pot is
  `pot.json`, as for the lid.
- First run with the cup **empty**, to see the motion. Then rice about a third full (about 30 ml), never more than
  half, over a towel. Do not shake it. Some rice may stay in a straight cup.
- **centre** (a tapered cup): the pad pushes the cup a few mm to centre it, as in `./cup`. Ctrl-C if it tips.
- **grasp the cup:** the jaws on its left and right sides, the hand leaning back, squeezing gently (a real thin cup
  may dent; the simulated one is rigid). Ctrl-C if a jaw comes down on the rim or the cup dents. In the simulation every failed grasp was the webcam seeing the cup 9-13 mm off: check the outline on the cup
  in the preview.
- **lift / carry:** the cup comes up and tilts its mouth toward the robot on the way. Ctrl-C if it tilts or slides
  in the jaws, or is about to touch the pot or its handles.
- **pause** (tilted 40°, nothing pours yet): the lip should be over the pot. It prints the gripper's load and
  temperature. Enter pours; or `along,across` in mm.
- **pour:** the cup tips well past level, holds, and comes back. Ctrl-C if the cup turns in the jaws (its tilt lags
  the gripper's) or rice lands outside the pot. A Ctrl-C here leaves the cup tilted: hold it upright before taking
  it out.
- **put it back / let go:** it sets the cup down where it stood. On the way back to rest, watch that the arm clears
  the pot (once in six simulated runs it nudged it 1 cm).

### Cup pick-and-place: `./cup --to X,Y`

- X,Y in cm in the robot's frame: x forward from the base, y to the robot's left (e.g. `--to 18,-6`; a value
  starting with a minus needs the `=` form, `--to=-5,20`). The cup is the yellow one in `pour_cup.json`. Keep it
  yellow: hot pink is taken for the pink plate, and teal (the rack) borders the pot's green.
- Where: the cup and X,Y 13-21 cm from the base, up to 90° to either side; X,Y not where the folded arm rests
  (14 cm or more straight ahead; 16.5 cm with some rest poses, and the plan says so), 3 cm or more from the cup,
  1.5 cm clear of anything. More than about 65° to the right the webcam does not see the cup. If the pot is in view
  (`pot.json`), the destination and the path keep clear of it.
- **centre:** the jaw's pad comes down beside the cup and pushes it slowly a few mm straight away from the robot
  (up to about 1.5 cm if the webcam saw it off), so that the grasp finds it centred. Ctrl-C if the cup tips or the
  pad rides up onto it. (`--no-center` skips the push; in the simulation the plain grasp lost 8 of 36 cups, the
  webcam having seen them 7-12 mm off, against none with the push.)
- **grasp the cup:** the hand rises, turns and comes down beside the cup; the jaws close on its wall at half its
  height. A tapered cup is squeezed gently, the jaws stopping short of shut. Watch the first grasp: the simulated cup
  was rigid, a real thin one may dent. Ctrl-C if it dents, or the jaws close near its bottom edge or on its rim.
  If it says `grasp_miss (no squeeze on the gripper ...)` while the cup was held, the grip reads lighter than
  expected: it lets go and goes back to rest. The run log keeps the gripper's load (README, the cup section).
- **lift, carry it over and set it down, let go, back to rest:** one smooth motion, stopping only to close and check
  the grip, to set down and to let go. Ctrl-C if it is about to hit something.
- Afterwards it says how far from X,Y the cup stands.

## 4. Stopping and recovering

- **Ctrl-C** at any moment (the prompts too) stops the arm where it is. The motors stay on and the jaws keep
  squeezing, so nothing drops.
- Take the object out of the jaws by hand (the gripper softens a few seconds after a stop). Hold a tilted cup upright
  first.
- `./<prog> --rest` (e.g. `./plate --rest`): slowly back to the rest pose, then the motors switch off. It refuses
  while the jaws still hold something. Ctrl-C stops it too.
- If `--rest` says the way back would dip toward the table, hold the arm, guide it to rest by hand, then switch the
  power off.
- A program that says `the arm is not at rest` wants `./<prog> --rest` first.
- The power switch is the last resort: the arm goes limp and falls, so hold it first.

## 5. What to keep

- `home_calib/runs/<time>_<prog>.json`: every run's log (what it saw, the plan, the touches, the grip readings,
  where it stopped and why).
- `home_calib/runs/<time>_<prog>/webcam.mp4`: the film, with `--record` (lid, plate).
- `home_calib/<prog>_preview.jpg` (the plan), `<prog>_preview_after.jpg` (the look after), `lid_pause.jpg`,
  `plate_pause.jpg`, `marker_seen.jpg`. They are overwritten by the next run: copy the ones that matter.
- A phone video from the side shows what the webcam cannot: heights, the grip, the landing.
