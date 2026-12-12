# Home kit: your SO-101 and a webcam pick up an object and put it where you click

This folder turns a LeRobot SO-101 follower arm and one ordinary USB webcam into a pick-and-place setup. The
webcam finds a coloured object on the table, the arm picks it up and sets it down where you click, and the
camera checks where it landed. It needs no depth camera, no training data and no GPU: about 15 minutes of
one-time calibration, then each pick and place takes about half a minute.

It uses the same pieces as the simulation in `../sim`: the SO-101 MuJoCo model for kinematics, and the carry
motion learned from the human video demo (`../demo_ep11.json`). It adds four things you need at home:

| Piece | What it does | File |
|---|---|---|
| Joint map | matches LeRobot's joint readings (degrees, gripper 0-100) to the model's joint angles | `procedures.py`, `rig.py` |
| Webcam calibration | places the webcam in the robot's frame from 6-10 fingertip touches on paper dots | `procedures.py` |
| Detection | finds the object by colour and fits an upright cylinder or box of its measured height to it | `vision.py` |
| Plan and run | plans a vertical grasp, the learned carry and a set-down, checks it, then streams it to the arm at 30 Hz | `planner.py`, `executor.py` |

**Status: tested only in simulation.** Nobody has run it on a real arm yet. The simulation randomises everything we
could think of (see [What was tested](#what-was-tested)), and the hardware code path has been run against LeRobot
0.7.0's own `SO101Follower` class with a simulated serial bus. A real arm will still surprise it: servo backlash,
sagging under load, lighting and lens distortion are modelled roughly or not at all. Start slowly (see
[Safety](#safety)).

## What you need

- **An SO-101 follower arm** that already works with LeRobot and has been calibrated with `lerobot-calibrate`. You
  need its port (from `lerobot-find-port`) and the `--robot.id` you calibrated it with.
- **The arm clamped to the table**, with the clamps from its kit or two C-clamps. Its base must not shift, because
  everything is measured relative to it.
- **A computer** with Python 3.12 and two free USB ports, one for the arm and one for the webcam.
- **A USB webcam**, 720p or 1080p; a basic one is fine. If it has autofocus, fix its focus (see
  [Webcam focus](#webcam-focus)).
- **A mount that holds the webcam still**, 35-60 cm above the table and 35-60 cm from the work area, from the front
  or side, looking down at it. The work area is 10-30 cm in front of the robot, left to right; the webcam must see
  all of it and the arm. A webcam with a narrow view (about 55° diagonal, common on basic models) needs to be
  further: 55-80 cm away and 45-70 cm up. A desk clamp with an arm, a gooseneck holder or a shelf is steadier than a light tripod. A tripod must be tall enough (most tabletop
  ones are not) and its legs must stay out of the arm's reach, more than 50 cm from the base. Don't bump the mount
  after step 3.
- **A plain, matte surface** under the work area, about 60 × 40 cm: black or dark grey poster board, foam board, or a
  thin cloth taped flat. No wrinkles, gloss or pattern. Keep it thin (under 2 mm), or stand the robot on it too, so
  that the objects stand at the same level as the robot's base. It must not be the colour of your objects.
- **Even light**: room light or a desk lamp, without strong shadows, glare on the objects, or sunlight moving across
  the table.
- **8 small flat markers**, such as round stickers or punched paper dots about 1 cm across, in a colour that stands
  out from the surface (white on black) and is not your objects' colour. Remove them after step 3 if you like.
- **Objects:** see [Choosing objects](#choosing-objects). You also need a ruler or calipers to measure them.
- **A way to cut power:** plug the arm's power supply into a switched power strip within reach. The arm goes limp
  when the power goes, so keep your hands clear of it.
- Optional but recommended: **a printed checkerboard** (OpenCV's 9x6 pattern) taped flat to stiff board, for step 2.

### Choosing objects

The webcam finds the object by its colour, and the gripper closes on its sides from above. So the object should be:
- **Narrow.** The side the gripper closes on must be under 5.4 cm; under 4.5 cm works best. In the simulated trials,
  65 of 66 objects under 4.5 cm succeeded, and 28 of 31 at 4.5-5.4 cm. Ordinary drinking or party cups (7-9 cm
  across) are too wide and are refused.
- **Straight-sided and upright:** a cylinder or a box, 4.5-8 cm tall. Tapered cups were not tested; if you use one,
  pick one with little taper.
- **Rigid and not too light:** 20-80 g was tested; stay under 100 g. The gripper squeezes to 1.5 cm narrower than
  the object, so a thin plastic cup would crush, and a very light object tips over when a jaw brushes it. Fill a cup
  with rice, sand or modelling clay.
- **Not slippery:** smooth plastic slips in the printed jaws, above all on wide objects (see
  [What was tested](#what-was-tested)). Paper, wood, matte paint, or a band of grip tape hold better.
- **One strong, matte colour:** red, orange, yellow, bright green or bright blue. Not white, grey, black or brown, and
  not a colour that also appears on the arm, its cables, the clamps, the camera mount or the markers: the kit takes
  the largest patch of the taught colour within reach. Give each object its own colour.

If you have a 3D printer, **[`printables/`](printables/)** has three cups, a peg and a block sized for the gripper,
with print settings and the step-4 command for each. Otherwise, good choices are painted wooden toy blocks and
cylinders, wooden dowel offcuts painted with matte acrylic, the smallest cups of a stacking-cup set, and pill
bottles or film canisters wrapped in coloured tape.

### Webcam focus

Step 3 measures the webcam's focal length, and an autofocus that refocuses (for example when the arm comes into
view) changes it. A fixed-focus webcam needs nothing. Otherwise turn autofocus off and set the focus by hand on the
table, before step 2 or 3, each time you plug the webcam in. On Linux, list the controls:

```bash
v4l2-ctl -d /dev/video0 --list-ctrls
```

Then switch autofocus off (older systems call the control `focus_auto`) and try focus values until the table looks
sharp in step 4's live view:

```bash
v4l2-ctl -d /dev/video0 -c focus_automatic_continuous=0 -c focus_absolute=30
```

On Windows or macOS, use the webcam maker's app. If the focus changed after step 3, repeat step 3. Locking the
exposure and white balance the same way also helps, but is less important.

## Install

Use Python 3.12 or newer, in the same environment as your LeRobot (or a fresh one):

```bash
pip install "lerobot[feetech]" mujoco robot_descriptions scipy trimesh
```

LeRobot installs a build of OpenCV that cannot open windows, and the steps need windows for clicking. Swap it:

```bash
pip uninstall -y opencv-python-headless opencv-python
```

```bash
pip install "opencv-python>=4.9,<4.14"
```

Get this repository and work from the `v2d_demo` folder. The kit is on the branch `claude/sharp-hawking-6an1uy`;
`main` does not have it yet:

```bash
git clone -b claude/sharp-hawking-6an1uy https://github.com/aebatirel/so101-viz.git
```

```bash
cd so101-viz/v2d_demo
```

The first run downloads the SO-101 model files from GitHub (via `robot_descriptions`), so be online for it.

Checked on 2026-12-08 with a fresh install as above: Python 3.13, LeRobot 0.7.0 (the newest release), MuJoCo 4.1.0,
OpenCV 4.13. `test_lerobot` passed 3/3.

**Your calibration file.** The kit connects through LeRobot with your `--robot-id`. LeRobot 0.7 reads the
calibration from `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<robot-id>.json`. Check it is there:

```bash
ls ~/.cache/huggingface/lerobot/calibration/robots/
```

- If your file is under `so101_follower/` instead, it was made by an older LeRobot. Copy it into `so_follower/`
  under the same name, or run `lerobot-calibrate` again with LeRobot 0.7.
- If LeRobot finds no file, the first step that connects starts LeRobot's own calibration. It switches the motors
  off and asks you to move the joints. That is safe, but unexpected; stop with Ctrl-C and sort out the file first.

**The servo SDK for `./bowl` and `./plate`.** Those two drive the servos directly (`--backend raw`, `rawarm.py`)
through Feetech's `scservo_sdk`. LeRobot 0.7's `feetech` extra no longer installs it (it uses `rustypot`). If
`./plate --check` reports `scservo_sdk` missing, install it into the same venv:

```bash
pip install feetech-servo-sdk
```

## Try it in simulation first (5 minutes, no robot)

Every step takes `--sim SEED`. It then runs on a simulated arm, table and webcam, and a scripted "person" does the
hand steps. Images are saved instead of shown. Run the five steps once like this to see what each one asks and
prints:

```bash
python -m home.step1_joints --sim 7 --calib-dir sim_calib
```

```bash
python -m home.step3_camera --sim 7 --calib-dir sim_calib
```

```bash
python -m home.step4_detect --sim 7 --calib-dir sim_calib
```

```bash
python -m home.step5_pick_place --sim 7 --calib-dir sim_calib --execute
```

Then check that the kit works with *your* installed LeRobot. This runs the whole flow through LeRobot's
`SO101Follower` (its unit conversions and safety clip) on top of a simulated arm. It should end with
`3/3 succeeded`:

```bash
python -m home.test_lerobot
```

On a headless machine, add `MUJOCO_GL=egl` in front of the simulated commands.

## The five steps on your robot

All files go to `home_calib/` (change it with `--calib-dir`). Replace the port, camera index and robot id with
yours. Steps 1 and 3 make the arm go limp: support it with your hand when the step starts.

### Step 1: joint map (2 minutes, arm limp)

```bash
python -m home.step1_joints --port /dev/ttyACM0 --robot-id my_awesome_follower_arm
```

You hold the arm in LeRobot's calibration pose (the "L" pose from `lerobot-calibrate`), move each joint by about 30-40°
in the direction it names, and open and close the gripper. This tells the kit which way each joint turns and where
its zero is. Afterwards it shows the fingertip position live. Touch the table with the tip of the fixed jaw:
**z should read about 0 cm** (within about 1 cm; step 3 refines it).

### Step 2: lens (optional, 3 minutes)

```bash
python -m home.step2_lens --camera 0 --board 9x6 --square-mm 25
```

Hold the checkerboard in front of the webcam: tilted, near and far, in every corner of the image. Frames are
captured automatically. A reprojection error below 0.5 px is good. Without this step, step 3 estimates the focal
length from the markers instead (see the results below for what that costs).

### Step 3: where the webcam is (5 minutes, arm limp)

Stick 8 markers on the table, spread over the area 10-30 cm in front of the robot, left to right. Then:

```bash
python -m home.step3_camera --port /dev/ttyACM0 --camera 0 --markers 8
```

Touch the centre of each marker with the tip of the fixed jaw, pressing Enter at each one. Then fold the arm out of
the way and click the markers **in the same order** in the webcam image. It prints the camera's accuracy, measured
by leaving out each marker in turn: **below 5 mm is good**. Look at `home_calib/camera_check.jpg`: the green
crosses should sit on your red clicks, and the white arcs (every 5 cm from the base) should look plausible. If the
webcam or the robot moves later, repeat this step.

### Step 4: teach the object (1 minute)

Measure the object's height (and width) with a ruler, put it on the table within reach, and run:

```bash
python -m home.step4_detect --camera 0 --shape cylinder --height-cm 6.5 --width-cm 4
```

For a box use `--shape box --height-cm 5 --width-cm 3 --length-cm 4`. Click once on the object to teach its colour.
A live view follows: move the object around and check that the green outline hugs it and the printed position
changes sensibly (x is forward from the robot, y is to its left). Press q to quit.

### Step 5: pick and place

Put the arm in its rest pose and the object 14-25 cm from the base (the range tested in simulation). First a dry run, in which **nothing
moves**:

```bash
python -m home.step5_pick_place --port /dev/ttyACM0 --camera 0
```

Click where the object should go. The planned motion is drawn on the webcam image (`home_calib/plan_preview.jpg`):
- ghosts of the arm at the start (grey), the grasp (green), the lift (orange) and the set-down (blue)
- the hand's path (cyan)
- the target (magenta)

**The grey ghost must sit on the real arm.** If it doesn't, redo step 3 (or steps 1 and 3). If the plan is refused,
the message says why (out of reach, too wide, the gripper would hit something).

When the preview looks right, run it for real:

```bash
python -m home.step5_pick_place --port /dev/ttyACM0 --camera 0 --execute
```

You can give the target as robot coordinates in cm instead of clicking, e.g. `--place-cm 20,-12`. Afterwards the
camera looks again and prints how far from the target the object ended up. A log of each run goes to
`home_calib/runs/`.

## Safety

- Keep the dry run habit: run step 5 without `--execute` first and look at the preview every time you change
  something.
- Keep your hand near the power switch or the USB cable. **Ctrl-C** stops the arm where it is. It is then asked
  whether to move slowly back to the start pose.
- The arm runs at half the planned speed by default (`--speed 0.5`). Raise it only after a few clean runs.
- Every command goes through LeRobot's `max_relative_target` (8 degrees per command), so a wrong value can't
  make a joint jump. The kit also stops the run if any joint lags its plan by more than 15 degrees, for example
  when something blocks the arm.
- If the gripper lands on the object instead of around it, the arm stops, opens and backs off. The same happens if
  the object is not between the jaws after closing.
- Keep the workspace clear of anything other than the object, and keep fingers out of the jaws.
- In steps 1 and 3 the motors are switched off: hold the arm so it doesn't fall.

## What was tested

Everything was tested in simulation (MuJoCo, the official SO-101 model with servo models), with a new random scene
for every trial:
- **Object:** cylinder or box, 4.5-8 cm tall, 2.5-7 cm sides, 20-80 g, placed 14-25 cm from the base within ±55°,
  with a random target. Its friction was drawn from 0.6-1.0, but that only acted against the table. At the jaws, the
  pads' 1.0 acted in every trial, because MuJoCo uses the larger of two coefficients. Lower friction at the jaws was
  tested separately (see below).
- **Webcam:** a random position 35-60 cm away and 32-60 cm up, from the front or either side, with a 42-58° field
  of view and sensor noise. A separate run tested a basic narrow webcam (see below).
- **Arm:** hidden joint-map errors of about ±4° per joint, random joint directions and gripper direction, encoder
  quantisation, and LeRobot-style clipping.
- **The scripted person:** holds the calibration pose within ±2°, touches markers within 1.2 mm and clicks within 1
  pixel.

Scoring uses the simulator's true object pose, which the kit itself never sees.

Final run: 100 random scenes, done twice, once with the focal length estimated in step 3 and once as if step 2 had
measured the lens. Code: so101-viz 53fc3eb. Data: `../results/home_sim/`.

| | Without step 2 (focal length estimated) | With step 2 (lens known) |
|---|---|---|
| Picked up and set down within 2 cm of the target, upright | **93 / 100** (95% CI 86-97%) | **94 / 100** (88-97%) |
| Refused: cylinder wider than the gripper allows | 3 | 3 |
| Knocked over or dropped | 3 (two 5.0-5.2 cm cylinders slipped while carried; one tall box clipped on the way down) | 2 (the two cylinders) |
| Set down upright but 25 mm off | 1 | 1 |
| Where the object ended up (successes): median / 90% / worst | 4.6 / 8.9 / 11.6 mm | 4.4 / 8.6 / 11.3 mm |
| Object position seen by the webcam, error: median / 90% | 1.9 / 3.6 mm | 1.7 / 3.4 mm |
| Camera calibration (step 3), leave-one-out: median / 90% | 3.0 / 4.6 mm | 2.6 / 4.2 mm |
| Joint zeros after step 3: median / 90% error | 0.5° / 2.3° | 0.6° / 2.3° |
| Planning time / motion time at half speed | 1.0 s / 31 s | 1.0 s / 31 s |

Object size matters more than anything else. In the final run:
- objects whose gripped side was under 4.5 cm: 65 of 66 succeeded without step 2 and 66 of 66 with it;
- objects whose gripped side was 4.5-5.4 cm: 28 of 31 in both runs;
- wider cylinders: refused (3 of 3).

Step 2 made little difference here, but the simulated webcam has no lens distortion and a real one does, so do it
if you can.

The kit was improved using these trials. An earlier version on the same 100 scenes also scored 93/100 and 94/100,
with different failures. Changes since:
- step 3 now also fits the wrist's zero, which the table touches alone could not see;
- the planner keeps 3.5° away from every joint limit;
- objects that are too wide are refused instead of attempted;
- a box that turns in the jaws still counts as held.

Fixed by these changes:
- in both runs: a cylinder knocked over by a jaw 15 mm off target (wrong wrist zero), and a box let go after it
  turned in the jaws;
- one run only: a tall box knocked over, two set down just over 2 cm off, and a stop while backing off.

Newly failing:
- a 5.0 cm cylinder dropped while carried (both runs);
- a tall box clipped on the way down (without step 2).

Two 5.4-5.5 cm cylinders that the earlier version happened to carry are now refused, together with the 5.6 cm one it
dropped.

The LeRobot check (`test_lerobot.py`) runs the same flow through LeRobot 0.7.0's `SO101Follower` with a fake serial
bus and off-centre calibration ranges. It confirmed:
- the motor names and units;
- the degree conversion (reads agree with the simulated arm within 0.05°);
- the 8° clip.

**Friction at the jaws.** In the runs above the jaw pads' friction of 1.0 acted at every grasp. Three more runs on
the same 100 scenes (focal length estimated) set it properly:
- random objects at 0.6-1.0: **93 / 100**, the same as above;
- random objects at 0.15-0.4, like smooth printed plastic on the printed jaws: **77 / 100**. Objects under 4.5 cm
  scored 60 / 66; objects of 4.5-5.4 cm scored 17 / 32, most of them slipping or swinging in the jaws and falling
  over at the target;
- the [printable set](printables/) at 0.15-0.4: **99 / 100**.

So slippery objects are a real risk, above all wide ones. Wrap grip tape around a slippery object or the jaws if
things slip. Data: `../results/home_sim/friction_summary.json`.

A basic narrow webcam (30° vertical field of view, about 55° diagonal at 16:9) placed 55-80 cm away and 45-70 cm up,
on the same 100 scenes without step 2, scored **94 / 100**: placement median 4.0 mm (90%: 8.0 mm), object seen within
1.7 mm (median). Data: `../results/home_sim/narrow_*`.

In 5 of 5 full runs through LeRobot's follower (seeds 500-504), the object was set down 3-11 mm from the target.

**Not tested, because it needs the real arm:**
- how closely the real servos follow (backlash, sag under load, the gripper's grip on slippery objects);
- your lighting and table colour;
- your webcam's lens distortion (the simulated webcam has none; step 2 measures it);
- whether your LeRobot calibration's "L" pose matches the model's zero closely enough for step 1. Step 3 corrects
  the shoulder, elbow and wrist zeros by up to a few degrees.

## When something goes wrong

| Symptom | Likely cause and fix |
|---|---|
| `OpenCV cannot open windows` | the headless OpenCV from LeRobot; see [Install](#install) |
| step 1: z far from 0 when touching the table | the calibration pose was not held well, or a joint was moved the wrong way; redo step 1 |
| step 3: leave-one-out error above 5 mm | a marker was clicked out of order or touched off-centre; markers bunched together; do step 2 |
| step 3: a zero moved by more than 6° | step 1 was off, or the robot is not on the same table as the markers |
| step 4: "object not found", or the outline is too small | pale or table-coloured object, or shadows; use a brighter object, even light, teach again |
| step 5: grey ghost not on the arm | the webcam or robot moved since step 3, or step 1 is off; redo step 3 |
| step 5: "unreachable" | the object or target is too close to the base or too far (14-25 cm was tested), or the side the gripper closes on is wider than 5.4 cm |
| the gripper misses by about 1 cm | detection or calibration error; check the live view in step 4 against a ruler |
| `STOPPED: ... lags its plan` | something blocked the arm, or the speed is too high for your servos; use `--speed 0.3` |

## Files

| File | Role |
|---|---|
| `step1_joints.py` ... `step5_pick_place.py` | the steps above |
| `cli.py` | shared flags, the real or simulated rig |
| `rig.py` | arm model, joint map, LeRobot arm, webcam, keyboard and mouse |
| `procedures.py` | joint map, marker touches, zero refinement, camera fit, teaching the object |
| `vision.py` | camera model, colour mask, object detection |
| `planner.py` | grasp choice, path, carry, checks |
| `executor.py` | 30 Hz streaming with lag checks, grasp check |
| `preview.py` | plan drawn on the webcam image |
| `simrig.py` | the simulated rig: arm, webcam, scripted person (used by `--sim` and the tests); `servo='fitted'` (`test_in_sim --servo fitted`) gives it the owner's real arm's lag and wiggle (`results/servo_fit/`) |
| `test_in_sim.py` | randomised trials: `python -m home.test_in_sim --trials 20 --lens estimated` |
| `test_lerobot.py` | the same flow through your installed LeRobot |
| `auto.py` | the owner's bowl mover, one command, no clicks (`v2d_demo/bowl`); see below |
| `plate.py`, `plateplan.py`, `plate_sim.py` | plate into a dish rack (`v2d_demo/plate`): seeing and running, the plan and its checks, the simulated trials; see the last section |
| `mug.py`, `mugplan.py`, `mug_sim.py`, `test_mug_real.py` | a mug into the basket, handle forward (`v2d_demo/mug`): seeing and running, the plan and its checks, the simulated trials, the fake-arm test; see the last section |
| `lid.py`, `lidplan.py`, `lid_sim.py`, `test_lid_real.py` | a lid off a pot and back on (`v2d_demo/lid`): seeing and running, the plan and its checks, the simulated trials, the fake-arm test; see the last section |
| `pour.py`, `pourplan.py`, `pour_sim.py`, `test_pour_real.py` | pour beads into another cup (`v2d_demo/pour`): seeing and running, the plan and its checks, the simulated trials, the fake-arm test; see the last section |
| `kitrun.py`, `mockarm.py` | what every one-command program shares (options, set-up check, stopping); a fake servo bus and webcam tab for testing them |
| `finder.py`, `rimgrasp.py` | bowl and tray by colour and shape; rim grasp, carry and set-down plan |
| `rawarm.py` | the servos driven directly over the bus (`--backend raw`), with speed and acceleration caps |
| `browsercam.py`, `camtrack.py` | webcam through a browser tab; following a nudged camera |
| `selfcal.py`, `calib_from_poses.py`, `video_overlay.py` | calibration checks from recorded runs; the arm model drawn over the film |
| `replay_real.py`, `fit_servo.py`, `wiggle_metric.py`, `wiggle_eval.py` | the recorded runs replayed on the simulated arm; the fitted servo model (`results/servo_fit/`) |

## The bowl mover (the owner's additions, run on the real arm on 2026-12-08)

The owner extended the kit into a one-command bowl mover: `./bowl` from `v2d_demo/`.
- It finds a blue, orange or purple bowl and the green tray with the webcam.
- It plans a rim grasp and a carry, shows the plan, and asks for `yes`.
- It moves the bowl into the tray or out of it, and can film the run.

Details are in the docstring of `auto.py`. The runs and what was learned are in
`results/owner_arm_2026-12-08/README.md`.

What changed in the shared files:
- `executor.py`: the stall check now compares each joint with where the path was over the last 0.35 s, not with the
  instant target. At speed 0.8 the servos trail the stream by about 0.25 s, which is not a stall. This is the fix after
  run 230038.

`bowl` starts the owner's LeRobot venv (`~/Documents/Code/lerobot/.venv`). Edit `PY=` there for another machine.

## Plate into a dish rack (`./plate`, not yet run on a real arm)

This is the dish-rack task from the V2D videos, put on the home kit. A person puts a dish into a rack in episodes 27
and 12 (episode 13 as a check). `extract_rack.py` turns their tracked hand and dish into `skill_rack.json`:
- the dish is turned up during the carry, starting right after the lift and finished before the final descent;
- it crosses into the rack about half a dish height above the rack's top;
- the last descent is slow, and the hand waits about half a second before letting go.

`home/plate.py` does that with the SO-101 and the webcam:
1. It finds the plate by colour and fits its outline.
2. It fits the rack's turn: the camera turns `rack.json` about the pan axis to match the rack's colour, up to 8°.
3. It picks the plate up by the brim, holding the fixed jaw inside the well and the moving jaw outside the rim.
4. It stands the plate up while lifting, carries it over the rack, lowers it into the slot, lets go and backs out.

It has been run in simulation only (numbers below). Watch the first runs with a hand on the power switch.

**Set-up** (the SO-101 has 5 joints, so it can only stand a plate up facing its base):
- **Rack direction.** Turn the rack so that its row of slots points at the robot's base, within about 5°. The camera
  corrects small turns; a row across the robot's view cannot be done.
- **Which slot.** Use the farthest free slot. The slots nearer the robot must be empty. Plates already standing in
  the rack should lean away from the robot.
- **Where the plate goes.** Lay it flat on the table, well side up, 15–25 cm from the base, beside the rack (not
  under it). It should be fully in the webcam's view and not touching anything.
- **Colours.** The defaults are the magenta plate and the teal rack from your photo. Other colours from
  `finder.COLOURS` can be set in `plate.json` (`colour`) and `rack.json` (`colour`). Keep other things of those
  colours out of view.

**Measure once, in metres** (the first run writes both files with defaults to `home_calib/`; edit them):

| `plate.json` | |
|---|---|
| `diameter` | across the rim |
| `height` | lying flat: the rim's top above the table |
| `foot_diameter` | the ring it stands on |
| `brim` | the flat ring at the edge, from the rim's outer edge to where the well starts |
| `hook` | how far below the brim's top the fixed jaw goes into the well (2–3 mm) |

| `rack.json` | |
|---|---|
| `slot_x`, `slot_y` | the middle of the slot to use, at the rack's floor, from the pan axis (`./plate --slot-cm 27,5` writes it) |
| `floor` | top of the rack's floor where the plate's edge stands |
| `fin_top` | top of the dividers between slots |
| `wall_top` | highest part of the rack itself |
| `top` | highest thing in the rack, plates already standing in it included |
| `slot_gap` | clear space between the slot's two dividers, along the row |
| `near`, `far` | distances from the pan axis to the rack's near and far ends, along the row |
| `width` | across the row |

**Run it** (from `v2d_demo/`, after the kit's calibration steps 1 and 3):

```
./plate --check          # set-up check: packages, files, USB port, servos (read only), webcam; nothing moves
./plate --slot-cm 27,5   # the slot's middle, x,y in cm from the pan axis (x forward, y to the robot's left);
                         # saved in rack.json, then a dry run with it; nothing moves
./plate --dry            # look and plan only: home_calib/plate_preview.jpg shows the plate, the rack and the path
./plate                  # look, plan, ask yes, do it at half speed
./plate --rest           # after a stop partway: slowly back to rest, then motors off (take the plate out first)
```

`./plate` runs `~/Documents/Code/lerobot/.venv/bin/python`; for another Python, `PLATE_PY=/path/to/python ./plate`.
The USB port defaults to the follower's port from the bowl runs (`/dev/tty.usbmodem5B3E0890521`); if `--check` says
it is missing, it lists the `/dev/tty.usbmodem*` ports there are: pass the follower's with `--port` (not the
leader arm's).

During a run:
- **After the grasp.** It checks the jaw gap: on nothing, or on the edge only, it opens and backs off. It checks
  again once the plate is turned up.
- **Above the slot.** It stops and asks. Look from the side: the plate should hang over the middle of the gap between
  two dividers.
  - Press Enter to put it in.
  - Or type a correction in mm, `along,across`, e.g. `4,-2`. Along the row away from the robot is +; across, to the
    robot's left is +. The arm moves there and asks again.
- **At the end.** It lets go, backs out, returns to rest and goes limp. It then looks again and reports whether the
  plate left the table and whether the slot now shows plate colour.

Every run is logged to `home_calib/runs/<time>_plate.json`.

**If you stop it.** Ctrl-C at any point (the prompts included) stops the arm where it is. The motors stay on and the
jaws keep squeezing what they hold, so a plate does not drop. Then:
1. Hold the plate and pull it out of the jaws. The gripper softens a few seconds after a stop.
2. `./plate --rest`: the arm goes slowly back to the rest pose and the motors switch off. It refuses while the jaws
   still hold something. It takes the arm to be at rest already only when it is folded on its stops, with the upper
   arm leaning back. Before this was fixed, a hand stopped low at the table also counted as "at rest", and `--rest`
   switched the motors off there. That affected `./bowl --rest` too; pull the branch before using it again.
3. If `--rest` says the way back would dip toward the table, hold the arm and guide it to rest by hand, then switch
   the power off.

The power switch is the last resort: everything goes limp and the arm falls, so hold it first.

### First run on the real arm: checklist

From `v2d_demo/` on the Mac, in this order:

1. `git pull` (branch `claude/sharp-hawking-6an1uy`).
2. `./plate --check`. Every line should say `[ok]`. It reads the servos but does not switch them on. It needs the
   "robot webcam" tab open in Chrome and the arm folded at rest.
3. Optional, no arm needed, about a minute: `~/Documents/Code/lerobot/.venv/bin/python -m home.test_plate_real`.
   It runs the whole program on a fake arm and webcam with your calibration from 2026-12-08. All 10 lines should
   say `PASS`.
4. Measure the plate and the rack with a ruler into `home_calib/plate.json` and `rack.json` (see the tables above).
   The first `--dry` or `--slot-cm` writes them with defaults.
5. `./plate --slot-cm X,Y` with the free slot's middle. Open `home_calib/plate_preview.jpg` and check:
   - the green outline sits on the plate;
   - the cyan box sits on the rack;
   - the yellow band is over the empty slot;
   - the magenta line is the hand's path.
   If it warns that the rack does not match, or the yellow band is off the slot, measure `X,Y` again.
6. `./plate --dry` after any change to the table. Nothing moves.
7. `./plate`, then type `yes`. Keep one hand free for Ctrl-C. The messages name each stage. Watch for:
   - **grasp the brim:** the fixed jaw goes down inside the plate's well, the moving jaw outside the rim. Ctrl-C if a
     jaw is coming down on top of the rim or on the table.
   - **standing it up / carry:** the plate turns up in the jaws and passes over the rack's top. Ctrl-C if it slides
     or swings in the jaws, or heads into the rack.
   - **the pause above the slot:** look from the side, level with the rack. The plate should hang over the middle of
     the gap between the two dividers. Start with **`-5,0`**: in simulation the plate hung on average 5.6 mm too far
     along the row, away from the robot. Look again, correct more if needed (each answer adds to the last; at most
     30 mm in all), then press Enter. If the plate visibly shakes, swings or turns in the jaws here, do not insert:
     Ctrl-C, take the plate out, `./plate --rest`. The simulation models neither gear backlash in the jaws nor a
     heavier plate shaking more.
   - **into the slot / let go / back to rest:** the plate goes down, the jaws open, the hand backs out towards the
     robot and rises. Ctrl-C if the hand drags the plate out again.
8. Afterwards it says whether the plate left the table and whether the slot shows plate colour. Keep
   `home_calib/runs/<time>_plate.json` and the two preview pictures; they show what happened.

If the grasp check says the jaws "stopped wide" or "slipped off" while the plate is clearly held, the gripper's gap
reading is off for this brim: the log has `gap_mm` against `brim_mm`. Send the log rather than changing the numbers.

**Testing a new task without the arm.** `home/mockarm.py` is not specific to plates. It replaces only the servo bus
(under the real `rawarm.RawArm`), the Chrome webcam tab (feeding the real `BrowserCam`), the clock and the person at
the keyboard. A new program (a lid onto a pot, say) can be run end to end the way `home/test_plate_real.py` runs
`plate.py`:
- draw the objects in their colours through `camera.json`;
- set `bus.jaw_stop_tick` to the object's width;
- answer the prompts with a `Script`, including Ctrl-C.

**What was tested** (simulation only: the home kit's simulated rig with the fitted model of the owner's servos, a
webcam with calibration errors, random plates, racks and rack poses; `python -m home.plate_sim`):

| | Seeds | Placed | Failures |
|---|---|---|---|
| Development | 3000–3019 | 18/20 | 1 refused (a small plate in a near slot: the hand would hit the rack's near wall); 1 dropped in a neighbouring slot (the plate crept out of the jaws while held for 21 s, a contact effect of the simulator) |
| Scored once, untuned | 23000–23099 | **90/100** | 6 stopped safely (5 refused before moving, as above; 1 grasp check found the jaws had slipped off the brim, opened and backed off); 3 caught on the far divider and fell over; 1 placed leaning 30.9° (limit 30°) |

With a servo model that also reproduces your arm's 5 Hz shoulder-pan buzz (`--servo pan_buzz`, fit v3c), the
same seeds gave 17/20 (dev: 3002 failed, which had leaned 28.9° of the allowed 30°) and 91/100 (fresh). The buzz is
about 0.5 mm at the gripper against a slot 25–30 mm wide; the 5.6 mm bias below matters far more. Ideal servos gave 91/100 on the
fresh seeds too (`results/plate_home/shake/README.md`).

The real-arm path (servo bus, webcam tab, prompts, Ctrl-C, `--rest`) was run end to end on a fake arm and webcam
with your 2026-12-08 calibration: `python -m home.test_plate_real`, 10/10 scenarios. That checks the program's
plumbing, not the servos, the grip or the colours.

Details and logs: `results/plate_home/`. The same task with the depth camera in the full simulation
(`programs/v2/rack.py`) placed 98/100 on fresh seeds.

In the scored run the plate hung on average 5.6 mm beyond the slot's centre, along the row, away from the robot
(half from the arm's calibration, half from the plate sitting further out in the jaws than planned). The four
wrong placements hung 9–20 mm beyond it. At the pause, if the plate is not over the middle of the gap, type a
negative along correction, e.g. `-5,0`.

Known limits:
- The camera fits the rack's turn but not its position along the row. Measure `slot_x`, `slot_y` to a few mm; a
  slot is only about 25–30 mm wide.
- The simulator's grip is not the real one. The program holds the brim 8 mm inside the gap the jaws closed to, and on
  the real arm `firm_grip` also raises the gripper's torque cap while it holds. If the plate turns or slides in the
  jaws, the pause above the slot is where to correct it.
- Small plates in the slots nearest the robot may be refused: the wrist would come down onto the rack's near wall.
  Use a farther slot or move the rack 2–3 cm away.

## Pour beads into another cup (`./pour`, not yet run on a real arm)

This is the pouring task from the V2D videos, put on the home kit. A person pours from a can into a cup in episode 21
(episode 22 as a check). `extract_skills.py` turns their tracked hand into `skill_pour.json`:
- the shape and timing of the tilt: up in about 1.4 s, held near the top for about 0.85 s, back in about 1.1 s;
- how far the can was tilted (81°) and how high its spout was held over the cup.

`home/pour.py` does it with the SO-101 and the webcam, with the task decisions of the full simulation
(`sim/pour.py`, `programs/v2/pour.py`):
1. It finds both cups by colour and fits their outlines at the heights you measured.
2. It picks up the cup with the beads from above, the jaws on its left and right sides.
3. It carries it over the target cup while tilting it to 40° (nothing pours yet), then stops and asks.
4. It pours by pitching the wrist: the cup turns about the jaws' closing axis and its mouth tips towards the robot.
   The lip stays still, 2.5 cm above the target's rim and a little past its middle (away from the robot), so the
   beads fall towards the robot across the target cup. The tilt follows the video's timing, slowed where a joint
   would turn faster than 100°/s (then run at half speed).
5. It tilts the cup back upright, puts it down where it stood, lets go and goes back to rest.

The arm tilts the cup until its wall slopes down towards the lip: 100° for a straight cup, less for a cup that is
wider at the top. Where the arm cannot reach that, it tilts less, down to 92°. The video's 81° is not used: a
straight cup keeps its beads until it is past 90°.

It has been run in simulation only (numbers below). Watch the first runs with a hand on the power switch.

**Set-up** (the SO-101 has 5 joints, so it pours by pitching its wrist towards itself):
- **Where the cups go.** Put the target cup 19–22 cm from the robot's base (measured from the pan axis). Put the
  cup with the beads 14–18 cm from the base, 35–45° round to either side of the target, with 9 cm or more between
  their centres. The arm pours into the target from its far side, so the target must be between the robot and the
  place where the cup is tipped. The arm reaches the full tilt only with the lip about 20–23 cm from the base. If the
  cups are elsewhere, the plan refuses before anything moves and says where to put them.
- **The cups.** Two cups of different colours. Both must be rigid: the jaws squeeze the cup with the beads hard (a
  thin, soft stacking cup dents and can slip). The cup with the beads must be at most 6.4 cm across its rim (the
  jaws open 2.6 cm wider than that); it is gripped at half its height. The simulation used 4.2–5 cm across and 6–7
  cm tall. The target should be wider and lower; the simulation used 6.6–8 cm across and 4.2–5.2 cm tall.
- **Colours.** The defaults are a **yellow** cup with the beads and a **red** target. Your bowls (blue, orange,
  purple), the green tray, the magenta plates and the teal rack already use the other colours. Keep them out of
  view during a pour: the red preset overlaps the orange bowl's pink-lit inside and the red end of the magenta
  plates. Other colours from `finder.COLOURS` are set with `./pour --colours <cup>,<target>`.
- **What to pour.** Start with the cup empty, to see the motion. Then a few round beads (10–20, 6–8 mm, like the
  simulation's), over a towel. Dry rice next: it does not roll like beads, and at a 92–100° tilt some may stay in
  the cup. Not water.
- **Calibration.** `home_calib/joint_map.json` and `camera.json` from the kit's calibration (steps 1 and 3, or
  `calib_from_poses.py`).

**Measure once, in metres** (the first run writes both files with defaults to `home_calib/`; edit them):

| `pour_cup.json` (the cup with the beads), `pour_target.json` (the target) | |
|---|---|
| `colour` | a `finder.COLOURS` name; the two must differ (`./pour --colours yellow,red` sets both) |
| `diameter` | across the rim, outside |
| `height` | standing on the table: the rim's top above the table |
| `foot_diameter` | across the bottom, outside; `null` for a straight cup (the same as the rim) |
| `wall` | the wall's thickness at the rim (2–3 mm) |
| `name` | what the messages call it |

Defaults: the cup with the beads 4.6 cm across and 6.5 cm tall, the target 7.2 cm across and 4.7 cm tall, both
straight.

**Run it** (from `v2d_demo/`, after the kit's calibration steps 1 and 3):

```
./pour --check                # set-up check: packages, files, USB port, servos (read only), webcam; nothing moves
./pour --colours yellow,red   # the cups' colours, the cup with the beads first (saved in both files), then a dry
                              # run with them; nothing moves
./pour --dry                  # look and plan only: home_calib/pour_preview.jpg shows the cups, the lip and the path
./pour                        # look, plan, ask yes, do it at half speed
./pour --rest                 # after a stop partway: slowly back to rest, then motors off (take the cup out first)
```

`./pour` runs `~/Documents/Code/lerobot/.venv/bin/python`; for another Python, `KIT_PY=/path/to/python ./pour`. The
USB port defaults to the follower's port from the bowl runs (`/dev/tty.usbmodem5B3E0890521`); if `--check` says it
is missing, it lists the `/dev/tty.usbmodem*` ports there are: pass the follower's with `--port`.

During a run:
- **After the grasp.** It checks the jaw gap against the cup's width. If the jaws closed on nothing, it opens, backs
  off and goes back to rest. It checks again once the cup is lifted, and stops there if the cup has slipped out.
- **Above the target.** The cup is tilted 40° and nothing pours yet. It stops and asks. Look from the side, level
  with the target's rim: the lip should be above the target cup, a little past its middle, on the side away from
  the robot.
  - Press Enter to pour.
  - Or type a correction in mm, `along,across`, e.g. `-5,0`. Along is away from the robot (+) or towards it (−);
    across is to the robot's left (+). The arm moves the lip there and asks again. Corrections add up, to at most
    30 mm each way.
- **At the end.** It puts the cup back where it stood, lets go, returns to rest and goes limp. It then looks again
  and reports how far the cup is from where it stood and whether the target cup has moved.

Every run is logged to `home_calib/runs/<time>_pour.json`.

**If you stop it.** Ctrl-C at any point (the prompts included) stops the arm where it is. The motors stay on and the
jaws keep squeezing the cup, so it does not drop. Then:
1. **If it stopped while carrying or pouring, the cup may still be tilted, with beads in it.** The program says so.
   Hold the cup upright with one hand, over the target cup or the towel, and pull it out of the jaws. The gripper
   softens a few seconds after a stop.
2. `./pour --rest`: the arm goes slowly back to the rest pose and the motors switch off. It refuses while the jaws
   still hold something.
3. If `--rest` says the way back would dip toward the table, hold the arm and guide it to rest by hand, then switch
   the power off.

The power switch is the last resort: everything goes limp and the arm falls, so hold it first.

### First run on the real arm: checklist

From `v2d_demo/` on the Mac, in this order:

1. `git pull` (branch `claude/sharp-hawking-6an1uy`).
2. `./pour --check`. Every line should say `[ok]`. It reads the servos but does not switch them on. It needs the
   "robot webcam" tab open in Chrome, the arm folded at rest, and both cups in view.
3. Optional, no arm needed, about a minute: `~/Documents/Code/lerobot/.venv/bin/python -m home.test_pour_real`.
   It runs the whole program on a fake arm and webcam with your calibration from 2026-12-08. All 13 lines should
   say `PASS`.
4. Measure the two cups with a ruler into `home_calib/pour_cup.json` and `pour_target.json` (see the table above).
   The first `--dry` writes them with defaults. If your cups are not yellow and red: `./pour --colours <cup>,<target>`.
5. Put the cups in place (see "Where the cups go"), **the cup with the beads empty**, a towel under both.
6. `./pour --dry`. Open `home_calib/pour_preview.jpg` and check:
   - the green outline sits on the cup with the beads, the orange one on the target;
   - the red cross (where the lip pours from) is over the target cup, a little past its middle, away from the robot;
   - the magenta line is the hand's path;
   - the arm "ghosts": green at the grasp, grey at the pause above the target, blue at the peak tilt.
   If it says no plan, move the cups as it says and try again.
7. `./pour`, then type `yes`, with the cup still empty. Keep one hand free for Ctrl-C. The messages name each stage.
   Watch for:
   - **grasp the cup:** the jaws come down on the cup's left and right sides. Ctrl-C if a jaw is coming down on the
     rim or on the target cup.
   - **lift:** the cup comes up straight. Ctrl-C if it tilts or slides in the jaws.
   - **carry it over the target cup:** the cup tilts its mouth towards the robot while it moves over the target.
     Ctrl-C if it is going to touch the target cup.
   - **the pause:** look from the side, level with the target's rim. The lip should be over the target cup, a little
     past its middle. Correct it if needed (`-5,0` moves it 5 mm towards the robot), then press Enter.
   - **pour:** the cup tips past horizontal and back. Ctrl-C if it turns in the jaws (its tilt lags the gripper's),
     or, with beads, if they land outside the target. The cup stays tilted after a Ctrl-C: see "If you stop it".
   - **tilt back / put it back / let go / back to rest:** the cup comes upright, goes down where it stood and is let
     go. Ctrl-C if it is about to land on something or is dragged when the jaws open.
8. Then a few beads, then more. Afterwards it says where the cups are. Keep `home_calib/runs/<time>_pour.json` and
   the two preview pictures; they show what happened.

If the grasp check says the jaws "stopped wider than the cup" or "slipped off it" while the cup is clearly held, the
gripper's gap reading is off at this width (in simulation it read 3–9 mm wide on a 4.2–5 cm cup; the check allows
10 mm): the log has `gap_mm` against `cup_mm`. Send the log rather than changing the numbers.

**What was tested** (simulation only: the home kit's simulated rig with the fitted model of your servos, a webcam
with calibration errors, the kit's own calibration done by a scripted person, two cups and 30–45 beads from the pour
task's distribution, coloured yellow and red, sizes measured with 1 mm ruler errors; `python -m home.pour_sim`):

| | Seeds | Success | Failures |
|---|---|---|---|
| Development | 11000–11019 | 20/20 | – (first version 12/20: 7 cups knocked over on the way back to rest, 1 not poured; the fixes are in `results/pour_home/README.md`) |
| Scored once, untuned | 31000–31099 | **90/100** | 9 stopped safely before moving: 5 did not recognise the yellow cup (its shaded side, seen from the webcam, fell outside the yellow preset), 4 refused by the plan (the hand would pass 4–5 mm over the target's rim; in one, the jaw opening to let go would pass 4 mm from the target's side). 1 poured 88 % (the limit is 90 %) at a 94° peak |

Success means at least 90 % of the beads in the target, at most 10 % spilled, the target not knocked over or moved
more than 2 cm, and the cup put back upright on the table (`sim/pour.py`'s scorer). In the scored run no beads were
spilled, no cup was knocked over or dropped, and every cup that was moved was put back upright, at most 7 mm from
where it stood.

The real-arm path (servo bus, webcam tab, prompts, Ctrl-C mid-tilt, `--rest`) was run end to end on a fake arm and
webcam with your 2026-12-08 calibration: `python -m home.test_pour_real`, 13/13 scenarios. That checks the program's
plumbing, not the servos, the grip, the colours or the beads.

Details and logs: `results/pour_home/`. The same task with the depth camera in the full simulation
(`programs/v2/pour.py`) poured 100/100 on fresh seeds.

Known limits:
- **The cup can turn in the jaws.** The pour turns the cup about the jaws' closing axis, and only the squeeze stops
  it turning. In simulation (two dev seeds measured) the cup lagged the gripper by 1.0° and 2.6° with the program's
  grip. With half the squeeze one of them lagged 4.3° and stayed below horizontal: nothing poured. On the real arm,
  `firm_grip` raises the gripper's torque cap and P gain while it holds. Whether hard printed jaws on a smooth
  plastic cup hold it is not known (the full simulation's grip study, `results/pour/README.md`). Watch the first
  pours: if the cup's tilt lags the gripper's, stop. Rubber or TPU pads on the jaws would help.
- **The tilt is limited by the wrist.** The planner keeps every joint 3.5° inside its calibrated range. That leaves
  92–100° of tilt where the cups are placed as above. The simulated beads are frictionless and roll out past 90°.
  Real beads roll too; rice and sugar slide only on a steeper slope and may partly stay in the cup.
- **Colour only tells the cups apart.** A cup of the wrong size but the right colour is taken for the cup. Keep
  other things of the two colours out of view.
- **Light the cups from the webcam's side.** In 5 of the 100 scored runs the webcam saw the yellow cup's shaded side;
  in shade it read olive, outside the yellow preset, and the program said the cup was not found. If that happens on
  the real table, light the cups or move the lamp, and check that the green outline in the preview covers the cup.
- **The jaw reading.** In simulation the jaws read 3–9 mm wider than the cup after closing on it (the moving jaw
  turns as it opens). The grip check refuses more than 10 mm, so a cup might be refused even though it is held; the
  log shows `gap_mm` and `cup_mm`.
- **The ruler matters.** The lip's height above the target comes from the two heights you measured, and the grasp
  height from the cup's. A few mm are fine; a centimetre is not.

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

`./lid` only starts with the arm folded at rest: low, with the upper arm leaning back on its stop. The kit's test
(`auto.at_rest_pose`) used to ask only that the arm be low, which a hand held just above the pot also is, and
`--rest` would then have switched the motors off there. The lid work found this; the stricter test is now the kit's
own, for every program (see "If you stop it" under the plate).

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

## Mug into the basket, handle forward (`./mug`, not yet run on a real arm)

This is the mug task of the V2D library (`programs/v2/mug.py`, the held-out task: put the mug into the basket,
standing, its handle pointing +x), put on the home kit. A person puts a cup into another cup in public episode 11
(`demo_ep11.json`). `skill_mug.json` keeps from it:
- the grasp height: high, at the rim;
- the clearance over the container's rim while carrying, in cup heights;
- the speed of the last descent (scaled by the cup's size) and the wait before letting go.

`home/mug.py` does that with the SO-101 and the webcam:
1. It finds the mug by colour and fits its body's outline at the measured height, leaving the handle and the arm
   out of the fit.
2. It finds where the handle points: the handle is drawn through the camera at each direction and compared with
   the mug-coloured pixels outside the body. A handle right behind the mug does not show; with a low webcam one right
   in front of it does not either (the same colour as the body). Then it keeps both possible directions.
3. It finds the basket by colour, and picks a spot inside where the mug and its handle, turned forward, fit with a
   margin. The mug goes half the handle's reach back from that spot's middle (the full simulation's rule).
4. It takes the mug high, across the rim, square to the handle, and lifts it just over the basket's rim. When the
   handle did not show, it turns the mug a quarter turn in the air and looks again: the handle then shows to one side.
   If the arm cannot turn that handle forward with this grasp (the wrist roll's range), it puts the mug back where it
   was and takes it again from the other side, once.
5. It carries the mug over the basket, turning it so that the handle ends forward, lowers it at the video's speed,
   lets go, steps the fixed jaw off the mug, rises and comes back to rest.

It has been run in simulation only (numbers below), and on a fake arm and webcam. Watch the first runs with a hand on
the power switch.

**Set-up:**
- **The basket.** The default is your green tray from the bowl runs (`basket.json`: `shape` "any", rim 12 mm, floor
  10 mm, as `target.json`). It fits the task: about 32 cm across, with room for a circle of about 21 cm; the mug and
  its handle need about 9 cm. Any shape found by colour works the same way. For a real basket with walls of 2 cm or
  more, set `shape` to "box" and measure its inside (`inside_x`, `inside_y`): its rectangle is then fitted to the
  picture, which also works when the arm hides part of it. In simulation the "any" way refused 6 of 20 baskets with
  3 cm walls near the base (the dark wall faces and the arm hid too much of them); "box" placed 20 of 20.
- **The mug.** The default colour is yellow, which none of your toys use (blue, orange and purple bowls, the green
  tray, magenta plates, the teal rack). For another colour: `./mug --mug-colour NAME` with a name from
  `finder.COLOURS` (blue, green, red, orange, yellow, purple, magenta, teal). Red overlaps the orange preset: with a
  red mug, keep the orange bowl out of view.
- **Where the mug goes.** Standing on the table, 12–21 cm from the base (the simulated range), not touching the tray,
  fully in the webcam's view, the handle any way. The program prefers spots in the tray within about 20 cm of the
  base: further out, the arm is at the edge of its reach at the carry height.
- **Nothing else** of the mug's or the basket's colour in view.

**Measure once, in metres** (the first run writes both files with defaults to `home_calib/`; edit them):

| `mug.json` | |
|---|---|
| `colour` | a `finder.COLOURS` name (`./mug --mug-colour` writes it) |
| `diameter` | across the rim, outside |
| `height` | the rim above the table |
| `foot_diameter` | across the bottom it stands on (the same as `diameter` for a straight mug) |
| `handle_out` | how far the handle sticks out beyond the body, at its widest |
| `handle_low`, `handle_high` | the handle's lowest and highest points above the table |
| `handle_thick` | the handle's thickness |

| `basket.json` | |
|---|---|
| `colour` | a `finder.COLOURS` name (`./mug --basket-colour` writes it) |
| `shape` | "any" (the tray: the outline as seen) or "box" (a rectangle, fitted) |
| `rim_height` | the top of its walls or rim above the table |
| `floor` | the top of the floor the mug will stand on |
| `wall` | the walls' thickness at the top |
| `inside_x`, `inside_y` | "box" only: the inside's length and width |
| `margin` | keep the mug and its handle this far inside the walls (default 1 cm) |

**Run it** (from `v2d_demo/`, after the kit's calibration steps 1 and 3):

```
./mug --check               # set-up check: packages, files, USB port, servos (read only), webcam; nothing moves
./mug --mug-colour yellow   # the mug's colour, saved in mug.json, then a dry run; nothing moves
./mug --dry                 # look and plan only: home_calib/mug_preview.jpg shows the mug, its handle, the tray and
                            # the path
./mug                       # look, plan, ask yes, do it at half speed
./mug --rest                # after a stop partway: slowly back to rest, then motors off (take the mug out first)
```

`./mug` runs `~/Documents/Code/lerobot/.venv/bin/python`; for another Python, `KIT_PY=/path/to/python ./mug`. The
USB port defaults to the follower's port from the bowl runs; if `--check` says it is missing, it lists the
`/dev/tty.usbmodem*` ports there are: pass the follower's with `--port`.

During a run:
- **After the grasp.** It checks the gripper: no load (closed on nothing), or the jaws stopped much wider than the
  mug (on the handle), and it opens and backs off. It checks again after the lift and after the carry.
- **In the air.** It looks at the mug again. When the first look did not show the handle, this look decides which
  way it points; it says which ("handle: seen in the air at ...").
- **Above the basket.** It stops and asks. Look from above: the mug should hang over a free part of the tray, its
  handle pointing forward (away from the robot).
  - Press Enter to put it down.
  - Or type a correction in mm, `x,y` (x forward +, y to the robot's left +), e.g. `5,0`; or `x,y,deg` with a turn
    in degrees (counter-clockwise seen from above +), e.g. `0,0,-10`. The arm moves there and asks again (at most
    3 cm and 45° in all).
- **At the end.** It lets go, steps the fixed jaw 4 mm off the mug, rises, returns to rest and goes limp. It then
  looks again and reports whether the mug stands in the tray and where its handle points.

Every run is logged to `home_calib/runs/<time>_mug.json`.

**If you stop it.** Ctrl-C at any point (the prompts included) stops the arm where it is. The motors stay on and the
jaws keep squeezing, so the mug does not drop. Then:
1. Hold the mug and pull it out of the jaws. The gripper softens a few seconds after a stop.
2. `./mug --rest`: the arm goes slowly back to the rest pose and the motors switch off. It refuses while the jaws
   still hold something. It counts as "at rest" only within 4° of the pose the run started from. (Stopped low over the
   tray, the arm's fingers are as low as at rest. The kit's old test, `auto.at_rest_pose`, took that for rest and
   switched the motors off; it has been fixed for every program, see "If you stop it" under the plate.)
3. If `--rest` says the way back would dip toward the table, hold the arm and guide it to rest by hand, then switch
   the power off.

The power switch is the last resort: everything goes limp and the arm falls, so hold it first.

### First run on the real arm: checklist

From `v2d_demo/` on the Mac, in this order:

1. `git pull`.
2. `./mug --check`. Every line should say `[ok]`. It reads the servos but does not switch them on. It needs the
   "robot webcam" tab open in Chrome, the arm folded at rest, and the mug and the tray in view (it counts their
   colours' pixels).
3. Optional, no arm needed, under a minute: `~/Documents/Code/lerobot/.venv/bin/python -m home.test_mug_real`.
   It runs the whole program on a fake arm and webcam with your calibration from 2026-12-08 and your tray's outline.
   All 11 lines should say `PASS`.
4. Measure the mug into `home_calib/mug.json` (the table above); the handle's numbers matter, it is fitted with them.
   `./mug --mug-colour NAME` writes both files with defaults first, and sets the colour.
5. `./mug --dry`. Open `home_calib/mug_preview.jpg` and check:
   - the green outline sits on the mug's body;
   - the red line lies on the handle (an orange one too: the program could not tell which of the two it is, and will
     look again in the air);
   - the cyan line follows the tray's rim, the blue line its inside;
   - the magenta circle is where the mug goes, the magenta line the hand's path.
   If the handle line is off, measure the handle again; if the mug is not found, check its colour in the picture.
6. `./mug`, then type `yes`. Keep one hand free for Ctrl-C. The messages name each stage. Watch for:
   - **grasp the mug:** the jaws come down open, across the mug, square to its handle: the fixed jaw just outside
     the wall, the moving jaw outside the far side, the pads' top just over the rim. Ctrl-C if a finger is coming
     down on the rim or on the handle.
   - **lifting it / a quarter turn:** the mug rises level in the jaws. Ctrl-C if it tips or slides down.
   - **carry it over the basket, turning it:** the wrist turns as the arm swings over (up to about half a turn).
     Ctrl-C if the mug swings in the jaws or the hand heads into the tray's rim.
   - **the pause above the basket:** look from above. The mug should hang over a free part of the tray, its handle
     pointing forward (away from the robot). Type a correction if needed (`x,y` in mm, `x,y,deg` with a turn), then
     press Enter. If the mug hangs tilted in the jaws, do not go on: Ctrl-C, take it out, `./mug --rest`.
   - **down into the basket / let go / back to rest:** the mug goes down slowly onto the tray's floor, the jaws open,
     the fixed jaw steps off the mug and the hand rises. Ctrl-C if the hand drags or tips the mug.
7. Afterwards it says whether the mug stands in the tray and where its handle points. Keep
   `home_calib/runs/<time>_mug.json` and the two preview pictures; they show what happened.

If the grasp check says "no load on the gripper" while the mug is clearly held, or "stopped wider than the mug" while
the jaws are on its body, send the log (`grip_after_close`: the gap against `mug_mm`, the load) rather than changing
the numbers.

**What was tested** (simulation only: the home kit's simulated rig with the fitted model of your servos, a webcam
with calibration errors, the mug task's random mugs and handle directions; `python -m home.mug_sim`):

| | Seeds | Placed | Failures |
|---|---|---|---|
| Development | 10000–10019 | 20/20 | – |
| Scored once, untuned | 30000–30099 | **77/100** | 20 stopped before moving: 17 refused as unreachable (9 the carry to a basket right next to the base, 4 a joint-speed jump, 4 the gripper unable to point down above the mug, 3 of them at the scenes' 21 cm edge); 3 not seen (the folded arm hid the basket twice, the mug's outline matched 54% once). 3 placed with the handle wrong (20.7°, 108°, 166°): each time the first look could not see the handle and the look in the air failed. None dropped, tipped or missed the basket |

Of the 80 scored runs where the arm moved, 77 succeeded: all 44 where the first look saw the handle, 33 of 36 where it
did not. Over the 80 placed the handle was median 2.7° from forward (90th percentile 13°). The simulated webcams are
often lower than yours, so the handle hid there in 41 of 100 first looks; on your webcam it rarely will (below).

The real-arm path (servo bus, webcam tab, prompts, Ctrl-C, `--rest`) was run end to end on a fake arm and webcam
with your 2026-12-08 calibration and your tray's outline: `python -m home.test_mug_real`, 11/11 scenarios. That
checks the program's plumbing, not the servos, the grip or the colours. It also showed that your webcam, high and
behind the robot, sees the handle in almost every direction: drawn at every 5° round a mug 19 cm out, it hid only
within about ±7° of pointing straight away from the webcam, and the program then still put it within 6°. The look in the air (step 4) matters
mostly for lower webcams.

Details and logs: `results/mug_home/`. The same task with the depth camera in the full simulation
(`programs/v2/mug.py`) placed 100/100 on fresh seeds (`results/library_v2`).

Known limits:
- The handle is found by colour alone. A shadow or a reflection of the mug's colour next to it, or a handle much
  thinner in the picture than `handle_thick` says, can put it a few tens of degrees off; check the red line in the
  preview.
- The simulator's grip is not the real one, and the simulation needed MuJoCo's no-slip solver to hold the mug
  through the 20–40 s of a half-speed run (as the plate test). The program closes the jaws 4 mm inside the mug's
  width, then holds them 8 mm inside the gap they stopped at; on the real arm `firm_grip` also raises the gripper's
  torque cap and P gain while it carries. If the mug slides or tips in the jaws, stop at the pause.
- The arm cannot point straight down above the tray at the carry height further than about 20 cm from the base; the
  gripper then leans up to 12° while it carries (straight again for the set-down), as the bowl mover does.
- Near the base, the wrist roll's range rules out some handle directions for a given grasp side. The planner picks
  the side that works; when the handle turns out to point the other way, the mug is put back and taken again (twice
  in the 20 development runs, twice in the 100 scored ones, all then placed).
- The planner refuses more than it needs to: in the scored runs 17 of 100 were refused as unreachable before moving,
  most for a basket right next to the base (the carry tracked a few mm off) or a mug at the edge of reach. Your tray
  stands in front of the robot, where the fake-arm test planned easily; if `./mug --dry` says "no plan", move the mug
  or the tray a few cm towards the front of the robot.
