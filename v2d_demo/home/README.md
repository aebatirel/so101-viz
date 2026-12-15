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

**The owner's kitchen programs** (`./lid`, `./plate`, `./pour`, `./cup`) are further down, from
[The kitchen programs](#the-kitchen-programs-lid-plate-pour-cup). The run sheet for the real arm is
[`REAL_RUN.md`](REAL_RUN.md).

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
| `pour.py`, `pourplan.py`, `pour_sim.py`, `test_pour_real.py` | pour from the small cup into another cup or the pot (`v2d_demo/pour`): seeing and running, the plan and its checks, the simulated trials, the fake-arm test |
| `cup.py`, `cupplan.py`, `cup_sim.py`, `test_cup_real.py` | pick the small cup up and put it down elsewhere (`v2d_demo/cup`): running, the plan, the simulated trials, the fake-arm test |
| `kitrun.py`, `mockarm.py` | what every one-command program shares (options, set-up check, stopping, feeling for touches, the camera at the start, the paper's white); a fake servo bus and webcam tab for testing them |
| `finder.py`, `rimgrasp.py` | bowl and tray by colour and shape; rim grasp, carry and set-down plan |
| `rawarm.py` | the servos driven directly over the bus (`--backend raw`), with speed and acceleration caps |
| `browsercam.py`, `camtrack.py` | webcam through a browser tab; following a nudged camera |
| `selfcal.py`, `calib_from_poses.py`, `video_overlay.py` | calibration checks from recorded runs; the arm model drawn over the film |
| `replay_real.py`, `fit_servo.py`, `wiggle_metric.py`, `wiggle_eval.py` | the recorded runs replayed on the simulated arm; the fitted servo model (`results/servo_fit/`) |
| `lid.py`, `lidplan.py`, `lidsee.py`, `test_lid_real.py` | lid onto a pot (`v2d_demo/lid`): running, the plan and its checks, seeing the pot and lid, the fake-arm test |
| `sideplan.py`, `grip_zero.py`, `plate_side_sim.py` | the plate's side pinch for a rack whose dividers point at the robot; the gripper's empty-close reading; the simulated trials |
| `marker.py`, `test_marker.py` | the printed marker page: print, register, find the webcam from it at every start; its simulated test |
| `lightnorm.py`, `test_lighting.py` | the room's light taken out of the picture before colours are judged; the lighting regression |
| `lid_sim.py`, `simstats.py` | the lid program on the simulated rig; how smoothly a simulated run moved, and a calibration as good as the owner's (shared by the four simulators) |
| `filmrun.py` | films a run with the webcam (`--record`), captioned with the program's messages |
| `pose_shots.py` | camera calibration shots: the arm visits a list of poses (`--pose-file` for more) and keeps a frame at each |
| `uvc.py` | the webcam's exposure, gain, white balance set over USB (Chrome on macOS offers none); `home_calib/uvc.json` is applied whenever a program opens the webcam |
| `shake_test.py` | how much the arm shakes under different servo settings, from its own encoders |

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

## The kitchen programs: `./lid`, `./plate`, `./pour`, `./cup`

Four one-command programs for the owner's kitchen tasks, run from `v2d_demo/`. For a session on the real arm, follow
the run sheet: **[`REAL_RUN.md`](REAL_RUN.md)**.

| Program | What it does | On the real arm so far |
|---|---|---|
| `./lid` | picks the lid up by its knob and puts it on the pot | run 1 (2026-12-13) closed the jaws above the knob. Feeling for the lid was built after that: simulated only |
| `./plate` | picks the plate up by its rim (a side pinch) and stands it in a slot of the dish rack | the side pinch ran end to end 4 times (2026-12-13, early morning). It lifted the plate every time, but the plate did not end up standing in the slot (one phone video: let go above the floor, it fell flat). The changes since are simulated only |
| `./pour` | pours from the small cup into another cup, or rice into the pot (`--into pot --rice`) | not yet |
| `./cup --to x,y` | picks the small cup up and puts it down at x,y (cm) | not yet (new on 2026-12-13) |

All four work the same way:
1. The arm must be at rest and the "robot webcam" tab open in Chrome. The program reads the arm (it refuses to start
   if the arm is not at rest) and takes a picture.
2. It finds where the webcam is from the printed marker page, or checks it the old way (next section).
3. It finds the objects by colour, in a picture with the room's light taken out ([Colours in any light](#colours-in-any-light-lightnormpy)).
4. It plans the whole task as one blended motion and checks it ([How the arm is moved](#how-the-arm-is-moved-one-blended-motion-and-feeling-for-touches)).
   It saves the plan drawn on the picture: `home_calib/<program>_preview.jpg`.
5. A dry run (`./<program> --dry`) stops there; nothing moves. Otherwise it asks you to type `yes`.
6. It runs at half speed. It checks the grip after closing the jaws. The lid, the plate and the pour stop above the
   target and ask: Enter goes on, or type a correction in mm, `along,across`.
7. At the end it lets go, goes back to rest and switches the motors off. It looks again and says how it went
   (`home_calib/<program>_preview_after.jpg`). Every run is logged to `home_calib/runs/<time>_<program>.json`.

The options every program takes (`kitrun.add_kit_args`): `--check` (the set-up check; nothing moves), `--rest`
(slowly back to rest after a stop, motors off), `--speed` (default 0.5), `--yes` (no question before moving),
`--port`, `--camera`, `--calib-dir`, `--arm-p`. Each also takes `--no-flow` (every move from rest to rest, as until
2026-12-13). `./lid` and `./plate` take `--record` (a film of the run in `home_calib/runs/<time>_<program>/`).

**Ctrl-C** at any point, the prompts included, stops the arm where it is. The motors stay on and the jaws keep
squeezing, so nothing drops. Take the object out of the jaws by hand (the gripper softens a few seconds after a stop),
then `./<program> --rest`. It refuses while the jaws still hold something.

## The marker page: the webcam found in an instant (`home/marker.py`)

Until 2026-12-13 the programs knew where the webcam is from the slow camera calibration, and checked it at every
start by matching the table with a saved picture. That check fails when the table changes (a new cloth, for example),
and redoing the calibration takes minutes. A printed page lying on the table fixes this: the programs find the
webcam from the page in every picture, whatever the cloth or the light. The page is also the white reference for the
colours (next section).

Tested in simulation only. Nobody has used the page with the real arm yet.

The commands below use the LeRobot venv's Python, as the launchers do, from `v2d_demo/`:
`~/Documents/Code/lerobot/.venv/bin/python -m home.marker ...` (written `python -m home.marker` here).

### 1. Print it

    python -m home.marker --print

This writes `results/marker_page.pdf` (and a PNG); the PDF is already in the repository. The page is a ChArUco
board: 5 × 7 squares of 35 mm, with a small ArUco marker in each white square, and a 100 mm ruler above it.

Print the PDF on A4 at **100 %**, also called "actual size". Do not use "fit to page". Matte paper is best.

### 2. Check the print with a ruler

- The line at the top of the page must measure **100 mm** between its two end ticks. Write down what your ruler
  says (for example 99.5): step 4 uses it.
- Each square should measure 35 mm.
- A millimetre or two off is fine, because the page is measured again through the webcam in step 4. If it is far
  off, print again at actual size.

How the size is checked:
- `--print` draws the page at exactly A4 (210 × 297 mm), with the ruler exactly 100 mm long (`test_marker` checks the
  PDF).
- `--register` measures the squares through the calibrated webcam and keeps the size it measured, so a page printed
  at 98 % works as well as one at 100 %. It warns if the squares measure more than 5 % off 35 mm ("was it printed at
  100 %?").
- With `--ruler-mm` (what your ruler measured on the 100 mm line) it also compares the webcam's measurement with
  your ruler's. More than 1.5 % apart means the camera calibration (`camera.json`) is probably off by about as much,
  and it says so.

### 3. Put it down

- Lay the page flat on the table, printed side up. Tape all four edges down so it cannot curl or slide.
- Put it where the webcam sees all of it, but where no object goes and the arm cannot reach: the far part of the
  table, more than 36 cm from the robot's base, near the middle of the webcam's picture. The long side can go left
  to right.
- Leave a little table around it in the picture, so a small bump of the webcam keeps the page in view.
- Avoid a lamp's reflection on it.

### 4. Register it, once

Do this when the webcam's calibration is right: right after the camera calibration, or after a run (or a dry run)
that found the webcam fine and drew the arm at rest on the real arm.

    python -m home.marker --register --ruler-mm 99.5

It takes a picture, finds the page and measures it through the calibrated webcam: where it lies on the table and how
big it printed. It saves `home_calib/marker.json` and shows what it found in `home_calib/marker_seen.jpg`. It prints
the measured square size next to the nominal 35.0 mm, and warnings if:
- the size is far off (see above);
- the corners do not lie on a flat page (it curls, or is not taped down);
- part of the page is within the arm's reach (closer than 36 cm to the pan axis);
- some corners were not found.

Register again if you move the page, or after you redo the camera calibration.

You can see what a program would get, without moving anything (it only reads the webcam):

    python -m home.marker --check

### What happens at every start

Every kitchen program calls `kitrun.start_camera` with the arm at rest, before it looks for anything:
- **No `home_calib/marker.json`** (the page was never registered): the older camera check (`lid.camera_check`). It
  matches the picture with the one saved at calibration (`camera_ref.jpg`). If the view moved, the arm at rest
  decides: if the arm did not move in the picture, the things on the table changed, not the webcam, and the
  calibration is kept. Otherwise the program follows the webcam and saves the new `camera.json`.
- **With `marker.json`** (`marker.camera_at_start`): it finds the page in the picture and works out from it where the
  webcam is now. This takes a few milliseconds.
  - If the webcam has not moved, nothing changes.
  - If the webcam moved, the program uses the new position and saves it as `camera.json`. Before that it checks the
    arm at rest in the picture: if the arm did not move in the picture, it was the page that moved, not the webcam.
    Then it says so, keeps the old calibration, falls back on the older check, and asks you to put the page back or
    register it again.
  - If the page is not seen well enough (covered, out of view, too dark, bent), it says why and uses the older check.
  - Whenever the page confirmed the webcam, the picture is saved as the new `camera_ref.jpg`, so the older check
    always has a current picture of this table to fall back on.

Part of the page may be covered, by the arm or an object, as long as about a third of it (8 of its 24 inner corners,
spread over the board) is still visible. The run log keeps what the page gave under `camera_marker`.

### What was tested

In simulation (`python -m home.test_marker`, 11 checks): the page lying on the simulated table, seen by a
simulated webcam placed exactly like the owner's. After the webcam was moved 2-5 cm and turned 2-5 degrees, points in
the work area were placed within 0.2 mm (median) and 0.6 mm (worst). This held for pages printed at 97 % and 103 %, in
dim, bright and coloured light, with a blurry webcam, and with part of the page covered. With half of the board
covered the page was refused or used with up to 1.5 mm error, and the program fell back on the older check. A real
webcam and real paper will do worse than this.

On the owner's real frames (the page registered on the evening of 2026-12-13, the test's `real` check): all 24
corners found, the square measured at 35.00-35.04 mm, the board fitted to 0.5-0.7 px. Whether the arm then lands
where the page says has not been measured yet.

## Colours in any light (`lightnorm.py`)

The webcam finds every object by its colour. But a webcam's picture of the same table changes with the room's light
and with the webcam's own settings: exposure and gain make everything brighter or darker, white balance shifts the
colours, gamma changes the contrast. Fixed colour ranges tuned on one picture broke: in the owner's frames the orange
bowl turned pink, the pink plate salmon, the white lid lavender.

So every finder (`finder.py`, `lidsee.py`) now looks at a **normalised picture** (`lightnorm.normalise`). It finds what
is white in the picture and scales the three colour channels, in linear light, so that white is neutral and about
230 of 255. The colour presets in `finder.COLOURS` (blue, green, red, orange, yellow, purple, magenta, teal, pink,
white) describe the normalised picture.

What counts as white:
- **The marker page's paper, when the page is registered** (`kitrun.paper_white`). Each time a program looks, it
  measures the paper's white margins and the board's black squares in that picture (`marker.paper_reference`) and
  hands them to the finders for that picture. If the paper is burnt out (clipped), it is not used. The run log keeps
  the readings under `paper`.
- **Otherwise an estimate from the picture itself**: three estimates of the light's colour, the median taken. They
  are led by the brightest parts, the edges, and the brightest near-grey pixels (the arm at rest, a lid, the rack).

Keep the webcam on a fixed exposure all the same (`home_calib/uvc.json`, applied when a program opens the webcam):
a burnt-out white has lost its colour, and nothing can bring it back.

**Tested** (`python -m home.test_lighting`, about a minute; nothing opens the webcam or the arm): 820 checks on real
webcam frames of the owner's bowls, tray, plate, rack, pot and lid, each changed the ways a webcam and a room change a
picture (exposure ×0.5–1.8, gamma, white balance ±25 %, noise, JPEG, blur, vignette, uneven light, evening, daylight),
plus 60 simulated scenes under other lights.
- Before: 674 of 880 passed.
- After: 862 of 880. The plate, the rack's turn, the pot, the lid and both pour cups pass every change.
- The pot and lid checks use `home_calib/camera_ref.jpg`, `camera.json` and `rest_pose.json` as they are. A real
  run that rewrites them (the marker refreshes `camera_ref.jpg`; each run saves its rest pose) makes those 80 checks
  fail until their recorded positions are updated: the count then drops to about 781 without anything being wrong
  with the finders.
- Still failing (all known): the green tray's outline when the orange bowl stands in it and the picture is overexposed
  or recoloured; the orange bowl 6-10 mm off when the paper is clipped in one channel; the purple bowl at gamma 0.7;
  the rack's outline in one plate frame (the plate beside the rack joins it) and twice in "evening" light.

## How the arm is moved: one blended motion, and feeling for touches

Every program (bowl, plate, pour, lid, cup) works the same way:

1. **See.** The webcam frame comes from a Chrome tab (`browsercam.py`). The calibrated camera model
   (`home_calib/camera.json`, checked against the marker page at the start) turns the objects' outlines into table
   positions (`finder.py`, `lidsee.py`).
2. **Plan, all of it, before anything moves.** The planner (`lidplan.py`, `sideplan.py`, `pourplan.py`, `cupplan.py`;
   `plateplan.py` for the older brim grasp) builds the
   whole task as joint trajectories sampled every 10 ms. It solves IK on a model robot (`planner.KinRobot`) and cuts the
   result into named segments (`approach`, `grasp`, `carry`, `lower`, `release`, `return`). Each piece inside a segment
   is a minimum-jerk move: it starts and ends at rest. Then the planner checks every sample for clearances, tilt and
   joint speed.
3. **Stream it.** `Executor.run` (`executor.py`) plays a segment at a fixed rate. Each tick reads the six joints, sends
   the next target and checks that no joint lags its path (a stall). Between segments the program checks things: did
   the jaws close on something, does the person want to correct the hover. Where the plan goes down onto something,
   the executor watches for the touch and stops there (below, "Feeling for touches").

**One blended motion (since 2026-12-13).** Every free move runs into the next one, so the arm does not stop between
the pieces of a plan; it stops only where the task needs the arm still. The lid, the plate's side pinch, the pour and
the cup all plan this way; `--no-flow` plans every move from rest to rest, as before. (The plate's older brim grasp,
for a rack whose slots run across, is not blended.) The stops kept:

| Program | Where the arm stops on purpose |
|---|---|
| `./lid` | the slow touch-down on the knob; closing the jaws and the grip check; the pause above the pot; the touch-down on the rim; opening the jaws |
| `./plate` (side pinch) | the touch on the table in front of the plate; the pinch and the grip check; the pause above the slot; the landing in the slot; opening the jaws |
| `./pour` | closing on the cup and the grip check; the pause above the target (40° tilt); setting the cup down; letting go |
| `./cup` | the end of the centring push; closing on the cup and the grip check; setting it down; letting go |

`--no-pause` (lid, plate, pour) skips the pause; the carry then runs straight on.

The details of how it got there, found on the lid:

### Why it moved in steps, and what changed (2026-12-13; simulated, not yet run on the real arm)

![hand speed, before and after](../results/lid_motion_before_after.png)

The same lid scene in the simulation at half speed (`python -m home.lid_sim`, below), three versions of the code.

**1. The control loop ran at 6 Hz, not 30 Hz.** This was the main cause.
- Every recorded run (all plate runs, lid run 1) ran at exactly 6.0 ticks per second. `RawArm.read()` asked the six
  servos one at a time: six bus round trips of about 28 ms each.
- The executor advanced the plan one sample per tick, not by the clock. So each tick jumped the target by up to ~7°,
  the servo rushed there and waited ~170 ms for the next one, and runs took about 5× their planned time.
- Now `RawArm.read()` reads all six positions in one `GroupSyncRead` transaction. After 3 failed sync reads it falls
  back to one servo at a time.
- `Executor.run` takes the plan's position from the clock. No joint's target moves more than `max_tick_deg` (3°) in
  one tick, so a slow tick slows the plan instead of jumping it.
- A segment that starts within 0.2 s of the last one's end carries on its clock, including the part of a tick the
  last one went past its end.
- Simulation: 29.5 ticks/s. Each run takes its planned time (before: 5×). On the one-at-a-time fallback it still
  works, at 1.2× and visibly jerkier.

**2. The plans stopped between pieces.** Each piece is a rest-to-rest minimum-jerk move.
- `KinRobot.flow(frac)` (`planner.py`) starts the next move while the one before still has `frac` of the shorter
  move's time to go. Their joint displacements add up, so the arm does not stop and the corner is rounded.
- The plans blend every free move (`FLOW` 0.6; 0.15, `FLOW_CORNER`, at a corner near the table or a rim). The
  plan's checks run on the blended plan.
- `--no-flow` (in the programs and the simulators) plans as before, for comparison.

**3. Kicks found while checking the smooth version, all fixed.** The worst one-tick change in any joint's planned
speed went from 59°/s to 5°/s. A minimum-jerk move's own peak is about 1.3°/s per tick.
- **Leaving rest:** the owner's rest pose has the palm lying on the arm's own shoulder. A move out of it that pushes
  the hand along the shoulder sticks, then lets go in a lurch (simulation: the elbow 13–25° behind, then 110°/s at
  the wrist).
  - The plan first lifts the hand off the shoulder, slowly (`planner.unfold`). It moves the lift, elbow and wrist
    flex along the clearance's gradient until the hand is 10 mm clear. At the end it folds in the same way.
  - Each of those joints also moves the hand forward, about 2.3 mm per mm of clearance (the lift is at its limit at
    rest). So the unfold stops short where the moves into or out of it would come near the pot or the lid.
  - Where the checked plan still comes too close, it plans again without folding in that way, then without
    unfolding.
  - Simulation: leaving rest peaks at 7–10°/s at the wrist (was 63–124°/s).
- **The carry started at full speed out of the grasp.** The 4 mm straight lift-off was a single sample, 59°/s in one
  tick. Now:
  - the lift-off has its own time;
  - the speed rises from rest and falls to rest over 0.4 s;
  - the video's 31-point path is interpolated smoothly (PCHIP) and smoothed over ±0.05 s (rounding the lift-off's
    corner by about 1.5 mm).
- **The IK stopped once within 0.2 mm.** Below 20 mm/s the joints stood still one tick and caught up the next: a
  stair-step in every creep. The planner's IK now solves to 0.01 mm (`IK_TOL`).
- **Joint limits:** a joint reaching its planning limit (the wrist flex at +94°, early in the carry and in the
  release) stopped within a tick, and the others jumped 20°/s. While tracking a path, a joint now moves no faster than
  it could still stop in the room left (`BRAKE_DEG_S2`, 200°/s² at full speed). It eases into the limit and the
  others take over.
- **Re-solving at a hand-over:** a straight move that follows a tracked one starts from the last target, not from where
  the hand is. With a joint at its limit the hand falls a little short, and re-solving for that point jumped 0.15°.

### Feeling for touches (`kitrun.feel`)

One overhead webcam cannot tell height well, and the arm's calibration is a few mm off. The lid's first real run
closed the jaws about 1 cm above the knob. So where the hand goes down onto something, the plan does not trust the
absolute height: it comes down slowly and feels for it.

- **The touch:** the arm is position-controlled. When the hand meets something it stops following its target down,
  so the measured hand (forward kinematics of the joints read) falls behind its target (`q_des`). A touch is:
  - the hand more than **3 mm** (`TOUCH_MM`) further above its target than it has been at any point since the watch
    began, **and**
  - the hand **still**: it moved less than 0.6 mm (`STALL_MM`) over the last 0.2 s (`STALL_S`).
- The executor's integral term is frozen while it watches, and the arm stops where it touched.
- The rest of the plan is shifted up or down by the difference between the touch and the plan (`kitrun.shifted`),
  fading back to the plan on the way home.
- Until 2026-12-13 a touch was a 2 mm lag, two samples in a row. With the servo model fitted to the owner's arm that
  gave false touches 4-5 mm over the table: the arm droops under gravity, more as it moves down faster, so as the
  descent slows to the creep the hand rises 2-3 mm towards its target; and at the creep the joints stick for a moment.
  A real touch stops the hand for good, hence the "still".

Where it is used:
- `./lid`: the knob (the approach slows 6 mm above where the jaws should reach the lid's dome), and the rim of the
  pot (it lets go where it feels the rim).
- `./plate` (side pinch): the table in front of the plate, before the jaw slides under the rim (it creeps down at
  12 mm/s at full speed from 6 mm above, up to 8 mm below where the table should be); and the landing in the slot
  (`plate.seat_side`, below).

## Plate into a dish rack (`./plate`; the side pinch ran on the real arm 2026-12-13, changes since simulated)

This is the dish-rack task from the V2D videos, put on the home kit. A person puts a dish into a rack in episodes 27
and 12 (episode 13 as a check). `extract_rack.py` turns their tracked hand and dish into `skill_rack.json`:
- the dish is turned up during the carry, starting right after the lift and finished before the final descent;
- it crosses into the rack about half a dish height above the rack's top;
- the last descent is slow, and the hand waits about half a second before letting go.

`home/plate.py` has two grips. `rack.json`'s `slots` chooses:
- `"along"` (the owner's white rack and pink plate today): the rack's dividers point at the robot's base, and the
  plate is picked up by a **side pinch** of its rim (`sideplan.py`). This is the one for the real experiment.
- anything else: the rack's row of slots points at the base, and the plate is picked up by its **brim** from above
  (`plateplan.py`), further below.

### The side pinch (`sideplan.py`; the least proven skill)

The owner's toy plate has a rim that is a thin sheet (about 2 mm) overhanging the dish's body by about 17 mm, hollow
underneath. Clamping that rim from above squeezed the plate out sideways three times (2026-12-12). So this grip takes
the sheet itself, the way a hand picks a plate off the table: one jaw under it, one on top.

What the arm does (the segment names are what the program prints):
1. **approach:** it comes down in front of the plate's near edge (on the robot's side), the fingers pointing away from
   the robot and tilted 20-40° below level, the fixed jaw underneath, the jaws open. There it **feels for the table**
   (see [Feeling for touches](#feeling-for-touches-kitrunfeel)) and slides in at the height it found. A touch more
   than 8 mm higher than the table should be is not the table (the plate?): it backs off.
2. **grasp:** it slides straight out until the fixed jaw's tip is 13 mm in under the rim (`S_IN`), about 1 mm under
   the sheet, then closes the moving jaw onto the rim's top. It squeezes towards `sideplan.pinch_q()`: a little past
   the jaws' closed angle (`PINCH_PAST`, 6.9 % of the gripper's span; on the owner's arm that is LeRobot's 0 %), so
   the 2 mm sheet stops the jaw. It is worked out from the arm's own gripper readings, so a gripper that reads the
   other way round does not open instead.
3. **grip check:** the gripper's reading against what it reads closed on nothing (`gripper_empty_pct` in
   `joint_map.json`, 1.74 % on the owner's arm, measured with `python -m home.grip_zero`). Within 0.1 % of that: it
   closed on nothing. Above 12 %: on something thicker than the rim. No load: no squeeze. In each case it lets go
   and backs off.
4. **turn_up:** straight up until the plate is clear of the table, then the wrist rolls a quarter turn while the arm
   rises and moves in: the plate stands edge-on, in the vertical plane through the hand. A 5-joint arm can only
   stand a plate held by its rim edge-on to its base, hence the dividers pointing at the base.
5. **carry** round the base to above the slot, the plate's lowest point 32 mm over the rack; then **hover** 25 mm over
   the rack's walls, and the **pause**.
6. **insert:** straight down between two dividers, feeling for where the plate lands (below).
7. **release:** the jaws open, the fixed jaw moves 2.5 mm off the sheet and slides back off the rim, the hand rises;
   **return** to rest.

**Where the plate goes in the slot (`RIM_AT`).** The standing plate's lowest part is its rim sheet. The plan puts
the sheet on the slot's centre line (`sideplan.RIM_AT` = 0). Until 2026-12-13 the plate's mid-thickness went
there, which put the rim 6.5 mm off the centre, at the edge of the owner's 14 mm slot: a few mm of error and the rim
came down on a divider's top (in the simulation, 3 of 4 lifted plates). The dish's 15 mm deep body cannot follow
the rim between the dividers anyway: once let go, the plate leans back onto the next divider.

**Feel and retry (`plate.seat_side`).** The rack's floor height is a guess, and the plate may sag in the pinch. So
the insert goes down to 4 mm past the floor in `rack.json` (`SEAT_LOW`; it was 8 mm above it until run 6's video
showed the plate let go above the floor and falling flat), and feels for where the plate lands:
- where the dish's body meets the next divider's top, or a divider's top, or the end of the insert.
- **Landed deep enough** (the plate's lowest point at least 18 mm under the dividers' tops, `SEAT_DEEP`): it lets go
  there. In the simulation, landings 18 mm or more in stood; 10-17 mm in fell over or stood high.
- **Not deep enough:** it backs up and comes down again half the gap's width to one side, first towards the dish's
  body, then to the other side (3 tries in all, `SEAT_TRIES`), and lets go where it went deepest.
- **On the dividers every time** (under 6 mm in): it holds the plate above the slot and says so. Take the plate from
  the gripper, check `rack.json`'s slot, and run again.

**The owner's set-up** (`home_calib/rack.json` and `plate.json`, 2026-12-13):
- the white rack with its dividers pointing at the base; the slot's middle at x 30.2, y 3.6 cm, a 14 mm gap;
- the pink plate, 10.3 cm across, lying flat, well side up, about 30-35 cm from the base to the robot's right (where
  the simulation puts it);
- the extra fields for the side pinch: in `rack.json` `slots: "along"`, `slot_az_deg` (the gaps' direction, degrees
  round the base), `left` and `right` (the rack's sides from the gap), `side_roll_deg` (-90: which way the wrist
  rolls); in `plate.json` `sheet` (the rim's thickness, 2 mm) and `overhang` (17 mm).

**Run it:**

```
./plate --check                # set-up check; nothing moves
./plate --slot-cm 30.2,3.6     # the gap's middle, x,y in cm from the pan axis (saved), then a dry run
./plate --save-rack-outline    # once rack.json is right: remember the rack's outline, so that later runs follow
                               # the rack when it slides or turns; nothing moves
./plate --dry                  # look and plan only: home_calib/plate_preview.jpg
./plate                        # look, plan, ask yes, do it at half speed (--record films it)
./plate --rest                 # after a stop partway: back to rest, motors off (take the plate out first)
```

At the pause above the slot the correction is `along,across` in mm: along the slot away from the robot +, across to
the robot's left +. The picture the webcam saw there is saved as `home_calib/plate_pause.jpg`.

**On the real arm (2026-12-13, early morning, before the changes above):** four runs went end to end. Each lifted
the plate off the table, but the look afterwards never found it standing in the slot; run 6's phone video showed it
let go above the slot's floor and falling flat. The table touch, `RIM_AT`, the lower `SEAT_LOW` and the
feel-and-retry came after; they are simulated only.

**In the simulation** (`plate_side_sim`, today's final plate code: the feel-and-retry, `RIM_AT` 0, the real
fingertip shape, the gripper's zero; the servo model fitted to the owner's arm, the owner's webcam; about a minute
a run):

| | Seeds | Placed | The rest |
|---|---|---|---|
| The owner's layout (`--owner`: rack.json and plate.json as measured) | 53000-53011 | **3/12** | 1 stood high in the slot; 1 landed in the neighbouring slot; 3 fell over after landing 8-13 mm under the divider tops; 4 could not be planned (2: the simulated rack was skewed 5.3° by its layout noise; 2: the jaws do not fit under the rim at 40°) |
| Random layouts | 52000-52007 | **3/8** | 2 standing in a slot but not fully down; 3 could not be planned |

The plate sags 9-15° in the pinch in the simulation. How much it sags on the real arm is not known yet, and that
decides how deep it lands. **This is the least proven of the four skills: expect to tune it on the real arm.**
Watch the pinch (does the plate hang down or turn in the jaws?), use the pause to put the rim over the middle of
the gap, and watch where it lands.

### The brim grasp (a rack whose row of slots points at the robot; simulated only)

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
   still hold something.
3. If `--rest` says the way back would dip toward the table, hold the arm and guide it to rest by hand, then switch
   the power off.

The power switch is the last resort: everything goes limp and the arm falls, so hold it first.

### First run on the real arm: checklist

From `v2d_demo/` on the Mac, in this order:

1. `git pull` (branch `claude/sharp-hawking-6an1uy`).
2. `./plate --check`. Every line should say `[ok]`. It reads the servos but does not switch them on. It needs the
   "robot webcam" tab open in Chrome and the arm folded at rest.
3. Optional, no arm needed, about a minute: `~/Documents/Code/lerobot/.venv/bin/python -m home.test_plate_real`.
   It runs the whole program on a fake arm and webcam with your calibration from 2026-12-08. All 12 lines should
   say `PASS` (`side` and `sidemiss` are the side pinch).
4. Measure the plate and the rack with a ruler into `home_calib/plate.json` and `rack.json` (see the tables above).
   The first `--dry` or `--slot-cm` writes them with defaults.
5. `./plate --slot-cm X,Y` with the free slot's middle. Open `home_calib/plate_preview.jpg` and check:
   - the green outline sits on the plate;
   - the cyan box sits on the rack;
   - the yellow band is over the empty slot;
   - the magenta line is the hand's path.
   If it warns that the rack does not match, or the yellow band is off the slot, measure `X,Y` again.
6. `./plate --dry` after any change to the table. Nothing moves.
7. `./plate`, then type `yes`. Keep one hand free for Ctrl-C. The messages name each stage. For the side pinch,
   watch what [`REAL_RUN.md`](REAL_RUN.md) lists. For the brim grasp, watch for:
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

**What was tested for the brim grasp** (2026-12-12, simulation only: the home kit's simulated rig with the fitted
model of the owner's servos, a webcam with calibration errors, random plates, racks and rack poses;
`python -m home.plate_sim`):

| | Seeds | Placed | Failures |
|---|---|---|---|
| Development | 3000–3019 | 18/20 | 1 refused (a small plate in a near slot: the hand would hit the rack's near wall); 1 dropped in a neighbouring slot (the plate crept out of the jaws while held for 21 s, a contact effect of the simulator) |
| Scored once, untuned | 23000–23099 | **90/100** | 6 stopped safely (5 refused before moving, as above; 1 grasp check found the jaws had slipped off the brim, opened and backed off); 3 caught on the far divider and fell over; 1 placed leaning 30.9° (limit 30°) |

With a servo model that also reproduces your arm's 5 Hz shoulder-pan buzz (`--servo pan_buzz`, fit v3c), the
same seeds gave 17/20 (dev: 3002 failed, which had leaned 28.9° of the allowed 30°) and 91/100 (fresh). The buzz is
about 0.5 mm at the gripper against a slot 25–30 mm wide; the 5.6 mm bias below matters far more. Ideal servos gave 91/100 on the
fresh seeds too (`results/plate_home/shake/README.md`).

The real-arm path (servo bus, webcam tab, prompts, Ctrl-C, `--rest`) was run end to end on a fake arm and webcam
with your 2026-12-08 calibration: `python -m home.test_plate_real`, 12/12 scenarios (two of them the side pinch:
a full run and a pinch on nothing). That checks the program's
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

## Pour from a small cup into a cup or the pot (`./pour`, not yet run on a real arm)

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
  thin, soft stacking cup dents and can slip). The cup with the beads must be at most 6.0 cm across its rim (the
  jaws open to 9 cm: 1 cm clear of the cup on the fixed jaw's side, which slides in as they close, and 2 cm more); it
  is gripped at half its height. The simulation used 4.2–5 cm across and 6–7
  cm tall. The target should be wider and lower; the simulation used 6.6–8 cm across and 4.2–5.2 cm tall.
- **Colours.** The defaults are a **yellow** cup with the beads and a **red** target. Your bowls (blue, orange,
  purple), the green tray, the magenta plates and the teal rack already use the other colours. Keep them out of
  view during a pour: the red preset overlaps the orange bowl's pink-lit inside and the red end of the magenta
  plates. Other colours from `finder.COLOURS` are set with `./pour --colours <cup>,<target>`.
- **What to pour.** Start with the cup empty, to see the motion. Then a few round beads (10–20, 6–8 mm, like the
  simulation's), over a towel. Rice into the pot: `--into pot --rice` (below). Not water.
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
./pour --into pot --rice      # rice into the pot instead of beads into the target cup (below)
./pour --no-flow              # every move from rest to rest, as until 2026-12-13 (default: one blended motion)
./pour --no-pause             # no stop above the target: the carry runs straight on into the pour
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

### Rice into the pot (`./pour --into pot --rice`)

For the owner's cooking: the small cup with rice, poured into the pot.
- **`--into pot`:** the target is the pot, as `./lid` knows it: its size from `home_calib/pot.json` and its finder
  (`lidsee.find_pot`: the pale green body and its two handles). The cup is still `pour_cup.json` (yellow by
  default). `--check` and `--dry` check and look for the pot instead of the target cup.
- **`--rice`:** for rice or any grains (beads into a cup: leave it out). A heap of grains stays in the cup until its
  wall slopes down towards the lip by about the angle of repose (real rice 30-35°), which needs 120-125° of tilt
  for a straight cup; the wrist alone stops at 94-100°. So the arm takes the cup with the gripper leaning back
  10-15° in the jaws (`LEAN_RICE`), and the same wrist pitch then tips it further: to 104-110° instead of about 95°.
  It holds the peak for 2 s at full speed (4 s at the default half speed): grains come out in a slug, then trickle.

**Where things go for `--into pot`:**
- the pot's centre 17.5-20.5 cm from the base (the pan axis), from 30° right of straight ahead to 5° left;
- the cup 14-18 cm from the base, 38-50° round from the pot (either side), at least 11 cm from the pot's centre
  (clear of its handles);
- the cup no more than 62° right of straight ahead (beyond that the owner's webcam may not see it).

The plan refuses before anything moves, and says where to put them, if they are elsewhere.

**The rice and the cup:**
- Fill the cup about a third (about 30 ml for a 4.6 × 6.5 cm cup), never more than half. Do not shake it.
- A cup that widens towards its mouth empties better: enter its bottom diameter as `foot_diameter` in
  `pour_cup.json`. In a straight-sided cup at 104-110°, about a quarter to a third of a third-full cup may stay in
  (a static estimate for real rice; the simulated grains heap at only 20-25°, so they all came out).
- The first run with the cup empty, then a little rice over a towel.

**In the simulation** (`python -m home.pour_sim`; the servo model fitted to the owner's arm, the owner's webcam, a
calibration as good as the owner's, one blended motion, no pause, half speed):

| | Command | Success | Failures |
|---|---|---|---|
| Rice into the pot | `--into pot --rice --trials 6 --seed0 12000` | **6/6** | none: everything poured (334-428 grains, the cup 35 % full), nothing spilled; peaks 101-110°, lean 10-15°; the pot moved 0-2 mm; the cup put back upright 3-6 mm from where it stood; 49-52 s a run |
| Beads into a cup | `--trials 6 --seed0 11000` and `--seed0 11200` | 9/12 | 1 not poured, 2 dropped the cup |
| Rice into the pot, before the `--rice` changes | | 0/6 | |

The leaned grasp aims the cup at the centre of the moving pad's top edge. Before that change, on the same seeds, the
cup slipped up to 17 mm along the pad during the pour (seed 12000 came back 29 mm off and moved the pot 12 mm); now
it slips at most 3.4 mm. Each simulated rice run takes 27-66 minutes. The simulated grains slide more easily than
real rice (see above).

All three cup-to-cup failures had the webcam seeing the cup 8.7-13.3 mm from where it stood, which put the cup off the
edge of the 16 mm wide pad. Every trial seen within 6.5 mm succeeded. As with `./cup`, the webcam's accuracy is
what limits the grasp: register the marker page and check the preview's outline on the cup.

**The owner's cup** (tapered: 46 mm across the rim, 32 mm at the foot, 55 mm tall, a 3 mm foot ring, 10 g). The
table above is for straight cups (the simulation's default). A tapered cup is handled like `./cup` handles it:
- first pushed by the fixed jaw's pad to centre it across the jaws (a `centre` step between approach and grasp);
- then closed in two steps (`pourplan.gap_for_edge`), its width taken where the pads' top edges touch it;
- held 4 mm in at the gripper's P gain 32 (about a third of the load limit, estimated) for the 27-30 s of the pour
  plus the pause; the pause prints the gripper's load and temperature;
- the lip at least 20 mm past the target's centre (`LIP_OUT_MIN`).

Enter it in `home_calib/pour_cup.json`:
`{"colour": "yellow", "diameter": 0.046, "height": 0.055, "foot_diameter": 0.032, "wall": 0.0025, "name": "cup with the rice"}`.
For cup to cup, the target in `pour_target.json` is the same with `"colour": "magenta"` and
`"name": "target cup"` (the hot pink cup; keep the pink plate off the table then, as its colours overlap).

In the simulation (`python -m home.pour_sim --owner-cup`; the cup is `pour_sim.OWNER_CUP`, to edit if the cup is
measured again):

| | Command | Success | Notes |
|---|---|---|---|
| Rice into the pot, a third full (212 grains) | `--owner-cup --into pot --rice`, seeds 14000-14006 | **6/6** of 14000-14001 and 14003-14006 | everything poured, nothing spilled; peaks 103-108°, lean 10-15° |
| | seed 14002 | | all the rice in, then the arm nudged the pot 9.7 mm on its way back to rest |
| The owner's cup into the owner's cup | `--owner-cup --trials 12 --seed0 13100` | **11/12** | 13105: a safe stop during the centring push (the webcam 13.3 mm off) |

The straight-cup default is unchanged (cup to cup, seeds 11000-11005: 5/6).

The fake-arm test (`python -m home.test_pour_real`) passes 15/15, including the owner's cup (`owner`).

### First run on the real arm: checklist

From `v2d_demo/` on the Mac, in this order:

1. `git pull` (branch `claude/sharp-hawking-6an1uy`).
2. `./pour --check`. Every line should say `[ok]`. It reads the servos but does not switch them on. It needs the
   "robot webcam" tab open in Chrome, the arm folded at rest, and both cups in view.
3. Optional, no arm needed, about a minute: `~/Documents/Code/lerobot/.venv/bin/python -m home.test_pour_real`.
   It runs the whole program on a fake arm and webcam with your calibration from 2026-12-08. All 15 lines should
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

**What was tested into a cup, 2026-12-12** (before the blended motion; simulation only: the home kit's simulated rig
with the fitted model of your servos, a webcam with calibration errors, the kit's own calibration done by a scripted
person, two cups and 30–45 beads from the pour task's distribution, coloured yellow and red, sizes measured with 1 mm
ruler errors; `python -m home.pour_sim`):

| | Seeds | Success | Failures |
|---|---|---|---|
| Development | 11000–11019 | 20/20 | – (first version 12/20: 7 cups knocked over on the way back to rest, 1 not poured; the fixes are in `results/pour_home/README.md`) |
| Scored once, untuned | 31000–31099 | **90/100** | 9 stopped safely before moving: 5 did not recognise the yellow cup (its shaded side, seen from the webcam, fell outside the yellow preset), 4 refused by the plan (the hand would pass 4–5 mm over the target's rim; in one, the jaw opening to let go would pass 4 mm from the target's side). 1 poured 88 % (the limit is 90 %) at a 94° peak |

Success means at least 90 % of the beads in the target, at most 10 % spilled, the target not knocked over or moved
more than 2 cm, and the cup put back upright on the table (`sim/pour.py`'s scorer). In the scored run no beads were
spilled, no cup was knocked over or dropped, and every cup that was moved was put back upright, at most 7 mm from
where it stood.

The real-arm path (servo bus, webcam tab, prompts, Ctrl-C mid-tilt, `--rest`) was run end to end on a fake arm and
webcam with your 2026-12-08 calibration: `python -m home.test_pour_real`, 15/15 scenarios. That checks the program's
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

## Lid onto a pot (`./lid`, first real run 2026-12-13: missed the knob)

`./lid` picks a lid up by its knob from the table, carries it over a pot along the V2D video's path, hovers about
15 mm above the rim, lowers it onto the pot and lets go. Options are at the top of `v2d_demo/lid`. It stops above the
pot and asks: Enter lowers the lid, or type a correction in mm, "along,across", and it moves there first. The picture
the webcam saw there is saved as `home_calib/lid_pause.jpg`, with the pot's outline (orange) and where the hovering
lid should be (green).

**Set-up:** the pot 16–21 cm from the base (the pan axis), so the gripper can point straight down onto it from about
8 cm up; the lid flat on the table beside it, right side up, 15–25 cm from the base, its edge 3 cm or more from the
pot's handles. The owner's pot is pale green (`pot.json` colour `green`) and the lid white, on the black cloth.

```
./lid --check       # set-up check; nothing moves
./lid --dry         # look and plan only: home_calib/lid_preview.jpg
./lid               # look, plan, ask yes, do it at half speed (--record films it)
./lid --no-flow     # every move from rest to rest, as until 2026-12-13
./lid --rest        # after a stop partway: back to rest, motors off (take the lid out of the jaws first)
```

- **Sizes:** the lid and pot sizes are in `home_calib/lid.json` and `pot.json`. The defaults in `lidplan.py` are the
  owner's lid and pot, from ruler photos and a webcam fit.
- **Webcam exposure:** the webcam must be on a fixed exposure (`python -m home.uvc --saved`; programs do this
  themselves). With auto exposure on the black cloth, the white lid clips to pure white and its outline fit fails.
- **Tests:** `python -m home.test_lid_real` runs it all on a fake arm and a drawn scene: 10 scenarios, including a lid
  6 mm lower and a rim 3 mm higher than planned (`touch`) and a bus without sync reads (`nosync`). It reads the live
  `home_calib/camera.json` and `rest_pose.json`. With the rest pose a real run saved at 21:00 on 2026-12-13 (the
  wrist 3° further folded), `full` fails: its pause correction of -4,2 is refused, a joint 0.5° past its planning
  range. With the rest pose before that it passes (10/10).
- **Simulation:** `python -m home.lid_sim --trials 8 --bus raw_sync --workers 4 [--height-err 10] [--no-flow]
  [--trace]` runs the whole program, from calibration on, on a simulated arm and webcam (see its docstring).

**Run 1 (`home_calib/runs/20261213_014440_lid`):**
- Found the pot and lid (fits 0.85 and 0.89) and went to the knob.
- The jaws closed to 6 mm with no load, so they closed on nothing. The lid did not move.
- In the film the knob is between the jaws in the image, so the jaws closed above it: at least ~10 mm higher than
  planned. Either the arm's height is off (joint zeros) or the lid's height is, or both. One overhead camera cannot tell
  height from a sideways shift along its line of sight. Plate run 1 missed the same way.

**Feeling for the lid (built 2026-12-13; simulated, not yet run on the real arm).** The plan no longer trusts the
absolute height.
- **The knob:** the approach slows to 10 mm/s (at full speed; 5 mm/s at the default half speed) from 6 mm above where
  the pads should reach the dome. If nothing is felt there, it creeps on down up to 15 mm (`PROBE_DEPTH`), less if the
  jaw tips would come within 5 mm of the table.
- **The touch:** the hand's measured height minus its target's (forward kinematics of `q` and `q_des`) rises more than
  3 mm (`TOUCH_MM`) above its lowest value so far, and the hand has stood still (under 0.6 mm in 0.2 s). The
  executor's integral term is frozen while it watches. The arm stops where it is. It was 2 mm, two samples in a
  row, until 2026-12-13 (see [Feeling for touches](#feeling-for-touches-kitrunfeel)).
- **The rest of the plan** is shifted up or down by the difference between the touch and the plan (`shift_z`: the
  IK re-solved along each segment). The return and the abort fade the shift out on the way home.
- **A touch more than 15 mm high** (`TOUCH_HIGH`) is not the lid's dome. It is the knob's top or something else, so
  it backs off and goes home (`landed_on_knob`). The grip check after the close catches a jaw on the knob's top below
  that.
- **At the pot,** the lowering creeps the last 6 mm onto the rim the same way, and on up to 8 mm past it
  (`SEAT_DEPTH`). It lets go where it feels the rim.
- **The lid finder** (`lidsee.py`) now models the lid as a dome on a thin flange, not a flat-topped cylinder. The
  cylinder put the lid 10–14 mm too far toward the camera in the simulation.

**In the simulation** (`lid_sim`, 2026-12-13): the owner-like camera and rest pose, the servo model fitted to the
owner's arm, sync reads, half speed, 8 drawn scenes each.

| setup | seated | the rest |
|---|---|---|
| the default: pause above the pot, answered with Enter (no correction) | 6/8 | 5.4 and 5.7 mm off |
| no pause (`--no-pause`) | 5/8 | 4.2–5.7 mm off |
| lid 10 mm lower than measured, pause | 4/8 | 5–6 mm off, and 12.8 and 15.5 mm in two scenes |
| lid 10 mm higher than measured | 2/8 | the planner refuses 5 scenes (as before these changes) |
| moves not blended (`--no-flow`), 4 scenes | 4/4 | 13–17 stops, 44 s instead of 31 s |
| one-at-a-time reads (6 ticks/s), 4 scenes | 2/4 | 1.2× the planned time, visibly jerkier |

- **No missed grasps** in any of these runs, with height errors of ±10 mm.
  - With no height error the touch came 0–4 mm from the plan: the calibration's own error.
  - With the lid 10 mm off, it measured 6–12 mm, and the grasp and the rest of the plan followed.
- **Every run took its planned time** within 0.1 s (about 31 s at half speed, was 186 s), at 29.5 ticks/s, with 4–9
  stops (the touches, the close and grip check, the release).
- **Seating within about 4 mm is the weak spot.** "Seated" means lying flat on the rim, which takes the lid within
  about 4 mm of centred.
  - Where the webcam puts the pot and the lid has a few mm of error (the calibration's).
  - A wrong lid height also shifts where the webcam puts the lid, along its line of sight. The touch corrects the
    height but not that shift, hence the 12.8 and 15.5 mm runs.
  - On the real arm the pause above the pot is where you correct it ("along,across" in mm).

## Pick a cup up and put it down elsewhere (`./cup --to x,y`, not yet run on a real arm)

New on 2026-12-13. `./cup --to x,y` picks up the small cup (the pour's cup, `home_calib/pour_cup.json`, yellow by
default) and puts it down at x,y: cm in the robot's frame, x forward from the base, y to the robot's left. It is the
pour without the pour, in one blended motion (`cupplan.py`):
1. **approach:** out of the rest pose, over the cup, straight down beside it, the jaws open.
2. **centre** (the default; `--no-center` skips it): the fixed jaw's pad pushes the cup slowly, near its foot (1 cm
   up, rising 8 mm along the wall, the hand leant 4-12° so the pad's lower edge leads), straight out from the base to
   6 mm beyond where the webcam saw it. Then where the cup stands along that line is known to a mm or two. A cup seen
   right is only nudged; one standing further out than seen is not touched. The pad backs off, the hand rises over
   the cup, turns a quarter turn and comes down beside it again. Why: the pads are 16 mm wide, so a cup seen more
   than about 8 mm off along that line is held on a pad's edge and slips out. A cup too near the base for the push
   gets the plain grasp (the run log's `plan.grasp_kind` says `centred` or `plain`).
3. **grasp:** the jaws close on the cup's wall at half its height, the fixed jaw sliding in onto it (the pour's
   grasp). The grip check follows: closed on nothing, it opens and backs off.
4. **lift** straight up 2.5 cm, and the grip is checked again.
5. **carry:** over to the destination in an arch, the cup's bottom at least 4.5 cm over the table at the top (higher,
   and flat-topped, where something stands under the path), the cup upright, the hand turning with the direction;
   then straight down.
6. **put_down** just over the table (the cup drops the last few mm when let go), **release** (the jaws open, the
   fixed jaw comes off the wall, the hand goes straight up), **return** to rest.

It stops only at the end of the push, to close and check the grip, to set the cup down and to let go. There is no
pause. Afterwards it looks again and says how far from the destination the cup stands.

**Where things can be** (`cupplan.WHERE`):
- the cup and the destination 13-21 cm from the robot's base (the pan axis), up to 90° to either side of straight
  ahead;
- the destination not where the folded arm rests: 14 cm or more straight in front of the base (with the 2026-12-08
  rest pose, 16.5 cm or more);
- the destination at least 3 cm from where the cup stands, and 1.5 cm (wall to wall) clear of anything else;
- the cup in the webcam's view: more than about 65° to the right it is not seen.

**The pot.** If `home_calib/pot.json` exists and the pot is not the cup's colour, the program looks for it and keeps
clear of it: the destination must not be on it, and the hand and the cup pass over it with room to spare. The moves
out of and back into the folded rest keep the hand over anything on the table. If the pot stands so close to the
folded arm that the hand is already near it at rest, the hand comes no nearer to it than at rest, and the program
says so.

**Run it:**

```
./cup --check                # set-up check; nothing moves
./cup --to 18,-6 --dry       # look and plan only: home_calib/cup_preview.jpg
./cup --to 18,-6             # look, plan, ask yes, do it at half speed
./cup --to 18,-6 --no-center # the plain grasp, without pushing the cup first
./cup --to 18,-6 --no-flow   # every move from rest to rest
./cup --colour red --to 18,6 # another cup colour (saved in pour_cup.json), then a dry run
./cup --rest                 # after a stop partway: back to rest, motors off (take the cup out first)
```

A destination whose first number is negative needs the `=` form: `--to=-5,20`.

**In the simulation** (`python -m home.cup_sim --workers 4 [--with-pot] [--no-center]`: the owner's webcam and
folded rest, the servo model fitted to the owner's arm, a calibration as good as the owner's, the pour's cup, 4.2-5 cm
across and 6-7 cm tall):

| | Seeds | With the centring (default) | Plain grasp (`--no-center`) |
|---|---|---|---|
| The cup alone | 17000-17011 | **12/12** | 11/12 (1 set down off target) |
| With the pot on the table (`--with-pot`) | 17100-17115 | **16/16** | 12/16 (3 off target, 1 knocked the pot) |
| With the pot, the seeds used while developing | 14100-14107 | **8/8** | 5/8 (2 off target, 1 not upright) |
| All | | **36/36** | 28/36 |

Success means the cup standing upright (under 10°) within 15 mm of the destination, the gripper open and away, and
the pot moved less than 10 mm. All 36 runs used the centring. The push moved the cup in 26 of them (median 7 mm, at
most 14 mm), at most 54 mm/s; the cup rocked at most 4.5° and never tipped. The centring costs time: a run takes about
46 s at half speed instead of 33 s, with 9 stops instead of 6. Every run took its planned time at 29.5 control ticks a
second; no joint is planned faster than about 90°/s.

**The owner's cup** (`--owner-cup`: tapered, 46 mm across the rim and 32 mm at the foot, 55 mm tall, 10 g; same
seeds, `--workers 3`):

| | Seeds | With the centring (default) | Plain grasp (`--no-center`) |
|---|---|---|---|
| The cup alone | 17000-17011 | **12/12** | 9/12 |
| With the pot | 17100-17115 | **16/16** | 11/16 |
| With the pot, the seeds used while developing | 14100-14107 | **8/8** | 5/8 |
| All | | **36/36** | 25/36 (9 off target: the cup slid sideways in the jaws, 17-210 mm off; 2 not upright) |

With the first grasp (squeeze shut, hold 16 mm in) this cup failed 6 of 6 either way. A tapered cup now gets the
pour's tapered grasp: the moving pad's top edge waits 4 mm outside the wall while the fixed jaw slides in, then
closes over 0.8 s to 8 mm inside the cup's width, not shut (`cupplan.SQUEEZE_IN`). It is held 6 mm in
(`cup.HOLD_SQUEEZE_TAPERED`; straight cups 16 mm), with the gripper's P gain left at LeRobot's 32 instead of 64:
the squeeze is P times the jaws' shortfall, and at 64 it would be near the cap, too much for a thin cup. The jaws
stop short of shut (about 42 mm) even when they miss, so a missed tapered cup is caught by the gripper's load, not
its gap. Straight cups are planned as before. The push on the light cup moved it in 26 of 36 runs (median 7 mm, at
most 14 mm, at most 22 mm/s); it rocked at most 5.4° and never tipped or skidded away. With the centring a run
takes about 46 s instead of 34 s, with 10 stops instead of 8.

The simulated cup is rigid: how a real thin cup gives under the squeeze is not modelled, and the real gripper load
at this gentler squeeze has not been measured. If a good grip reads 8 % or less, the check calls it a miss and the
arm lets go and goes back to rest (a safe stop). If the real cup is squeezed too hard, lower `HOLD_SQUEEZE_TAPERED`
(`cup.py`) and `SQUEEZE_IN` (`cupplan.py`).

The fake-arm test (`python -m home.test_cup_real`) passes 10/10, including the owner's cup held 6 mm in at P 32
(`owner`) and missed (`ownermiss`: no squeeze on the gripper).

**Why the plain grasp fails: where the webcam puts the cup.** In every plain-grasp failure the cup was seen
6.7-12.5 mm from where it stood (with the true camera, under 1.5 mm). The jaws then held it on the moving pad's lower
edge, and it slid out during the carry. The plain grasp tolerates about ±8 mm along the line from the base and about
10 mm towards the fixed jaw. The simulation's calibration error gives a median 5.2 mm error on the cup (10 % above
9.5 mm); the owner's real calibration is about 3 mm, and on the real arm `firm_grip` holds harder than the
simulation's grip. The centring takes most of that error out. Watch the push and the grasp: Ctrl-C if the push tips
the cup, or the jaws close near its bottom edge or on its rim.

## The simulators: a program tried without the arm

`lid_sim`, `plate_side_sim`, `pour_sim` and `cup_sim` run the real program (the same `run()` the launcher calls, with
`--execute`) on a simulated arm, table and webcam (MuJoCo, the SO-101 model). A scripted person does the hand steps.
Each trial is scored from the simulator's true state, which the program never sees. No hardware is needed. From
`v2d_demo/`, with the LeRobot venv's Python:

```
python -m home.lid_sim --trials 8 --bus raw_sync --workers 4 [--pause] [--height-err 10] [--no-flow]
python -m home.plate_side_sim --owner --trials 12 --seed0 53000 --workers 4 [--lift-err 1.5] [--pause] [--no-flow]
python -m home.pour_sim --trials 6 --seed0 11000 --workers 2 [--owner-cup] [--into pot] [--rice] [--pause] [--no-flow]
python -m home.cup_sim --trials 8 --workers 4 [--owner-cup] [--rice] [--with-pot] [--no-center] [--no-flow]
```

Add `--out DIR --trace` to keep each trial's preview pictures and the hand's path. On a machine without a screen,
put `MUJOCO_GL=egl` in front. A trial takes from a few seconds to about a minute; `--workers` runs several at once.

What they model, so that the problems seen on the real arm show up in the simulation too:
- **The owner's webcam:** placed where the owner's is (about 59 cm above the table, behind the robot's base, looking
  forward and down; a narrow 31° vertical field of view), moved a little in each trial. It renders colour pictures
  only, with sensor noise. (`--camera random` in `lid_sim` and `pour_sim`: a random place instead.)
- **The owner's rest pose:** folded, the palm lying on the arm's own shoulder (`home_calib/rest_pose.json`).
- **The servos** (`--servo fitted`, the default): the model fitted to the owner's arm (`results/servo_fit/`): its
  speed and acceleration caps, stiffness, damping and stick-slip friction, so the arm lags, sags under gravity and
  sticks for a moment at a creep, as the real one does. Its readings go through a hidden joint map (offsets, and
  joints counting the other way) that the kit must measure. `--servo none`: ideal servos.
- **The servo bus:** every read and send takes time, as on the real arm. `raw_sync` (one read for all six servos,
  about 30 control ticks a second) is the arm today; `raw_serial` (six one-at-a-time reads, 6 ticks a second) is how
  every real run went until 2026-12-13. `lid_sim`'s default is still `raw_serial`: pass `--bus raw_sync`.
- **Calibration error:**
  - `plate_side_sim`, `pour_sim` and `cup_sim` (`--calib good`, the default) use a calibration as good as the
    owner's real one (`simstats.good_calibration`): the webcam turned about 0.25° and moved about 3 mm (standard
    deviations, about each axis), its focal length 0.5 % off, each joint's zero 0.3° off. The printed marker page
    should do as well.
  - `lid_sim`, and `--calib stickers` in the others, run the kit's own step 3 (8 sticker touches by the scripted
    person). With the owner's narrow, far webcam that leaves the far side of the table 1-4 cm off.
  - The person measures the objects with a ruler (1-2 mm off). `--height-err` (`lid_sim`: the lid's height off by
    that many mm) and `--lift-err` (`plate_side_sim`: the shoulder lift's zero off by that many degrees) add more.
- **The objects,** shaped and coloured like the owner's, sizes drawn a little differently in each trial:
  - lid: a white dome lid with a knob, a pale green pot with two handles, a dark table;
  - plate: the pink plate with its thin overhanging rim, the white rack with its dividers pointing at the base
    (`--owner`: `rack.json` and `plate.json` as measured);
  - pour: the yellow cup with 30-45 beads (`--rice`: rice-like grains, small and with friction, that heap) into a red
    cup or into the pot (`--into pot`);
  - cup: the pour's small cup, empty or with rice (`--rice`), alone or with the pot on the table to keep clear of
    (`--with-pot`).

Each trial prints its result and how smoothly it moved (`simstats.py`): control ticks per second, the run's time
against the plan's, stops (the hand at rest between two moving stretches) and judder (dips of the speed that are not
stops).

What they cannot tell: the real grip (printed jaws on a smooth cup, the plate sagging in the pinch), the real lens's
distortion, real paper and real rice, and the owner's printer.

The results are with each program: [the lid](#lid-onto-a-pot-lid-first-real-run-2026-12-13-missed-the-knob),
[the plate](#plate-into-a-dish-rack-plate-the-side-pinch-ran-on-the-real-arm-2026-12-13-changes-since-simulated),
[the pour](#pour-from-a-small-cup-into-a-cup-or-the-pot-pour-not-yet-run-on-a-real-arm),
[the cup](#pick-a-cup-up-and-put-it-down-elsewhere-cup---to-xy-not-yet-run-on-a-real-arm).

