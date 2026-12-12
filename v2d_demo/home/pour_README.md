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
