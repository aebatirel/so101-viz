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
   still hold something. It counts as "at rest" only within 4° of the pose the run started from: stopped low over the
   tray, the arm's fingers are as low as at rest, and the bowl mover's test (`auto.at_rest_pose`) would take that for
   rest and switch the motors off.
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
