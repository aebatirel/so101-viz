# Mug into the basket, handle forward, home kit, simulated trials

These are trials of `home/mug.py` (the webcam and SO-101 version of the mug task) in the home kit's simulated rig
(`home/mug_sim.py`):
- the fitted model of the owner's servos, at speed 0.5;
- a simulated webcam at a random place with an unknown focal length, calibrated by the kit's own steps 1 and 3 with a
  scripted person (pan zero up to about 6° off, focal length up to about 20%);
- the mug task's scenes (`sim/mug.py`, which draws them as `sim/pick_place.py`): a mug with a handle, radius
  19–26 mm, height 55–70 mm, 20–80 g, friction 0.5–1.1, 12–21 cm from the base at an azimuth of −40° to +20°, the
  handle any way; a basket with a 12 × 12 cm inside and 3 cm walls at (2, 18.5) cm. Drawn again until the mug is clear
  of the folded arm. The mug is yellow and the basket green (the program's defaults);
- the owner's ruler: the mug 1 mm (height 0.5 mm), the handle 1 mm (thickness 0.5 mm), the basket's heights 1 mm, its
  wall 0.5 mm, its inside 1 mm. `basket.json` says `shape: box` (except where noted).

Success is `sim/mug.py`'s scorer, unchanged: the mug's bottom centre inside the basket's inside (and below 3 cm),
tilted under 20°, its handle within 20° of +x. Failure labels: the program's (perception, unreachable, grasp_miss,
dropped, stopped; a mug put back after the retry counts as unreachable) or the scorer's (dropped, outside_basket,
tipped, handle). The program never reads the simulator's state; the mug's pose in `trials.json` (`mug_trace`,
`handle_seen.err_deg` and the like) is read only by the scorer and the diagnostics.

One change to the simulator's settings against `sim/mug.py`'s scenes: MuJoCo's no-slip solver
(`noslip_iterations = 5`), as `home/plate_sim.py` sets it for the plate (from `sim/rack.py`). Without it the mug slid
down through the jaws and dropped during the 20–40 s that a half-speed run holds it (dev seeds 10001–10003, with no
slip on a real pinch to explain it); with it the same seeds held. The full simulation's mug task does not set it (it
holds the mug for a few seconds).

All runs used this container's CPU (2 worker processes), at no cost. Every command ran from `so101-viz/v2d_demo` with
`MUJOCO_GL=egl`.

## Scored once on fresh seeds (untuned)

```
cd so101-viz/v2d_demo
MUJOCO_GL=egl python3 -m home.mug_sim --trials 100 --seed0 30000 --servo fitted --workers 2 --out <scratch dir>
```

Code at commit 606c4e4 (frozen; run once, 19:30–19:55 UTC on 2026-12-12). **77/100 placed.**

| Failure | n | Seeds | What happened |
|---|---|---|---|
| unreachable | 17 | 30003, 30006, 30025, 30036, 30053, 30057, 30065, 30070, 30087; 30029, 30032, 30060, 30067; 30034, 30045, 30047, 30075 | Refused before moving; the arm did not move. 9: the carry over to the basket next to the base (at 2, 18.5 cm) tracked more than 4 mm off with the gripper leaning only 3–6° (the planner's limit; the lean allowed is 12°). 4: a joint would have moved faster than 120°/s (an IK jump; 2 of them with the handle's direction unsure, where the plan must serve both directions). 4: the gripper could not point straight down above the mug (3 at 20.7–20.8 cm, the edge of the scenes' range; 1 at 13.1 cm). |
| perception | 3 | 30054, 30088, 30089 | Refused before moving. 30088, 30089: the folded arm hid the basket from the webcam (all but a corner; `preview_30089_half.jpg`). 30054: the mug's outline matched only 54% (the threshold is 60%). |
| handle | 3 | 30004, 30005, 30068 | Placed in the basket, upright, the handle 20.7°, 108° and 166° off. All three had a handle the first look could not see (two directions kept), and the look in the air failed: 30004 did not see the handle either, and the guessed direction's middle was 20.7° off; 30068 did not find the mug in the air at all and guessed the wrong direction; 30005 saw the handle in the wrong place in the air (both directions it kept were wrong) and the program took the edge of the wrong sector. |

So 20 runs stopped before moving and 3 put the mug in the basket with its handle wrong. None dropped, tipped or
missed the basket. Of the 80 runs where the arm moved, 77 succeeded: 44/44 where the first look saw the handle, 33/36
where it did not (the look in the air decided 30 of these; 2 were put back and taken again from the other side,
30020 and 30024, both then placed). Handle error over the 80 placed: median 2.7°, 90th percentile 13.4°; the mug's
bottom centre 13.4 mm from the basket's centre (median, at most 29.6 mm). The first look did not see the handle in
41 of 100 (this simulation's webcams are often lower than the owner's; see the fake-arm test).

The development seeds (20/20) were easier than these: one refusal came up there (10000, the carry to the basket next
to the base, fixed by letting the gripper lean, t9), but not every way the carry near the base, or a mug at the edge
of reach, can fail. Not tuned on these seeds, and not run again.

After the scored run, one line of `home/mug.py` changed (commit after 606c4e4): the colour the preview draws the
basket's inside in (orange, while its legend says blue). It changes nothing else; the fake-arm test was run again
after it (11/11, `test_mug_real.log`).

## Development (seeds 10000–10019)

Every development run, in order. The early ones ran on working code that was committed only later; their trial files
were not kept (only the ones listed under Files), and their results are as printed.

| Run | Code | Command | Result | What it showed, and the change after it |
|---|---|---|---|---|
| t1 | working copy before da62bea | `--trials 1 --seed0 10002` | 0/1 grasp_miss | Closing the jaws fully pressed the moving jaw's tilted pad onto the rim and tipped the mug. Closed 4 mm inside its width instead (the full simulation's SQUEEZE). |
| t2 | working copy | `--trials 4 --seed0 10000` | 0/4 (1 unreachable, 3 dropped) | The mug slid down through the jaws during the long hold; the look in the air did not find the mug (the arm hides most of it). Held 8 mm inside the gap after the check (plate.py's GRIP_SQUEEZE); fitted the held mug's place near where the arm says it is. |
| t3 | working copy | `--trials 4 --seed0 10000` | 0/4 (1 unreachable, 3 dropped) | Still sliding, with the jaw holding: the soft-contact creep. |
| t4 | working copy, `MUG_SIM_NOSLIP=5` | `--trials 2 --seed0 10002` | 2/2 | The no-slip solver stops the slide. Kept (above). Grasps up to 40° off square to the handle; the put-back and second grasp when the handle's turn is out of the wrist's range. |
| t5 | working copy | `--trials 6 --seed0 10000` | 4/6 (unreachable, handle) | 10000: no grasp serves both handle directions near the base. 10001: the look in the air was 22° off. |
| t6 | working copy | `--trials 10 --seed0 10000` | 8/10 (unreachable, handle) | The look in the air is less accurate than a clear first look (diagnostic: up to 96° off). Plan for one direction when no grasp serves both. |
| t7 | working copy | `--trials 10 --seed0 10000` | 8/10 (unreachable, handle) | The held mug's body fitted first (a grid search), then its handle; the first look used when it was clear, the look in the air only to pick between the two directions, kept within the first look's sector. |
| t8 | da62bea | `--trials 10 --seed0 10000` | 9/10 (unreachable) | 10000: near the base the wrist flex stops before the gripper points down at the carry height. The carry may lean (rimgrasp.py's weight, at most 12°). |
| t9 | da62bea + the lean | `--trials 20 --seed0 10000` | 19/20 (handle) | 10017: the handle not seen in the air: `finder.colour_mask`'s 5 × 5 opening erased it (4–6 px thick). The handle's evidence taken without the opening. |
| t10 | c5bb3c4 | `--trials 20 --seed0 10000` | **20/20** | |
| dev_606c4e4 | 606c4e4 (the scored code) | `--trials 20 --seed0 10000 --workers 2` | **20/20** | After the real-path fixes (the fake-arm test): the fixed jaw steps off the mug before rising, the rise may lean, place spots beyond 20 cm cost room, a strict rest test. Same outcome per seed as t10. |
| dev_any_606c4e4 | 606c4e4 | `--trials 20 --seed0 10000 --workers 2 --shape any` | 14/20 (6 unreachable) | The tray's way of finding the basket (the outline as seen) on this small basket with 3 cm walls next to the base: the dark wall faces and the arm hide too much of it, so the mug and its handle did not fit inside what was seen; it never put the mug in the wrong place. The README advises `shape: box` for such a basket. |

All dev commands: `MUJOCO_GL=egl python3 -m home.mug_sim <options> --out <scratch dir>` (t1–t9 with one worker or
two). The table above is the diagnosis in short; the code changes are also described in the commit messages of
da62bea, c5bb3c4 and 606c4e4.

dev_606c4e4 in numbers (20 placed): handle error median 3.0°, 90th percentile 6.7°, largest 10.3°; the mug's bottom
centre 15.4 mm from the basket's centre (median; at most 23.7 mm, the inside being ±60 mm). The first look did not see
the handle in 9 of 20; the look in the air decided 7 of them; 2 (10001, 10012) were put back and taken again from the
other side, then placed.

## Fake-arm test of the real path

`python3 -m home.test_mug_real` at 606c4e4: 11/11 scenarios pass (check, dry, colour, cancel, full, hidden, ctrlc,
carry, miss, notrest, missing). See `home/README.md`, the mug section.

## Files

- `dev/dev_606c4e4.log`, `dev/dev_606c4e4_trials.json`: the scored code's development run (printout, every trial:
  scene, calibration errors, the program's log, the mug's trace by segment, the score).
- `dev/dev_c5bb3c4_trials.json`: t10.
- `dev/dev_any_606c4e4.log`, `dev/dev_any_606c4e4_trials.json`: the `--shape any` run.
- `fresh_30000/fresh_30000.log`, `fresh_30000/trials.json`: the scored run (printout; every trial as above).
- `fresh_30000/preview_<seed>_half.jpg`: the three handle failures and a basket hidden by the arm, half size (the
  program's preview: green the mug, red and orange the handle's possible directions, cyan the basket, magenta the place
  and the path; at the scored commit the basket's inside is drawn orange).
- `test_mug_real.log`: the fake-arm test's printout after the preview fix.
