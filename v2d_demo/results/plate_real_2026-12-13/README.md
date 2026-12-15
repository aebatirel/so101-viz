# Real-arm plate-to-rack runs, 12-13 Dec 2026: trajectories as run, and their plans

This export is read-only. The arm did not move, and no program parameter or skill file changed. It contains every
plate run logged on 12 and 13 Dec (`home_calib/runs/*_plate.json`; the 13 Dec bundle's `real_runs/logs/` holds
byte-identical copies). For each of the 8 runs that moved the arm it gives:

- the arm as run, from the log's executor entries;
- the plan, re-planned offline with the code the run used, and checked against the logged plan;
- the numbers in Appendix B's units;
- the film times of each event.

Run numbers follow the lead session's count to the owner. The "13 Dec" runs ran just after midnight (00:15-00:50
local, UTC+3), straight after the 12 Dec ones.

## The successful runs: 7 and 8

**Runs 7 (`20261213_004659`) and 8 (`20261213_004945`)** are the two runs that left the plate in the slot. Both
used the side pinch: the jaws went 13 mm in under the rim, and the plate was lowered until its lowest point was
4 mm below rack.json's floor guess before the jaws opened.

- **What happened:** the arm lifted the plate, stood it on edge, carried it over the rack and lowered it into the
  slot.
- **End state:** after the hand left, the plate stayed in the slot leaning on the next divider: not upright, and
  not flat (the webcam film's last frames).
- **How it was judged at the time:**
  - the lead session told the owner the plate was standing ("leans a little against the arch");
  - the owner replied "not really its kinda okay";
  - the program's after-check found the plate off the table, with 14 % and 9 % plate colour in the slot.
- **Note:** the request said 13 Dec "left it standing 0 of 4". By the films it is 2 of 4 (runs 7 and 8, leaning);
  runs 5 and 6 ended lying flat. Which count is right depends on what "standing" means.

`successful_runs_7_8.png` shows both: height over the seat against share of the carry, and a side view in the rack.

| run 7 / run 8 | plan | as run |
|---|---|---|
| peak height (D) | 0.883 / 0.881 | 0.900 / 0.894 |
| share at 95 % of the peak | 0.357 / 0.344 | 0.361 / 0.346 |
| share at which the plate is 90 % turned up | 0.341 / 0.328 | 0.340 / 0.331 |
| hover height (D) | 0.864 / 0.863 | 0.863 / 0.862 |
| carry, s (at speed 0.5; operator pause removed) | 31.1 / 32.4 | 30.9 / 32.2 (pause 1.7 / 1.4) |
| TCP height when the jaws open, mm | 97.9 / 97.9 | 97.7 / 97.7 |
| plate's lowest point minus slot floor at release, mm | −3.9 / −3.9 | −4.2 / −4.2 |

Film times for run 7 / run 8 (s on the webcam film's clock; full table in `events.csv`):

| event | run 7 | run 8 |
|---|---|---|
| plate leaves the table | 31.4 | 30.9 |
| plate above the slot | 54.8 | 55.5 |
| set down | 63.0 | 63.6 |
| jaws start opening (commanded) | 65.4 | 66.1 |
| jaws open (measured) | 66.0 | 66.7 |

The films are not committed (each is 47 MB):

- here: `home_calib/runs/20261213_004659_plate/webcam.mp4` (86.9 s) and `…_004945_plate/webcam.mp4` (87.7 s);
- in the 13 Dec bundle, re-encoded: `real_runs/videos/20261213_004659_plate_webcam.mp4` and
  `…_004945_plate_webcam.mp4`;
- also in `~/Movies/so101_runs/2026-12-13_plate_side_grip/`.

## All runs that moved the arm

Every one was started with `./plate --record --yes`, which runs `python -W ignore -m home.plate --execute --record
--yes`. All used the defaults: speed 0.5, pause above the slot on, no `--slot-cm`. `plate.py` has no `--aim`. At
the pause the answer was always Enter, with no correction typed.

| run | id | planner | code (see below) | what happened |
|---|---|---|---|---|
| 1 | 20261212_224539 | brim grasp, "across" | d16216b | Grasp missed: the jaws stopped at 7.7 mm on the 20 mm brim, so they slipped off it. Backed off. |
| 2 | 20261212_230613 | brim grasp | d16216b | Closed on nothing. The outer jaw pushed the plate about 12 mm. Backed off. |
| 3 | 20261212_232042 | brim grasp | d16216b | Closed on nothing. The jaws landed on the rim and the plate squeezed out sideways. Backed off. |
| 4 | 20261213_001523 | side pinch, "along" | 0ff62ec + rec_2115 | The pinch held (2.07 %), but the grip check's threshold (2.27 %) called it a miss. Let go and backed off. |
| 5 | 20261213_002036 | side pinch, 10 mm in, seat +8 mm | 0ff62ec + rec_2115 | Carried and set down, then let go about 7 mm above the floor. It tipped over 80.5–80.7 s, about 3 s after opening, and ended lying flat on the dividers. |
| 6 | 20261213_003942 | side pinch, 35° grasp, 10 mm in, seat +8 mm | 0ff62ec + rec_2139 | Let go about 7 mm above the floor. Fell flat onto the arches at 66.0–66.3 s, about 0.5 s after opening. |
| **7** | 20261213_004659 | side pinch, 13 mm in, seat −4 mm | 0ff62ec | **Stayed in the slot, leaning.** |
| **8** | 20261213_004945 | same | 0ff62ec | **Stayed in the slot, leaning.** |

Ten more logs moved nothing:

- 7 dry runs (`./plate --dry`): 12 Dec 22:40, 22:58, 23:05, 23:14, 23:19; 13 Dec 00:37, 00:49;
- 1 no-plan (12 Dec 22:56: the plate was too close to the robot);
- 2 stopped at the start-up camera check before the arm moved (13 Dec 00:14, 00:26).

They are all in `runs.csv`, which gives for every run:

- time, command and flags;
- code, planner, the logged plan summary;
- `plate.json` and `rack_used`;
- the execution dict (grip readings, firm grip, shift, stop reason);
- the after-check;
- the film and its length;
- one line on what happened.

## Files

| file | what |
|---|---|
| `runs.csv` | one row per plate log (18) |
| `run_<id>_arm.csv` | arm as run, one row per logged executor tick (the log keeps every 5th tick of 30 Hz, so about 6 Hz) |
| `run_<id>_plan.csv` | the re-plan in 10 ms samples |
| `run_<id>_metrics.json` | the re-plan check (diffs, worst commanded-joint difference), the segment start times on the film's clock, `rack_used`, `plate_spec`, the plate's centre in the hand (`loc`), and the numbers below |
| `numbers.csv` | page units, planned and as run, per run |
| `events.csv` | film times per run |
| `run_<id>_height.png` | height (D) against share of the carry, plan and as run |
| `side_view.png` | side view of all runs in the rack |
| `successful_runs_7_8.png` | runs 7 and 8 only |
| `code/` | `export_all.sh` (rebuilds this folder), `export_run.py`, `summarize.py`, and the two patches that rebuild the uncommitted planner states |

**`run_<id>_arm.csv` columns:**

- `t_s`: the film's clock. Segment starts come from the film's captions; hover starts right after the carry.
- `t_seg_s`, `segment`.
- `q_cmd_*_rad` and `q_meas_*_rad`: the 6 commanded and 6 measured joints, in model radians (pan, lift, elbow,
  wflex, wroll, jaw).
- `tcp_cmd_*`, `tcp_meas_*`: TCP x, y, z in metres, forward kinematics of each, in the robot frame (origin on the
  table under the pan axis, x forward, z up).
- `plate_cmd_*`, `plate_meas_*`: the plate's centre, TCP + R·loc.
- `*_tilt_deg`: the plate's tilt from vertical; 0 is on edge, 90 is flat.
- `*_lowest_z_m`: the plate's lowest point.
- `plate_in_hand`: 1 from `turn_up` to `insert`.

**`run_<id>_plan.csv` columns:**

- `t_s`: plan time at full speed, 10 ms steps;
- `t_at_run_speed_s`: `t_s` / 0.5;
- `segment`, TCP x, y, z;
- plate centre x, y, z, tilt, lowest point;
- `plate_in_hand`, `q_jaw_rad`.

## Definitions

- **Height:** the plate's centre above its planned seated centre, divided by D (103 mm). The seated centre is the
  plan's plate centre at the end of the insert's descent.
- **Share of the carry:**
  - 0 = lift (the first `turn_up` tick); 1 = set-down (the last tick at which the commanded arm still moves in
    `insert`, before the wait).
  - The operator's pause above the slot is removed from the as-run time.
  - As-run set-down is found on the 6 Hz log, so it can be up to 0.17 s early.
- **Turned up 90 %:** from flat (90°) to the set-down tilt: 0° for the side pinch; 5° or 10° for the brim plans,
  which insert leaning.
- **Hover height:** at the end of the `hover` segment.
- **Jaws open:**
  - the first tick at which the commanded jaw has opened by 0.02 rad from its set-down value;
  - "jaws start opening (commanded)" in `events.csv` is the start of the `release` segment;
  - "jaws open (measured)" is the first tick at which the measured jaw opened by 0.02 rad.
- **Gap at release:** the plate's lowest point minus `rack_used.floor` (15 mm, rack.json's floor guess) at that
  tick.
- **"Peak share" is not reported.** The carry is a flat plateau, so the share at which the curve first reaches
  95 % of the peak is given instead.
- **The plate is not tracked.** Its pose is the planner's in-hand model: the plate fixed in the jaws as planned
  (TCP + R·loc).
  - At the side pinch's lift the jaws are tilted 20° (35° in run 6) while the real plate still lies flat. Until it
    pivots up, the model puts the plate partly through the table.
  - The plots draw that stretch grey dotted, or leave it out of the side views.
  - `in_hand_model_clear_of_table_from_share` in `numbers.csv` says where the model becomes valid (share
    0.07-0.10).
  - In simulation the plate also sagged 9-15° in the pinch. Nothing measured the real plate's sag, so the as-run
    plate is "where the jaws were, with the plate as planned in them".

## Code commit of each run, and the re-plan check

None of the plate runs used a clean commit. The re-plans used the planner state each run had, established like
this:

- **12 Dec, runs 1-3:**
  - `d16216b`: the plate planner files are unchanged from there to the branch head at run time (`4edf5d4`).
  - The working tree also had uncommitted pause-prompt edits to `plate.py`. They don't touch the planner and are
    not reconstructed.
- **13 Dec:**
  - `sideplan.py` was uncommitted until `0ff62ec` (13 Dec 13:16). The lead session edited it between the runs.
  - From that session's transcript I took every write to the planner files between the runs and the commit.
    Reversing the later ones gives:
    - **rec_2115** (runs 4 and 5): `PHI_GRASP` 20/25/30°, `MAX_SKEW` 4°, `S_IN` 10 mm, `SEAT_LOW` +8 mm, both
      wrist rolls tried (no `side_roll_deg`);
    - **rec_2139** (run 6): `S_IN` 10 mm, `SEAT_LOW` +8 mm.
  - Runs 7 and 8 match `0ff62ec` as committed. Nothing in the planner changed after them.
  - The patches are `code/0ff62ec_to_rec_2115.patch` and `code/0ff62ec_to_rec_2139.patch`.
  - Between runs 4 and 5, `plate.py`'s grip-check threshold changed (the fix for run 4's false miss). It does not
    affect the plan.
- **Inputs:**
  - `q0` is the first commanded joint vector in the log (the plan starts at q0).
  - The joint map is the identity map in `home_calib/joint_map.json`. At 00:19 only a gripper note was added, so
    runs before that use the earlier copy, which is the same map.
  - The limits come from `my_follower.json` (unchanged since October).
- **Check:**
  - For all 8 runs, every logged plan check matches the re-plan: duration, carry clearance, IK errors, joint
    speeds, jaw margins, skew, `loc`, the tilts tried.
  - At every logged tick (exact tick index), the commanded joints match the re-plan to within 0.006°, which is the
    log's 4-decimal rounding.
  - With `0ff62ec` as committed, runs 4-6 do **not** match (for example `loc` −55 vs −58 mm, the hand over the rack
    15 vs 29 mm). That is how the edits were found.

## Commands

```
git fetch origin
git worktree add -b claude/plate-real-export-2026-12-15 <wt> origin/claude/home-kit-2026-12-13
git archive d16216b | tar -x -C <work>/code_d16216b;  git archive 0ff62ec | tar -x -C <work>/code_0ff62ec
# the transcript of the lead session that ran the plate runs (Claude Code project folder, session 4b245338):
#   listed every Edit/Write and every Bash write to sideplan/plateplan/plate/planner/executor/rig/rimgrasp/
#   skill_rack between 12 Dec 19:00 and 13 Dec 10:20 UTC, then reversed the post-run ones by hand (the patches)
cd v2d_demo/results/plate_real_2026-12-13 && ./code/export_all.sh .
#   = for each run: python export_run.py --code <code dir> --log <runs>/<id>_plate.json \
#       --captions <runs>/<id>_plate/captions.json --joint-map <joint_map.json> --out . --tag <code>
#     then python3 summarize.py --runs <runs> --out .
```

The film times of the falls (runs 5, 6) and the end states come from looking at the films' frames (10 fps) around
the release. There was no tracking.

## What could not be recovered

- **`plate.py` at run time:** only the planner state was rebuilt and verified. Its uncommitted run-flow edits
  (pause prompt, camera follow, grip-check thresholds) were not reconstructed.
- **The arm traces are about 6 Hz,** not 30 Hz: the log keeps every 5th executor tick.
- **The plate itself** (sag in the pinch, the pivot at the lift, the angle it rests at in the slot) was not
  measured. The lean of runs 7 and 8 is from the overhead film only.
- **The dry runs** logged no joint reading, so they were not re-planned. `q0` is unknown for them.
- **The owner's phone video of run 6** (`IMG_4241.mp4`, in the bundle's `real_runs/phone_videos/`) is not synced
  to the webcam film.
