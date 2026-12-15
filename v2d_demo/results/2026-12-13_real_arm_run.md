# Real-arm lid runs, 2026-12-13 evening (side session "Real arm: check marker, run lid and plate")

**Result:** the lid never went onto the pot fully on its own. Run 2 got it there with the owner's help (they slid the pot under the hovering lid). Runs 4–7 died on servo-bus dropouts, which the follow-up session traced to a failing gripper servo (ID 6).

Arm: SO-101 follower, 12 V, port `/dev/tty.usbmodem5B3E0890521`. Program: `./lid` in `so101-viz/v2d_demo`, at 50 % speed. Logs: `home_calib/runs/<stamp>_lid.json`, plus a folder with the webcam video for recorded runs.

## 1. Webcam and marker calibration

| Step | What was done | Outcome |
|---|---|---|
| Arm-based webcam calibration | `home.pose_shots --execute`, 13 poses. Fit of the camera's 6 DoF and focal length (no distortion) to the auto-found fingertips (σ 5 px) plus the page's 24 ChArUco corners (σ 0.5 px). Shot LO4 dropped as a 38 px outlier. | f 1621 px; camera centre ≈ (−26.4, −6.0, 78.1) cm; leave-one-out at fingertip height: median 5.4 mm, max 10.5 mm. Pot fit 0.90, lid fit 0.87. |
| Fingertips only (failed) | The same fit without the page | Correct at 8–24 cm height but 10–13 % off in scale at the table: pot, lid and page all looked too big, and the lid fit fell under 0.80. Rejected. |
| Marker page | Registered from one frame | Square 35.02 mm (100.0 %), fit 0.66 px. Page centre (48.9, −33.4) cm, yaw −83.4°. |
| Camera check at run start | `marker.camera_at_start`; falls back to `lid.camera_check` (follow the reference image) when the predicted σ is above 2.0 mm | The marker's σ was 1.7–2.2 mm across runs, so it switched between the two methods. Both agreed on the pot to within 1–2 mm. |
| Webcam bumped (~21:30) | The follow method read the pot 6 mm off (view shift 22.7 px). I recomputed `camera.json` from the marker and reset `camera_ref.jpg`. | Afterwards the view shift was 0.3–2 px per run. |

Backups in `home_calib/`: `camera_2026-12-13_{before-marker,page-outline-fit,tips-only}.json`. Pose shots are in `home_calib/pose_shots_1213b/`.

## 2. Runs (dry runs left out unless they show something)

| # | Stamp | Pot / lid fit | Result | Why |
|---|---|---|---|---|
| – | 204735 | 0.84 / 0.76 | not_found | Lid fit too low |
| – | 205002 | 0.91 / 0.87 | no_plan | Lid 30 cm and pot 23 cm away: out of reach; the owner moved them |
| 1 | 205350 | 0.90 / 0.87 | "dropped" (false alarm) | Touched the knob 13 mm higher than planned. Grip 11.1 mm after closing, 9.3 mm after the carry (load 58 %, 838 mA, 31 °C), still holding the 14 mm knob. `GAP_NOTHING` 10 mm called that "closed on nothing" and the run stopped over the pot. The owner pulled the lid out; `--rest` fine. |
| 2 | 210016 | 0.90 / 0.87 | crash; the lid ended on the pot with help | Felt no knob down to −15 mm, but grip 11.1 mm. The hover was ~8 mm too far out and 3–5 mm to the robot's right. Every pause correction was refused (§4). Paused ~13 min in `firm_grip` (P 64, 85 % cap; gripper reached ~56 °C). The owner slid the pot under; 0.5 s into the lowering, `shoulder_pan (id 1) is not answering`. All six servos then had **torque 0** (a reset). The log has `result` None. |
| 3 | 213414 | **0.73** / 0.87 | cancelled at the prompt | Pot fit stuck in a bad local optimum (phi 85°, centre ~1 cm off). Led to the re-look fix (§3). |
| 4 | 213724 | 0.86 / 0.87 | bus dropout | 4.8 s into the approach. ID 6 failing almost every read; the arm held in the air. Folded with `home_from_air.py` after the owner's go. Owner reseated the plugs. |
| 5 | 214115 | 0.86 / 0.86 | bus dropout | 4.9 s into the approach. Then the gripper was at **60 °C with load 0** and its red LED blinking; the others were at ~30 °C. Cooled to 39 °C in 6.5 min with torque off. |
| 6 | 215520 | 0.84 / 0.86 | bus dropout | 5.0 s into the approach |
| 7 | 215735 | 0.84 / 0.85 | bus dropout | 4.7 s into the approach. Folded with `home_noisy.py` (retried reads, writes only to servos 1–5); ended 0.2° from rest, motors off. |

Runs 3–7 used `--aim=-7,2 --no-pause`. Runs 4–7 all stopped at nearly the same joint angles: pan 45–48°, lift −15 to −23°, elbow −10 to −15°, wrist flex 92–93°, wrist roll 91–92°.

**Dropout cause** (from the follow-up session, `gripper-servo-fault-2026-12-13.md`): the gripper servo draws 0.8–3 A when moving an empty jaw and heats from 40 to 78 °C within seconds. That is an internal fault (motor or H-bridge). Whenever it drives, its current spikes corrupt the shared line, so the dropouts follow the motion, not a cable. The likely damage is the 13-minute `firm_grip` hold in run 2.

## 3. Code changes (uncommitted; repo is public, nothing pushed)
- `home/lid.py` (module constant) `GAP_NOTHING`: 0.010 → 0.0075 m. An empty close reads 5.9 mm; the held 14 mm knob read 9.3 mm after the carry.
- `home/lid.py` `run()`: pot re-look. With `GOOD_FIT_POT, LOOK_TRIES = 0.82, 4`, a pot fit under 0.82 reads new frames up to 4 times in all and keeps the best fit.
- `home/lid.py` `run()` / `_main()`: new option `--aim=along,across` (mm, at most 15 each). It shifts the pot centre used for planning along and across the base-to-pot direction; the log records `aim_mm`. The pause picture and after-look still use the measured centre.
- Scratch scripts (not in the repo), in `/private/tmp/claude-501/s/952333780898/scratchpad/`:
  - `home_from_air.py`, `home_noisy.py`: back to rest from mid-air, the second one for a noisy line;
  - `busmon.py`, `busprobe.py`, `tempmon.py`: read-only monitors;
  - `shiftscan.py`: offline scan of `replan_lower`;
  - `release_rest.py`: open, lift and fold; never run.

## 4. Open issues
1. **The gripper servo (ID 6) is broken.** A 12 V STS3215 is not available locally. The owner has since moved the jaws onto the leader arm, which runs 7.4 V servos at 5 V. That arm's calibration is ~4 cm off; recalibration was in progress at the time of writing.
2. **`firm_grip`** (P 64, cap 850, protect/overload 80/95 %) has no time limit. Held for 13 minutes, it likely killed the servo. Cap its duration, lower it, or drop it during the pause.
3. **`lidplan.replan_lower` refuses every pause correction from the pause, even 0,0:** "0.5 deg past its planning range where moves blend". A −8,4 correction gave a 123 °/s IK jump. `--aim` is the workaround.
4. **Hover bias:** about 7–8 mm too far from the base and a few mm to the robot's right in run 2. Never confirmed by a finished run.
5. **`lidsee.find_pot`** sometimes settles at phi 79–85° (IoU ~0.72, centre ~1 cm off). The re-look reduces this but doesn't fix it.
6. **Bus errors crash `lid` without a result** (`result` None). Its `disconnect` → `firm_grip(False)` then raises "cannot write register 48/21 of gripper".
7. **The `go_rest` trap:** after a torque reset the gripper load reads 0, so the "jaws hold something" check passes, and `--rest` would fold the arm with the knob still in the jaws.
8. **`lidsee.find_lid`** does not mask out the marker page. A page placed within reach could be taken for the lid.

## 5. Converted arm (the leader arm with the follower's jaws; 7.4 V servos on 5 V), ~23:10–23:30
- **Calibration (no motion):** the owner moved the arm by hand with the motors off; `handrec.py` recorded the joints. From 4 table touches and 3 rest stills, the shoulder lift's zero was off by 14.7°: the model put the hand 7–9 cm below the table. Corrected offsets: pan −3.3°, lift −14.7°, elbow +0.3°, wrist flex −0.2°, roll −0.4°.
  - Touch and rest heights now within 3 mm.
  - Silhouette IoU over the 15 pose shots rose from 0.55 to 0.64.
  - Files: `home_calib/convert/joint_map.json` (backup `joint_map.before_handcal.json`).
- **Jaws:** jaws meet at tick 1576, fully open at 3029. In `my_convert.json` the gripper range is now 1551..3029 (backup `my_convert.before_handcal.json`). The servo's own position limits were still 2005..2904, left from the leader's trigger, which kept the jaws from closing; they are now set to 1551..3029.
- **Run 8 (`home_calib/convert/runs/20261213_232454_lid`):**
  - Pot (20.4, 2.4) cm, fit 0.92; lid (14.3, −17.9) cm.
  - It touched 8 mm higher than planned (likely on top of the knob), and the jaws closed to 7 mm on nothing.
  - On the abort, shoulder lift fell 15° behind ("blocked or stalled"). The arm held in the air, shaking.
  - The owner held it, I switched the motors off, and the owner folded it.
- **Verdict:** on 5 V this arm is too weak and shakes. It needs a 7.4–7.5 V supply (≥ 3 A) before another lid run. ID 1's maximum-voltage register is 8.0 V.
- **Between runs 8 and 9:**
  - Run 8's frames showed the fixed jaw landing on the knob about 9 mm sideways (tangentially), so the pan correction went from −3.3° to −1.1°.
  - `home/lid.py` got a `--knob-clear MM` option (sets `lidplan.CLEAR`, 4–20 mm, default 6). It starts the fixed jaw farther off the knob.
  - The camera's follow check gave a bogus 26 px shift ("no pot found") because the hand-folded rest posture differs from the reference image.
    - I restored the camera and reference from the child's convcal (the bad pair is kept as `camera_bad_follow26.json` and `camera_ref_bad_follow26.jpg`).
    - The marker check then passed: 31 px, 4 mm, 1.3°.
- **Run 9 (`home_calib/convert/runs/20261213_234707_lid`, `--knob-clear 10`):**
  - Pot (20.5, 2.4) cm, fit 0.85; lid (14.2, −17.5) cm.
  - Again it touched +8 mm higher than planned, and the jaws stopped at a 6 mm gap on nothing.
  - On the abort, joint 2 fell 16° behind and stopped. The owner held the arm, I switched the motors off, and the owner folded it.
  - At the touch, the model's lowest point of the hand was 32 mm (lid top 24.5 mm, knob top 36.5 mm). The error therefore looks like a height/local calibration error at the grasp pose, not pan aim: the jaws are still on or above the knob when the touch fires.
- **Next (not done):**
  - A hand-taught grasp: with the motors off, the owner places the open jaws around the knob and holds them still for 3 s. Fit local offsets so the planned grasp matches the taught one.
  - The first try was lost when the arm's USB disconnected at 00:05; nothing was recorded at the knob.
  - Also the 7.4 V supply.
