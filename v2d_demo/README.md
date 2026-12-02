# Video → one demonstration → SO-101 pick and place (MuJoCo)

A human video from our V2D Challenge work becomes one demonstration. The SO-101 arm then repeats the task in
simulation: it finds the cup with a fixed depth camera, grasps it, and places it in a basket with its handle in a
fixed direction. The cup's size, position, rotation, mass and friction, the camera noise and the camera calibration
are all randomised. In the second task the cups arrive on a moving conveyor belt whose speed the robot estimates
from the camera.

```
human video (V2D Challenge, public ep. 11)             robot (MuJoCo, SO-101 12 V model)
------------------------------------------             ---------------------------------
our challenge pipeline: cup 6-D tracks + 3-D hands     fixed RGB-D camera at a calibrated pose
        |                                                      |  depth only, table-plane fit
extract_demo.py: events + object-relative keyframes    cup detection: centre, radius, height, handle
        |                                                      |
demo_ep11.json  ---------- task template ----------->  grasp plan (IK, wrist-roll limits, handle clearance)
(checked against mocap: check_vs_mocap.py)                     |
                                                       lift -> carry with Roman's FMM + DS planner -> lower
                                                       -> release -> camera / jaw checks -> retry if needed
```

## 1. From the video to a demonstration

`data/ep11_video_outputs.npz` holds what our challenge pipeline extracted from the three head-camera videos of
public episode 11 ("Cup_Stack": the right hand puts the beige cup into the blue cup). The arrays are the cup 6-D
tracks and the 3-D hand joints. No motion capture was used. Provenance and checksums are in
`data/ep11_provenance.json`.

`extract_demo.py` finds the events automatically and expresses the task relative to the objects:

| quantity (from the video) | value | used by the robot as |
|---|---|---|
| grasp height on the cup | 1.07 H (at the rim) | grasp as high as the pads and the arm's reach allow |
| lift: cup bottom clears the container rim by | 0.227 H (3.9 cm) | lift = basket rim + 0.227 × cup height |
| set-down offset from the container centre | 0.6 mm | place at the basket centre |
| closing the grip (grasp → lift) | 0.40 s | jaw closing time |
| lowering phase | 2.1 s for 20.6 cm | lowering time per metre |
| wait between set-down and release | 0.45 s | release wait |
| approach azimuth | 77° | not used (see below) |

Some things are not transferred. A 5-DoF arm approaches radially from its base, and the SO-101's vertical reach
stops at a gripper height of about 9–10 cm. So the robot always grasps from above, with its fingers clear of the
handle, and it lowers the grasp height when the human's rim grasp is out of reach. These are robot-side choices.

**Check against motion capture** (`check_vs_mocap.py`, diagnostic only, run after the extraction):

| quantity | video | mocap | error |
|---|---|---|---|
| lift peak | 0.206 m | 0.206 m | 0.000 |
| nested rest height | 0.027 m | 0.030 m | −0.003 |
| pick-to-place distance | 0.175 m | 0.174 m | +0.002 |
| set-down offset | 0.006 m | 0.003 m | +0.002 |
| lift start / peak time | 1.30 / 1.85 s | 1.25 / 1.85 s | +0.05 / 0.00 |
| set-down time | 3.95 s | 3.50 s | +0.45 (the video's slow tail) |

## 2. The simulation (`sim/`)

- **Arm:** the official SO-101 MJCF (TheRobotStudio, via `robot_descriptions`). Its servo model is the STS3215 at
  kp 17.8 N·m/rad with a ±3.35 N·m force limit, which fits our 12 V servos. Two changes:
  - the gripper's mesh hulls fill the gap between the fingers, so they are replaced by two pad boxes measured from
    the meshes, plus a palm box;
  - the arm is mounted facing +x.
- **Control:** position targets from damped least-squares inverse kinematics, plus an outer integrator on the joint
  encoders that removes gravity sag. The same loop can run on the real servos, which report their positions.
  - **Jaw:** a squeeze 4 mm inside the detected diameter, so the grip force is limited by the servo.
- **Camera:** a fixed RGB-D camera at a known pose. The detector uses only the depth image and the *calibrated* pose:
  - the true pose differs from the calibrated one by 1.5 mm (position) and 2.5 mm (aim point) at 1σ;
  - the depth has 1.5 mm noise at 0.5 m and 2 % dropout;
  - the detector fits the table plane, then the rim circle with RANSAC, then the handle from points outside the
    rim circle.
- **Carry:** Roman Klis's planner `plan_offline.plan_reference` from this repository (FMM travel time on the scene's
  signed distance field, plus a velocity field with a control-barrier term). It is called with constants scaled to
  a table top and plans the path of the cup's bottom around the basket walls and the robot base.
- **Checks and retries:**
  - after closing, the jaw angle tells whether something stopped the jaw;
  - after the lift, the camera checks that the cup has left the table;
  - a retry grasps lower and from the other side;
  - a cup that has fallen over stops the trial.
- **Conveyor** (`sim/conveyor.py`, objective 5): a belt 9 cm wide runs past the arm along +y, 17 cm in front of
  its base. Each cup starts upstream at y = −25 cm. The belt runs at a constant speed of 2–5 cm/s, drawn at random
  for each trial; the controller does not know it.
  - The camera detects the cup every 0.25 s as it approaches. A straight-line fit through all the detections gives
    its position and velocity. The robot keeps tracking until it has to start moving, so the prediction only has to
    cover about 2 s.
  - The arm moves to hover over where the cup will be. It descends, closes and holds while moving along with the
    cup at the estimated speed, then lifts, carries and places exactly as in the static task.
  - After the lift, the camera checks that no cup is still riding on the belt.
  - Found in development: a velocity fitted over the first 0.6 s, extrapolated over a 6 s wait, put the grasp
    off-centre, and the cup slipped. Tracking until departure fixed it.
- **Scoring** (reads the simulator's true cup pose after the run): success means the cup is inside the basket and
  upright (tilt < 20°). The trial also reports the placement error from the basket centre and the error of the
  handle direction.

Randomised per trial:
- cup diameter 3.8–5.2 cm, height 5.5–7.0 cm, mass 20–80 g, friction 0.5–1.1, colour;
- position anywhere in a 12–21 cm ring sector in front of the arm, any rotation (handle direction);
- camera noise and calibration error as above.

## 3. Results

Each trial is one cup, randomised as above, with a fresh seed. Static task: code `bea5402`. Conveyor: code `4bb934e`.
In `4bb934e` the static task's code was reorganised; it gives the same results on the seeds checked (5000, 5001,
5002, 5066).

| condition | trials | success | 95 % interval (Wilson) | placement error median / p95 / max | handle error median / p95 / max | failures |
|---|---|---|---|---|---|---|
| default: calibration error 1.5 mm / 2.5 mm (1σ) | 300 | **299 (99.7 %)** | 98.1–99.9 % | 4.0 / 7.5 / 15.4 mm | 1.1 / 3.5 / 8.5° | 1 grasp miss after 3 attempts |
| same seeds 5000–5099, retries off | 100 | 98 | 93.0–99.5 % | 4.0 / 8.0 / 13.5 mm | 1.0 / 4.2 / 8.5° | 2 grasp misses |
| calibration error doubled (3 mm / 5 mm) | 100 | 90 | 82.6–94.5 % | 5.1 / 16.8 / 18.5 mm | 1.5 / 4.4 / 7.0° | 4 tipped, 3 grasp misses, 1 knocked over, 1 unreachable, 1 outside |
| **conveyor**, belt 2–5 cm/s, default calibration error | 100 | **99** | 94.5–99.8 % | 4.3 / 8.3 / 13.0 mm | 0.7 / 3.0 / 8.3° | 1 dropped during the carry (seed 7042) |

What this says:
- **Calibration drives reliability.** Doubling the camera calibration error drops success from 99.7 % to 90 %. The real rig
  needs a hand-eye calibration good to about 1–2 mm.
- **Verify and retry adds about 1 point** (98 → 99 on the same 100 seeds). The median cup-centre error from
  the camera is 2.9 mm (6.0 mm with doubled calibration error).
- **The one conveyor failure** (seed 7042, see its clip) is the same kind of failure as the static grasp misses.
  - The camera put this cup's centre 5.5 mm off (twice the median) and its radius 1.3 mm too small. Together these
    used up the fixed finger's 6 mm clearance, so the finger came down on the rim and tipped the cup.
  - The gripper then closed on the tilted cup. The jaw check passed because the cup was between the fingers. The
    camera lift check also passed, because the cup was still hanging in the gripper. It slipped out half a second
    later.
  - Hypothesis, not yet tested: a check that the cup is upright in the gripper after the lift would turn this into a
    retry. Testing it needs new fresh seeds.
- **The conveyor costs little accuracy.** The belt speed estimate is off by 0.8 mm/s at the median (1.5 mm/s at
  most), and the placement error is about the same as for a static cup. The cycle is 16 s per cup at the median
  (20 s at p95), from the first sighting to the arm back at its home pose. Most of it is waiting for the cup to
  arrive.
- **Scope.** These are simulation numbers for one kind of object, inside the reach limits below. They are not a
  claim about the real arm.


Development used seeds 0–39 and 1000–1059 (static) and 0–11 (conveyor). The numbers above come from fresh seeds
(5000+ and 6000+ static, 7000–7099 conveyor), run once, with no tuning afterwards. Raw per-trial logs: `results/*/trials.jsonl`. Summaries: `results/*/summary.json`.

## 4. Run it

```bash
pip install mujoco robot_descriptions scikit-fmm scipy trimesh imageio imageio-ffmpeg opencv-python-headless matplotlib
cd v2d_demo
python extract_demo.py                         # video outputs -> demo_ep11.json (+ png)
python check_vs_mocap.py --parquet <V2D track_3>/data/chunk-000/episode_000011.parquet   # optional diagnostic
MUJOCO_GL=egl python -m sim.run_trials --n 300 --seed0 5000 --out results/static_default
MUJOCO_GL=egl python -m sim.run_trials --task conveyor --n 100 --seed0 7000 --out results/conveyor
MUJOCO_GL=egl python -m sim.run_trials --n 3 --seed0 5000 --out /tmp/videos --videos 5000,5001,5002   # keep videos out of git
python make_reel.py /tmp/clips <V2D track_3>/public   # highlights reel; see the script header for the clips it needs
```

## 5. Caveats

- **Simulation only.**
  - The cup is rigid, and its collision shape is a cylinder plus a handle box. The pads are boxes. Contacts are
    MuJoCo soft contacts.
  - The camera is an ideal pinhole with added noise. There is no lens distortion, motion blur or specular failure.
- **Workspace.** The SO-101 keeps its gripper vertical only up to a gripper height of about 9–10 cm, 10–22 cm from
  the base. This limits cups to about 7 cm tall in this top-down mode. Taller cups need a side grasp, which is also
  what the human did. It is not built yet.
- **Not covered:**
  - lying or tipped cups;
  - several cups at once, on the table or on the belt;
  - a belt that changes speed, or cups that move on the belt.
- **Not ROS/Gazebo.** We chose MuJoCo for speed. The planner is the same Python as in the ROS 2 package; the
  controller is new.
- **Licences.**
  - The episode comes from the NVIDIA V2D Challenge dataset (CC-BY-4.0).
  - The video outputs were made with FoundationPose and FoundationStereo, which are under NVIDIA non-commercial
    licences. For commercial use, re-derive them with licence-clean tools. MediaPipe is Apache-2.0.
  - This repository is public.
