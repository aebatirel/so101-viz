# Video → one demonstration → SO-101 pick and place (MuJoCo)

A human video from our V2D Challenge work becomes one demonstration. The SO-101 arm then repeats the task in
simulation: it finds the cup with a fixed depth camera, grasps it, and places it in a basket with its handle in a
fixed direction. The cup's size, position, rotation, mass and friction, the camera noise and the camera calibration
are all randomised. In the second task the cups arrive on a moving conveyor belt whose speed the robot estimates
from the camera. The arm's lift, carry and set-down can also follow a motion model fitted to the cup's
path in the video. On the same 100 cups it is as reliable as Roman's planner (98/100 each), and when the
demonstration is edited, the robot's motion changes with it (section 4). Three more manipulations learned from other V2D episodes follow the same pattern (section 5): pouring
(100/100 fresh trials), taking a lid off and putting it back (98/100) and assembling two slotted boards (99/100).

```
human video (V2D Challenge, public ep. 11)             robot (MuJoCo, SO-101 12 V model)
------------------------------------------             ---------------------------------
our challenge pipeline: cup 6-D tracks + 3-D hands     fixed RGB-D camera at a calibrated pose
        |                                                      |  depth only, table-plane fit
extract_demo.py: events + object-relative keyframes    cup detection: centre, radius, height, handle
        |                                                      |
demo_ep11.json  ---------- task template ----------->  grasp plan (IK, wrist-roll limits, handle clearance)
(checked against mocap: check_vs_mocap.py)                     |
        |                                              lift -> carry -> lower, either with Roman's FMM + DS planner
sim/demo_motion.py: motion model fitted to  -------->  or with the motion learned from the video (section 4)
the cup's path in the video (objective 4)                      |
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
- **Carry:** two options (`--carry`).
  - `planner` (the default, used for the numbers in section 3): Roman Klis's planner `plan_offline.plan_reference` from
    this repository (FMM travel time on the scene's signed distance field, plus a velocity field with a
    control-barrier term). It is called with constants scaled to a table top and plans the path of the cup's bottom
    around the basket walls and the robot base. The lift before it and the lowering after it are straight lines.
  - `learned`: lift, carry and lowering follow the motion model fitted to the cup's path in the video, with Roman's
    route and barrier term for the obstacles. See section 4.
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

## 4. Learning the motion from the video (objective 4)

Sections 1–3 take about six numbers from the video: the lift height, the set-down offset and four timings. The
shape of the carry came from Roman's planner. Here the lift, the carry and the lowering instead follow a motion
model fitted to the cup's path in the video. The comparison below runs that model, Roman's planner and a direct copy
of the human's path on the same 100 new cups, then changes the demonstration to check that the robot's motion
changes with it.

**What is learned** (`sim/demo_motion.py`). The cup's tracked path is taken from the moment it is at rest to the
set-down, 2.75 s in the video. It becomes three profiles over a phase s from 0 to 1, uniform in the human's time:
- progress towards the container;
- sideways drift;
- height.

Each profile is a ridge regression on 25 Gaussian basis functions of s, as in dynamic movement primitives (Ijspeert
et al., *Neural Computation* 2013). The fit residual is 0.5–0.8 mm. So the model keeps both the path's shape and its
timing: where the human was fast or slow, and when the cup reached the top.

**How it adapts to a new cup and basket:**
- **Horizontal.** Progress is measured along the route from Roman's planner, scaled to that route's length. The
  route goes around the robot's base, which the human never had to avoid. The human's 2 cm sideways drift is left
  out: in development, adding it to a route that already passes close to the base pushed cups into the base.
- **Height.** The human lifted the cup bottom 21 cm, which this arm cannot reach. Heights are measured from the
  container rim:
  - below the rim they scale with the rim height;
  - above it they scale with the cup height.
  The robot therefore clears the basket rim by the same 0.227 cup heights as the human did (a peak of about 4.5 cm
  here).
- **Ends.** The start and end are pinned to the cup and the place point, as in a movement primitive.

**How the robot runs it.** The model runs as a velocity field:
`v = dp/ds · ds/dt + K (p(s) − x)`.
- The phase waits when the cup falls behind (phase stopping).
- Roman's control-barrier term (α = 5) removes any velocity component that would bring the cup's footprint into
  the basket walls or the robot base.
- The whole motion is slowed uniformly until its fastest point is 0.2 m/s.
- On the way, the gripper turns from the grasp direction to the place direction. It turns the way the joints move,
  so the wrist roll stays inside its ±160° stop. This was a development fix: before it, 6 of 40 development cups
  failed.

**Baseline "copy".** The human's path in metres, placed at the cup and pointed at the basket. It has the same speed
cap and barrier, but nothing is adapted.

### Results: same 100 cups, three ways to carry

Fresh seeds 8000–8099. Code `6918773`, run once with no changes afterwards; everything except the carry is
identical. CPU only, about 2–3 min per 100 cups on 4 cores, $0. Shape rows come from the true cup path in the
simulator, recorded by `trace_carry.py` for seeds 8000–8019. That recording is a diagnostic only: the controller
never sees it. The traced trials reproduce the batch outcomes exactly.

| | Roman's planner | learned from the video | copy the human's path |
|---|---|---|---|
| cups placed (of 100) | **98** (95 % CI 93–99 %) | **98** (95 % CI 93–99 %) | **21** (95 % CI 14–30 %) |
| failures | 1 grasp miss, 1 tipped | 2 dropped | 21 dropped, 17 tipped, 41 outside the basket |
| placement error, median / p95 | 3.7 / 6.0 mm | 3.6 / 7.3 mm | 41.5 / 51.5 mm |
| handle direction error, median | 1.2° | 1.1° | 2.0° |
| cycle time, median | 12.1 s | 15.6 s | 14.5 s |
| arm tracking error in the carry, median / max | 9.1 / 43.2 mm | 1.8 / 31.9 mm | 171 / 322 mm |
| peak height of the cup above its start | 5.8 cm | 4.5 cm | 39 cm |
| progress when the cup reaches 90 % of its height | 44 % | 37 % | 4 % |
| time to 90 % height (share of the carry) | 39 % | 22 % | 14 % |
| set-down share of the carry | 52 % | 65 % | 65 % |

For comparison, the human in the video reached 90 % of the height 27 % of the way across and 20 % of the way
through the carry, and spent 59 % of the carry setting the cup down. The peak was 20.8 cm.

![carry modes](results/fig_carry_modes.png)

What this says:
- **The learned motion is as reliable and as accurate as the planner:** 98/100 each, and a median placement error
  of 3.6 vs 3.7 mm. This shows the two are equal, not that one is better. With 100 cups the confidence intervals
  are identical.
- **Its shape and timing follow the human.**
  - It rises while moving forward: it reaches 90 % of its height 37 % of the way across (human: 27 %). The planner
    lifts straight up first and then follows its own route.
  - It reaches the top at 22 % of the carry (human: 20 %; planner: 39 %).
  - It lowers slowly, like the human: 65 % of the carry (human: 59 %).
- **It costs 3.5 s per cup.** The human's fastest moment sets the slow-down: the whole motion is scaled until that
  moment is at 0.2 m/s.
- **The arm tracks it more closely:** a median tracking error of 1.8 mm against 9.1 mm for the planner.
- **Copying the human's hand fails (21/100), for two reasons:**
  - **Height.** The arm cannot hold the gripper vertical at the human's 21 cm. The inverse kinematics tilts the
    gripper instead. On seed 8000 the cup turned 108° and swung up to about 40 cm. 38 cups were dropped or tipped.
  - **Distance.** The copied path ends 17.5 cm from the start, where the human's container was. All 21 successes
    started 17–24 cm from the basket centre. Every cup farther than 24.4 cm failed; 41 of them landed outside the
    basket.
- **The two failures are on the same two cups in both modes.** Seeds 8041 and 8046 have the 12th- and
  3rd-percentile friction of the 100 cups.
  - The planner missed the grasp on 8041 three times. On 8046 the cup tipped onto the basket wall.
  - With the learned motion, both cups slipped out of the gripper during the carry.
  - Hypothesis tested and refuted: that the learned motion accelerates harder. In the traces it is gentler (medians
    over 20 cups):
    - peak speed 0.18 vs 0.26 m/s;
    - horizontal acceleration (99th percentile) 0.67 vs 1.02 m/s².
  - The cause is not established. The grip on very low-friction cups is marginal in both modes.

### Change the demonstration, and the robot's motion changes

`make_edited_demos.py` writes two **synthetic** edits of the video's cup path. Everything else in the demonstration
file stays the same. The robot code does not change. The cups are the same: seeds 8000–8029, and the first 20
traced.
- **straight:** straight up to the same peak, across at the top, then straight down;
- **fast set-down:** the same path, with the lowering after the peak 3× faster.

Each cell gives the demonstration's value, then the robot's median over 20 cups:

| demonstration the robot learned from | progress at 90 % height | time to 90 % height | set-down share of the carry | cups placed |
|---|---|---|---|---|
| real video (episode 11) | 27 % / 37 % | 20 % / 22 % | 59 % / 65 % | 98 / 100 |
| edit: straight up, across, down | 0 % / 0 % | 18 % / 19 % | 31 % / 42 % | 30 / 30 |
| edit: set-down 3× faster | 27 % / 32 % | 39 % / 42 % | 39 % / 41 % | 30 / 30 |

![demonstration edits](results/fig_demo_edits.png)

- With the straight demonstration, the robot lifts straight up: it reaches 90 % of its height before moving
  across (0 %, against 37 % with the real video).
- With the faster set-down, the robot's set-down drops from 65 % to 41 % of the carry (the demonstration's from
  59 % to 39 %). The top moves from 22 % to 42 % of the carry (demonstration: 20 % to 39 %).
- All 60 edited trials placed the cup. Median placement error was 3.1 mm (straight) and 3.6 mm (fast set-down).
- **Limit:** the robot's total time does not shrink with the faster set-down (carry 5.6 s against 5.1 s). The
  faster set-down raises the demonstration's top speed, so the uniform slow-down to 0.2 m/s slows everything else
  too. The proportions follow the demonstration; the total time is set by the arm's speed limit.

Caveats for this section:
- The edits are synthetic, so this is not yet a second real demonstration. Episodes 12 and 13 of the public set
  show a different task: the cup is flipped and handed from one hand to the other onto a rack peg.
- What is learned is the cup's path shape and timing, from one demonstration. Other parts come from elsewhere:
  - the route around obstacles and the barrier come from Roman's planner;
  - the grasp, the place pose and the release come from the rules in section 1.
- Development used seeds 0–39 and 1000–1099. Fixes found there, all before evaluation:
  - start the profiles from the cup at rest, not from the lift;
  - use Roman's route rather than a straight line;
  - drop the sideways drift;
  - set the direction of the wrist turn.
  One development failure remained: seed 10, where the handle hooked a finger as the gripper retreated after the
  release.

## 5. Three more manipulations from the NVIDIA videos

Roman asked for "two or more different manipulations from the NVIDIA videos ... something which shows utility". We
picked three public V2D episodes whose motion a 5-axis SO-101 can do from the table: pouring, taking a lid off and
putting it back, and assembling two slotted boards. `extract_skills.py` turns our challenge pipeline's object tracks
(head-camera videos only, no motion capture; `data/skills_provenance.json`) into robot-independent numbers:
`skill_pour.json`, `skill_lid.json`, `skill_slot.json`. Each sim task scales those numbers to its objects, sees the
scene only through the fixed depth camera, and is scored on 100 fresh randomised seeds never used in development.

| task (episode) | what comes from the video | what the robot adds | fresh result (seeds) | Wilson 95 % |
|---|---|---|---|---|
| **Pouring** (ep21 Water_Can_Blue_Cup; ep22 check) | tilt profile (up 1.4 s, hold 0.85 s, back 1.1 s), lip height over the target | pitch pour about the jaw axis, lip held over the target's far half, clearance check of cup and hand, encoder grasp check | **100/100** (16000-16099) | 0.963-1.000 |
| **Lid off / lid on** (ep2 Pot_with_lid) | set-aside distance (1.31 pot diameters), path shapes, hover 2.5 cm, final descent speed | knob grasp that centres the knob, rim detection of the open pot, retry with jaws swapped | **98/100** (15100-15199) | 0.930-0.995 |
| **Slot assembly** (ep24 Planter_Stand) | crossing angle (88.3, design 90 deg), line-up height (1.24 board heights), descent profile | second look with B held above A, horizontal admittance on the way down, side search, release that relaxes the arm | **99/100** (17000-17099) | 0.946-0.998 |

All results: cloud-session CPU, $0, about 1-2 minutes of wall time per 100 trials (4 workers). The full development
history, with every failed variant kept, is in `results/pour/README.md`, `results/slot/README.md` and
`results/lid/`.

**Pouring** (`sim/pour.py`). 30-45 frictionless beads stand in for a liquid or a granular product. The robot grasps
the cup from above and pours by pitching the wrist, so the cup turns about the jaws' closing axis and the lip
stays at a fixed point above the target.
- **Where we deliberately differ from the video:**
  - **Peak tilt.** The human's can has a low spout and pours from 81 deg. A straight cup keeps its contents below
    90 deg: the video's 81 deg poured nothing in 40 of 40 dev trials. The robot tilts until the wall slopes 10 deg
    down to the lip (92-100 deg).
  - **Lip position.** The video's lip height (1.3 cup radii) sent beads over the near rim. The robot holds the lip
    2.5 cm above the rim and 0.6 radii out over the far half of the target.
- **Fresh run:** poured fraction median 1.0, spilled max 0, no grasp retries.

**Lid off / lid on** (`sim/lid.py`). Lift the lid by its knob, set it down beside the pot, pick it up again and put
it back.
- **v1** (9de38f9): 90/100. 7 failures pushed the pot during the knob grasp.
- **v2** (d46f1ea): the arm moves the fixed pad in while the jaw closes, so the knob is centred without pushing. 98/100.
- **v2 metrics:** seat offset median 2.0 mm, p95 2.9 mm. The 2 failures are camera-calibration tails: knob or rim
  detected 7-8 mm off.

**Slot assembly** (`sim/slot.py`). Board A stands in a fixture (the human's other hand held it), slotted from the
top. The robot picks board B (slotted from the bottom) by its top edge, turns it across A, lines the slots up and
lowers B until both slots are fully engaged.
- **Joint:** 1 mm clearance per side and 3 mm lead-ins.
- **Second look.** B is measured against A's slot in the same image while it hangs above A, so most of the camera
  calibration error cancels.
- **Release.** The arm relaxes once and its integral term is reset to its free-air value. Without this, the seated
  B was turned 6-13 deg in the slots' play as the jaw opened: development runs b-d.
- **Fresh run:** crossing error median 0.6 deg, max 2.3 deg; slot offset max 1.1 mm; no jams.
- **The one failure (17046):** the first look was 10.5 mm off, more than the pad clearance, and the pad knocked B
  over.
- **Second fresh range (2026-12-08, seeds 17100-17199):** 96/100 (3 twisted: seated but turned 6-8 deg; 1 jammed).
  This used the library program, which the true-length run shows is the original apart from one window, and every
  window gave the same failures. Both fresh ranges together: **195/200 (Wilson 95 % 0.943-0.989)**. See
  `results/slot_window/README.md`.

**Clips.** One successful trial per task (pour 16000, lid 15100, slot 17000) plus the slot failure (17046), rendered
with `--videos` and joined by `make_reel_tasks.py` (86 s); kept out of git. Re-rendering reproduced each batch result.

### CPU timing of the robot side

`measure_latency.py` runs whole trials of each task (5 seeds each: pick-and-place with the learned motion 8000-8004,
pour 16000-16004, lid 15100-15104, slot 17000-17004) and times everything the controller computes between two
control ticks: IK, the learned motion, perception and planning. It leaves out what a real robot would not run: the
physics steps and the simulated camera render. Single process, 4-core Intel Xeon 2.1 GHz cloud CPU, no GPU; all 20
trials succeeded; 72 s wall time; code at 750c549 plus this script. Results: `results/latency.json`, log
`results/latency.log`.

| task | control step: median / p99 / max | camera look (perception), median | planning pause: median / max | compute / task time |
|---|---|---|---|---|
| pick-and-place | 0.11 / 4.8 / 7.7 ms | 61 ms | 253 / 808 ms | 0.109 |
| pour | 0.24 / 4.1 / 7.7 ms | 232 ms | 228 / 873 ms | 0.091 |
| lid | 0.07 / 4.2 / 9.3 ms | 171 ms | 11 / 12 ms | 0.062 |
| slot | 0.08 / 0.3 / 4.7 ms | 153 ms | 74 / 143 ms | 0.053 |

- **Control step:** no step over 10 ms (one 100 Hz tick) in 38 190 steps. The worst, 9.3 ms, is close to the tick.
- **Camera look and planning pause:** the arm holds still while it looks or plans, as it does now in the trials.
- **Not measured** (no hardware here): camera capture and transfer, servo-bus reads and writes, operating-system
  jitter. So this is the computation's share of the latency only, not the robot's end-to-end latency.
- **Not on the robot:** the 3-D reconstruction of the human video (FoundationStereo, FoundationPose, SAM2,
  hand tracking) runs once per video, offline, on a GPU.

### Short narrated video

`make_promo.py` (3 min 37 s, 1080p, kept out of git) is the short version of the explainer, for people
outside the project:
- the human video with our 3-D reconstruction and the learned motion;
- the cup task with the learned motion, and the edited demonstrations;
- the three section-5 skills, each next to the head-camera video it was learned from, with our reconstruction
  drawn on it (`promo_parts.py`);
- the test results and the CPU timing above;
- a closing "under the hood" grid of six live panels:
  - the reconstruction;
  - the motion model;
  - one camera look as a depth image and segmented point cloud (`capture_look.py`, slot seed 17000);
  - the slot second look;
  - the conveyor;
  - the control-step timing;
- the count of randomised trials recorded under `results/` (2,050 `trials.jsonl` lines).

The narration is in `promo_narration.json`. Every number in it is measured: the results above and in sections 4-5.
`make_narration.py` voices it locally with Kokoro-82M (Apache-2.0, CPU, no service). The other arms and the real
SO-101 are shown as next steps only.

### On your own SO-101 with a webcam (home kit)

`home/` runs pick and place on a real LeRobot SO-101 with one ordinary USB webcam. It needs no depth camera, no
training and no GPU. Five steps:
1. a joint map from LeRobot's readings to the model;
2. an optional lens calibration;
3. the webcam and joint zeros from 8 fingertip touches on paper dots;
4. teaching the object by one click plus its measured size;
5. plan, preview, and run.

The carry is the one learned from the video demo above. Every step also runs on a simulated rig (`--sim SEED`),
and `home/test_lerobot.py` runs the whole flow through LeRobot's own `SO101Follower` class with a simulated serial
bus. In 100 random simulated scenes it picked and placed the object 93-94 times (93/100 with the focal length estimated, 94/100 with the lens known); objects under 4.5 cm wide succeeded 65-66 of 66 times. It has not been run on a real arm yet. See [`home/README.md`](home/README.md).

### An action library for task programs

`actions/` is a shared library for SO-101 task programs, and `programs/` holds the three section-5 tasks rewritten on
it, each as one `run(r, sk)` function. This is the form an LLM would write. `actions/API.md` is the reference such
a program writer reads.
- **Contents:** the robot's sensing, encoder state, kinematics, motion, encoder-checked grasp, release, compliant
  insertion and logging, plus the perception functions.
- **Ground truth:** a program never reads the simulator's object state. `programs/harness.py` builds the scenes and
  does the scoring.
- **Check:** on the published seeds the programs score pour 100/100, lid 98/100 and slot 99/100,
  the same as the originals. Pour and lid give identical results and logs on every seed.
- **Size:** the programs are 152-172 code lines, against 241-286 for the same part of the original task files. The
  library's own code is 274 lines.
- **Leak fixed:** writing slot this way exposed one ground-truth leak in the original: its second look used the true
  board length. The program uses the measured length. This changes 7 slot seeds slightly; all 7 still
  succeed. With that one window put back, slot also matches the original on every seed. A window sized from B's far
  end (`window='far_end'`, now the default) measures as well as the leaking one without ground truth: tested on
  200 dev seeds, then once on new fresh seeds ([`results/slot_window/README.md`](results/slot_window/README.md)).

Details: [`results/library/README.md`](results/library/README.md).

## 6. Run it

```bash
pip install mujoco robot_descriptions scikit-fmm scipy trimesh imageio imageio-ffmpeg opencv-python-headless matplotlib
cd v2d_demo
python extract_demo.py                         # video outputs -> demo_ep11.json (+ png)
python check_vs_mocap.py --parquet <V2D track_3>/data/chunk-000/episode_000011.parquet   # optional diagnostic
MUJOCO_GL=egl python -m sim.run_trials --n 300 --seed0 5000 --out results/static_default
MUJOCO_GL=egl python -m sim.run_trials --task conveyor --n 100 --seed0 7000 --out results/conveyor
MUJOCO_GL=egl python -m sim.run_trials --n 3 --seed0 5000 --out /tmp/videos --videos 5000,5001,5002   # keep videos out of git
# objective 4 (section 4): learned motion vs planner vs copying the hand, then edited demonstrations
for m in planner learned copy; do MUJOCO_GL=egl python -m sim.run_trials --carry $m --n 100 --seed0 8000 --out results/carry_$m; done
python make_edited_demos.py                    # demos_edited/*.json (synthetic edits of demo_ep11.json)
MUJOCO_GL=egl python -m sim.run_trials --carry learned --demo demos_edited/demo_edit_straight.json --n 30 --seed0 8000 --out results/demo_edits/straight
MUJOCO_GL=egl python -m sim.run_trials --carry learned --demo demos_edited/demo_edit_fast_lower.json --n 30 --seed0 8000 --out results/demo_edits/fast_lower
MUJOCO_GL=egl python trace_carry.py --n 20 --seed0 8000   # true cup paths for the figures (diagnostic)
python compare_carry.py                        # table + figures
# step-by-step explainer video (kept out of git); needs the clips above rendered with --videos, the V2D episode 11
# video + parquet, and our pipeline run folder for the reconstruction overlay (see the script header)
python make_explainer.py --clips <clips> --v2d <V2D track_3>/public --run <run 20261025-cups-46b8389> --out explainer.mp4
python make_reel.py /tmp/clips <V2D track_3>/public   # highlights reel; see the script header for the clips it needs
# section 5: three more skills from the videos, then 100 fresh trials each (add --videos <seed> --workers 1 for a clip)
python3 extract_skills.py --meshes <v2d-track3>/meshes/library_v2   # -> skill_pour.json, skill_lid.json, skill_slot.json
MUJOCO_GL=egl python -m sim.run_trials --task pour --n 100 --seed0 16000 --workers 4 --out results/pour/fresh_16000
MUJOCO_GL=egl python -m sim.run_trials --task lid  --n 100 --seed0 15100 --workers 4 --out results/lid/fresh_15100_v2
MUJOCO_GL=egl python -m sim.run_trials --task slot --n 100 --seed0 17000 --workers 4 --out results/slot/fresh_17000
MUJOCO_GL=egl python -m sim.run_trials --task pour --n 40 --seed0 6000 --opt 'peak="video"' --out /tmp/pour_video_peak   # the video's 81 deg
python make_reel_tasks.py <clips dir> three_tasks_reel.mp4   # reel of the section-5 clips; see the script header
MUJOCO_GL=egl python measure_latency.py --seeds 5 --out results/latency.json   # CPU timing (section 5)
# action library (section 5): the same three tasks as programs on actions/, same seeds; compare with the runs above
for t in pour:16000 lid:15100 slot:17000; do MUJOCO_GL=egl python -m sim.run_trials --task ${t%:*}_lib --n 100 --seed0 ${t#*:} --workers 4 --out results/library/library_${t%:*}_${t#*:}; done
# slot second-look window (dev, then fresh 17100-17199): commands in results/slot_window/README.md
# short narrated video (kept out of git): voice, then video; see the script headers for the inputs
pip install kokoro-onnx soundfile               # + kokoro-v1.0.onnx and voices-v1.0.bin (kokoro-onnx releases)
python make_narration.py --model <kokoro dir> --out <narr dir>
MUJOCO_GL=egl python capture_look.py --seed 17000 --out look_slot.npz   # depth + points of one look (panel)
MUJOCO_GL=egl python make_promo.py --clips <clips> --tasks <task clips> --v2d <V2D track_3>/public --run <ep11 run> \
    --run2 <run with perc2m/ep2,21,24> --ego <head-camera videos> --meshes <v2d-track3>/meshes/library_v2 \
    --narr <narr dir> --look look_slot.npz --out promo.mp4
# re-edit kit for the short video (kept out of git): clean clips, reconstruction layers, graphics with their data
MUJOCO_GL=egl python render_clean.py --out <kit>/clean --workers 3   # same seeds, no labels; + robot-camera RGB / depth
python export_overlays.py --run <run with perc2m/ep2,21,24> --run11 <ep11 run> --ego <head-camera videos> \
    --meshes <v2d-track3>/meshes/library_v2 --out <kit>/overlays   # fill + matte layers per raw video
MUJOCO_GL=egl python export_graphics.py --look look_slot.npz --run <ep11 run> --run2 <run with perc2m/ep2,21,24> \
    --ego <head-camera videos> --meshes <v2d-track3>/meshes/library_v2 --clip <kit>/clean/cup_learned_8000/view.mp4 \
    --out <kit>/graphics
```

## 7. Caveats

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
- **Section 5 tasks:**
  - the beads are frictionless spheres, not a fluid;
  - the boards are rigid boxes with machined-style lead-ins;
  - board A is held by a fixture, where the human held it with the other hand;
  - the pot does not slide unless pushed hard.
  None of these were tested on hardware.
- **How much the demonstration matters (measured 2026-12-08).** Every number the pour, lid and slot tasks take from
  the video was replaced by a round value chosen without it. On the same fresh seeds the results were unchanged:
  pour 100/100, lid 98/100, slot 99/100, with the same accuracy. The video sets the motion's style and timing (as
  section 4 shows for the cup) and named the task. Success comes from the task programs. See
  `results/demo_effect/README.md`.
- **Grip model (found 2026-12-08).**
  - In every task, the jaw pads' friction of 1.0 acted at the grasp, whatever friction the object was given:
    MuJoCo uses the larger of two coefficients. The pick-and-place, lid and slot results have not been re-measured
    with that fixed.
  - The pour turns the cup about the jaws' axis, which only the torsional grip resists. Its 100/100 depends on that
    unmeasured value (0.01 m per unit friction). At 0.0033 (a ~5 mm contact patch) it scored 73/100; at 0 it scored
    53-56/100. The cup turned 10-18° in the jaws and did not tip far enough. See `results/pour/README.md`.
- **Not ROS/Gazebo.** We chose MuJoCo for speed. The planner is the same Python as in the ROS 2 package; the
  controller is new.
- **Licences.**
  - The episode comes from the NVIDIA V2D Challenge dataset (CC-BY-4.0).
  - The video outputs were made with FoundationPose and FoundationStereo, which are under NVIDIA non-commercial
    licences. For commercial use, re-derive them with licence-clean tools. MediaPipe is Apache-2.0.
  - This repository is public.
