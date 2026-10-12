# 4R arm + planar base — Gazebo port

Port of a self-contained Python simulator (FMM + DS reference, Fourier
trajectory optimisation, computed-torque control) to **ROS 2 Humble + Gazebo
Classic 11**, run inside Docker with a WSL2/WSLg GUI.

The same math runs in both worlds: `arm_model.py` is the single source of truth
for the plant, imported by the offline planner and by the real-time controller.

```
offline (once)                                  runtime (Gazebo)
--------------                                  ----------------
plan_offline  ->  data/<scenario>/              sim.launch.py
  FMM + DS reference   arm4r_gazebo.urdf    ->  robot_description + spawn
  Fourier optimisation gazebo_scene_*.world ->  gzserver world
  rho time-dilation    trajectory_*.csv         (offline replay reference)
  computed-torque      trajectory_*.npz     ->  trajectory_controller.py
  (sanity)                                       -> /arm_effort_controller/commands
                                                 -> /cmd_vel (planar_move)
```

The simulator prepares every Gazebo artifact (aligned model, world, trajectory);
the package consumes them.

## Layout

```
potential-field-example/
  output/                      ALL generated artifacts (host: this dir;
                               container: /workspace/output) -- see Outputs
  Dockerfile, docker/          image + WSLg runner
  ros2_ws/src/arm4r_gazebo/    the ONLY source package
    arm4r_gazebo/arm_model.py  plant model (shared, no ROS deps)
    arm4r_gazebo/frames.py     canonical model<->Gazebo transforms
    arm4r_gazebo/plan_offline.py   planner + Gazebo exporters + GIFs
    arm4r_gazebo/urdf_tools.py     URDF vs arm_model checks + replay
    arm4r_gazebo/paths.py      artifact resolution (ARM4R_DATA_DIR first)
    scripts/trajectory_controller.py   real-time computed torque + base /cmd_vel
    config/controllers.yaml    arm_effort_controller
    launch/sim.launch.py       full bring-up (reads output/)
  ros2_ws/{build,install,log}/ colcon-generated (gitignored); NOT source
```

There is exactly one source package and one output directory; the colcon
`build/`, `install/`, `log/` trees are generated copies and can be deleted.
The Gazebo model and world are produced only by the simulator into `output/`.

## Build the image

```bash
docker/build.sh            # -> arm4r_gazebo:humble
```

## Run

```bash
# interactive shell (sources ROS + the overlay if already built)
docker/run.sh

# inside the container, once:
cd /workspace/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

### 1. Generate the plan(s)

```bash
ros2 run arm4r_gazebo plan_offline --scenario easy     # or medium / hard / all
ros2 run arm4r_gazebo plan_offline --scenario shelf_easy   # or shelf_medium / shelf_hard / shelf_all
ros2 run arm4r_gazebo plan_offline --scenario house        # AWS small house (provision: docker/house.sh)
```

### Shelf -> table scenarios (`shelf_easy` / `shelf_medium` / `shelf_hard`)

A harder, mobile-manipulation task: the robot **colocates at a shelf, reaches a
point on it, then relocates to a table and reaches a point on it**, navigating
around obstacles. There is no grasping — "reach" means driving the TCP to the
target point.

* **Scene:** a crop of the Moving AI Lab "room" benchmark map
  `8room_000.map` (bundled under `arm4r_gazebo/bench_maps/`, Open Data Commons
  Attribution License v1.0; cite Sturtevant 2012). Rooms and doorways become
  full-height walls; the doorway is widened so the base can pass.
* **Reach targets:** two designated cells — a high "shelf" point and a low
  "table" point; `shelf_medium`/`shelf_hard` add sphere obstacles.
* **Two-phase reference:** `plan_reference_multi` concatenates two DS rollouts
  (start->shelf, shelf->table) with a dwell at each; the optimiser runs once
  over the combined horizon.
* **Base relocation:** the base Fourier basis gains a smoothstep "settle" column
  (so it can end at a displaced pose instead of being forced back to the
  origin), the envelope is enlarged, and a base-footprint clearance term keeps
  the base off walls/spheres. Measured base travel is ~4 m with positive
  clearance, and both targets are reached to < 25 mm.

Artifacts are named `trajectory_shelf_<d>.npz`, `gazebo_scene_shelf_<d>.world`,
`testbed_shelf_<d>_{top,3d}.gif`, etc.

### House scenario (`house`)

A full-house benchmark on the **AWS RoboMaker Small House World** (`ros1` branch,
MIT), provisioned once with `docker/house.sh` into `output/aws_small_house/`
(worlds + models + maps + `NOTICE.md`, ~180 MB).

* **Scene:** the packaged SLAM map `maps/turtlebot3_waffle_pi/map.pgm` (500×500,
  0.05 m/px, origin (−12.5,−12.5)), downsampled ×2 to 0.10 m and cropped to the
  occupied bbox + 0.5 m; the two target furniture footprints are carved out and
  re-added as 3-D boxes. Whole-house AABB ≈ x[−10,10], y[−6.3,6.1], z[0,2.5].
* **Base:** a prescribed 2-D A\* route on the map (`base_route.py`) used directly
  as the base plan (~0.35 m/s, 1.5 s dwells); the base is not optimised.
* **Arm:** optimised only, in short **local windows around each dwell**
  (dwell ± `pad`, occupancy restricted to the base corridor ± `r_win`, i.e. the
  robot's direct surroundings), holding the retract pose in between. The arm
  reference is base-relative (retract during transit, reach at each dwell), not a
  whole-house TCP DS. Targets `ShoeRack_01` (4.298,−5.174) → `CoffeeTable_01`
  (1.512,−1.733), reach z 0.55.
* **Gazebo:** `gazebo_scene_house.world` is a copy of the packaged
  `small_house.world` (89 models incl. the ShoeRack/CoffeeTable and a sun light);
  `sim.launch.py` adds `output/aws_small_house/models` to `GAZEBO_MODEL_PATH` so
  the `model://aws_robomaker_*` URIs resolve.
* **Base frame:** `gazebo_ros_planar_move` expects `cmd_vel.linear` in the
  **base** frame; `trajectory_controller` rotates the world-frame plan velocity
  into the base frame by the measured yaw (essential once the heading turns —
  `easy`/`shelf_*` keep ψ≈0 and are unaffected).

```bash
docker/house.sh                                            # provision once (~180 MB)
ros2 run arm4r_gazebo plan_offline --scenario house --gifs
ros2 launch arm4r_gazebo sim.launch.py scenario:=house gui:=false
```

Both reaches land < 25 mm with positive self/env/joint clearance and small time
dilation (`rho ≈ 1–1.3`, `T_end ≈ 39 s`). Artifacts are `trajectory_house.npz`,
`testbed_house_{top,3d}.gif`, `gazebo_house_{top,3d}.gif`. Caveats: the map's 205
unknown pixels are treated as free, and the SLAM map disconnects some furniture
clusters (the colocations are chosen inside the robot's connected component).

This runs the model self-checks, the FMM+DS reference, the Fourier optimiser,
the offline computed-torque replay, and writes into **`output/`** (host:
`<repo>/output`, container: `/workspace/output`) — see [Outputs](#outputs).

Add `--figures` for the debug PNGs and `--gifs` for the animations. Planning is
heavy (minutes).

## Outputs

Everything generated goes to one directory: **`<repo>/output/`** in the project
base (mounted at `/workspace/output` in the container, set via `ARM4R_DATA_DIR`).
No generated Gazebo/model files live anywhere else.

| file | produced by | contents |
|---|---|---|
| `trajectory_<scenario>.npz` | `plan_offline` | controller input (T_real, Q_d, bd_off, bd_psi, tcp_w, …) |
| `trajectory_<scenario>.csv` | `plan_offline` | `time, base_x, base_y, base_yaw, q, qd, tau` |
| `arm4r_gazebo.urdf` | `plan_offline` | aligned Gazebo model |
| `model.json` | `plan_offline` | mechanical dynamic model (links/joints/limits/damping) extracted from the URDF, for the solver |
| `gazebo_scene_<scenario>.world` | `plan_offline` | world (ground, sun, obstacles); for `house` a copy of the AWS `small_house.world` |
| `testbed_<scenario>_top.gif` | `plan_offline --gifs` | Python-sim top-view animation |
| `testbed_<scenario>_3d.gif` | `plan_offline --gifs` | Python-sim 3D animation |
| `testbed_<scenario>_*.png` | `plan_offline --figures` | debug/3D/potential/collision figures |
| `gazebo_run_<scenario>.csv` | `trajectory_controller` (`record:=true`) | measured `t, plan_t, base, q` during the Gazebo run |
| `gazebo_<scenario>_top.gif` | `trajectory_controller` (auto) / `gazebo_gif` | the Gazebo run, same style/orientation as the Python top GIF |
| `gazebo_<scenario>_3d.gif` | `trajectory_controller` (auto) / `gazebo_gif` | the Gazebo run, same style/orientation as the Python 3D GIF |

The `testbed_*` GIFs are the Python simulation's own visualization (same scene,
obstacle positions, base motion and joint trajectory), so they can be compared
directly with the Gazebo window.

### Compare Python vs Gazebo one-to-one

The Gazebo run is recorded (`record:=true`) and, **when the plan completes, the
controller renders the GIFs itself and the launch ends automatically**:

```bash
ros2 run arm4r_gazebo plan_offline --scenario easy --gifs   # testbed_easy_{top,3d}.gif
ros2 launch      arm4r_gazebo sim.launch.py scenario:=easy   # runs; ends by itself and
                                                             # writes gazebo_easy_{top,3d}.gif
```

Both pairs share the same renderer, axes, scene and plan overlay, so the only
difference is the data (offline plan vs. measured in Gazebo) — a true one-to-one
comparison. Options: `exit_after:=false` keeps Gazebo open after the plan,
`render_gif:=false` skips the GIF. To re-render from a recorded run:
`ros2 run arm4r_gazebo gazebo_gif --scenario easy`.

To list them from the host:

```bash
ls -la output/
```

### 2. Launch Gazebo

```bash
ros2 launch arm4r_gazebo sim.launch.py scenario:=easy
```

Headless (no GUI window):

```bash
ros2 launch arm4r_gazebo sim.launch.py scenario:=easy gui:=false
```

Expected: Gazebo GUI with the world and the plan's obstacle spheres, the 4R arm
on its pedestal at `(-1.5, -0.45, 0)`, executing the planned motion while the
base drifts/yaws along `bd_off`/`bd_psi`. The controller logs TCP error and
loop timing about once per second.

## Observed topics

| topic | type | direction |
|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | controller_manager -> node |
| `/odom` | `nav_msgs/Odometry` | planar_move -> node |
| `/arm_effort_controller/commands` | `std_msgs/Float64MultiArray` | node -> hardware |
| `/cmd_vel` | `geometry_msgs/Twist` | node -> planar_move |

## Design decisions

* **Gazebo Classic 11 + Humble**, using `gazebo_ros2_control`, `controller_manager`
  and `gzserver`/`gzclient`.
* **The simulator prepares Gazebo.** `plan_offline` writes the aligned URDF, the
  scenario world and the trajectory, so the simulated robot/world always match
  the plan (no hand-copied coordinates, no divergence).
* **Mobile platform base.** `base_link` is the model root (a heavy platform);
  `gazebo_ros_planar_move` drives it forward/back and turns via `/cmd_vel` and
  holds z/roll/pitch, so the robot stays upright — matching the Python's mobile
  (x, y, yaw) base. (This replaced a `world`-rooted prismatic/revolute chain that
  Gazebo did not hold.) The commanded base velocity is **feedforward (plan) + a
  proportional correction on `/odom`** (`base_kp`, `base_kp_yaw`), so the base
  tracks the plan instead of lagging/under-travelling.
* **Robot topology.** `base_link (platform) -> j0_yaw -> pedestal -> j1 ->
  upper_arm -> j2 -> forearm -> j3 -> wrist -> tcp`. The pedestal rotates with
  the shoulder yaw (matches `arm_model`); `urdf_tools check` verifies this tree in
  addition to the kinematics/inertia.
* **Joint friction** equals `ARM['b'] = [2, 2, 1, 0.5]`; pitch axes `0 -1 0`.
* **Sim clock.** The controller uses `/clock` (`use_sim_time:=true`), so replay
  speed is independent of the Gazebo real-time factor.
* **Start in `q_start`.** Humble's `spawn_entity.py` cannot set joint positions
  (`-J` is disabled), so the arm spawns at `q=0`. `trajectory_controller` runs a
  `snap` startup: physics is paused (best effort), `arm_pos` (a
  `JointGroupPositionController`) holds the plan's `q_start`, then it switches to
  `arm_effort_controller` and unpauses. The run therefore *starts* at the planner's
  initial configuration (TCP at `START`), and the recording starts there too.

## Two things to check if something looks wrong

1. **Joint sign convention.** The pitch joints use `axis="0 -1 0"` so URDF `+q`
   equals the model's `Ry(-q)`. Verify with
   `ros2 topic echo /joint_states` against `joint_positions(q, ARM)`.
2. **Controller rate.** `joint_dynamics` costs one `mass7` plus five
   finite-difference `mass7` evaluations per step. If the logged step time
   exceeds budget, relaunch with `rate_hz` lower, e.g. via a parameter override,
   or reduce `--symlink-install` overhead by using a C++ node.

## GUI notes (WSL2)

`docker/run.sh` mounts `/tmp/.X11-unix`, sets `DISPLAY`/`WAYLAND_DISPLAY`, and
forces software rendering (`LIBGL_ALWAYS_SOFTWARE=1`) plus `QT_X11_NO_MITSHM=1`.
Gazebo will run on llvmpipe: correct but low-FPS for this small scene. If you
have working GPU passthrough you can drop `LIBGL_ALWAYS_SOFTWARE` and add
`--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl`.

## Coordinate frames and `urdf_tools`

`arm4r_gazebo/frames.py` is the single source of truth for the transforms
between the planner and Gazebo. Three frames are involved:

| frame | meaning |
|---|---|
| `W` | Gazebo world (z up, x forward). Obstacles, `start`, `goal`, base pose. |
| `M` | `arm_model` frame. `joint_positions(q)`/`tcp_pos(q)` already return `W` points with the base at `ARM['base']` and zero yaw. |
| `B` | URDF `base_link` frame (origin at the base, x forward). |

Rules:

- **Scene is verbatim.** Obstacles (`obs_centers`) are already in `W`; the SDF
  `<pose>` is the value unchanged. Never apply the base transform to the scene.
- **Only robot quantities are transformed** by the base pose:
  `p_base = ARM['base'] + [bd_off_x, bd_off_y, 0]`, `R_base = Rz(bd_psi)`;
  `p_W = p_base + R_base @ (p_M - ARM['base'])` (and the exact inverse).
- **Joint sign.** The pitch joints use `axis="0 -1 0"`, so `q_urdf == q_model`
  (`frames.PITCH_SIGN = +1`). With the "usual" `axis="0 1 0"` the sign flips.

Helpers: `base_pose`, `q_model_to_urdf`/`q_urdf_to_model`,
`point_model_to_world`/`point_world_to_model`, `tcp_world_from_q`,
`obstacles_to_world`, `quat_wxyz_to_ros_xyzw`/`quat_to_euler_rpy`. Used by the
planner export, the launch and the controller.

### Consistency tools

```bash
PKG=$(ros2 pkg prefix arm4r_gazebo)/share/arm4r_gazebo

ros2 run arm4r_gazebo urdf_tools selftest   # frame round-trips
ros2 run arm4r_gazebo urdf_tools check  $PKG/data/arm4r_gazebo.urdf
ros2 run arm4r_gazebo urdf_tools replay $PKG/data/arm4r_gazebo.urdf \
                                        $PKG/data/trajectory_easy.npz
```

`check` verifies the topology (world -> base chain -> platform -> pedestal -> arm
-> tcp) and compares axes, origins, COMs, `M(q)`, `g(q)`, limits and damping
against `arm_model`; `replay` pushes the plan through the URDF (setting the base
joints to `bd_off`/`bd_psi`) and prints the TCP error vs the plan (should be 0 mm).
