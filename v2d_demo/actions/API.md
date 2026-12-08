# Action library: reference for writing SO-101 task programs

A task program is one Python function, `run(r, sk, **options)`, in `programs/<task>.py`. It receives:

- `r`: a `Robot` (below): the arm with joint encoders, the gripper and a fixed, calibrated depth camera.
- `sk`: the numbers taken from the human video for this task (`skill_<task>.json`, its `main` part).

It returns `None` when it has done the task, or a failure label (a short string such as `'perception'`,
`'unreachable'`, `'grasp_miss'`). Scoring is done afterwards by the test harness, from the simulator. The program
must never read the simulator's object state: it knows the scene only from `r.look()`, the joint encoders and the
robot's own geometry. Fixed facts about the parts (from their design, e.g. a board's thickness) may be constants.

```python
from actions import *
```

## Conventions

- Metres, radians, seconds. World frame: origin at the arm's base on the table, z up. `r.look()` gives heights
  above the table.
- The TCP (tool centre point) is the middle of the fixed pad's inner face. The gripper's x axis is the closing
  direction (from the fixed pad towards the moving jaw); its z axis points up out of the wrist, so the tool points
  down along -z. `topdown_R(az)` is the gripper pointing straight down with its closing axis at azimuth `az`.
- The SO-101 is a 5-axis arm: the tool axis can only point within the vertical plane through the base. Not every
  pose is reachable; always check with `r.reach` before moving.
- The gripper has one fixed and one moving jaw. Use `r.grasp`, which handles this (centring close).

## Robot `r`

**Sensing**

| Call | Returns / does |
|---|---|
| `r.look(roi=WORKSPACE)` | `(rgb, P)`: one depth image; `P` = points (k x 3) inside `roi` = (x0, x1, y0, y1), z = height above the table, only z > 6 mm. Noisy; the camera's calibration is off by a few mm. |
| `r.show(rgb, polys=(), texts=())` | Overlay for the video: polys = [(k x 3 world points, BGR colour, closed)]. No effect on the robot. |
| `r.camera_sees(q, pts)` | Fraction of world points the camera would see past the robot's own body at joint vector `q`. |
| `r.rng` | Random generator to pass to the fitting functions (RANSAC). |

**State (encoders)**

| Call | Returns |
|---|---|
| `r.t` | time (s) |
| `r.q` | commanded joint vector (5 arm joints + jaw), a copy |
| `r.tcp()` / `r.tcp_measured()` | commanded / measured TCP position |
| `r.tracking_error()` | distance between them (m): large = the arm is held back (caught, pushing on something) |
| `r.gap()` | jaw gap from the jaw encoder (m); over-reads wide openings by ~4-5 mm |
| `r.jaw(gap)` | jaw joint value for a gap |

**Kinematics**

| Call | Returns |
|---|---|
| `r.fk(q)` | `(TCP position, gripper orientation 3x3)` |
| `r.ik(p, R, q0, iters=80, w_rot=0.25)` | `(q, position error m, orientation error rad)`; lower `w_rot` lets orientation give way |
| `r.seed(p)` | a starting joint vector for IK towards p |
| `r.reach(p, R, q0, loose=False)` | `(ok, q)`: ok if within 3 mm and 0.05 rad (loose: the tool may tilt 0.35 rad). Chain calls, passing the last `q`, to check a sequence of poses. |
| `r.hand_points(q)` | points on the wrist, gripper and moving jaw at `q` (for clearance checks) |

**Motion** (all block until done; T in seconds)

| Call | Does |
|---|---|
| `r.move_joints(q, T, jaw=None)` | joint-space move, minimum-jerk timing; jaw = joint value or None (keep) |
| `r.move_line(p, R, T, jaw_fn=None, w_rot=0.25)` | straight TCP line to p; returns `(ok, worst IK error)` |
| `r.follow(p_fn, R_fn, T, jaw_fn=None, w_rot=0.25)` | track `p_fn(u)`, `R_fn(u)`, u from 0 to 1 over T; returns `(ok, worst)` |
| `r.follow_points(s, X, T, R, w_rot=0.08)` | track points X (k x 3) at phases s (0..1) |
| `r.lift(dz, R, T, w_rot=0.25)` | straight up by dz |
| `r.hold(T)` | keep still |
| `r.open(gap, T=0.3)` | set the jaw to `gap`, arm still |
| `r.home(T=1.5, settle=0.4)` | fold the arm out of the camera's view (do this before `r.look()`) |

**Grasp and release**

`r.grasp(q_pre, at, closed_at, R, width, gap_open, close_s=0.5, lift=0.015, lift_s=0.5, check_before_lift=False, track_max=0.006)`
→ `Grasp(held, closed, gap, track, closed_at, R, width, gap_open)`.
Top-down grasp of an object `width` wide across the closing axis. Moves to the pre-grasp joint vector `q_pre`
with the jaw open to `gap_open`, goes straight down to `at` (fixed pad a clearance outside the object), then closes
the jaw while moving the fixed pad in to `closed_at` (centring close: both pads converge on the object, so a
detection error pushes it by that error only). Then lifts by `lift` and checks with the encoders: `closed` = the
jaw stopped on the object; `held` = closed and the gripper is within `track_max` of its command (not caught low or
dragging). Typical clearance: 6-9 mm. `check_before_lift=True`: do not lift on a miss.

| Call | Does |
|---|---|
| `r.back_off(grasp, up=0.03, settle=0.4, set_down=None)` | after a failed grasp: set the object down if it is held badly (TCP `set_down` above the close position), open, lift, go home |
| `r.release(R, gap_open, up=0.03, to=None, T_up=0.8)` | open, wait, move up by `up` (or to point `to`) |
| `r.servo_effort()` | the servos' integral term now; take it while a held part hangs in free air |
| `r.relax(R, effort=None, T=0.3)` | before releasing parts in contact: stop pushing sideways (and restore `effort`) so opening the jaw does not shove them |

**Contact**

| Call | Does |
|---|---|
| `r.descend_compliant(xy, z_from, z_to, T, R, h_fn, admittance=True)` | lower the TCP at xy, height `z_to + (z_from - z_to) * h_fn(u)`; gives way sideways when a chamfer pushes; stops if held up. Returns `(reached, last position, xy offset, worst tracking error)` |
| `r.insert(xy, z_from, z_to, T, R, h_fn, search_axis, admittance=True, steps=(0.0025, -0.0025, 0.005, -0.005), backup=0.006)` | `descend_compliant`, and if held up: back up, shift along `search_axis` by each step, go down again. Returns `(seated, xy offset, worst, search log)` |

**Reporting**

| Call | Does |
|---|---|
| `r.log(event, **values)` | record an event (arrays stored rounded) |
| `r.report(**values)` | values for the trial's result (e.g. attempts used) |
| `r.checkpoint(name, **values)` | tell the test harness a phase is done (it may record the scene) |

## Perception (functions on the points from `r.look()`)

| Function | Returns |
|---|---|
| `clusters(P, cell=0.004, min_pts=80)` | list of point arrays, one per object (connected on an xy grid), largest first |
| `find_open_containers(P, rng, r_range=(0.015, 0.05), max_top=0.12)` | cups/bowls: dicts `center` (xy), `radius` (wall middle), `outer`, `height` (rim), `n` |
| `fit_rim(P, rng, r_range)` | circle through the top band of one object's points: same dict, or None |
| `top_face(P, band=0.004)` | `(points, centroid xy, height)` of the top face of one object |
| `principal_axis(xy)` | `(axis, centroid, (u_lo, u_hi), (v_lo, v_hi))`: direction of largest spread and spread along/across (percentiles) |
| `edge_line(xy)` | a thin straight edge seen from above: dict `axis`, `normal`, `center`, `line_point`, `u` (sorted positions along), `mid`, `extent`, `width`, `length` |
| `largest_gap(u)` | `(index, width, middle)` of the widest gap between sorted positions |

Objects whose centre is within 9 cm of the base axis are the arm itself; `find_open_containers` skips them.

## Geometry and the video's numbers

| Name | Is |
|---|---|
| `topdown_R(az)` | gripper pointing down, closing axis at azimuth az |
| `rot(axis, a)` | rotation matrix |
| `min_jerk(s)` | smooth 0 → 1 for s in [0, 1] |
| `wrap(a)` | angle to [-pi, pi) |
| `circle_pts(c, r, z, n=48)` | points on a horizontal circle (for `r.show`) |
| `video_path(s, progress, rise, xy0, xy1, z_ref, k_up, k_down, z0, z1)` | the video's path shape on this scene: horizontal progress xy0 → xy1, heights scaled from the video, ends pinned to z0, z1; returns `(s, X)` |
| `TIME_SCALE` | 2.0: run the video's phase durations at half speed on this arm |

## Constants

`HOME` (folded joint vector), `SQUEEZE` (0.004: the jaw is commanded this far inside the object's width),
`PAD_HALF_H` (0.0165: half the pad height; keep the TCP this far plus a margin above the table or an edge),
`TCP_LOCAL` (the TCP in the gripper body frame), `WORKSPACE` (0.04, 0.40, -0.30, 0.22), `TRACK_MAX` (0.006).

## Pattern

```python
def run(r, sk, max_retries=2):
    for attempt in range(max_retries + 1):
        rgb, P = r.look()
        cups = find_open_containers(P, r.rng)
        if not cups:
            return 'perception'
        c = cups[0]
        az = np.arctan2(c['center'][1], c['center'][0]) + np.pi / 2     # closing axis tangential
        cv = np.array([np.cos(az), np.sin(az)])
        z = max(0.5 * c['height'], PAD_HALF_H + 0.006)
        at = np.r_[c['center'] - cv * (c['outer'] + 0.006), z]
        ok1, q = r.reach(at, topdown_R(az), r.seed(at))
        ok2, q_pre = r.reach(at + [0, 0, c['height'] - z + PAD_HALF_H + 0.008], topdown_R(az), q)
        if not (ok1 and ok2):
            return 'unreachable'
        g = r.grasp(q_pre, at, at + np.r_[cv * 0.006, 0], topdown_R(az), 2 * c['outer'], 2 * c['outer'] + 0.026)
        if g.held:
            break
        r.back_off(g, set_down=0.002)
    else:
        return 'grasp_miss'
    ...                       # the task: move, pour, place, insert
    r.release(topdown_R(az), g.gap_open)
    r.home()
    return None
```
