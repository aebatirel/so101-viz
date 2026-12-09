# Action library v2: reference for writing SO-101 task programs

A task program is one Python module with a function `run(r, sk, **options)`. It receives:

- `r`: the robot: an SO-101 arm with joint encoders, a gripper with one fixed and one moving jaw, and a fixed,
  calibrated depth camera looking down at the table.
- `sk`: numbers measured from a video of a person doing the task (listed in the task description).

It returns `None` when it has done the task, or a short failure label (`'perception'`, `'unreachable'`,
`'grasp_miss'`, ...). The program knows the scene only from `r.look()`, the encoders and the robot's own geometry.

```python
import numpy as np
from actions2 import *          # everything below
```

## The idea: plan where the part goes, the library moves the gripper

Pick a **reference point** on the part you will carry, for example the middle of its underside. Plan the grasp
with `plan_grasp(..., ref=that point)`. After the grasp, `held` (a `Held`) knows where that point sits in the
gripper; the jaw encoder corrects it across the jaws. Then say where the part should go:

- `move_object(r, held, p)`: straight line;
- `carry(r, held, p)`: up, across, down;
- `follow_object(r, held, s, X, T)`: along a path;
- `lower(r, held, p)`: straight down onto p.

In each, `p` is where the reference point goes. `turn=a` turns the part about the vertical by `a` radians,
relative to how it was gripped. You rarely need TCP coordinates; `held.tcp_for(p, turn)` gives them.

## Conventions

- Metres, radians, seconds. World frame: origin at the arm's base on the table, z up. Heights are above the table.
- The TCP (tool centre point) is the middle of the fixed pad's inner face. The gripper's x axis is the closing
  direction (fixed pad towards moving jaw). `topdown_R(az)` = gripper pointing straight down, closing axis at
  azimuth `az`.
- The SO-101 is a 5-axis arm: the tool can only tilt within the vertical plane through the base. Top-down
  poses near the table are reachable roughly 12-25 cm from the base axis. Always plan with reachability checks
  (`plan_grasp` does them).
- The arm must be out of the camera's view when you look: `let_go` and `r.home()` fold it away.
- Time limits: 60 s of simulated time per scene (`TimeoutError` past it), 180 s of computing time.

## Perception (on the points `P` from `rgb, P = r.look()`)

| Function | Returns |
|---|---|
| `objects(P)` | every object on the table, largest first: dicts `center` (xy), `top` (height), `axis` (xy unit, longest spread), `length`, `width` (spread along/across), `n`, `P` (its points). Skips the arm. |
| `nearest(objs, xy, max_dist=None)` | the object nearest to xy (or None) |
| `find_open_containers(P, r.rng, r_range=(0.015, 0.05), max_top=0.12)` | cups/bowls: dicts `center`, `radius` (wall middle), `outer`, `height` (rim), `n` |
| `fit_rim(obj_points, r.rng, r_range)` | circle through the top band of one object: same dict as above, or None |
| `top_feature(obj_points, min_rise=0.006, r_range=(0.004, 0.03))` | a small part on top of a larger one (a knob on a lid): `center`, `radius`, `top`, `base_top` (the larger part's top face), `base_radius`, `rise`; or None |
| `find_boards(P)` | thin boards standing on an edge: `axis`, `normal`, `center`, `top`, `length`, `gap` (widest gap in the top edge), `gap_at`, `slot` (gap_at if it looks like a slot, else None), `n` |
| `top_face(obj_points)`, `principal_axis(xy)`, `edge_line(xy)`, `largest_gap(u)`, `clusters(P)` | lower-level helpers (v1) |

The camera's calibration is off by a few mm and the depth is noisy: detected positions are typically 2-6 mm off.
Approaching with a clearance and the centring close absorbs this. For precise placing, look again with the part
held near its goal and correct; the camera error then mostly cancels.

## Grasping

`plan_grasp(r, center, width, top, z=None, floor=0.0, ref=None, az=None, later=(), check=None, clear=0.006, open_extra=0.02, flip=False, roll_ok=1.2, roll_weight=1.0, first_ok=True)` → `GraspPlan`

Plans a top-down grasp across a part `width` wide.
- `center`: xy of the middle of the section the jaws close on.
- `top`: the part's top height.
- `z`: TCP height (default `grasp_z(top, floor)`: mid-height, the pads at least 3 mm above `floor`, the height of
  whatever is under the gripped section).
- `ref`: the reference point (default: `center` at height `floor`).
- `az`: candidate closing-axis azimuths (a list or one number); default `azimuths(center, flip=flip)`: around the
  radial direction, then the same turned 180°.
- `flip=True` (with the default `az`): the jaws swapped. A direction turned 180° is used whenever one is reachable;
  the others only when none is.
- `later`: poses the part must reach with this same grasp: `pose(p, turn=0, loose=False, tol=0.003)` or plain points
  (p = where the reference point goes). Checked for reachability, so the grasp suits the whole task.
- `check(plan)` → `bool` or `(ok, cost)` or `(ok, cost, info_dict)`: any other test; its cost is added.

Returns the best plan: `.ok`, `.reason`, `.az`, `.R`, `.at`, `.closed_at`, `.above`, `.width`, `.gap_open`,
`.ref`, `.ref_local`, `.roll`, `.later_q`, `.info`, `.tcp_for(p, turn)`.

`pick(r, find, retries=2, tag='pick', set_down=None, back_up=0.03, settle=0.4, **grab_options)` → `(held, None)` or `(None, label)`

The usual way to grasp. `find(attempt)` is your function: it looks and returns a `GraspPlan`, a failure label, or
None. Use `flip=attempt % 2 == 1` so a retry comes from the other side.
- A plan that is not `.ok` ends the pick with `'unreachable'`.
- On a miss, it backs off: puts the part down first if `set_down` (TCP height above the close position) is given,
  opens, goes home, then calls `find` again.
- Labels: `'perception'`, `'unreachable'`, `'grasp_miss'`.
- grab_options: `lift=0.015`, `close_s=0.5`, `lift_s=0.5`, `check_before_lift=False` (do not lift on a miss),
  `track_max=0.006` (None: do not judge by the tracking error, e.g. for a part that hangs).

`grab(r, plan, ...)` → `Held` does one attempt. `Held`: `.ok`, `.plan`, `.grasp` (`.gap`, `.closed`, `.track`),
`.ref_local`, `.turn`, `.R(turn=None)`, `.tcp_for(p, turn=None)`, `.where(r)` (the reference point now).

Other helpers:
- `grasp_z(top, floor=0.0)`;
- `azimuths(xy, around='radial'|'tangential'|angle, offsets_deg=..., both=True, flip=False)`;
- `in_hand_centre(gap)`, `width_from_gap(gap)`: jaw-encoder calibration;
- `MAX_GRASP_WIDTH` = 0.08.

## Moving a held part

| Function | Does |
|---|---|
| `move_object(r, held, p, turn=None, T=None, speed=0.08)` | the reference point in a straight line to p, turning to `turn`; returns `(ok, worst IK error m)` |
| `carry(r, held, p, turn=None, height=None, clear=(), margin=0.01)` | up, across at one height, down to p. `clear`: `[(xy, radius, top)]` obstacles to pass over. Returns the height used. |
| `follow_object(r, held, s, X, T, turn=None)` | along points X (k x 3) at phases s (0..1) over T s |
| `keep_above(X, regions, margin=0.005)` | a copy of path X raised over `(xy, r_out, z_min[, r_in])` regions |
| `video_path(s, progress, rise, xy0, xy1, z_ref, k_up, k_down, z0, z1)` | the video's path shape on this scene → `(s, X)` |
| `tilt_pose(at, theta, local, side, psi0=None)` | for pouring/tipping: `(tcp, R, psi)` putting the held point `local` (gripper frame, e.g. `held.ref_local + [0, side * radius, height]`) at `at`, tilted by theta about the closing axis; the closing axis must be tangential (`az = azimuth(part) + side * pi/2`). `tilt_R(psi, theta, side)`: that orientation. Move with `r.follow`. |

## Putting it down

`lower(r, held, p, turn=None, speed=0.02, T=None, profile=None, compliant=False, search_axis=None, settle=0.2)` → `dict(seated, offset, worst, search)`

Lowers the part straight down until its reference point is at p. If the part is not above p, it first moves across.
- `profile(u)`: height fraction from 1 to 0, for a video's descent shape.
- `compliant=True`: gives way sideways when a chamfer pushes, and stops if held up.
- `search_axis`: if held up, backs up and retries shifted ±2.5 / ±5 mm along that axis.

It stores the servo effort before the descent for `let_go(relax=True)`.

`let_go(r, held, relax=False, open_to=None, open_s=0.3, step_off=0.0, up=0.03, to=None, T_up=0.8, home=True, settle=0.4)`

Releases the part and leaves, in this order:
1. `relax`: first stop pushing on parts in contact; use it after an insertion.
2. Open the jaw to `open_to` (default: the approach opening).
3. Move the fixed pad `step_off` off the part.
4. Go up by `up`, or to the point `to`.
5. Go home.

`free_spot(r, center, dist, z, directions=None, P=None, clear_r=0.0)` → xy or None

A reachable spot in the work area `dist` from center, to set a part down. Pass `P` and `clear_r` to keep clear of
other objects. `z` is the TCP height there.

## Watching what happens (sensors only)

| Function | Does |
|---|---|
| `with step(r, name, **info) as s:` | logs the phase's begin and end (duration, failure, sensors at the end); an exception inside is logged with the step's name. `s.note(**values)`; `return s.fail(label, **values)` records and returns a failure label. |
| `check_holding(r, held)` | still in the jaw? `dict(ok, gap_mm, gap_at_grasp_mm, margin_mm, track_mm)` (logged). ok while the gap stays more than half-way from the empty-jaw target back to its value at the grasp (a carried part creeps 1-2 mm) |
| `compare(objs_before, objs_after)` | what changed between two looks: `dict(moved, gone, new, unchanged)` |
| `check_placed(objs, xy, top=None, radius=0.02, top_tol=0.006, r=r)` | is an object at xy (and at that height)? `dict(ok, found, offset_mm, top)` |
| `sensors(r)` | `t`, measured TCP, tracking error, jaw gap |

The skills log their own outcomes:
- `pick`, `grab`: held, closed, gap, width from the gap, tracking error;
- `lower`: drop, seated, offset, worst tracking error;
- `let_go`;
- `move_warning`: a move the arm missed by more than 5 mm.

Together with your `step`s, these logs are what you get back after a test run.

## Video numbers

| Name | Is |
|---|---|
| `curve(s, v, lo=None, hi=None)` | a video profile as a function of u in [0, 1], scaled so lo → 0, hi → 1 |
| `video_seconds(sk, frame0, frame1)` | seconds between two video frames at this arm's pace (× `TIME_SCALE` = 2) |

## Geometry

`topdown_R(az)`, `rot(axis, a)`, `min_jerk(s)`, `wrap(a)`, `radial(xy)` (unit vector from the base), `tangent(xy)`,
`circle_pts(c, r, z)` (for `r.show`).

## The robot `r` (lower level)

All calls of the v1 API are available. Points must be 3 numbers (x, y, z): a 2-number point raises a clear
`ValueError`. An orientation may be a 3x3 matrix or a number (taken as `topdown_R(az)`).

| Call | Returns / does |
|---|---|
| `r.look(roi=WORKSPACE)` | `(rgb, P)`, P = k x 3 points, z = height above the table (> 6 mm) |
| `r.show(rgb, polys=(), texts=())` | overlay for the video: polys = `[(k x 3 points, BGR colour, closed)]` |
| `r.camera_sees(q, pts)` | fraction of the points the camera would see past the arm at joints q |
| `r.t`, `r.q`, `r.tcp()`, `r.tcp_measured()`, `r.tracking_error()`, `r.gap()`, `r.jaw(gap)` | time, commanded joints (5 + jaw), TCP commanded / from encoders, their distance, jaw gap (m), jaw joint value for a gap |
| `r.fk(q)`, `r.ik(p, R, q0, iters=80, w_rot=0.25)`, `r.seed(p)`, `r.reach(p, R, q0=None, loose=False)` | kinematics; reach → `(ok, q)` (3 mm, 0.05 rad; loose: tilt up to 0.35 rad) |
| `r.hand_points(q)` | points on the wrist and jaws at q (clearance checks) |
| `r.move_joints(q, T, jaw=None)`, `r.move_line(p, R, T)`, `r.follow(p_fn, R_fn, T)`, `r.follow_points(s, X, T, R)`, `r.lift(dz, R, T)`, `r.hold(T)`, `r.open(gap, T=0.3)`, `r.home(T=1.5, settle=0.4)` | motion; move_line / follow return `(ok, worst IK error)` |
| `r.grasp(...)`, `r.back_off(grasp, ...)`, `r.release(R, gap_open, ...)`, `r.servo_effort()`, `r.relax(R, effort)`, `r.descend_compliant(...)`, `r.insert(...)` | the v1 building blocks the skills use |
| `r.log(event, **values)`, `r.report(**values)`, `r.checkpoint(name, **values)` | events for the log (any values), values for the result, a phase the scorer may record |

Constants: `HOME`, `SQUEEZE` (0.004, the jaw is commanded this far inside the part), `PAD_HALF_H` (0.0165, half the
pad height), `TCP_LOCAL`, `WORKSPACE` (0.04, 0.40, -0.30, 0.22), `TRACK_MAX` (0.006), `CLEAR` (0.006), `V_CARRY` (0.08).

## Template

```python
import numpy as np
from actions2 import *


def run(r, sk, max_retries=2):
    with step(r, 'look') as s:
        rgb, P = r.look()
        objs = objects(P)
        if len(objs) < 2:
            return s.fail('perception', n_objects=len(objs))
        part, goal = objs[0], objs[1]                  # the task's decision: which object is which
        r.log('detect', part=part['center'], part_top=part['top'], goal=goal['center'], goal_top=goal['top'])
    target = np.r_[goal['center'], goal['top']]        # where the part's reference point (its underside) goes

    def find(attempt):                                 # look (again on a retry) and plan
        o = part
        if attempt > 0:
            o = nearest(objects(r.look()[1]), part['center'], 0.03)
            if o is None:
                return 'perception'
        return plan_grasp(r, o['center'], o['width'], o['top'],
                          later=[pose(target + [0, 0, 0.02]), pose(target)], flip=attempt % 2 == 1)

    with step(r, 'pick') as s:
        held, why = pick(r, find, retries=max_retries, set_down=0.002)
        if held is None:
            return s.fail(why)

    with step(r, 'place') as s:
        carry(r, held, target + [0, 0, 0.02], clear=[(goal['center'], 0.05, goal['top'])])
        if not check_holding(r, held)['ok']:
            return s.fail('dropped')
        lower(r, held, target + [0, 0, 0.001], speed=0.02)
        let_go(r, held)

    with step(r, 'check') as s:
        placed = check_placed(objects(r.look()[1]), goal['center'], r=r)
        if not placed['ok']:
            return s.fail('not_placed', **placed)
    return None
```
