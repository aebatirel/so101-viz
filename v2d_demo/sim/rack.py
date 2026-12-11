"""Plate into a dish rack, learned from V2D episodes 27 and 12 (a pot and a cup put into a plastic dish rack;
episode 13 as a check; skill_rack.json). December 2026 request: "a video of someone putting a plate on the dish
rack ... create a policy in the simulation ... I will run my SO-101 with that".

Set-up: a toy plate (a flat well and a brim) lies on the table. A plate rack stands within reach: a floor with
low walls and a row of thin fins across it; each gap between two fins is a slot for one plate standing on its
edge. Some of the slots farthest from the robot may already hold plates. The task: put the plate into a free slot,
standing on its edge, without knocking the other plates out.

Why the rack must face the robot (geometry, not a choice): the plate is pinched across its brim with the gripper
pointing down, so the plate's face is square to the gripper axis. The SO-101 has five joints: its gripper axis
always lies in the vertical plane through the base. A plate standing upright therefore faces the robot's base, and
the row of slots must point at the base (within a few degrees; the fins leave about +-7 deg of play). The scenes
here sample a set-up error of +-3 deg and +-6 mm.

Design choices (labelled): plates 9.5-12 cm across and 1.2-1.8 cm deep, 15-35 g; fins 3 mm thick, 4-5 cm tall,
leaving 1.0-1.6 cm of room beside a plate (with 2.5 cm fins a plate leaning on a fin slid over: it needs tall
supports or a deep cradle, as real racks have); the rack's walls 0.8-1.5 cm above the fins; a fixed RGB-D camera with the calibration error of
the other tasks. Only finish() reads the simulator's object state, after the program has returned.
"""
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np
import trimesh

from .scene import add_cameras, add_ring, base_spec
from .tasks_common import true_camera

FAILURES = ('perception', 'unreachable', 'grasp_miss', 'dropped', 'not_in_slot', 'tilted', 'shared_slot',
            'knocked', 'time_limit')
METRICS = ('slot', 'lean_deg', 'yaw_deg', 'bottom_mm', 'sim_time_s')
ROI = (0.04, 0.40, -0.30, 0.22)
PLATE_RGBA = (0.85, 0.12, 0.55, 1.0)
RACK_RGBA = (0.10, 0.72, 0.78, 1.0)
T_PLATE = 0.0025                  # plate material thickness
FIN_T = 0.003
FLOOR_Z = 0.008                   # rack floor top
WALL_T = 0.005
END_MARGIN = 0.012                # end fin to end wall
LEAN_MAX_DEG = 30.0               # standing: plate face within this of vertical
YAW_MAX_DEG = 30.0                # ... and facing along the row within this


@dataclass
class PlateSpec:
    D: float = 0.11               # outer diameter
    h: float = 0.015              # total height (lying flat)
    r_floor: float = 0.03         # radius of the well's flat floor
    taper: float = 0.6            # well wall: angle from vertical (rad), leaning outwards going up
    mass: float = 0.025
    friction: float = 0.6

    @property
    def R(self):
        return self.D / 2

    @property
    def r_well(self):             # outer radius of the well wall at its top (where the brim starts)
        return self.r_floor + (self.h - T_PLATE) * np.tan(self.taper)


@dataclass
class RackScene:
    plate: PlateSpec = field(default_factory=PlateSpec)
    plate_xy: tuple = (0.15, -0.12)
    row_az: float = 0.15          # azimuth of the row line (rad)
    row_dir_err: float = 0.0      # the row's direction minus the radial direction (rad): set-up error
    row_offset: float = 0.0       # the row line's offset from the base axis, sideways (m): set-up error
    r_near: float = 0.255         # distance from the base to the nearest slot's centre, along the row
    n_slots: int = 4
    pitch: float = 0.031
    fin_h: float = 0.025          # fin height above the floor
    inner_w: float = 0.13         # inside width across the row
    wall_z: float = 0.05          # wall top above the table
    n_pre: int = 0                # plates already standing in the farthest slots
    pre_lean: tuple = ()          # their initial lean (rad) each
    cam_pos: tuple = (0.22, -0.30, 0.52)
    cam_target: tuple = (0.22, -0.02, 0.0)

    # --- derived geometry (world), used by build() and finish() only
    def row(self):
        """(origin xy of slot 0's centre, unit row direction away from the base, unit sideways direction)."""
        rad = np.array([np.cos(self.row_az), np.sin(self.row_az)])
        side = np.array([-rad[1], rad[0]])
        a = self.row_az + self.row_dir_err
        u = np.array([np.cos(a), np.sin(a)])
        o = rad * self.r_near + side * self.row_offset
        return o, u, np.array([-u[1], u[0]])

    def slot_centres(self):
        o, u, _ = self.row()
        return [o + u * k * self.pitch for k in range(self.n_slots)]

    def fins_u(self):
        """Fin positions along the row, relative to slot 0's centre."""
        return [(k - 0.5) * self.pitch for k in range(self.n_slots + 1)]


def sample_scene(rng, cal_err=None):
    cp, ct = true_camera(rng, cal_err)
    for _ in range(500):
        D = rng.uniform(0.095, 0.12)
        h = rng.uniform(0.012, 0.018)
        plate = PlateSpec(D=D, h=h, r_floor=D / 2 * rng.uniform(0.45, 0.58), taper=np.radians(rng.uniform(25, 45)),
                          mass=rng.uniform(0.015, 0.035), friction=rng.uniform(0.45, 0.8))
        if plate.R - plate.r_well < 0.012:            # a brim at least 1.2 cm wide
            continue
        pr, pa = rng.uniform(0.15, 0.20), np.radians(rng.uniform(-55, -28))
        n = int(rng.choice([3, 4]))
        s = RackScene(plate=plate, plate_xy=(pr * np.cos(pa), pr * np.sin(pa)),
                      row_az=np.radians(rng.uniform(0, 18)), row_dir_err=np.radians(rng.uniform(-3, 3)),
                      row_offset=rng.uniform(-0.006, 0.006), r_near=rng.uniform(0.245, 0.27), n_slots=n,
                      pitch=h + FIN_T + rng.uniform(0.010, 0.016), fin_h=rng.uniform(0.040, 0.050),
                      inner_w=D + rng.uniform(0.015, 0.03), wall_z=0.0, cam_pos=cp, cam_target=ct)
        s.wall_z = FLOOR_Z + s.fin_h + rng.uniform(0.008, 0.015)
        if s.r_near + (n - 1) * s.pitch > 0.355:
            continue
        # the whole rack inside the camera's work area, clear of the plate
        corners = rack_corners(s)
        if not (corners[:, 0].min() > ROI[0] + 0.02 and corners[:, 0].max() < ROI[1] - 0.005
                and corners[:, 1].max() < ROI[3] - 0.005):
            continue
        if np.min(np.linalg.norm(corners - np.asarray(s.plate_xy), axis=1)) < plate.R + 0.03:
            continue
        s.n_pre = int(rng.choice([0, 1, 2], p=[0.4, 0.35, 0.25]))
        s.n_pre = min(s.n_pre, n - 1)
        s.pre_lean = tuple(float(x) for x in rng.uniform(0.04, 0.10, s.n_pre))
        return s
    raise RuntimeError('no scene')


def rack_corners(s):
    o, u, v = s.row()
    f = s.fins_u()
    u0, u1 = f[0] - END_MARGIN - WALL_T, f[-1] + END_MARGIN + WALL_T
    w = s.inner_w / 2 + WALL_T
    return np.array([o + u * a + v * b for a in (u0, u1) for b in (-w, w)])


# ---------------------------------------------------------------- the parts
def plate_mesh(p: PlateSpec, sections=64):
    """Visual mesh: the plate's cross-section revolved about its axis (body origin = bottom centre)."""
    t, h, R, rf, rw = T_PLATE, p.h, p.R, p.r_floor, p.r_well
    lean = np.tan(p.taper)
    prof = [(0, 0), (rf, 0), (rw, h - t), (R, h - t), (R, h), (rw - t * lean, h), (rf - t * lean, t), (0, t)]
    m = trimesh.creation.revolve(np.array(prof, float), sections=sections)
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def add_plate(spec, wb, name, p: PlateSpec, pos, quat, rgba=PLATE_RGBA):
    b = wb.add_body(name=name, pos=list(pos), quat=list(quat))
    b.add_freejoint(name=name)
    b.explicitinertial = True
    b.mass = p.mass
    b.ipos = [0, 0, 0.6 * p.h]
    b.inertia = [p.mass * p.R ** 2 / 4, p.mass * p.R ** 2 / 4, p.mass * p.R ** 2 / 2]
    if f'{name}_vis' not in [m.name for m in spec.meshes]:
        v, f = plate_mesh(p)
        spec.add_mesh(name=f'{name}_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    b.add_geom(name=f'{name}_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'{name}_vis', contype=0,
               conaffinity=0, group=1, rgba=list(rgba), density=0)
    kw = dict(rgba=[1, 0, 0, 0.3], friction=p.friction, group=3, solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    b.add_geom(name=f'{name}_floor', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[p.r_floor, T_PLATE / 2],
               pos=[0, 0, T_PLATE / 2], friction=[p.friction, 0.005, 0.0001], condim=4, group=3, rgba=[1, 0, 0, 0.3],
               solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    # (the tilted wall boxes reach ~0.6 mm below their base: start them 0.8 mm up)
    add_ring(b, f'{name}_wall', p.r_well, p.h - T_PLATE - 0.0008, T_PLATE, z0=0.0008, n_seg=24, bottom=False,
             taper=p.taper, **kw)
    add_ring(b, f'{name}_brim', p.R, T_PLATE, p.R - p.r_well + T_PLATE, z0=p.h - T_PLATE, n_seg=32, bottom=False, **kw)
    return b


def upright_quat(u, lean=0.0):
    """Plate frame for a plate standing in a slot: its axis (well opening) along -u (towards the base), leaning by
    `lean` rad towards +u (away from the base)."""
    a = -np.r_[u, 0.0]
    a = a * np.cos(lean) + np.array([0, 0, 1.0]) * np.sin(lean)
    a /= np.linalg.norm(a)
    x = np.array([0, 0, 1.0]) - a * a[2]
    x /= np.linalg.norm(x)
    y = np.cross(a, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, a], 1).ravel())
    return q


def build(s: RackScene):
    spec = base_spec(center=(0.2, 0.0, 0.06))
    # The plate hangs from a pinch across its brim for ~10 s. MuJoCo's soft contacts let a pinched part creep
    # (dev seed 1001: 5 deg of pivot in 3 s under a ~34 N squeeze holding a ~0.001 N m load, then a drop); the
    # noslip post-solver removes that artifact (with it the same grasp holds within 0.1 mm). Rack task only: the
    # other tasks' scores were measured without it.
    spec.option.noslip_iterations = 5
    wb = spec.worldbody
    p = s.plate
    add_plate(spec, wb, 'plate', p, (s.plate_xy[0], s.plate_xy[1], 0.0002), (1, 0, 0, 0))
    o, u, v = s.row()
    yaw = float(np.arctan2(u[1], u[0]))
    rack = wb.add_body(name='rack', pos=[o[0], o[1], 0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=list(RACK_RGBA), group=1, condim=4, friction=[0.6, 0.005, 0.0001])
    f = s.fins_u()
    u0, u1 = f[0] - END_MARGIN, f[-1] + END_MARGIN
    w = s.inner_w / 2
    rack.add_geom(name='rack_floor', size=[(u1 - u0) / 2 + WALL_T, w + WALL_T, FLOOR_Z / 2],
                  pos=[(u0 + u1) / 2, 0, FLOOR_Z / 2], **kw)
    for k, side in enumerate((-1, 1)):
        rack.add_geom(name=f'rack_side{k}', size=[(u1 - u0) / 2 + WALL_T, WALL_T / 2, s.wall_z / 2],
                      pos=[(u0 + u1) / 2, side * (w + WALL_T / 2), s.wall_z / 2], **kw)
        rack.add_geom(name=f'rack_end{k}', size=[WALL_T / 2, w, s.wall_z / 2],
                      pos=[(u0 if side < 0 else u1) + side * WALL_T / 2, 0, s.wall_z / 2], **kw)
    for k, fu in enumerate(f):
        rack.add_geom(name=f'rack_fin{k}', size=[FIN_T / 2, w, s.fin_h / 2], pos=[fu, 0, FLOOR_Z + s.fin_h / 2], **kw)
    # plates already in the farthest slots: standing on the floor, leaning a little away from the base
    cs = s.slot_centres()
    for i in range(s.n_pre):
        k = s.n_slots - 1 - i
        lean = s.pre_lean[i]
        q = upright_quat(u, lean)
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, q)
        Rm = Rm.reshape(3, 3)
        # body origin = the plate's bottom centre (on its axis). Local x points up: the rim's lowest point is at
        # local (-R, 0, h - t/2); put it 1 mm above the floor, with the plate's mid-thickness over the slot centre.
        pos = np.zeros(3)
        pos[:2] = cs[k] - (Rm @ np.array([-p.R, 0, p.h / 2]))[:2]
        pos[2] = FLOOR_Z + 0.001 - (Rm @ np.array([-p.R, 0, p.h - T_PLATE / 2]))[2]
        add_plate(spec, wb, f'pre{i}', p, pos, q, rgba=(0.7, 0.15, 0.6, 1))
    add_cameras(spec, s.cam_pos, s.cam_target, 55.0, view_pos=(0.62, -0.40, 0.42), view_target=(0.2, 0.02, 0.06))
    return spec.compile()


# ---------------------------------------------------------------- scoring (simulator state, after the program)
def plate_state(s, P, R):
    """For a plate body at P (origin = bottom centre) with rotation R: its centre, axis, the slot it is in
    (index, or None), lean (deg of its face from vertical: 0 standing, 90 lying), yaw (deg between its axis and the row), lowest point."""
    p = s.plate
    o, u, v = s.row()
    ax = R[:, 2]
    centre = P + ax * p.h / 2
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rim = P[None] + (np.c_[p.R * np.cos(a), p.R * np.sin(a), np.full_like(a, p.h)]) @ R.T
    low = float(rim[:, 2].min())
    lean = float(np.degrees(np.arcsin(min(1.0, abs(ax[2])))))
    h_ax = ax[:2] / max(np.linalg.norm(ax[:2]), 1e-9)
    yaw = float(np.degrees(np.arccos(min(1.0, abs(h_ax @ u)))))
    cu, cv = (centre[:2] - o) @ u, (centre[:2] - o) @ v
    f = s.fins_u()
    slot = None
    if abs(cv) < s.inner_w / 2 and f[0] < cu < f[-1]:
        slot = int(np.searchsorted(f, cu) - 1)
    return dict(centre=centre, slot=slot, lean=lean, yaw=yaw, low=low, cu=float(cu), cv=float(cv))


def finish(rb, d, truth, s, log, result, recorder):
    """Success: the plate stands in a slot that was free (lowest rim point within 8 mm of the floor, face within
    30 deg of vertical and facing along the row within 30 deg) and every plate that was in the rack is still in its
    slot, standing. Failure labels: a label the program returned is kept; else dropped (not over the rack's
    inside), not_in_slot (inside the rack but not standing in a slot, e.g. lying on the fins), tilted, shared_slot
    (in an occupied slot), knocked (another plate left its slot or fell)."""
    pp, Rp = truth('plate')
    st = plate_state(s, pp, Rp)
    occupied = {s.n_slots - 1 - i for i in range(s.n_pre)}
    knocked = []
    for i in range(s.n_pre):
        pi, Ri = truth(f'pre{i}')
        si = plate_state(s, pi, Ri)
        if si['slot'] != s.n_slots - 1 - i or si['lean'] > LEAN_MAX_DEG + 15:
            knocked.append(i)
    lean_from_vertical = st['lean']
    result.update(slot=st['slot'], lean_deg=round(lean_from_vertical, 1), yaw_deg=round(st['yaw'], 1),
                  bottom_mm=round((st['low'] - FLOOR_Z) * 1000, 1), plate_final=np.round(st['centre'], 4).tolist(),
                  across_mm=round(st['cv'] * 1000, 1), n_pre=s.n_pre, sim_time_s=round(rb.t, 2))
    if result['failure'] is None:
        o, u, v = s.row()
        f = s.fins_u()
        inside = abs(st['cv']) < s.inner_w / 2 + WALL_T and f[0] - END_MARGIN < st['cu'] < f[-1] + END_MARGIN
        standing = lean_from_vertical < LEAN_MAX_DEG and st['yaw'] < YAW_MAX_DEG
        if not inside:
            result['failure'] = 'dropped'
        elif st['slot'] is None or st['low'] > FLOOR_Z + 0.008 or lean_from_vertical > 60:
            result['failure'] = 'not_in_slot'
        elif st['slot'] in occupied:
            result['failure'] = 'shared_slot'
        elif not standing:
            result['failure'] = 'tilted'
        elif knocked:
            result['failure'] = 'knocked'
        else:
            result['success'] = True
    result['log'] = log
    if recorder:
        recorder.end(result)
    return result


def scene_info(s):
    """Plain-number summary of a scene for logs."""
    out = asdict(s)
    out['slot_centres'] = [np.round(c, 4).tolist() for c in s.slot_centres()]
    return out
