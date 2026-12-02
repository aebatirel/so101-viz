"""MuJoCo scene: SO-101 arm (official TheRobotStudio MJCF, 12 V STS3215 servo model), table, one cup with a
handle, a basket, an optional conveyor belt, and a fixed RGB-D camera at a known pose.

World frame: z up, table top at z = 0, the arm's pan axis at the origin, the arm facing +x.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np
import trimesh

# Gripper geometry measured from the official meshes (v2d_demo/README.md, "Gripper pads"):
# gripper body frame: x = closing direction (fixed jaw -> moving jaw), z = away from the fingertips.
FIXED_PAD = dict(pos=(-0.0135, 0.0, -0.0875), size=(0.0045, 0.008, 0.0165))      # inner face at x = -0.009
MOVING_PAD = dict(pos=(-0.0073, -0.0647, 0.0189), size=(0.005, 0.0173, 0.008))   # jaw frame, inner face x = -0.0123
PALM = dict(pos=(0.0, 0.0, -0.01), size=(0.02, 0.02, 0.01))
FIXED_FACE_X = -0.009
PAD_Z = -0.0875                     # pad centre along the gripper z axis
PAD_HALF_H = 0.0165

BASE_POS = (-0.0231, -0.0208, -0.0301)      # puts the pan axis at the origin and the base on the table
BASE_QUAT = (np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))   # +90 deg about z: the arm faces +x
ROBOT_BOX = (-0.08, -0.065, 0.0, 0.04, 0.065, 0.17)             # keep-out box around the base (planner)


@dataclass
class CupSpec:
    radius: float = 0.022         # outer radius at the rim (m)
    height: float = 0.07
    wall: float = 0.0025
    mass: float = 0.035
    friction: float = 0.8
    handle: bool = True
    rgba: tuple = (0.86, 0.80, 0.68, 1.0)


@dataclass
class SceneSpec:
    cup: CupSpec = field(default_factory=CupSpec)
    cup_xy: tuple = (0.22, -0.05)
    cup_yaw: float = 0.0          # handle azimuth (rad)
    basket_xy: tuple = (0.10, 0.22)
    basket_inner: tuple = (0.12, 0.12)
    basket_wall_h: float = 0.05
    cam_pos: tuple = (0.22, -0.30, 0.52)       # the camera's true pose (may differ from the calibrated one)
    cam_target: tuple = (0.22, -0.02, 0.0)
    cam_fovy: float = 55.0
    conveyor: bool = False
    conveyor_y: tuple = (-0.20, 0.08)          # belt extent along y (cups travel in +y)
    conveyor_x: float = 0.22
    conveyor_speed: float = 0.03               # m/s


def look_at_xyaxes(pos, target, up=(0, 0, 1)):
    """MuJoCo camera: looks along -z, y is up in the image."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return np.r_[x, y]


def cup_mesh(c: CupSpec):
    """Visual mesh of an open cup with a C-shaped handle (body origin = bottom centre)."""
    r, h, t = c.radius, c.height, c.wall
    wall = trimesh.creation.annulus(r_min=r - t, r_max=r, height=h - t, sections=48)
    wall.apply_translation([0, 0, t + (h - t) / 2])
    bottom = trimesh.creation.cylinder(radius=r, height=t, sections=48)
    bottom.apply_translation([0, 0, t / 2])
    parts = [wall, bottom]
    if c.handle:
        hr = 0.3 * h
        tor = trimesh.creation.torus(major_radius=hr, minor_radius=0.0035, major_sections=32, minor_sections=10)
        tor.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        tor.apply_translation([r + 0.2 * hr, 0, 0.5 * h])
        keep = tor.vertices[:, 0] > r - 0.002            # drop the half inside the cup wall
        faces = tor.faces[keep[tor.faces].all(1)]
        parts.append(trimesh.Trimesh(tor.vertices, faces, process=True))
    m = trimesh.util.concatenate(parts)
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def handle_box(c: CupSpec):
    """Collision box for the handle, in the cup frame: (pos, half sizes)."""
    hr = 0.3 * c.height
    out = 1.2 * hr + 0.0035                     # radial reach beyond the wall
    return (c.radius + out / 2 - 0.001, 0.0, 0.5 * c.height), (out / 2, 0.004, hr + 0.0035)


def base_spec(mjcf_path=None, center=(0.12, 0.05, 0.1)):
    """Arm (with the pad, palm and TCP additions), table and lights: the part every task scene shares."""
    if mjcf_path is None:
        from robot_descriptions import so_arm101_mj_description as d
        mjcf_path = d.MJCF_PATH
    spec = mujoco.MjSpec.from_file(mjcf_path)
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.stat.extent = 0.6
    spec.stat.center = list(center)

    base = spec.body('base')
    base.pos = BASE_POS
    base.quat = BASE_QUAT
    for name in ('gripper', 'moving_jaw_so101_v1'):        # mesh hulls fill the space between the fingers
        for g in spec.body(name).geoms:
            if g.group == 3:
                g.contype = 0
                g.conaffinity = 0
    pad_kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, condim=4, friction=[1.0, 0.01, 0.0001], group=3,
                  rgba=[0.15, 0.15, 0.15, 1], solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    spec.body('gripper').add_geom(name='pad_fixed', **pad_kw, **FIXED_PAD)
    spec.body('moving_jaw_so101_v1').add_geom(name='pad_moving', **pad_kw, **MOVING_PAD)
    spec.body('gripper').add_geom(name='palm', type=mujoco.mjtGeom.mjGEOM_BOX, group=3, **PALM)
    spec.body('gripper').add_site(name='tcp', pos=(FIXED_FACE_X, 0, PAD_Z), size=[0.003] * 3)

    wb = spec.worldbody
    spec.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.55, 0.47, 0.38], rgb2=[0.52, 0.44, 0.35], width=300, height=300)
    mat = spec.add_material(name='table')
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    mat.texrepeat = [8, 8]
    wb.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.01], pos=[0.15, 0, 0],
                material='table', friction=[0.8, 0.005, 0.0001])
    wb.add_light(name='sun', pos=[0.3, -0.2, 1.2], dir=[-0.2, 0.15, -1], diffuse=[0.7, 0.7, 0.7],
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
    wb.add_light(name='fill', pos=[-0.3, 0.4, 0.8], dir=[0.3, -0.4, -0.8], diffuse=[0.3, 0.3, 0.3])
    return spec


def add_cameras(spec, cam_pos, cam_target, cam_fovy, view_pos=(0.62, -0.42, 0.42), view_target=(0.12, 0.05, 0.05)):
    """The fixed RGB-D camera the robot uses ('cam') and the camera the videos are rendered from ('view')."""
    wb = spec.worldbody
    wb.add_camera(name='cam', pos=list(cam_pos), xyaxes=look_at_xyaxes(cam_pos, cam_target).tolist(), fovy=cam_fovy)
    wb.add_camera(name='view', pos=list(view_pos), xyaxes=look_at_xyaxes(view_pos, view_target).tolist(), fovy=45)


def add_ring(body, name, r_out, h, wall, z0=0.0, n_seg=24, rgba=(0.8, 0.8, 0.8, 1), friction=0.8, bottom=True,
             group=3, taper=0.0, **kw):
    """Hollow cylinder for collisions: n_seg wall boxes (flat faces outward) plus an optional bottom disc.
    Body frame: z along the axis, bottom at z0. taper (rad): the wall leans inward towards the bottom (a lead-in
    chamfer, like the flange of a pot lid); r_out is then the outer radius at the top."""
    half_w = r_out * np.tan(np.pi / n_seg) + 0.0005
    rc = r_out * np.cos(np.pi / n_seg) - wall / 2            # box centre radius: outer face on the inscribed circle
    hs = h / 2 / np.cos(taper)
    rc -= hs * np.sin(taper)
    for k in range(n_seg):
        a = 2 * np.pi * k / n_seg
        qz = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        qy = np.array([np.cos(taper / 2), 0, np.sin(taper / 2), 0])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qz, qy)
        body.add_geom(name=f'{name}_w{k}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[wall / 2, half_w, hs],
                      pos=[rc * np.cos(a), rc * np.sin(a), z0 + h / 2], quat=q.tolist(),
                      friction=[friction, 0.005, 0.0001], condim=4, group=group, rgba=list(rgba), **kw)
    if bottom:
        body.add_geom(name=f'{name}_bottom', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r_out - 0.0005, wall / 2],
                      pos=[0, 0, z0 + wall / 2], friction=[friction, 0.005, 0.0001], condim=4, group=group,
                      rgba=list(rgba), **kw)


def ring_mesh(r_out, h, wall, bottom=True, sections=48):
    """Visual mesh of an open cylinder (bottom at z = 0)."""
    w = trimesh.creation.annulus(r_min=r_out - wall, r_max=r_out, height=h - (wall if bottom else 0), sections=sections)
    w.apply_translation([0, 0, (wall if bottom else 0) + (h - (wall if bottom else 0)) / 2])
    parts = [w]
    if bottom:
        b = trimesh.creation.cylinder(radius=r_out, height=wall, sections=sections)
        b.apply_translation([0, 0, wall / 2])
        parts.append(b)
    m = trimesh.util.concatenate(parts)
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def build(s: SceneSpec, mjcf_path=None):
    spec = base_spec(mjcf_path)
    wb = spec.worldbody

    # basket: floor + four walls
    bx, by = s.basket_xy
    ix, iy = s.basket_inner
    t, h = 0.006, s.basket_wall_h
    bas = wb.add_body(name='basket', pos=[bx, by, 0])
    brgba = [0.25, 0.45, 0.70, 1]
    bas.add_geom(name='basket_floor', type=mujoco.mjtGeom.mjGEOM_BOX, size=[ix / 2 + t, iy / 2 + t, 0.002],
                 pos=[0, 0, 0.002], rgba=brgba)
    for k, (px, py, sx, sy) in enumerate([(ix / 2 + t / 2, 0, t / 2, iy / 2 + t), (-ix / 2 - t / 2, 0, t / 2, iy / 2 + t),
                                          (0, iy / 2 + t / 2, ix / 2, t / 2), (0, -iy / 2 - t / 2, ix / 2, t / 2)]):
        bas.add_geom(name=f'basket_wall{k}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, h / 2],
                     pos=[px, py, h / 2], rgba=brgba)

    if s.conveyor:
        y0, y1 = s.conveyor_y
        belt = wb.add_body(name='belt', pos=[s.conveyor_x, (y0 + y1) / 2, 0])
        belt.add_geom(name='belt', type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, (y1 - y0) / 2, 0.002], pos=[0, 0, 0.002],
                      rgba=[0.12, 0.12, 0.12, 1], friction=[1.0, 0.005, 0.0001])

    # cup: free body, cylinder + handle collision, hollow visual mesh
    c = s.cup
    cup = wb.add_body(name='cup', pos=[s.cup_xy[0], s.cup_xy[1], 0.004 if s.conveyor else 0.0],
                      quat=[np.cos(s.cup_yaw / 2), 0, 0, np.sin(s.cup_yaw / 2)])
    cup.add_freejoint(name='cup')
    cup.explicitinertial = True
    cup.mass = c.mass
    cup.ipos = [0, 0, 0.4 * c.height]
    ixx = c.mass * (3 * c.radius ** 2 + c.height ** 2) / 12
    cup.inertia = [ixx, ixx, c.mass * c.radius ** 2 / 2]
    v, f = cup_mesh(c)
    spec.add_mesh(name='cup_vis', uservert=v.ravel().tolist(), userface=f.ravel().tolist())
    cup.add_geom(name='cup_vis', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='cup_vis', contype=0, conaffinity=0,
                 group=1, rgba=list(c.rgba), density=0)
    cup.add_geom(name='cup_body', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c.radius, c.height / 2],
                 pos=[0, 0, c.height / 2], friction=[c.friction, 0.005, 0.0001], condim=4, group=3, rgba=[1, 0, 0, 0.3])
    if c.handle:
        hp, hs = handle_box(c)
        cup.add_geom(name='cup_handle', type=mujoco.mjtGeom.mjGEOM_BOX, size=list(hs), pos=list(hp),
                     friction=[c.friction, 0.005, 0.0001], group=3, rgba=[1, 0, 0, 0.3])

    add_cameras(spec, s.cam_pos, s.cam_target, s.cam_fovy)
    model = spec.compile()
    return model, spec
