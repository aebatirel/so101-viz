"""A simulated stand-in for your rig, so the whole kit can be run and tested without hardware.

- SimArm answers like LeRobot's SO101Follower (degrees, gripper 0..100, send_action with max_relative_target),
  but its readings follow a hidden joint map: offsets of a few degrees and some joints counting the other way,
  as a real calibration can. The servos are position-only (no integral), so the arm sags under gravity.
- servo='fitted' (or 'pan_buzz', or a fit JSON path) swaps the ideal position servos for the model fitted to the owner's real arm
  (results/servo_fit/): the servos' speed and acceleration caps, the fitted stiffness, damping and friction, and
  stick-slip friction, so the arm lags and wiggles as the real one does. The default (None) is unchanged.
- bus= gives the servo bus a cost in time, as on the real arm: each read and each send takes that long while the
  physics goes on (BUSES: 'raw_serial', the raw backend's six one-at-a-time reads, about 6 per second;
  'raw_sync', one sync read for all six). The default (None) answers instantly, as before.
- SimWebcam renders RGB only (no depth) from a randomly placed camera with unknown intrinsics.
- ScriptedUser plays you: it moves the limp arm when asked, touches stickers on the table with the fingertip
  (to within about 1 mm), and clicks on images (to within about 1 px).
The scoring at the end of a test reads the object's true pose; nothing in the pipeline does.
"""
import mujoco
import numpy as np

from .rig import JAW_RANGE, JointMap, Kin, arm_spec
from sim.control import topdown_R
from sim.scene import look_at_xyaxes

REST_POSES = (np.array([0.0, -1.74, 1.57, 1.3, 0.0, 0.0]),    # folded down, gripper hanging in front of the base
              np.array([0.0, -1.74, 1.2, -1.4, 0.0, 0.0]))    # folded up, gripper pointing up
REST = REST_POSES[0]
# servo bus timing presets (seconds per read and per send). raw_serial: rawarm.RawArm reading the six servos one
# at a time, as every real raw-backend run until 2026-12-13 (167 +- 3 ms a control tick, i.e. 6 Hz, in all their
# logs); raw_sync: one sync read for all six (LeRobot's bus did this: the bowl runs streamed at 29 Hz)
BUSES = dict(raw_serial=dict(read_s=0.164, send_s=0.002, jitter=0.02),
             raw_sync=dict(read_s=0.012, send_s=0.002, jitter=0.2))
COLOURS = dict(red=(0.85, 0.12, 0.10), green=(0.15, 0.65, 0.25), blue=(0.15, 0.35, 0.85), yellow=(0.95, 0.80, 0.10),
               orange=(0.95, 0.45, 0.08), purple=(0.55, 0.2, 0.75))


def polar(r, a_deg):
    return np.array([r * np.cos(np.radians(a_deg)), r * np.sin(np.radians(a_deg))])


class SimRig:
    def __init__(self, seed, shape=None, n_stickers=8, width=1280, height=720, cam_fovy=None, cam_dist=(0.35, 0.6),
                 cam_up=(0.32, 0.6), objects='random', friction=None, servo=None, scene=None, bus=None,
                 cam_pose=None, rest=None):
        """cam_fovy: a fixed vertical field of view (degrees) instead of a random webcam's 42-58. cam_dist, cam_up:
        horizontal distance from the workspace and height of the camera (m). The same seed gives the same scene.

        objects: 'random' (a cylinder or box of random size and mass) or 'printed' (one of home.printables, drawn
        from its mesh, with its printed mass and inertia).
        friction: None keeps the original model, where the object's friction (0.6-1.0) only acts on the table: MuJoCo
        uses the larger of two geoms' coefficients, so the jaw pads' 1.0 wins at the grasp. A (low, high) range draws
        one coefficient and gives it to the object and both jaw pads, so it is the one acting at the grasp (the pads
        keep their own contact stiffness). Against the table the larger of it and the table's 0.8 still acts.
        servo: None (ideal position servos), 'fitted', 'pan_buzz' or a fit JSON (see the module docstring).
        bus: None (instant), a BUSES name or dict(read_s, send_s, jitter): the time each bus read and send takes.
        cam_pose: dict(pos, target, fovy, jitter): the webcam there (each of pos and target moved by up to jitter
        metres), instead of a random place, e.g. where the owner's webcam is. rest: the start pose (model radians)
        instead of one of REST_POSES.
        scene: instead of the random object, a function scene(spec, rng, clear) that adds its own bodies (the one to
        move named 'object', with a free joint) and returns dict(obj_xy, dims, shape, colour, mu_grip, sticker_ok
        (a test for where a calibration sticker may go), and anything else it wants kept as rig.scene_info);
        clear(xy, r) says whether a disc is clear of the folded arm. The default scenes are unchanged."""
        rng = self.rng = np.random.default_rng(seed)
        self.W, self.H = width, height
        spec = arm_spec()
        wb = spec.worldbody
        # ---- the object ----
        self.design = None
        self.scene_info = None
        if scene is not None:
            pass
        elif objects == 'printed':
            from .printables import DESIGNS, size_m
            self.design = str(rng.choice(list(DESIGNS)))
            self.shape, h, w, l = size_m(self.design)
            self.colour_name = str(rng.choice(list(COLOURS)))
        else:
            self.shape = shape or rng.choice(['cylinder', 'box'])
            self.colour_name = str(rng.choice(list(COLOURS)))
            h = rng.uniform(0.045, 0.08)
            if self.shape == 'cylinder':
                w = l = 2 * rng.uniform(0.016, 0.028)
            else:
                w, l = sorted([rng.uniform(0.025, 0.05), rng.uniform(0.025, 0.07)])
        if scene is None:
            self.dims = dict(height=h, width=w, length=l)
        if scene is not None:
            pass
        elif self.shape == 'cylinder':
            gkw = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[w / 2, h / 2, 0])
        else:
            gkw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=[l / 2, w / 2, h / 2])
        # the arm starts folded (as LeRobot leaves it); objects are never put where the folded arm already is
        self.rest = REST_POSES[int(rng.integers(2))] if rest is None else np.asarray(rest, float)
        rest_xy = Kin().cloud_world(self.rest)[:, :2]
        clear = lambda p, r: np.linalg.norm(rest_xy - p, axis=1).min() > r + 0.02
        if scene is not None:
            info = self.scene_info = scene(spec, rng, clear)
            self.obj_xy, self.place_xy = np.asarray(info['obj_xy'], float), info.get('place_xy')
            self.dims, self.shape, self.colour_name = info['dims'], info['shape'], info['colour']
            self.mu_grip = info['mu_grip']
        else:
            self._add_object(spec, wb, rng, clear, objects, friction, gkw)
        sticker_ok = (lambda p: True) if scene is None else info['sticker_ok']
        self.bus = BUSES[bus] if isinstance(bus, str) else bus
        self.cam_pose = cam_pose
        self.on_step = []                                    # f(rig) after every physics step (diagnostics)
        self._stickers_camera_compile(spec, wb, rng, n_stickers, cam_fovy, cam_dist, cam_up, friction, servo,
                                      sticker_ok)

    def _add_object(self, spec, wb, rng, clear, objects, friction, gkw):
        h = self.dims['height']
        half = 0.5 * np.hypot(self.dims['width'], self.dims['length'])
        while True:
            self.obj_xy = polar(rng.uniform(0.14, 0.25), rng.uniform(-55, 55))
            self.place_xy = polar(rng.uniform(0.14, 0.25), rng.uniform(-55, 55))
            if np.linalg.norm(self.obj_xy - self.place_xy) > 0.09 and clear(self.obj_xy, half) \
                    and clear(self.place_xy, half):
                break
        yaw = rng.uniform(-np.pi, np.pi)
        ob = wb.add_body(name='object', pos=[*self.obj_xy, h / 2 + 0.0005], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        ob.add_freejoint(name='object')
        mass = rng.uniform(0.02, 0.08)
        X, Y = (self.dims['length'], self.dims['width'])
        ob.explicitinertial = True
        ob.mass = mass
        ob.ipos = [0, 0, 0]                 # explicit: left unset, the compiled centre of mass is not the centre
        ob.inertia = [mass * (Y ** 2 + h ** 2) / 12, mass * (X ** 2 + h ** 2) / 12, mass * (X ** 2 + Y ** 2) / 12]
        rgba = [*COLOURS[self.colour_name], 1]
        if self.design is not None:
            # the printed part as it looks (open cup, chamfers); it collides as its cylinder or box (same outside)
            from .printables import mesh as design_mesh, printed_mass_g
            mm = design_mesh(self.design)
            mm.apply_scale(1e-3)
            mm.apply_translation([0, 0, -h / 2])
            ob.mass = mass = printed_mass_g(self.design) / 1000
            mm.density = mass / mm.volume
            ob.ipos = mm.center_mass.tolist()
            ob.inertia = np.diag(mm.moment_inertia).tolist()
            spec.add_mesh(name='object_mesh', uservert=mm.vertices.ravel().tolist(),
                          userface=mm.faces.ravel().tolist())
            ob.add_geom(name='object_visual', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='object_mesh', rgba=rgba,
                        density=0, contype=0, conaffinity=0, group=1)
            rgba, group = [0, 0, 0, 0], 3
        else:
            group = 1
        mu = rng.uniform(0.6, 1.0) if friction is None else rng.uniform(*friction)
        self.mu_grip = max(mu, 1.0) if friction is None else mu      # coefficient acting at the jaws
        tors = 0.005 if friction is None else 0.005 * mu               # torsional friction scales with the coefficient
        ob.add_geom(name='object', **gkw, rgba=rgba, density=0, friction=[mu, tors, 0.0001], condim=4, group=group)
        self._mu = mu

    def _stickers_camera_compile(self, spec, wb, rng, n_stickers, cam_fovy, cam_dist, cam_up, friction, servo,
                                 sticker_ok):
        # ---- stickers for the camera calibration: white paper dots, glued flat ----
        self.stickers = []
        for k in range(n_stickers):
            for _ in range(200):
                p = polar(rng.uniform(0.11, 0.28), rng.uniform(-60, 60))
                if all(np.linalg.norm(p - q) > 0.06 for q in self.stickers) and np.linalg.norm(p - self.obj_xy) > 0.05 \
                        and sticker_ok(p):
                    break
            self.stickers.append(p)
            wb.add_geom(name=f'sticker{k}', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.005, 0.0002, 0],
                        pos=[*p, 0.0002], rgba=[0.97, 0.97, 0.97, 1], contype=0, conaffinity=0, group=1)
        self.stickers = np.array(self.stickers)
        # ---- the webcam: somewhere around the workspace, 35-60 cm up, looking down at it ----
        for _ in range(0 if self.cam_pose else 500):
            az = np.radians(rng.uniform(-100, 100))
            dist, up = rng.uniform(*cam_dist), rng.uniform(*cam_up)
            ctr = np.array([0.19, 0.0, 0.0]) + np.r_[rng.normal(0, 0.03, 2), 0]
            pos = ctr + np.r_[dist * np.cos(az), dist * np.sin(az), up]
            fovy = rng.uniform(42, 58) if cam_fovy is None else cam_fovy
            if np.hypot(*pos[:2]) < 0.38:
                continue
            self._set_cam(pos, ctr, fovy)
            ws = np.array([np.r_[polar(r, a), z] for r in (0.1, 0.3) for a in (-60, 0, 60) for z in (0, 0.08)])
            uv = self.project_true(ws)
            if (uv[:, 0] > 30).all() and (uv[:, 0] < self.W - 30).all() and (uv[:, 1] > 30).all() \
                    and (uv[:, 1] < self.H - 30).all() and (self.Rcv @ (ws - pos).T)[2].min() > 0.1:
                break
        if self.cam_pose:
            cp, jit = self.cam_pose, self.cam_pose.get('jitter', 0.0)
            pos = np.asarray(cp['pos'], float) + rng.uniform(-jit, jit, 3)
            ctr = np.asarray(cp['target'], float) + np.r_[rng.uniform(-jit, jit, 2), 0]
            fovy = cp['fovy']
            self._set_cam(pos, ctr, fovy)
        wb.add_camera(name='webcam', pos=list(pos), xyaxes=look_at_xyaxes(pos, ctr).tolist(), fovy=fovy)
        self.cam_pos, self.fovy = pos, fovy
        self.m = spec.compile()
        if friction is not None and self.scene_info is None:
            for pad in ('pad_fixed', 'pad_moving'):
                self.m.geom_friction[self.m.geom(pad).id] = [self._mu, 0.01 * self._mu, 0.0001]
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:6] = self.rest
        self.d.ctrl[:6] = self.rest
        mujoco.mj_forward(self.m, self.d)
        self.oid = self.m.body('object').id
        self.servo = ServoModel(self.m, servo, self.rest) if servo is not None else None
        # ---- the hidden joint map (what LeRobot would report) ----
        flips = rng.random(5) < 0.3
        closed = rng.uniform(0, 4) if rng.random() < 0.5 else rng.uniform(96, 100)
        self.truth = JointMap(sign=np.where(flips, -1.0, 1.0).tolist(), zero_deg=rng.normal(0, 4, 5).tolist(),
                              grip_closed=closed, grip_open=100 - closed)
        self.kin = Kin()
        self.renderer = None
        self.arm, self.cam, self.clock, self.user = SimArm(self), SimWebcam(self), SimClock(self), ScriptedUser(self)

    # ---- true camera (OpenCV convention), for the scripted clicks and for scoring only ----
    def _set_cam(self, pos, target, fovy):
        xy = look_at_xyaxes(pos, target)
        x, y = xy[:3], xy[3:]
        z = np.cross(x, y)
        self.Rcv = np.stack([x, -y, -z])                  # world -> OpenCV camera
        self.tcv = -self.Rcv @ pos
        f = 0.5 * self.H / np.tan(np.radians(fovy) / 2)
        self.Ktrue = np.array([[f, 0, self.W / 2 - 0.5], [0, f, self.H / 2 - 0.5], [0, 0, 1]])

    def project_true(self, P):
        Pc = (self.Rcv @ np.asarray(P, float).reshape(-1, 3).T).T + self.tcv
        uv = Pc[:, :2] / Pc[:, 2:3]
        return uv * [self.Ktrue[0, 0], self.Ktrue[1, 1]] + self.Ktrue[:2, 2]

    def object_pose(self):                                  # scoring only
        return self.d.xpos[self.oid].copy(), self.d.xmat[self.oid].reshape(3, 3).copy()

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, self.H, self.W)
        self.renderer.update_scene(self.d, camera='webcam')
        return self.renderer.render()

    def close(self):
        """Free the offscreen renderer (each one holds a GL context and frame buffers, ~175 MB)."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class ServoModel:
    """The servo model fitted to the owner's real arm (results/servo_fit/README.md), on top of the rig's model: each
    servo's set point follows the goal through its speed and acceleration caps (home.replay_real.Servos, the same
    code the fit used), the fitted stiffness, damping and kinetic friction replace the official values, and each
    arm joint's friction switches to its static value while the joint is nearly still (stick-slip). The fitted
    payload term is left out: the simulated rig carries real objects."""

    def __init__(self, m, servo, q0):
        import json
        import os
        from .replay_real import CAP_A, CAP_V, DEFAULT, Servos
        named = dict(fitted='fit_v2_stickslip.json', pan_buzz='fit_v3c_pan_resonance.json')
        if servo in named:
            servo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'servo_fit',
                                 named[servo])
        p = {**DEFAULT, **json.load(open(servo))['params']}
        for j in range(6):
            k = m.actuator_gainprm[j, 0] * p['kp_scale'][j]
            m.actuator_gainprm[j, 0] = k
            m.actuator_biasprm[j, 1] = -k
            m.actuator_forcerange[j] *= p['force_scale']
            if p['damping'][j] is not None:
                m.dof_damping[j] = p['damping'][j]
            if p['frictionloss'][j] is not None:
                m.dof_frictionloss[j] = p['frictionloss'][j]
            if p['armature'][j] is not None:
                m.dof_armature[j] = p['armature'][j]
        self.p, self.source = p, servo
        self.fk = m.dof_frictionloss[:6].copy()
        self.fs = np.array([self.fk[j] if p['fs'][j] is None else p['fs'][j] for j in range(6)])
        self.stick = any(x is not None for x in p['fs'])
        self.v_stick = np.broadcast_to(np.asarray(p['v_stick'], float), (6,))
        self.v_max, self.a_max = CAP_V * p['v_scale'], CAP_A * p['a_scale']
        self._Servos = Servos
        self.reset(q0)

    def reset(self, q):
        self.profile = self._Servos(np.array(q, float), self.v_max, self.a_max)
        self.goal = np.array(q, float)

    def before_step(self, m, d):
        d.ctrl[:6] = self.profile.step(self.goal, m.opt.timestep)
        if self.stick:
            m.dof_frictionloss[:6] = np.where(np.abs(d.qvel[:6]) < self.v_stick, self.fs, self.fk)


class SimArm:
    """Answers like lerobot.robots.so_follower.SO101Follower(use_degrees=True)."""

    def __init__(self, rig, max_step_deg=8.0):
        self.rig, self.max_step = rig, max_step_deg
        self.torque_on = True
        self.last = None                                     # (time, reading) of the last read

    def connect(self):
        pass

    def _bus(self, key):
        """The bus busy for a read or a send (rig.bus): time passes and the physics goes on."""
        b = self.rig.bus
        if b and b.get(key):
            dt = b[key] * (1 + b.get('jitter', 0.0) * float(self.rig.rng.uniform(-1, 1)))
            self.rig.clock.sleep_until(self.rig.clock.now() + dt)

    def read(self):
        self._bus('read_s')
        a = self.rig.truth.to_action(self.rig.d.qpos[:6])
        r = {k: round(v / (360 / 4096)) * (360 / 4096) if k != 'gripper.pos' else round(v, 1) for k, v in a.items()}
        self.last = (self.rig.d.time, r)
        return r

    def send(self, action):
        if self.rig.bus and self.last is not None and self.rig.d.time - self.last[0] < 0.2:
            present = self.last[1]                           # as rawarm.RawArm: the clip uses the last reading
        else:
            present = self.read()
        goal = {k: float(np.clip(v, present[k] - self.max_step, present[k] + self.max_step)) for k, v in action.items()}
        q = self.rig.truth.to_q(goal)
        q[5] = np.clip(q[5], *JAW_RANGE)
        if self.rig.servo is not None:
            self.rig.servo.goal = q                       # the servos' own profile moves the set point (SimClock)
        else:
            self.rig.d.ctrl[:6] = q
        self._bus('send_s')
        return goal

    def torque(self, on):
        self.torque_on = on
        if on:
            self.rig.d.ctrl[:6] = self.rig.d.qpos[:6]
            self.rig.d.qvel[:] = 0
            if self.rig.servo is not None:
                self.rig.servo.reset(self.rig.d.qpos[:6])

    def disconnect(self):
        pass


class SimClock:
    def __init__(self, rig):
        self.rig = rig

    def now(self):
        return self.rig.d.time

    def sleep_until(self, t):
        d, m = self.rig.d, self.rig.m
        while d.time < t - 1e-9:
            if self.rig.arm.torque_on:
                if self.rig.servo is not None:
                    self.rig.servo.before_step(m, d)
                mujoco.mj_step(m, d)
            else:
                d.time += m.opt.timestep
            for f in self.rig.on_step:
                f(self.rig)


class SimWebcam:
    def __init__(self, rig):
        self.rig = rig

    def read(self):
        rgb = self.rig.render().astype(np.float32)
        rgb += self.rig.rng.normal(0, 2.5, rgb.shape)                  # sensor noise
        return np.clip(rgb[..., ::-1], 0, 255).astype(np.uint8)         # BGR, like OpenCV

    def close(self):
        pass


class ScriptedUser:
    """Does what the steps ask a person to do, with a person's imprecision."""

    def __init__(self, rig):
        self.rig = rig
        self.touched = []
        tk = Kin(rig.kin.m)
        tk.rb.sid = tk.tip_id                                # IK for the fingertip instead of the TCP
        self.tip_kin = tk

    def _set(self, q):
        assert not self.rig.arm.torque_on, 'the scripted person only moves the arm while its torque is off'
        self.rig.d.qpos[:6] = q
        self.rig.d.qvel[:] = 0
        mujoco.mj_forward(self.rig.m, self.rig.d)

    def ask(self, key, msg):
        rng, q = self.rig.rng, self.rig.d.qpos[:6].copy()
        if key == 'calib_pose':
            q[:5] = rng.normal(0, np.radians(2), 5)                       # by eye: within a few degrees
        elif key.startswith('move:'):
            j = int(key.split(':')[1])
            q[j] += rng.uniform(0.4, 0.7)                                 # in the direction the step asked for
        elif key == 'grip_closed':
            q[5] = JAW_RANGE[0]
        elif key == 'grip_open':
            q[5] = JAW_RANGE[1]
        elif key == 'rest':
            q = self.rig.rest.copy()
        elif key.startswith('touch:'):
            k = int(key.split(':')[1])
            p = np.r_[self.rig.stickers[k] + rng.normal(0, 0.0012, 2), rng.uniform(0, 0.0008)]
            az = np.arctan2(p[1], p[0]) + np.pi / 2
            seed = np.r_[-np.arctan2(p[1], p[0]), -0.2, 0.8, 1.0, 0.0, 0.0]
            q, e, _ = self.tip_kin.rb.ik(p, topdown_R(az), seed, w_rot=0.08, iters=200)
            q[5] = 0.0
            self.touched.append(k)
        self._set(q)

    def confirm(self, msg):
        return True

    def click(self, img, n, msg, key=None):
        rng = self.rig.rng
        if key == 'stickers':
            P = np.c_[self.rig.stickers[self.touched[:n]], np.zeros(n)]
        elif key == 'object':
            pos, _ = self.rig.object_pose()
            P = pos[None]
        elif key == 'place':
            P = np.r_[self.rig.place_xy, 0.0][None]
        else:
            raise ValueError(key)
        return self.rig.project_true(P) + rng.normal(0, 1.0, (len(P), 2))
