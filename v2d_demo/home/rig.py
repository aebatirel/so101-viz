"""The hardware side of the home kit: the arm model, the joint map between LeRobot's readings and the model,
the real arm (LeRobot SO-101 follower), a webcam (OpenCV), a clock and the person at the keyboard.

Conventions (robot frame, metres): the origin is on the table under the shoulder-pan axis, x points forward
(away from the base), y to the robot's left, z up. The table top is z = 0.

The model is the SO-101 MuJoCo description `so101_new_calib.xml`. Its joint zero is LeRobot's calibration pose
(upper arm up, forearm forward and level, gripper straight ahead with the moving jaw on top). LeRobot in degrees
mode reports roughly 0 there too, but not exactly (its zero is the middle of the range you swept during
calibration), and some joints may count the other way. Step 1 measures both, per joint.
"""
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sim.control import N_ARM, Robot  # noqa: E402
from sim.scene import base_spec  # noqa: E402

MOTORS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
TIP = (-0.011, 0.0, -0.104)          # fixed-jaw fingertip in the gripper frame (lowest vertices of the jaw mesh)
JAW_RANGE = (-0.1745, 1.745)         # model jaw angle, closed .. open (rad)
DEFAULT_CALIB = os.path.join(os.getcwd(), 'home_calib')

# How each joint moves when its model angle increases, seen by a person standing behind the robot
DIRECTIONS = {
    'shoulder_pan': 'swing the whole arm to the robot\'s RIGHT (clockwise seen from above)',
    'shoulder_lift': 'tilt the upper arm FORWARD, towards the table in front of the robot',
    'elbow_flex': 'bend the forearm DOWN',
    'wrist_flex': 'tilt the gripper tip DOWN',
    'wrist_roll': 'roll the gripper so that the moving jaw turns to the robot\'s LEFT '
                  '(counter-clockwise, seen from behind the robot)',
}


def arm_spec():
    spec = base_spec()
    spec.body('gripper').add_site(name='tip', pos=list(TIP), size=[0.002] * 3)
    return spec


class Kin:
    """Kinematics of the arm (no physics): fingertip and TCP positions, IK, the jaw's angle-to-gap table, and a
    cloud of points on the gripper for clearance checks."""

    def __init__(self, model=None):
        self.m = model if model is not None else arm_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.rb = Robot(self.m, self.d)
        self.tip_id = self.m.site('tip').id
        self.lo, self.hi = self.m.jnt_range[:6, 0].copy(), self.m.jnt_range[:6, 1].copy()
        self._cloud()

    def tip(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tip_id].copy()

    def tcp(self, q):
        return self.rb.fk(q)

    def gap(self, q6):
        return float(np.interp(q6, self.rb.jaw_q, self.rb.jaw_gap))

    def q_for_gap(self, gap):
        return self.rb.q_for_gap(gap)

    def _cloud(self, n=120):
        """Mesh vertices of the wrist, gripper and moving jaw (subsampled), in their body frames."""
        mujoco.mj_kinematics(self.m, self.d)
        self.cloud = []
        rng = np.random.default_rng(0)
        for name in ('wrist', 'gripper', 'moving_jaw_so101_v1'):
            b = self.m.body(name).id
            pts = []
            for g in range(self.m.ngeom):
                if self.m.geom_bodyid[g] == b and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH \
                        and self.m.geom_group[g] == 2:
                    mid = self.m.geom_dataid[g]
                    v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
                    pw = v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
                    pts.append((pw - self.d.xpos[b]) @ self.d.xmat[b].reshape(3, 3))
            if pts:
                P = np.vstack(pts)
                low = np.argsort(P[:, 2])[:n // 2]                  # keep the lowest points (fingertips) ...
                P = np.vstack([P[low], P[rng.choice(len(P), n, replace=False)]])    # ... and a random spread
                self.cloud.append((b, P))

    def cloud_world(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return np.vstack([P @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b] for b, P in self.cloud])

    def silhouette_px(self, cam, q, shape, pad_px=4):
        """Where the arm at joints q covers the image (uint8 mask, 1 = arm): each visual mesh's projected convex hull,
        grown by pad_px. Used to leave the arm out when fitting an object's outline it may hide."""
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mask = np.zeros(shape[:2], np.uint8)
        for g in range(self.m.ngeom):
            if self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or self.m.geom_group[g] != 2:
                continue
            mid = self.m.geom_dataid[g]
            v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
            pw = v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            if (cam.R @ pw.T + np.reshape(cam.t, (3, 1)))[2].min() <= 0.01:     # behind or at the camera
                continue
            uv = cam.project(pw).astype(np.float32)
            cv2.fillConvexPoly(mask, np.round(cv2.convexHull(uv).reshape(-1, 2)).astype(np.int32), 1)
        if pad_px > 0:
            mask = cv2.dilate(mask, np.ones((2 * pad_px + 1, 2 * pad_px + 1), np.uint8))
        return mask


@dataclass
class JointMap:
    """LeRobot reading (degrees; gripper 0..100) <-> model angle (rad).
    q = sign * (deg - zero_deg) * pi / 180 for the five arm joints; the gripper is linear between the readings
    for fully closed and fully open."""
    sign: list = field(default_factory=lambda: [1.0] * N_ARM)
    zero_deg: list = field(default_factory=lambda: [0.0] * N_ARM)
    grip_closed: float = 0.0
    grip_open: float = 100.0
    notes: dict = field(default_factory=dict)

    def to_q(self, obs):
        q = np.zeros(6)
        for j, mname in enumerate(MOTORS):
            q[j] = self.sign[j] * (obs[f'{mname}.pos'] - self.zero_deg[j]) * np.pi / 180
        u = (obs['gripper.pos'] - self.grip_closed) / (self.grip_open - self.grip_closed)
        q[5] = JAW_RANGE[0] + u * (JAW_RANGE[1] - JAW_RANGE[0])
        return q

    def to_action(self, q):
        a = {f'{mname}.pos': float(self.zero_deg[j] + self.sign[j] * q[j] * 180 / np.pi)
             for j, mname in enumerate(MOTORS)}
        u = (q[5] - JAW_RANGE[0]) / (JAW_RANGE[1] - JAW_RANGE[0])
        a['gripper.pos'] = float(np.clip(self.grip_closed + u * (self.grip_open - self.grip_closed), 0, 100))
        return a

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        json.dump(asdict(self), open(path, 'w'), indent=1)

    @classmethod
    def load(cls, path):
        return cls(**json.load(open(path)))


# ------------------------------------------------------------------------------------------------- real hardware
class RealArm:
    """LeRobot's SO-101 follower in degrees mode. `max_step_deg` is LeRobot's own safety clip: no command moves a
    joint more than this many degrees away from where it is now."""

    def __init__(self, port, robot_id, max_step_deg=8.0):
        import logging
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        # LeRobot warns on every clipped command. While the jaws squeeze an object the gripper command is always
        # clipped (it asks for a narrower gap than the object allows), which would flood the console. The executor
        # watches the arm joints itself (it stops when one lags its plan by more than 15 deg).
        logging.getLogger('lerobot.robots.utils').setLevel(logging.ERROR)
        cfg = SO101FollowerConfig(port=port, id=robot_id, use_degrees=True, max_relative_target=max_step_deg,
                                  disable_torque_on_disconnect=True)
        self.robot = SO101Follower(cfg)

    def connect(self):
        self.robot.connect(calibrate=True)        # uses your LeRobot calibration file; asks only if there is none

    def read(self):
        obs = self.robot.get_observation()
        return {k: float(v) for k, v in obs.items() if k.endswith('.pos')}

    def send(self, action):
        return self.robot.send_action(action)

    def torque(self, on):
        (self.robot.bus.enable_torque if on else self.robot.bus.disable_torque)()

    def disconnect(self):
        self.robot.disconnect()


class Webcam:
    def __init__(self, index=0, width=1280, height=720):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(int(index) if str(index).isdigit() else index)
        if not self.cap.isOpened():
            raise RuntimeError(f'cannot open camera {index}')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(15):                         # let auto exposure settle
            self.cap.read()

    def read(self):
        for _ in range(3):                          # drop buffered frames: we want the scene as it is now
            self.cap.grab()
        ok, img = self.cap.read()
        if not ok:
            raise RuntimeError('camera read failed')
        return img                                  # BGR

    def close(self):
        self.cap.release()


class Clock:
    def now(self):
        return time.monotonic()

    def sleep_until(self, t):
        dt = t - time.monotonic()
        if dt > 0:
            time.sleep(dt)


class Console:
    """The person at the keyboard. The simulated rig replaces this with a scripted person (simrig.ScriptedUser)."""

    def ask(self, key, msg):
        print('\n' + msg)
        input('    ... press Enter when done ')

    def confirm(self, msg):
        return input('\n' + msg + ' [type yes] ').strip().lower() in ('y', 'yes')

    def click(self, img, n, msg, window='click'):
        """Collect n clicks on an image. Left click adds a point, right click / Backspace removes the last."""
        import cv2
        pts = []
        print('\n' + msg)

        def cb(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
                pts.append((float(x), float(y)))
            elif ev == cv2.EVENT_RBUTTONDOWN and pts:
                pts.pop()
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, cb)
        while True:
            vis = img.copy()
            for i, (x, y) in enumerate(pts):
                cv2.drawMarker(vis, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(vis, str(i + 1), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(vis, f'{len(pts)}/{n} clicked - Enter to accept, right click to undo', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(window, vis)
            k = cv2.waitKey(30) & 0xFF
            if k in (8, 127) and pts:
                pts.pop()
            if k in (13, 10) and len(pts) == n:
                break
            if k == 27:
                cv2.destroyWindow(window)
                raise KeyboardInterrupt
        cv2.destroyWindow(window)
        return np.array(pts)


def calib_path(calib_dir, name):
    return os.path.join(calib_dir, name)
