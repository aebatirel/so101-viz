"""Shared command-line plumbing for the step scripts: the same flags everywhere, and --sim to run any step on the
simulated rig (a scripted person does the hand steps; images are saved instead of shown)."""
import argparse
import json
import os
import time

import cv2
import numpy as np

from .rig import Clock, Console, JointMap, RealArm, Webcam


def parser(desc, arm=True, camera=True):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if arm:
        ap.add_argument('--port', help='serial port of the follower arm, e.g. /dev/ttyACM0 (lerobot-find-port)')
        ap.add_argument('--robot-id', default='my_awesome_follower_arm',
                        help='the id you calibrated the follower with (lerobot-calibrate --robot.id)')
    if camera:
        ap.add_argument('--camera', default='0', help='webcam index or device path')
        ap.add_argument('--width', type=int, default=1280)
        ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--calib-dir', default='home_calib', help='where the calibration files are kept')
    ap.add_argument('--sim', type=int, default=None, metavar='SEED',
                    help='use the simulated rig with this seed instead of hardware (try the flow first)')
    return ap


def check_gui():
    """The steps show images and take clicks. LeRobot installs opencv-python-headless, which has no windows."""
    try:
        cv2.namedWindow('check')
        cv2.destroyWindow('check')
    except cv2.error:
        raise SystemExit('OpenCV cannot open windows here (LeRobot installs the headless build). Fix it with:\n'
                         '    pip uninstall -y opencv-python-headless opencv-python\n'
                         '    pip install "opencv-python>=4.9,<4.14"')


class Rig:
    """What a step needs: arm, camera, the person, a clock; real or simulated."""

    def __init__(self, a, arm=True, camera=True):
        self.sim = None
        os.makedirs(a.calib_dir, exist_ok=True)
        self.dir = a.calib_dir
        if a.sim is not None:
            from .simrig import SimRig
            self.sim = SimRig(a.sim)
            self.arm, self.cam, self.user, self.clock = self.sim.arm, self.sim.cam, self.sim.user, self.sim.clock
            self.kin = self.sim.kin
            return
        from .rig import Kin
        if camera:
            check_gui()
        self.kin = Kin()
        self.user, self.clock = Console(), Clock()
        self.arm = self.cam = None
        if arm:
            if not a.port:
                raise SystemExit('--port is required (find it with: lerobot-find-port)')
            self.arm = RealArm(a.port, a.robot_id)
            self.arm.connect()
        if camera:
            self.cam = Webcam(a.camera, a.width, a.height)

    def path(self, name):
        return os.path.join(self.dir, name)

    def show(self, name, img, wait=True):
        """Save the image in the calibration folder; on hardware also show it (any key closes it)."""
        cv2.imwrite(self.path(name), img)
        if self.sim is None:
            cv2.imshow(name, img)
            cv2.waitKey(0 if wait else 1)
            if wait:
                cv2.destroyWindow(name)

    def close(self):
        if self.sim is not None:
            self.sim.close()
        else:
            if self.arm:
                self.arm.disconnect()
            if self.cam:
                self.cam.close()
            cv2.destroyAllWindows()


def load_map(rig):
    p = rig.path('joint_map.json')
    if not os.path.exists(p):
        raise SystemExit(f'{p} not found: run step 1 first')
    return JointMap.load(p)


def save_run(rig, name, data):
    d = os.path.join(rig.dir, 'runs')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, time.strftime('%Y%m%d_%H%M%S_') + name + '.json')
    json.dump(data, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
    return p
