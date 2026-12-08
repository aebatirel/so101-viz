"""Small geometry helpers for task programs: gripper orientations, rotations, smooth interpolation."""
import numpy as np

from sim.control import min_jerk, topdown_R          # noqa: F401  (re-exported)
from sim.tasks_common import circle_pts               # noqa: F401  (re-exported)


def rot(axis, a):
    """Rotation matrix: angle a (rad) about axis."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def wrap(a):
    """Angle wrapped to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi
