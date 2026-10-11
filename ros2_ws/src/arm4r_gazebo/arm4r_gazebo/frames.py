"""Canonical coordinate transforms between the planner model and Gazebo.

Three frames are involved:

* ``W``  world / Gazebo frame (z up, x forward).  Obstacles (``obs_centers``),
  ``start``/``goal`` and the robot base pose all live here.
* ``M``  the model frame used by ``arm_model``.  ``joint_positions(q)`` /
  ``tcp_pos(q)`` already return points in ``W`` with the base at
  ``ARM['base']`` and zero base yaw.
* ``B``  the URDF ``base_link`` frame: origin at the base point, x forward.

Rules (single source of truth):

* scene coordinates (obstacles) are used **verbatim** -- no base transform;
* only robot quantities are transformed by the base pose;
* joint angles carry a sign convention: the pitch joints use ``axis=(0,-1,0)``
  so ``q_urdf == q_model``; with the "usual" ``axis=(0,1,0)`` the sign flips.

``PITCH_SIGN = +1`` is confirmed by ``urdf_tools replay`` (0 mm with +1, large
with -1).  Everything is pure numpy and ROS-free.
"""

import numpy as np

from .arm_model import ARM

# Sign between the model's pitch angles and the URDF joint angles.
# +1 for URDF axis (0,-1,0):  Rot((0,-1,0), q) == Ry(-q) == the model convention.
PITCH_SIGN = 1.0
SIGNS = np.array([1.0, PITCH_SIGN, PITCH_SIGN, PITCH_SIGN], float)

ARM_BASE = np.asarray(ARM['base'], float)


def quat_wxyz_to_ros_xyzw(q_wxyz):
    """Internal (w, x, y, z) quaternion -> ROS/Gazebo (x, y, z, w)."""
    q = np.asarray(q_wxyz, float)
    return np.array([q[1], q[2], q[3], q[0]])


def quat_to_euler_rpy(q_wxyz):
    """(w, x, y, z) quaternion -> (roll, pitch, yaw)."""
    w, x, y, z = np.asarray(q_wxyz, float)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------- joint angles
def q_model_to_urdf(q):
    """Model joint vector -> URDF joint vector."""
    return np.asarray(q, float) * SIGNS


def q_urdf_to_model(q):
    """URDF joint vector -> model joint vector (SIGNS is its own inverse)."""
    return np.asarray(q, float) * SIGNS


# ---------------------------------------------------------------- base pose
def base_pose(bd_off, bd_psi):
    """Return (p_base, R_base) for a base offset (2- or 3-vector) and yaw.

    ``p_base = ARM['base'] + [off_x, off_y, 0]`` and ``R_base = Rz(psi)``.
    """
    off = np.asarray(bd_off, float).reshape(-1)
    p_base = ARM_BASE + np.array([off[0], off[1], 0.0])
    return p_base, Rz(float(bd_psi))


# ---------------------------------------------------------------- points
def point_model_to_world(p_M, p_base, R_base):
    """Model-frame point (M) -> world point (W)."""
    return p_base + R_base @ (np.asarray(p_M, float) - ARM_BASE)


def point_world_to_model(p_W, p_base, R_base):
    """World point (W) -> model-frame point (M).  Exact inverse of the above."""
    return ARM_BASE + R_base.T @ (np.asarray(p_W, float) - p_base)


# ---------------------------------------------------------------- convenience
def tcp_world_from_q(q_model, bd_off, bd_psi):
    """World TCP position for a model joint vector and base pose."""
    from .arm_model import tcp_pos
    p_base, R_base = base_pose(bd_off, bd_psi)
    return point_model_to_world(tcp_pos(q_model, ARM), p_base, R_base)


def obstacles_to_world(obs_centers):
    """Obstacles are already in W; this is the identity (kept explicit so the
    base transform is never accidentally applied to the scene)."""
    return np.asarray(obs_centers, float)
