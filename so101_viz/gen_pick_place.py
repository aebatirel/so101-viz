#!/usr/bin/env python3
"""Generate a pick-and-place scenario with jaw animation and physics feedback.

Outputs trajectory data compatible with the mesh viewer, adding:
- Jaw angle per frame (gripper open/close)
- Object position per frame (follows gripper when grasped, falls when released)
- Joint torques per frame (gravity + payload)
- Grip force and slip margin

Usage:
    python3 gen_pick_place.py

Outputs:
    so101_viz/pick_place_data.json  (~174 KB)
"""
import numpy as np
import sys, os, json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJ, 'ros2_ws/src/arm4r_gazebo'))
import arm4r_gazebo.so101_model as sm
import arm4r_gazebo.plan_offline as po

# ---- URDF FK (same chain as prepare_indexed_mesh.py) ----
def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def rpy_to_matrix(r, p, y):
    return Rz(y) @ Ry(p) @ Rx(r)
def make_transform(xyz, rpy):
    T = np.eye(4); T[:3,:3] = rpy_to_matrix(*rpy); T[:3,3] = xyz; return T

JOINTS = [
    dict(name='shoulder_pan', parent='base_link', child='shoulder_link',
         xyz=(0.0388353, -8.97657e-09, 0.0624), rpy=(3.14159, 4.18253e-17, -3.14159)),
    dict(name='shoulder_lift', parent='shoulder_link', child='upper_arm_link',
         xyz=(-0.0303992, -0.0182778, -0.0542), rpy=(-1.5708, -1.5708, 0)),
    dict(name='elbow_flex', parent='upper_arm_link', child='lower_arm_link',
         xyz=(-0.11257, -0.028, 1.73763e-16), rpy=(-3.63608e-16, 8.74301e-16, 1.5708)),
    dict(name='wrist_flex', parent='lower_arm_link', child='wrist_link',
         xyz=(-0.1349, 0.0052, 3.62355e-17), rpy=(4.02456e-15, 8.67362e-16, -1.5708)),
    dict(name='wrist_roll', parent='wrist_link', child='gripper_link',
         xyz=(5.55112e-17, -0.0611, 0.0181), rpy=(1.5708, 0.0486795, 3.14159)),
    dict(name='gripper', parent='gripper_link', child='jaw_link',
         xyz=(0.0202, 0.0188, -0.0234), rpy=(1.5708, -5.24284e-08, -1.41553e-15)),
]

P_SWAP = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]], dtype=np.float64)

LINK_NAMES = ['base_link', 'shoulder_link', 'upper_arm_link',
              'lower_arm_link', 'wrist_link', 'gripper_link', 'jaw_link']

def urdf_fk_full(q4, jaw_angle=0.0):
    transforms = {'base_link': np.eye(4)}
    angles = [q4[0], q4[1], q4[2], q4[3], 0.0, jaw_angle]
    for i, j in enumerate(JOINTS):
        T_joint = make_transform(j['xyz'], j['rpy'])
        T_rot = np.eye(4); T_rot[:3,:3] = Rz(angles[i])
        transforms[j['child']] = transforms[j['parent']] @ T_joint @ T_rot
    return transforms

def urdf_tcp(q4):
    tf = urdf_fk_full(q4)
    return tf['gripper_link'][:3, 3]

def compute_link_transforms_js(q4, jaw_angle=0.0):
    transforms = urdf_fk_full(q4, jaw_angle)
    result = {}
    for name in LINK_NAMES:
        T_urdf = transforms[name]
        T_js = P_SWAP @ T_urdf @ P_SWAP
        T_js[:3, 3] *= 1000.0
        T_js[3,:] = [0, 0, 0, 1]
        result[name] = np.round(T_js.flatten('F'), 3).tolist()
    return result

# ---- IK solver ----
from scipy.optimize import minimize

ik_signs = np.array([-1, -1, -1, -1])
ik_offsets = np.array([-0.00864, 1.40726, -0.99122, 0.10536])

def solve_ik(target_tcp, q_init):
    def obj(q4):
        tcp = urdf_tcp(q4)
        return np.sum((tcp - target_tcp)**2)
    q_map = ik_signs * q_init + ik_offsets
    res1 = minimize(obj, q_map, method='Nelder-Mead',
                   options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-14})
    res2 = minimize(obj, q_init if np.any(q_init != 0) else q_map, method='Nelder-Mead',
                   options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-14})
    return res1.x if res1.fun < res2.fun else res2.x

# ---- Physics ----
def gravity_torques(q_plan, m_object=0.0):
    P = dict(sm.ARM)
    if m_object > 0:
        P = dict(P)
        P['m4'] = P['m4'] + m_object
    return sm.gravity(q_plan, P)

# ---- Quintic interpolation ----
def quintic_interp(t, t0, t1, x0, x1):
    if t <= t0: return x0
    if t >= t1: return x1
    s = (t - t0) / (t1 - t0)
    s3 = s*s*s
    return x0 + (x1 - x0) * (10*s3 - 15*s3*s + 6*s3*s*s)

def interp_waypoints(waypoints, dt=0.05):
    t_start = waypoints[0][0]
    t_end = waypoints[-1][0]
    times = np.arange(t_start, t_end + dt/2, dt)
    n = len(times)
    tcps = np.zeros((n, 3))
    jaws = np.zeros(n)

    for i, t in enumerate(times):
        seg = 0
        for j in range(len(waypoints) - 1):
            if t >= waypoints[j][0]:
                seg = j
        t0, tcp0, jaw0 = waypoints[seg]
        t1, tcp1, jaw1 = waypoints[seg + 1] if seg < len(waypoints) - 1 else waypoints[seg]
        s = quintic_interp(t, t0, t1, 0, 1)
        tcps[i] = tcp0 + s * (tcp1 - tcp0)
        jaws[i] = jaw0 + s * (jaw1 - jaw0)

    return times, tcps, jaws


def main():
    # Object: a 50g cube at (0.28, 0.0, 0.015) on the table
    OBJ_POS = np.array([0.28, 0.0, 0.015])
    OBJ_MASS = 0.050
    OBJ_SIZE = 0.025
    PLACE_POS = np.array([0.28, 0.12, 0.015])
    GRASP_HEIGHT = 0.025
    APPROACH_HEIGHT = 0.08
    JAW_OPEN = 0.5
    JAW_CLOSED = 0.0
    GRIP_TORQUE = 1.3
    JAW_LENGTH = 0.020
    FRICTION_COEFF = 0.6
    grasp_phi = np.radians(-45)

    waypoints = [
        (0.0,  np.array([0.28, -0.08, 0.08]),   JAW_OPEN),
        (2.0,  np.array([OBJ_POS[0], OBJ_POS[1], APPROACH_HEIGHT]), JAW_OPEN),
        (3.5,  np.array([OBJ_POS[0], OBJ_POS[1], GRASP_HEIGHT]),    JAW_OPEN),
        (4.5,  np.array([OBJ_POS[0], OBJ_POS[1], GRASP_HEIGHT]),    JAW_CLOSED),
        (5.5,  np.array([OBJ_POS[0], OBJ_POS[1], APPROACH_HEIGHT]), JAW_CLOSED),
        (8.0,  np.array([PLACE_POS[0], PLACE_POS[1], APPROACH_HEIGHT]), JAW_CLOSED),
        (9.5,  np.array([PLACE_POS[0], PLACE_POS[1], GRASP_HEIGHT]),    JAW_CLOSED),
        (10.5, np.array([PLACE_POS[0], PLACE_POS[1], GRASP_HEIGHT]),    JAW_OPEN),
        (11.5, np.array([PLACE_POS[0], PLACE_POS[1], APPROACH_HEIGHT]), JAW_OPEN),
        (13.0, np.array([0.28, 0.08, 0.08]),    JAW_OPEN),
    ]

    print("Interpolating waypoints...")
    times, tcps, jaws = interp_waypoints(waypoints, dt=0.05)
    n_frames = len(times)
    print(f"  {n_frames} frames, {times[-1]:.1f}s")

    print("Solving IK for each frame...")
    q_plan_all = []
    q_urdf_all = []

    q_plan_prev = po.ik(tcps[0], grasp_phi, sm.ARM)
    if q_plan_prev is None:
        q_plan_prev = np.array([0, 0.3, -0.5, -0.3])
    q_urdf_prev = ik_signs * q_plan_prev + ik_offsets

    for i in range(n_frames):
        target = tcps[i]
        q_plan = po.ik(target, grasp_phi, sm.ARM)
        if q_plan is None:
            q_plan = q_plan_prev.copy()
        q_plan_all.append(q_plan)
        q_plan_prev = q_plan.copy()

        q_urdf = solve_ik(target, q_plan)
        q_urdf_all.append(q_urdf)
        q_urdf_prev = q_urdf.copy()

        if i % 50 == 0:
            err = np.linalg.norm(urdf_tcp(q_urdf) - target) * 1000
            print(f"  frame {i}/{n_frames}: err={err:.3f}mm")

    q_plan_all = np.array(q_plan_all)
    q_urdf_all = np.array(q_urdf_all)

    # ---- Physics computation ----
    print("Computing physics...")
    grasped = np.zeros(n_frames, dtype=bool)
    obj_positions = np.zeros((n_frames, 3))
    obj_vel = np.zeros(3)
    obj_pos = OBJ_POS.copy()
    dt = times[1] - times[0] if n_frames > 1 else 0.05

    grip_forces = np.zeros(n_frames)
    joint_torques = np.zeros((n_frames, 4))
    payload_torques = np.zeros((n_frames, 4))
    torque_margins = np.zeros((n_frames, 4))

    for i in range(n_frames):
        jaw = jaws[i]
        tcp = tcps[i]
        q_plan = q_plan_all[i]

        grip_force = GRIP_TORQUE / JAW_LENGTH * max(0, 1.0 - jaw / JAW_OPEN)
        grip_forces[i] = grip_force

        near_obj = np.linalg.norm(tcp[:2] - obj_pos[:2]) < 0.03
        was_grasped = grasped[i-1] if i > 0 else False

        if jaw < 0.15 and (near_obj or was_grasped):
            obj_weight = OBJ_MASS * 9.81
            needed_force = obj_weight / (2 * FRICTION_COEFF)
            if grip_force >= needed_force:
                grasped[i] = True
                obj_pos = tcp.copy()
                obj_pos[2] -= 0.005
                obj_vel = np.zeros(3)
        elif not grasped[i]:
            if obj_pos[2] > OBJ_SIZE / 2:
                obj_vel[2] -= 9.81 * dt
                obj_pos += obj_vel * dt
                obj_pos[2] = max(OBJ_SIZE / 2, obj_pos[2])
                if obj_pos[2] <= OBJ_SIZE / 2:
                    obj_vel = np.zeros(3)

        obj_positions[i] = obj_pos.copy()

        m_held = OBJ_MASS if grasped[i] else 0.0
        joint_torques[i] = gravity_torques(q_plan, m_object=0.0)
        payload_torques[i] = gravity_torques(q_plan, m_object=m_held) - joint_torques[i]
        total_tau = joint_torques[i] + payload_torques[i]
        torque_margins[i] = sm.TAU_MAX - np.abs(total_tau)

    # ---- Compute mesh transforms ----
    print("Computing mesh transforms...")
    frames = []
    tcp_js_positions = []
    for i in range(n_frames):
        tf = compute_link_transforms_js(q_urdf_all[i], jaw_angle=jaws[i])
        frames.append(tf)
        gripper_tf = tf['gripper_link']
        tcp_mm = [gripper_tf[12], gripper_tf[13], gripper_tf[14]]
        tcp_js_positions.append([round(v, 1) for v in tcp_mm])

    # Sample to 201 frames for the viewer
    n_out = min(n_frames, 201)
    idx = np.linspace(0, n_frames - 1, n_out, dtype=int)

    output = {
        'Q': np.round(q_plan_all[idx], 4).tolist(),
        'T': np.round(times[idx], 3).tolist(),
        'transforms': [frames[i] for i in idx],
        'tcp': [tcp_js_positions[i] for i in idx],
        'jaw': np.round(jaws[idx], 3).tolist(),
        'obj_pos': np.round(obj_positions[idx], 4).tolist(),
        'grasped': grasped[idx].astype(int).tolist(),
        'grip_force': np.round(grip_forces[idx], 2).tolist(),
        'joint_torques': np.round(joint_torques[idx], 4).tolist(),
        'payload_torques': np.round(payload_torques[idx], 4).tolist(),
        'torque_margins': np.round(torque_margins[idx], 4).tolist(),
        'obs_centers': [],
        'obs_radii': [],
        'start': tcps[0].tolist(),
        'goal': tcps[-1].tolist(),
        'obj_start': OBJ_POS.tolist(),
        'obj_place': PLACE_POS.tolist(),
        'obj_mass': OBJ_MASS,
        'obj_size': OBJ_SIZE,
    }

    out_path = os.path.join(SCRIPT_DIR, 'pick_place_data.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, separators=(',', ':'))
    size_kb = os.path.getsize(out_path) / 1024
    print(f"Written {out_path} ({size_kb:.0f} KB)")
    print(f"  {n_out} frames, {times[idx[-1]]:.1f}s duration")
    print(f"  Max grip force: {grip_forces.max():.1f}N")
    print(f"  Object weight: {OBJ_MASS * 9.81:.2f}N")
    print(f"  Grasp frames: {grasped.sum()}/{n_frames}")

if __name__ == '__main__':
    main()
