#!/usr/bin/env python3
"""Prepare SO-101 mesh data with indexed geometry (no decimation gaps).

Uses vertex welding to deduplicate shared vertices, keeping ALL triangles
so meshes are watertight and look solid. Outputs per-link indexed geometry
plus per-frame transforms for the Three.js viewer.

Usage:
    python3 prepare_indexed_mesh.py

Outputs:
    so101_viz/arm_mesh_indexed.json  (~8-9 MB)
"""
import struct
import json
import numpy as np
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPT_DIR)
ASSETS = os.path.join(PROJ, 'so101_ref', 'assets')

# ---- Binary STL parser ----
def load_stl(path):
    with open(path, 'rb') as f:
        f.read(80)
        n_tri = struct.unpack('<I', f.read(4))[0]
        data = np.frombuffer(f.read(n_tri * 50), dtype=np.uint8).reshape(n_tri, 50)
        v1 = np.frombuffer(data[:, 12:24].tobytes(), dtype='<f4').reshape(n_tri, 3)
        v2 = np.frombuffer(data[:, 24:36].tobytes(), dtype='<f4').reshape(n_tri, 3)
        v3 = np.frombuffer(data[:, 36:48].tobytes(), dtype='<f4').reshape(n_tri, 3)
    return np.stack([v1, v2, v3], axis=1).astype(np.float64)

# ---- Transforms ----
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
    T = np.eye(4)
    T[:3,:3] = rpy_to_matrix(*rpy)
    T[:3,3] = xyz
    return T

def apply_transform_verts(T, verts_flat):
    homo = np.column_stack([verts_flat, np.ones(len(verts_flat))])
    return (T @ homo.T).T[:,:3]

# ---- URDF data ----
JOINTS = [
    dict(name='shoulder_pan', parent='base_link', child='shoulder_link',
         xyz=(0.0388353, -8.97657e-09, 0.0624),
         rpy=(3.14159, 4.18253e-17, -3.14159), axis='z'),
    dict(name='shoulder_lift', parent='shoulder_link', child='upper_arm_link',
         xyz=(-0.0303992, -0.0182778, -0.0542),
         rpy=(-1.5708, -1.5708, 0), axis='z'),
    dict(name='elbow_flex', parent='upper_arm_link', child='lower_arm_link',
         xyz=(-0.11257, -0.028, 1.73763e-16),
         rpy=(-3.63608e-16, 8.74301e-16, 1.5708), axis='z'),
    dict(name='wrist_flex', parent='lower_arm_link', child='wrist_link',
         xyz=(-0.1349, 0.0052, 3.62355e-17),
         rpy=(4.02456e-15, 8.67362e-16, -1.5708), axis='z'),
    dict(name='wrist_roll', parent='wrist_link', child='gripper_link',
         xyz=(5.55112e-17, -0.0611, 0.0181),
         rpy=(1.5708, 0.0486795, 3.14159), axis='z'),
    dict(name='gripper', parent='gripper_link', child='jaw_link',
         xyz=(0.0202, 0.0188, -0.0234),
         rpy=(1.5708, -5.24284e-08, -1.41553e-15), axis='z'),
]

LINK_VISUALS = {
    'base_link': [
        ('base_motor_holder_so101_v1.stl', (-0.00636471, -9.94414e-05, -0.0024), (1.5708, -1.67685e-15, 1.5708)),
        ('base_so101_v2.stl', (-0.00636471, -8.97657e-09, -0.0024), (1.5708, -2.78073e-29, 1.5708)),
        ('sts3215_03a_v1.stl', (0.0263353, -8.97657e-09, 0.0437), (-8.21148e-16, 7.84513e-18, 1.249e-15)),
        ('waveshare_mounting_plate_so101_v2.stl', (-0.0309827, -0.000199441, 0.0474), (1.5708, -1.35493e-14, 1.5708)),
    ],
    'shoulder_link': [
        ('sts3215_03a_v1.stl', (-0.0303992, 0.000422241, -0.0417), (1.5708, 1.5708, 0)),
        ('motor_holder_so101_base_v1.stl', (-0.0675992, -0.000177759, 0.0158499), (1.5708, -1.5708, 0)),
        ('rotation_pitch_so101_v1.stl', (0.0122008, 2.22413e-05, 0.0464), (-1.5708, 2.35221e-33, 0)),
    ],
    'upper_arm_link': [
        ('sts3215_03a_v1.stl', (-0.11257, -0.0155, 0.0187), (-3.14159, -5.27356e-16, -1.5708)),
        ('upper_arm_so101_v1.stl', (-0.065085, 0.012, 0.0182), (3.14159, -0, -1.30911e-30)),
    ],
    'lower_arm_link': [
        ('under_arm_so101_v1.stl', (-0.0648499, -0.032, 0.0182), (3.14159, -0, 6.67202e-31)),
        ('motor_holder_so101_wrist_v1.stl', (-0.0648499, -0.032, 0.018), (-3.14159, -2.55351e-15, -1.83387e-30)),
        ('sts3215_03a_v1.stl', (-0.1224, 0.0052, 0.0187), (-3.14159, -7.88861e-31, -3.14159)),
    ],
    'wrist_link': [
        ('sts3215_03a_no_horn_v1.stl', (8.32667e-17, -0.0424, 0.0306), (1.5708, 1.5708, 0)),
        ('wrist_roll_pitch_so101_v2.stl', (0, -0.028, 0.0181), (-1.5708, -1.5708, 0)),
    ],
    'gripper_link': [
        ('sts3215_03a_v1.stl', (0.0077, 0.0001, -0.0234), (-1.5708, -5.19179e-17, -1.66533e-16)),
        ('wrist_roll_follower_so101_v1.stl', (8.32667e-17, -0.000218214, 0.000949706), (-3.14159, -5.55112e-17, 0)),
    ],
    'jaw_link': [
        ('moving_jaw_so101_v1.stl', (-5.55112e-17, -5.55112e-17, 0.0189), (9.53145e-17, 6.93889e-18, 1.24077e-24)),
    ],
}

LINK_NAMES = ['base_link', 'shoulder_link', 'upper_arm_link',
              'lower_arm_link', 'wrist_link', 'gripper_link', 'jaw_link']

# Coordinate swap: URDF Z-up -> Three.js Y-up
P_SWAP = np.array([
    [1,0,0,0],
    [0,0,1,0],
    [0,1,0,0],
    [0,0,0,1]
], dtype=np.float64)

def weld_vertices(all_verts, tol_mm=0.05):
    quant = np.round(all_verts / tol_mm).astype(np.int64)
    quant_c = np.ascontiguousarray(quant)
    keys = quant_c.view(dtype=[('x','i8'),('y','i8'),('z','i8')]).reshape(-1)
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_unique = len(counts)
    unique_verts = np.zeros((n_unique, 3))
    np.add.at(unique_verts, inv, all_verts)
    unique_verts /= counts[:, None]
    return unique_verts, inv

def prepare_link_mesh(link_name):
    visuals = LINK_VISUALS.get(link_name, [])
    all_verts = []
    all_faces = []
    vert_offset = 0

    for stl_file, viz_xyz, viz_rpy in visuals:
        path = os.path.join(ASSETS, stl_file)
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found")
            continue
        tris = load_stl(path)
        n_tri = len(tris)
        T_viz = make_transform(viz_xyz, viz_rpy)
        flat = tris.reshape(-1, 3)
        flat = apply_transform_verts(T_viz, flat)
        flat_mm = flat * 1000.0
        flat_js = flat_mm[:, [0, 2, 1]]
        all_verts.append(flat_js)
        faces = np.arange(n_tri * 3).reshape(n_tri, 3) + vert_offset
        all_faces.append(faces)
        vert_offset += n_tri * 3

    if not all_verts:
        return None

    all_verts = np.concatenate(all_verts, axis=0)
    all_faces = np.concatenate(all_faces, axis=0)

    unique_verts, idx_map = weld_vertices(all_verts, tol_mm=0.05)
    welded_faces = idx_map[all_faces.flatten()].reshape(-1, 3)

    good = ~((welded_faces[:,0] == welded_faces[:,1]) |
             (welded_faces[:,1] == welded_faces[:,2]) |
             (welded_faces[:,0] == welded_faces[:,2]))
    welded_faces = welded_faces[good]

    unique_verts = np.round(unique_verts, 1)

    return {
        'positions': unique_verts.flatten().tolist(),
        'indices': welded_faces.flatten().tolist(),
        'n_verts': len(unique_verts),
        'n_faces': len(welded_faces),
    }

def compute_link_transforms(q4, wrist_roll=0.0, jaw_angle=0.0):
    transforms = {}
    transforms['base_link'] = np.eye(4)

    joint_angles = [q4[0], q4[1], q4[2], q4[3], wrist_roll, jaw_angle]
    for i, j in enumerate(JOINTS):
        T_joint = make_transform(j['xyz'], j['rpy'])
        T_rot = np.eye(4)
        T_rot[:3,:3] = Rz(joint_angles[i])
        transforms[j['child']] = transforms[j['parent']] @ T_joint @ T_rot

    result = {}
    for name in LINK_NAMES:
        T_urdf = transforms[name]
        T_js = P_SWAP @ T_urdf @ P_SWAP
        T_js[:3, 3] *= 1000.0
        T_js[3,:] = [0, 0, 0, 1]
        result[name] = np.round(T_js.flatten('F'), 3).tolist()
    return result

def main():
    import sys
    sys.path.insert(0, os.path.join(PROJ, 'ros2_ws/src/arm4r_gazebo'))
    import arm4r_gazebo.so101_model as sm
    from scipy.optimize import minimize

    print("Preparing indexed mesh data (all triangles, no decimation)...")
    mesh_data = {}
    total_verts = 0
    total_faces = 0

    for link_name in LINK_NAMES:
        print(f"  {link_name}...")
        data = prepare_link_mesh(link_name)
        if data:
            mesh_data[link_name] = {
                'positions': data['positions'],
                'indices': data['indices'],
            }
            total_verts += data['n_verts']
            total_faces += data['n_faces']
            print(f"    {data['n_verts']} verts, {data['n_faces']} faces")

    print(f"  Total: {total_verts} vertices, {total_faces} faces")

    # Solve URDF IK per frame to match planner TCP
    print("Solving URDF IK per frame to match planner trajectory...")

    ik_signs = np.array([-1, -1, -1, -1])
    ik_offsets = np.array([-0.00864, 1.40726, -0.99122, 0.10536])

    def urdf_tcp_pos(q4):
        transforms = {'base_link': np.eye(4)}
        angles6 = [q4[0], q4[1], q4[2], q4[3], 0.0, 0.0]
        for i, j in enumerate(JOINTS):
            T_j = make_transform(j['xyz'], j['rpy'])
            T_r = np.eye(4); T_r[:3,:3] = Rz(angles6[i])
            transforms[j['child']] = transforms[j['parent']] @ T_j @ T_r
        return transforms['gripper_link'][:3, 3]

    def solve_ik(target_tcp, q_init):
        def obj(q4):
            tcp = urdf_tcp_pos(q4)
            return np.sum((tcp - target_tcp)**2)
        res = minimize(obj, q_init, method='Nelder-Mead',
                      options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-14})
        return res.x, np.sqrt(res.fun) * 1000

    transform_data = {}
    tcp_data = {}
    for sc in ['easy', 'medium', 'hard']:
        print(f"  {sc}...")
        d = np.load(os.path.join(PROJ, f'output/so101/trajectory_{sc}.npz'), allow_pickle=True)
        Q = d['Q_d']
        idx = np.linspace(0, len(Q)-1, 101, dtype=int)

        tcp_planner = np.array([sm.tcp_pos(Q[i], sm.ARM) for i in idx])

        frames = []
        tcp_positions = []
        q_prev = ik_signs * Q[idx[0]] + ik_offsets
        max_err = 0.0

        for fi, i in enumerate(idx):
            target = tcp_planner[fi]
            q_map = ik_signs * Q[i] + ik_offsets
            q_sol1, err1 = solve_ik(target, q_map)
            q_sol2, err2 = solve_ik(target, q_prev)
            if err1 < err2:
                q_sol, err = q_sol1, err1
            else:
                q_sol, err = q_sol2, err2
            max_err = max(max_err, err)
            q_prev = q_sol.copy()

            tf = compute_link_transforms(q_sol)
            frames.append(tf)
            gripper_tf = tf['gripper_link']
            tcp_mm = [gripper_tf[12], gripper_tf[13], gripper_tf[14]]
            tcp_positions.append([round(v, 1) for v in tcp_mm])

        transform_data[sc] = frames
        tcp_data[sc] = tcp_positions
        print(f"    max IK error: {max_err:.4f} mm")

    out = {
        'meshes': mesh_data,
        'transforms': transform_data,
        'tcp': tcp_data,
    }

    out_path = os.path.join(SCRIPT_DIR, 'arm_mesh_indexed.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    size_mb = os.path.getsize(out_path) / (1024*1024)
    print(f"Written {out_path} ({size_mb:.1f} MB)")

if __name__ == '__main__':
    main()
