#!/usr/bin/env python3
"""URDF <-> arm_model consistency tools for the 4R-arm-on-planar-base testbed.

The planner's plant (arm_model.py) uses these conventions:

  * world z up; the arm frame is the world frame translated to ARM['base'];
  * q1 = yaw about +z (positive = counter-clockwise seen from above);
  * q2,q3,q4 are PITCH angles with R = Ry(-q): a positive angle RAISES the link
    (link direction elevation = q2, q2+q3, q2+q3+q4).  As a URDF revolute joint
    this is an axis of (0,-1,0), NOT the usual (0,1,0);
  * q = 0 is the arm fully stretched along +x at height L1;
  * the column (mass m1, inertia about z) rotates with q1; shoulder axis at z = L1.

Usage
-----
  ros2 run arm4r_gazebo plan_offline --scenario easy     # writes data/arm4r_gazebo.urdf
  ros2 run arm4r_gazebo urdf_tools check  <data>/arm4r_gazebo.urdf
  ros2 run arm4r_gazebo urdf_tools replay <data>/arm4r_gazebo.urdf <data>/trajectory_easy.npz
  ros2 run arm4r_gazebo urdf_tools selftest

``check`` compares your URDF with arm_model (axes, origins, COMs, M(q), g(q), limits,
damping) and tells you which convention is off.  ``replay`` pushes the exported plan
through the URDF kinematics and reports the TCP error against the plan's TCP path, which
is how each mistake shows up in Gazebo.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

try:
    from arm4r_gazebo import arm_model as AM
    from arm4r_gazebo import frames as FR
except Exception:                                   # plain-file usage
    import arm_model as AM
    import frames as FR

ARM_JOINTS = ['j0_yaw', 'j1_shoulder_pitch', 'j2_elbow', 'j3_wrist']
G = 9.81


# ---------------------------------------------------------------- rotations
def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def rpy_to_R(r, p, y):
    return Rz(y) @ Ry(p) @ Rx(r)                   # URDF fixed-axis rpy


def axis_angle(a, th):
    a = np.asarray(a, float)
    a = a / (np.linalg.norm(a) + 1e-15)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# ---------------------------------------------------------------- generator
def generate_urdf(P=None, pitch_axis_sign=-1.0, with_world_joint=True,
                  controllers_yaml='$(find arm4r_gazebo)/config/controllers.yaml'):
    """URDF whose kinematics/inertias reproduce arm_model exactly."""
    P = P or AM.ARM
    r, L1, L2, L3, L4 = P['r'], P['L1'], P['L2'], P['L3'], P['L4']
    ps = -1.0 if pitch_axis_sign < 0 else 1.0
    lim = lambda i: (AM.Q_MIN[i], AM.Q_MAX[i], AM.TAU_MAX[i])

    def inertial(m, com, ixx, iyy, izz):
        return (f'<inertial><origin xyz="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" rpy="0 0 0"/>'
                f'<mass value="{m:.6f}"/><inertia ixx="{ixx:.9f}" ixy="0" ixz="0" '
                f'iyy="{iyy:.9f}" iyz="0" izz="{izz:.9f}"/></inertial>')

    def rod(name, m, L, rad_vis):
        iy = m * (3 * r * r + L * L) / 12
        return (f'<link name="{name}">' + inertial(m, (L / 2, 0, 0), 0.5 * m * r * r, iy, iy) +
                f'<visual><origin xyz="{L/2:.6f} 0 0" rpy="0 {np.pi/2:.6f} 0"/><geometry><cylinder '
                f'radius="{rad_vis}" length="{L}"/></geometry></visual>'
                f'<collision><origin xyz="{L/2:.6f} 0 0" rpy="0 {np.pi/2:.6f} 0"/><geometry><cylinder '
                f'radius="{rad_vis}" length="{L}"/></geometry></collision></link>')

    def rev(name, parent, child, xyz, axis, i):
        lo, hi, eff = lim(i)
        return (f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}" rpy="0 0 0"/>'
                f'<axis xyz="{axis[0]:g} {axis[1]:g} {axis[2]:g}"/>'
                f'<limit lower="{lo:.6f}" upper="{hi:.6f}" effort="{eff:.1f}" velocity="3.0"/>'
                f'<dynamics damping="{P["b"][i]:.4f}" friction="0.0"/></joint>')

    I1x = P['m1'] * (3 * r * r + L1 ** 2) / 12
    parts = ['<robot name="arm4r">', '<link name="world"/>' if with_world_joint else '',
             '<link name="base_link"/>',
             '<joint name="world_fixed" type="fixed"><parent link="world"/><child link="base_link"/>'
             '<origin xyz="0 0 0" rpy="0 0 0"/></joint>' if with_world_joint else '',
             rev(ARM_JOINTS[0], 'base_link', 'link1', (0, 0, 0), (0, 0, 1), 0),
             '<link name="link1">' + inertial(P['m1'], (0, 0, L1 / 2), I1x, I1x, 0.5 * P['m1'] * r * r) +
             f'<visual><origin xyz="0 0 {L1/2:.6f}" rpy="0 0 0"/><geometry><cylinder radius="{AM.R_PED}" '
             f'length="{L1}"/></geometry></visual><collision><origin xyz="0 0 {L1/2:.6f}" rpy="0 0 0"/>'
             f'<geometry><cylinder radius="{AM.R_PED}" length="{L1}"/></geometry></collision></link>',
             rev(ARM_JOINTS[1], 'link1', 'link2', (0, 0, L1), (0, ps, 0), 1),
             rod('link2', P['m2'], L2, AM.R_LINK),
             rev(ARM_JOINTS[2], 'link2', 'link3', (L2, 0, 0), (0, ps, 0), 2),
             rod('link3', P['m3'], L3, AM.R_LINK),
             rev(ARM_JOINTS[3], 'link3', 'link4', (L3, 0, 0), (0, ps, 0), 3),
             rod('link4', P['m4'], L4, AM.R_LINK),
             '<link name="tcp_link"/>',
             f'<joint name="tcp_fixed" type="fixed"><parent link="link4"/><child link="tcp_link"/>'
             f'<origin xyz="{L4:.6f} 0 0" rpy="0 0 0"/></joint>']
    ros2c = ['<ros2_control name="GazeboSystem" type="system"><hardware>'
             '<plugin>gazebo_ros2_control/GazeboSystem</plugin></hardware>']
    for j in ARM_JOINTS:
        ros2c.append(f'<joint name="{j}"><command_interface name="effort"/>'
                     f'<state_interface name="position"/><state_interface name="velocity"/></joint>')
    ros2c.append('</ros2_control>')
    parts += ros2c
    parts.append(f'<gazebo><plugin name="gazebo_ros2_control" filename="libgazebo_ros2_control.so">'
                 f'<parameters>{controllers_yaml}</parameters></plugin></gazebo>')
    parts.append('</robot>')
    return '\n'.join(p for p in parts if p)


# ---------------------------------------------------------------- parser / FK
class URDF:
    def __init__(self, xml_text):
        root = ET.fromstring(xml_text)
        f3 = lambda s, d=(0, 0, 0): np.array([float(v) for v in (s or ' '.join(map(str, d))).split()])
        self.links, self.joints, self.children = {}, {}, {}
        for l in root.findall('link'):
            d = dict(mass=0.0, com=np.zeros(3), com_rpy=np.zeros(3), comR=np.eye(3), I=np.zeros((3, 3)))
            ine = l.find('inertial')
            if ine is not None:
                o = ine.find('origin')
                if o is not None:
                    d['com'] = f3(o.get('xyz'))
                    d['com_rpy'] = f3(o.get('rpy'))
                    d['comR'] = rpy_to_R(*f3(o.get('rpy')))
                d['mass'] = float(ine.find('mass').get('value'))
                i = ine.find('inertia')
                ixx, iyy, izz = (float(i.get(k)) for k in ('ixx', 'iyy', 'izz'))
                ixy, ixz, iyz = (float(i.get(k, 0)) for k in ('ixy', 'ixz', 'iyz'))
                d['I'] = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            self.links[l.get('name')] = d
        for j in root.findall('joint'):
            o, a, lm, dy = j.find('origin'), j.find('axis'), j.find('limit'), j.find('dynamics')
            self.joints[j.get('name')] = dict(
                type=j.get('type'), parent=j.find('parent').get('link'), child=j.find('child').get('link'),
                xyz=f3(o.get('xyz')) if o is not None else np.zeros(3),
                rpy=f3(o.get('rpy')) if o is not None else np.zeros(3),
                R0=rpy_to_R(*f3(o.get('rpy'))) if o is not None else np.eye(3),
                axis=f3(a.get('xyz'), (1, 0, 0)) if a is not None else np.array([1.0, 0, 0]),
                lower=float(lm.get('lower', 0)) if lm is not None else None,
                upper=float(lm.get('upper', 0)) if lm is not None else None,
                effort=float(lm.get('effort', 0)) if lm is not None else None,
                velocity=float(lm.get('velocity', 0)) if lm is not None else None,
                damping=float(dy.get('damping', 0)) if dy is not None else 0.0,
                friction=float(dy.get('friction', 0)) if dy is not None else 0.0)
            self.children.setdefault(j.find('parent').get('link'), []).append(j.get('name'))
        childs = {j['child'] for j in self.joints.values()}
        self.root = next(n for n in self.links if n not in childs)
        self.parent_joint = {j['child']: n for n, j in self.joints.items()}

    def ancestors(self, link):
        out = []
        while link in self.parent_joint:
            jn = self.parent_joint[link]
            out.append(jn)
            link = self.joints[jn]['parent']
        return out[::-1]

    def fk(self, q, root_R=None, root_p=None):
        """q: dict joint->value.  Returns link poses and per-joint world origin/axis."""
        poses = {self.root: (np.eye(3) if root_R is None else root_R,
                             np.zeros(3) if root_p is None else root_p)}
        jo, ja, stack = {}, {}, [self.root]
        while stack:
            ln = stack.pop()
            Rp, pp = poses[ln]
            for jn in self.children.get(ln, []):
                j = self.joints[jn]
                Ro, po = Rp @ j['R0'], pp + Rp @ j['xyz']
                jo[jn], ja[jn] = po, Ro @ j['axis']
                Rc = Ro @ axis_angle(j['axis'], q.get(jn, 0.0)) if j['type'] in ('revolute', 'continuous') else Ro
                poses[j['child']] = (Rc, po)
                stack.append(j['child'])
        return poses, jo, ja

    def dynamics(self, qvec, arm_joints, root_R=None, root_p=None):
        poses, jo, ja = self.fk(dict(zip(arm_joints, qvec)), root_R, root_p)
        n = len(arm_joints)
        M, g = np.zeros((n, n)), np.zeros(n)
        for ln, L in self.links.items():
            if L['mass'] <= 0:
                continue
            R, p = poses[ln]
            pc, Rc = p + R @ L['com'], R @ L['comR']
            Iw = Rc @ L['I'] @ Rc.T
            anc = self.ancestors(ln)
            Jv, Jw = np.zeros((3, n)), np.zeros((3, n))
            for i, jn in enumerate(arm_joints):
                if jn in anc:
                    Jw[:, i] = ja[jn]
                    Jv[:, i] = np.cross(ja[jn], pc - jo[jn])
            M += L['mass'] * Jv.T @ Jv + Jw.T @ Iw @ Jw
            g += L['mass'] * G * Jv[2]
        return M, g

    def to_model(self, arm_joints=ARM_JOINTS, base=None, tool=None):
        """Serialize the mechanical dynamic model (from the URDF) to a plain
        dict suitable for JSON and for the Rust solver."""
        base = np.asarray(AM.ARM['base'] if base is None else base, float)
        tool_name = tool
        if tool_name is None:
            for n in self.links:
                if 'tcp' in n.lower() or 'tool' in n.lower():
                    tool_name = n
                    break
        links = []
        for n, L in self.links.items():
            I = L['I']
            links.append(dict(
                name=n, mass=float(L['mass']),
                com=[float(x) for x in L['com']],
                com_rpy=[float(x) for x in L['com_rpy']],
                inertia=[float(I[0, 0]), float(I[0, 1]), float(I[0, 2]),
                         float(I[1, 1]), float(I[1, 2]), float(I[2, 2])],
                parent_joint=self.parent_joint.get(n)))
        joints = []
        for n, J in self.joints.items():
            joints.append(dict(
                name=n, type=J['type'], parent=J['parent'], child=J['child'],
                origin_xyz=[float(x) for x in J['xyz']],
                origin_rpy=[float(x) for x in J['rpy']],
                axis=[float(x) for x in J['axis']],
                limits=dict(lower=J['lower'], upper=J['upper'],
                            effort=J['effort'], velocity=J['velocity']),
                dynamics=dict(damping=float(J['damping']), friction=float(J['friction']))))
        return dict(name='arm4r', base_link=self.root, tool=tool_name,
                    links=links, joints=joints, arm_joints=list(arm_joints),
                    base=dict(type='planar', dof=['x', 'y', 'yaw'],
                              origin=[float(x) for x in base]))


def model_from_urdf(path, arm_joints=ARM_JOINTS):
    """Parse a URDF file and return the mechanical dynamic model dict."""
    with open(path) as f:
        return URDF(f.read()).to_model(arm_joints=arm_joints)


def check_gazebo(model, name='arm4r', verbose=True):
    """Best-effort: compare the model's joint axes/limits to the *live* Gazebo
    model (``gz model -m <name> -i``).  Returns True/False, or None if skipped."""
    if shutil.which('gz') is None:
        if verbose:
            print('  gz CLI not found; SKIP live Gazebo check')
        return None
    try:
        out = subprocess.run(['gz', 'model', '-m', name, '-i'],
                             capture_output=True, text=True, timeout=15).stdout
    except Exception as e:      # noqa: BLE001
        if verbose:
            print(f'  gz model failed ({e}); SKIP')
        return None
    if 'joint' not in out:
        if verbose:
            print('  Gazebo model not available (not running?); SKIP')
        return None
    gz = {}
    for b in re.split(r'\bjoint\s*\{', out)[1:]:
        m = re.search(r'name:\s*"([^"]+)"', b)
        if not m:
            continue
        jn = m.group(1).split('::')[-1]
        ax = re.search(r'xyz\s*\{\s*x:\s*([-\d.eE+]+)\s*y:\s*([-\d.eE+]+)\s*z:\s*([-\d.eE+]+)', b)
        lo = re.search(r'limit_lower:\s*([-\d.eE+]+)', b)
        hi = re.search(r'limit_upper:\s*([-\d.eE+]+)', b)
        gz[jn] = dict(axis=[float(ax.group(i)) for i in (1, 2, 3)] if ax else None,
                      lower=float(lo.group(1)) if lo else None,
                      upper=float(hi.group(1)) if hi else None)
    ok = True
    if verbose:
        print('=' * 92)
        print('Live Gazebo model vs model.json')
        print('=' * 92)
    for J in model['joints']:
        jn = J['name']
        g = gz.get(jn)
        if g is None:
            continue
        errs = []
        if g['axis'] is not None:
            errs.append(np.abs(np.array(g['axis']) - np.array(J['axis'])).max())
        if g['lower'] is not None and J['limits']['lower'] is not None:
            errs.append(abs(g['lower'] - J['limits']['lower']))
        if g['upper'] is not None and J['limits']['upper'] is not None:
            errs.append(abs(g['upper'] - J['limits']['upper']))
        e = max(errs) if errs else 0.0
        good = e < 1e-3
        ok &= good
        if verbose:
            print(f'  [{"PASS" if good else "FAIL"}] {jn:<22} err {e:.2e}')
    return ok


# ---------------------------------------------------------------- topology
def topology_check(U, verbose=True):
    """Assert the link/joint tree matches the design:
       base_link --fixed--> pedestal --j0(yaw)--> shoulder
                 --j1--> upper_arm --j2--> forearm --j3--> wrist --fixed--> tcp."""
    expected = [('base_link', 'pedestal', 'revolute'),
                ('pedestal', 'upper_arm', 'revolute'),
                ('upper_arm', 'forearm', 'revolute'),
                ('forearm', 'wrist', 'revolute'),
                ('wrist', 'tcp', 'fixed')]
    bypair = {(j['parent'], j['child']): jn for jn, j in U.joints.items()}
    ok = True
    if verbose:
        print('=' * 92)
        print('Topology (link -> link)')
        print('=' * 92)
    for a, b, ty in expected:
        jn = bypair.get((a, b))
        good = jn is not None and U.joints[jn]['type'] == ty
        ok &= good
        if verbose:
            print(f'  [{"PASS" if good else "FAIL"}] {a} --{jn}--> {b}  '
                  f'(type {U.joints[jn]["type"] if jn else "?"}, want {ty})')
    # j0_yaw: base_link -> pedestal (the column rotates with the shoulder yaw).
    j0 = U.joints.get('j0_yaw')
    good = j0 is not None and j0['parent'] == 'base_link' and j0['child'] == 'pedestal'
    ok &= good
    if verbose:
        print(f'  [{"PASS" if good else "FAIL"}] j0_yaw connects base_link -> pedestal')
    return ok


# ---------------------------------------------------------------- checker
def check(urdf_text, arm_joints=ARM_JOINTS, verbose=True):
    U = URDF(urdf_text)
    P = AM.ARM
    miss = [j for j in arm_joints if j not in U.joints]
    if miss:
        print(f'  *** joints not found in the URDF: {miss}; pass --arm-joints a,b,c,d')
        return False
    rs = np.random.default_rng(0)
    base = FR.ARM_BASE
    ok = bool(topology_check(U, verbose))
    ang_err, inv, org_err, com_err, M_err, g_err, tcp_err = [], [False]*4, [], [], [], [], []
    for _ in range(12):
        q = rs.uniform(-0.8, 0.8, 4)
        # base_link is the model root; place it at ARM['base'] for comparison.
        poses, jo, ja = U.fk(dict(zip(arm_joints, q)), root_p=base)
        p_sh, p_el, p_wr, p_tcp = AM.joint_positions(q, P)
        q1 = q[0]
        exp_ax = [np.array([0, 0, 1.0])] + [np.array([np.sin(q1), -np.cos(q1), 0.0])]*3
        for i, jn in enumerate(arm_joints):
            a = ja[jn] / np.linalg.norm(ja[jn])
            d = float(a @ exp_ax[i])
            ang_err.append((i, np.degrees(np.arccos(np.clip(d, -1, 1)))))
            inv[i] |= d < -0.99
        for jn, pe in zip(arm_joints[1:], (p_sh, p_el, p_wr)):
            org_err.append(np.linalg.norm(jo[jn] - pe))
        org_err.append(np.linalg.norm(jo[arm_joints[0]][:2] - base[:2]))
        for ln, pe in [(U.joints[arm_joints[1]]['child'], 0.5*(p_sh + p_el)),
                       (U.joints[arm_joints[2]]['child'], 0.5*(p_el + p_wr)),
                       (U.joints[arm_joints[3]]['child'], 0.5*(p_wr + p_tcp))]:
            R, p = poses[ln]
            com_err.append(np.linalg.norm(p + R @ U.links[ln]['com'] - pe))
        for ln in poses:
            if 'tcp' in ln.lower() or 'tool' in ln.lower() or ln.lower() in ('ee', 'ee_link', 'gripper'):
                tcp_err.append(np.linalg.norm(poses[ln][1] - p_tcp))
        Mu, gu = U.dynamics(q, arm_joints, root_p=base)
        Mm, gm = AM.mass_matrix(q, P), AM.gravity(q, P)
        M_err.append(np.abs(Mu - Mm).max() / np.abs(Mm).max())
        g_err.append(np.abs(gu - gm).max() / max(np.abs(gm).max(), 1e-9))
    ax_worst = [max(e for i2, e in ang_err if i2 == i) for i in range(4)]

    def row(name, val, tol, unit='', note=''):
        nonlocal ok
        good = val <= tol
        ok &= good
        print(f'  [{"PASS" if good else "FAIL"}] {name:<44} {val:10.3e} {unit}  {note}')

    print('=' * 92)
    print('URDF vs arm_model.py')
    print('=' * 92)
    for i, jn in enumerate(arm_joints):
        note = '<-- axis sign INVERTED (use axis -y for pitch joints, or flip q/qdot/tau)' if inv[i] and i > 0 else \
               ('<-- yaw axis inverted' if inv[i] else '')
        row(f'world axis of {jn}', ax_worst[i], 0.5, 'deg', note)
    row('joint origin positions (shoulder/elbow/wrist/yaw)', max(org_err), 1e-6, 'm')
    row('link COM positions', max(com_err), 1e-6, 'm')
    if tcp_err:
        row('TCP frame position', max(tcp_err), 1e-6, 'm')
    else:
        print('  [SKIP] no tcp/tool frame found (checked names containing tcp/tool/ee)')
    row('mass matrix M(q) (relative)', max(M_err), 1e-6, '', '(inertia values / frames / pedestal)')
    row('gravity vector g(q) (relative)', max(g_err), 1e-6)
    # limits and damping
    for i, jn in enumerate(arm_joints):
        j = U.joints[jn]
        if j['lower'] is not None:
            e = max(abs(j['lower'] - AM.Q_MIN[i]), abs(j['upper'] - AM.Q_MAX[i]))
            row(f'limits of {jn}', e, 1e-3, 'rad', '(sign of lower/upper must follow the axis)')
        row(f'damping of {jn} (model b)', abs(j['damping'] - P['b'][i]), 1e-9, '', f'URDF {j["damping"]}')
    print('=' * 92)
    print('RESULT:', 'URDF matches the model' if ok else 'MISMATCH - fix the FAIL rows above')
    return ok


# ---------------------------------------------------------------- replay
def replay(urdf_text, npz_path, pitch_sign=1.0, yaw_sign=1.0, ignore_base=False, spawn_dz=0.0,
           arm_joints=ARM_JOINTS, signs=None):
    """TCP world path obtained by pushing the exported plan through the URDF kinematics.
       pitch_sign / yaw_sign: sign applied to model angles before commanding the URDF joints."""
    U = URDF(urdf_text)
    d = np.load(npz_path)
    Q, tcp_ref = d['Q_d'], d['tcp_w']
    off = np.zeros_like(d['bd_off']) if ignore_base else d['bd_off']
    psi = np.zeros_like(d['bd_psi']) if ignore_base else d['bd_psi']
    if signs is None:
        signs = np.array([yaw_sign, pitch_sign, pitch_sign, pitch_sign], float)
    signs = np.asarray(signs, float)
    tcp = []
    tip = next(n for n in U.links if 'tcp' in n.lower() or 'tool' in n.lower())
    for k in range(0, len(Q), 5):
        qq = FR.q_model_to_urdf(Q[k]) * signs         # urdf = model * SIGNS * override
        p_base, R_base = FR.base_pose(off[k], psi[k])
        p_base = p_base + np.array([0.0, 0.0, spawn_dz])
        poses, _, _ = U.fk(dict(zip(arm_joints, qq)), root_R=R_base, root_p=p_base)
        tcp.append(poses[tip][1])
    err = np.linalg.norm(np.array(tcp) - tcp_ref[::5], axis=1)
    return err, np.array(tcp), tcp_ref[::5]


def selftest():
    """Round-trip checks for the canonical transforms in frames.py."""
    rs = np.random.default_rng(0)
    e_w = e_q = 0.0
    for _ in range(500):
        off = rs.uniform(-1.0, 1.0, 2)
        psi = rs.uniform(-np.pi, np.pi)
        p_base, R_base = FR.base_pose(off, psi)
        pM = rs.uniform(-2.0, 2.0, 3)
        pW = FR.point_model_to_world(pM, p_base, R_base)
        e_w = max(e_w, float(np.abs(FR.point_world_to_model(pW, p_base, R_base) - pM).max()))
        q = rs.uniform(-3.0, 3.0, 4)
        e_q = max(e_q, float(np.abs(FR.q_urdf_to_model(FR.q_model_to_urdf(q)) - q).max()))
    ok = e_w < 1e-12 and e_q < 1e-12
    print(f'frames selftest: world round-trip {e_w:.2e} m, joint round-trip {e_q:.2e} rad  '
          f'[{"PASS" if ok else "FAIL"}]')
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--pitch-axis-sign', type=float, default=-1.0)
    g.add_argument('--no-world-joint', action='store_true')
    c = sub.add_parser('check')
    c.add_argument('urdf')
    c.add_argument('--arm-joints', default=','.join(ARM_JOINTS))
    r = sub.add_parser('replay')
    r.add_argument('urdf')
    r.add_argument('npz')
    r.add_argument('--pitch-sign', type=float, default=1.0)
    r.add_argument('--yaw-sign', type=float, default=1.0)
    r.add_argument('--ignore-base', action='store_true')
    r.add_argument('--spawn-dz', type=float, default=0.0)
    r.add_argument('--arm-joints', default=','.join(ARM_JOINTS))
    m = sub.add_parser('model')
    m.add_argument('urdf')
    m.add_argument('--out', default=None, help='write model JSON here (default: stdout)')
    z = sub.add_parser('gzcheck')
    z.add_argument('model_or_urdf')
    z.add_argument('--name', default='arm4r')
    sub.add_parser('selftest')
    a = ap.parse_args()
    if a.cmd == 'generate':
        print(generate_urdf(pitch_axis_sign=a.pitch_axis_sign, with_world_joint=not a.no_world_joint))
    elif a.cmd == 'check':
        sys.exit(0 if check(open(a.urdf).read(), a.arm_joints.split(',')) else 1)
    elif a.cmd == 'model':
        mdl = model_from_urdf(a.urdf)
        text = json.dumps(mdl, indent=2)
        if a.out:
            with open(a.out, 'w') as f:
                f.write(text)
            print(f'wrote model -> {a.out}')
        else:
            print(text)
    elif a.cmd == 'gzcheck':
        if a.model_or_urdf.endswith('.json'):
            with open(a.model_or_urdf) as f:
                mdl = json.load(f)
        else:
            mdl = model_from_urdf(a.model_or_urdf)
        sys.exit(0 if check_gazebo(mdl, a.name) is not False else 1)
    elif a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    else:
        err, _, _ = replay(open(a.urdf).read(), a.npz, a.pitch_sign, a.yaw_sign, a.ignore_base,
                           a.spawn_dz, a.arm_joints.split(','))
        print(f'TCP error vs plan: max {1e3*err.max():.1f} mm, mean {1e3*err.mean():.1f} mm')


if __name__ == '__main__':
    main()
