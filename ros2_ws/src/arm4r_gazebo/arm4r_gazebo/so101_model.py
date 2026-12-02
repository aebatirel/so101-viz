"""SO-101 5-DOF arm model for the potential-field planner.

Kinematic chain (from URDF so101_new_calib.urdf):
  shoulder_pan  (yaw,   Z axis)  base -> shoulder
  shoulder_lift (pitch, Y axis)  shoulder -> upper_arm
  elbow_flex    (pitch, Y axis)  upper_arm -> lower_arm
  wrist_flex    (pitch, Y axis)  lower_arm -> wrist
  wrist_roll    (roll,  X axis)  wrist -> gripper  [orientation only]

Planning uses the first 4 DOF (identical topology to the original 4R arm).
Wrist roll is held fixed during planning; gripper is a separate actuator.

Dimensions extracted from the official SO-101 URDF (onshape-to-robot export).
Masses from URDF inertial tags (3D-printed PLA+ parts + STS3215 servos).
"""

import numpy as np

np.seterr(all='ignore')

# ------------------------------------------------------------------
# SO-101 parameters (from URDF so101_new_calib.urdf)
# ------------------------------------------------------------------
# Link lengths (m) between consecutive joint axes:
#   L1: shoulder_pan axis to shoulder_lift axis  (pedestal)    = 64.8 mm
#   L2: shoulder_lift to elbow_flex              (upper arm)   = 116.0 mm
#   L3: elbow_flex to wrist_flex                 (forearm)     = 135.0 mm
#   L4: wrist_flex to TCP (through wrist_roll + gripper_frame) = 99.8 mm
#
# TCP is at gripper_frame_link (fixed joint offset from gripper_link).
# When wrist_roll = 0, the TCP sits in the arm's sagittal plane.

ARM = dict(
    base=np.array([0.0, 0.0, 0.0]),
    L1=0.0648,     # pedestal height (shoulder_pan -> shoulder_lift)
    L2=0.1160,     # upper arm
    L3=0.1350,     # forearm
    L4=0.0998,     # wrist + gripper to TCP
    # Masses (kg) from URDF inertial tags (printed part + servo combined)
    m1=0.100,      # shoulder (rotation platform + servo)
    m2=0.103,      # upper arm (arm + servo)
    m3=0.104,      # lower arm (arm + servo + wrist holder)
    m4=0.166,      # wrist + gripper + jaw (0.079 + 0.087 combined, as payload)
    r=0.020,       # approximate link radius for inertia
    b=np.array([0.3, 0.3, 0.2, 0.1]),  # viscous friction (estimated)
    g=9.81,
)

# Controller model: slight mass overestimate for robustness
ARM_HAT = {**ARM, 'm2': 1.1 * ARM['m2'], 'm3': 1.1 * ARM['m3'],
           'm4': 1.1 * ARM['m4'], 'b': np.zeros(4)}

R_LINK, R_PED = 0.012, 0.020

# Joint limits (rad) from URDF
Q_MIN = np.array([
    np.radians(-110.0),   # shoulder_pan
    np.radians(-100.0),   # shoulder_lift
    np.radians(-96.8),    # elbow_flex
    np.radians(-95.0),    # wrist_flex
])
Q_MAX = np.array([
    np.radians(110.0),
    np.radians(100.0),
    np.radians(96.8),
    np.radians(95.0),
])

# STS3215 torque limits (Nm): 16.5 kg.cm @ 6V ≈ 1.62 Nm stall
# Derate to ~80% for continuous operation
TAU_MAX = np.array([1.3, 1.3, 1.3, 1.3])

# Default start in the scaled workspace (must have valid IK at PHI_GOAL)
START = np.array([0.22, 0.05, 0.06])
EZ = np.array([0.0, 0.0, 1.0])


# ------------------------------------------------------------------
# Rotations / forward kinematics (same math as arm_model.py)
# ------------------------------------------------------------------
def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def Rz_batch(psi):
    c, s = np.cos(psi), np.sin(psi)
    R = np.zeros((len(psi), 3, 3))
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    R[:, 2, 2] = 1.0
    return R


def rotations(q):
    R1 = Rz(q[0])
    R2 = R1 @ Ry(-q[1])
    R3 = R2 @ Ry(-q[2])
    R4 = R3 @ Ry(-q[3])
    return R1, R2, R3, R4


def joint_positions(q, P):
    _, R2, R3, R4 = rotations(q)
    ex = np.array([1.0, 0, 0])
    p_sh = P['base'] + np.array([0, 0, P['L1']])
    p_el = p_sh + P['L2'] * (R2 @ ex)
    p_wr = p_el + P['L3'] * (R3 @ ex)
    return p_sh, p_el, p_wr, p_wr + P['L4'] * (R4 @ ex)


def _pt_pos_jac(q, P, ls):
    q1 = q[0]
    ang = np.array([q[1], q[1] + q[2], q[1] + q[2] + q[3]])
    er = np.array([np.cos(q1), np.sin(q1), 0.0])
    et = np.array([-np.sin(q1), np.cos(q1), 0.0])
    ls = np.asarray(ls, float)
    rr = ls @ np.cos(ang)
    hh = ls @ np.sin(ang)
    p = P['base'] + P['L1'] * EZ + rr * er + hh * EZ
    J = np.zeros((3, 4))
    J[:, 0] = rr * et
    J[:, 1] = -hh * er + rr * EZ
    r3 = ls[1:] @ np.cos(ang[1:])
    h3 = ls[1:] @ np.sin(ang[1:])
    J[:, 2] = -h3 * er + r3 * EZ
    J[:, 3] = ls[2] * (-np.sin(ang[2]) * er + np.cos(ang[2]) * EZ)
    return p, J


def tcp_jac(q, P):
    return _pt_pos_jac(q, P, (P['L2'], P['L3'], P['L4']))[1]


def tcp_pos(q, P):
    return joint_positions(q, P)[3]


J_PHI = np.array([0.0, 1.0, 1.0, 1.0])


# ------------------------------------------------------------------
# Batch kinematics
# ------------------------------------------------------------------
def pts_batch(Q, P):
    q1 = Q[:, 0]
    a = Q[:, 1]
    b = a + Q[:, 2]
    c = b + Q[:, 3]
    er = np.stack([np.cos(q1), np.sin(q1), np.zeros_like(q1)], -1)
    p_sh = P['base'] + np.array([0, 0, P['L1']])

    def along(ang, L):
        return L * (np.cos(ang)[:, None] * er + np.sin(ang)[:, None] * EZ)

    p_el = p_sh + along(a, P['L2'])
    p_wr = p_el + along(b, P['L3'])
    return p_sh, p_el, p_wr, p_wr + along(c, P['L4'])


def task_jac_batch(Q, P):
    q1 = Q[:, 0]
    a = Q[:, 1]
    b = a + Q[:, 2]
    c = b + Q[:, 3]
    er = np.stack([np.cos(q1), np.sin(q1), np.zeros_like(q1)], -1)
    et = np.stack([-np.sin(q1), np.cos(q1), np.zeros_like(q1)], -1)
    L2, L3, L4 = P['L2'], P['L3'], P['L4']
    rr = L2 * np.cos(a) + L3 * np.cos(b) + L4 * np.cos(c)
    hh = L2 * np.sin(a) + L3 * np.sin(b) + L4 * np.sin(c)
    r3 = L3 * np.cos(b) + L4 * np.cos(c)
    h3 = L3 * np.sin(b) + L4 * np.sin(c)
    J = np.zeros((len(Q), 4, 4))
    J[:, :3, 0] = rr[:, None] * et
    J[:, :3, 1] = -hh[:, None] * er + rr[:, None] * EZ
    J[:, :3, 2] = -h3[:, None] * er + r3[:, None] * EZ
    J[:, :3, 3] = L4 * (-np.sin(c)[:, None] * er + np.cos(c)[:, None] * EZ)
    J[:, 3, :] = J_PHI
    return J


def to_world(p_kin, p_b, R_wb):
    return p_b + np.einsum('nij,nj->ni', R_wb, p_kin - ARM['base'])


# ------------------------------------------------------------------
# Rigid-body dynamics (4 planning DOF)
# ------------------------------------------------------------------
def link_data(q, P):
    R1, R2, R3, R4 = rotations(q)
    z = np.zeros(3)
    et = np.array([-np.sin(q[0]), np.cos(q[0]), 0.0])
    coms = [(P['L2'] / 2, 0, 0), (P['L2'], P['L3'] / 2, 0),
            (P['L2'], P['L3'], P['L4'] / 2)]
    pj = [_pt_pos_jac(q, P, c) for c in coms]
    Jw = [np.column_stack([EZ, z, z, z]),
          np.column_stack([EZ, -et, z, z]),
          np.column_stack([EZ, -et, -et, z]),
          np.column_stack([EZ, -et, -et, -et])]
    r = P['r']
    I1 = np.diag([P['m1'] * (3 * r**2 + P['L1']**2) / 12] * 2 +
                 [0.5 * P['m1'] * r**2])

    def rod(m, L):
        return np.diag([0.5 * m * r**2] +
                       [m * (3 * r**2 + L**2) / 12] * 2)

    return dict(
        m=[P['m2'], P['m3'], P['m4']],
        p=[a for a, _ in pj],
        Jv=[b for _, b in pj],
        Jw=Jw,
        R=[R1, R2, R3, R4],
        I=[I1, rod(P['m2'], P['L2']), rod(P['m3'], P['L3']),
           rod(P['m4'], P['L4'])],
    )


def mass_matrix(q, P):
    ld = link_data(q, P)
    M = np.zeros((4, 4))
    for m, Jv in zip(ld['m'], ld['Jv']):
        M += m * Jv.T @ Jv
    for Jw, R, I in zip(ld['Jw'], ld['R'], ld['I']):
        M += Jw.T @ (R @ I @ R.T) @ Jw
    return M


def gravity(q, P):
    ld = link_data(q, P)
    return P['g'] * sum(m * Jv[2] for m, Jv in zip(ld['m'], ld['Jv']))


def mass7(q, psi, P):
    ld = link_data(q, P)
    R = Rz(psi)
    M = np.zeros((7, 7))
    ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for m, p, Jv, Jw, Ri, I in zip(
            ld['m'], ld['p'], ld['Jv'], ld['Jw'][1:],
            ld['R'][1:], ld['I'][1:]):
        Rrel = R @ (p - P['base'])
        Jvw = np.zeros((3, 7))
        Jvw[:, :4] = R @ Jv
        Jvw[:, 4] = ex
        Jvw[:, 5] = ey
        Jvw[:, 6] = np.cross(EZ, Rrel)
        Jww = np.zeros((3, 7))
        Jww[:, :4] = R @ Jw
        Jww[:, 6] = EZ
        M += m * Jvw.T @ Jvw + Jww.T @ (R @ Ri @ I @ Ri.T @ R.T) @ Jww
    M[4, 4] += P['m1']
    M[5, 5] += P['m1']
    Jw1 = np.zeros((3, 7))
    Jw1[:, 0] = EZ
    Jw1[:, 6] = EZ
    M += Jw1.T @ (R @ ld['R'][0] @ ld['I'][0] @ ld['R'][0].T @ R.T) @ Jw1
    return M


def joint_dynamics(q, qd, bs, P, eps=1e-6):
    psi = bs['psi']
    M7 = mass7(q, psi, P)
    dM = np.zeros((7, 7, 7))
    for i in (0, 1, 2, 3):
        dq = np.zeros(4)
        dq[i] = eps
        dM[i] = (mass7(q + dq, psi, P) - mass7(q - dq, psi, P)) / (2 * eps)
    dM[6] = (mass7(q, psi + eps, P) - mass7(q, psi - eps, P)) / (2 * eps)
    xd = np.array([*qd, bs['v'][0], bs['v'][1], bs['psid']])
    h7 = (np.einsum('ijk,i,k->j', dM, xd, xd) -
          0.5 * np.einsum('jik,i,k->j', dM, xd, xd))
    bias = h7[:4] + M7[:4, 4:] @ np.array([bs['a'][0], bs['a'][1], bs['psidd']])
    return M7[:4, :4], bias, gravity(q, P)


def forward_dynamics(q, qd, tau, bs, P):
    M, bias, g = joint_dynamics(q, qd, bs, P)
    return np.linalg.solve(M, tau - bias - g - P['b'] * qd)


BS_ZERO = dict(psi=0.0, psid=0.0, psidd=0.0, v=(0.0, 0.0), a=(0.0, 0.0))
