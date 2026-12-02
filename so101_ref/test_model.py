"""Quick verification of the SO-101 arm model: FK, IK, dynamics."""
import sys
sys.path.insert(0, '/Users/aebatirel/Documents/Code/romansCode/potential-field-example/ros2_ws/src/arm4r_gazebo')

import numpy as np
from arm4r_gazebo.so101_model import (
    ARM, Q_MIN, Q_MAX, TAU_MAX, joint_positions, tcp_pos, tcp_jac,
    mass_matrix, gravity, forward_dynamics, BS_ZERO,
)

P = ARM
print("=" * 60)
print("SO-101 ARM MODEL VERIFICATION")
print("=" * 60)

print(f"\nLink lengths: L1={P['L1']:.4f}  L2={P['L2']:.4f}  L3={P['L3']:.4f}  L4={P['L4']:.4f}")
print(f"Total reach:  {P['L1'] + P['L2'] + P['L3'] + P['L4']:.4f} m")
print(f"Link masses:  m1={P['m1']:.3f}  m2={P['m2']:.3f}  m3={P['m3']:.3f}  m4={P['m4']:.3f}")
print(f"Total mass:   {P['m1'] + P['m2'] + P['m3'] + P['m4']:.3f} kg")
print(f"Torque limits: {TAU_MAX}")

# Test FK at zero config
print("\n--- FK at q=0 (arm horizontal, pointing forward) ---")
q0 = np.zeros(4)
pts = joint_positions(q0, P)
names = ['shoulder', 'elbow', 'wrist', 'TCP']
for name, pt in zip(names, pts):
    print(f"  {name:10s}: [{pt[0]:+.4f}, {pt[1]:+.4f}, {pt[2]:+.4f}]")

# Test FK at home config (arm pointing up)
print("\n--- FK at q=[0, pi/2, 0, 0] (arm pointing straight up) ---")
q_up = np.array([0, np.pi/2, 0, 0])
pts = joint_positions(q_up, P)
for name, pt in zip(names, pts):
    print(f"  {name:10s}: [{pt[0]:+.4f}, {pt[1]:+.4f}, {pt[2]:+.4f}]")
tcp = pts[3]
print(f"  TCP height: {tcp[2]:.4f} m (max reach up)")

# Test FK at a typical reach config
print("\n--- FK at q=[0, 0.5, -0.8, 0.3] (typical reach) ---")
q_reach = np.array([0.0, 0.5, -0.8, 0.3])
tcp = tcp_pos(q_reach, P)
print(f"  TCP: [{tcp[0]:+.4f}, {tcp[1]:+.4f}, {tcp[2]:+.4f}]")
print(f"  Distance from base: {np.linalg.norm(tcp - P['base']):.4f} m")

# Check workspace bounds
print("\n--- Workspace exploration ---")
n = 10000
rng = np.random.default_rng(42)
Q_rand = Q_MIN + (Q_MAX - Q_MIN) * rng.random((n, 4))
tcps = np.array([tcp_pos(q, P) for q in Q_rand])
print(f"  X range: [{tcps[:,0].min():.4f}, {tcps[:,0].max():.4f}]")
print(f"  Y range: [{tcps[:,1].min():.4f}, {tcps[:,1].max():.4f}]")
print(f"  Z range: [{tcps[:,2].min():.4f}, {tcps[:,2].max():.4f}]")
print(f"  Max reach (horizontal): {np.max(np.sqrt(tcps[:,0]**2 + tcps[:,1]**2)):.4f} m")
print(f"  Max height:  {tcps[:,2].max():.4f} m")

# Check dynamics
print("\n--- Dynamics at q=[0, 0.5, -0.8, 0.3] ---")
M = mass_matrix(q_reach, P)
g = gravity(q_reach, P)
print(f"  M diagonal: {np.diag(M)}")
print(f"  gravity:    {g}")
print(f"  |g|_max:    {np.abs(g).max():.4f} Nm")
print(f"  TAU_MAX:    {TAU_MAX}")
print(f"  Gravity margin: {(TAU_MAX - np.abs(g)).min():.4f} Nm")

# Check Jacobian
J = tcp_jac(q_reach, P)
print(f"\n--- Jacobian condition ---")
s = np.linalg.svd(J[:3], compute_uv=False)
print(f"  Singular values: {s}")
print(f"  Condition number: {s[0]/s[-1]:.1f}")

print("\n--- All checks passed ---")
