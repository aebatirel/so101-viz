"""Parse the SO-101 URDF and extract the kinematic chain for arm_model adaptation."""
import xml.etree.ElementTree as ET
import numpy as np

def parse_origin(elem):
    xyz = np.array([float(v) for v in elem.get('xyz', '0 0 0').split()])
    rpy = np.array([float(v) for v in elem.get('rpy', '0 0 0').split()])
    return xyz, rpy

def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])

def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def rpy_to_R(r, p, y):
    return Rz(y) @ Ry(p) @ Rx(r)

tree = ET.parse('so101_new_calib.urdf')
root = tree.getroot()

print("=" * 70)
print("SO-101 KINEMATIC CHAIN")
print("=" * 70)

# Extract links
print("\nLINK MASSES:")
for link in root.findall('.//link'):
    name = link.get('name')
    inertial = link.find('inertial')
    if inertial is not None:
        mass = float(inertial.find('mass').get('value'))
        com_xyz, _ = parse_origin(inertial.find('origin'))
        print(f"  {name:30s}  mass={mass:.4f} kg  com={com_xyz}")

# Extract joints and build chain
print("\nJOINT CHAIN:")
chain = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
cumulative_pos = np.zeros(3)
cumulative_R = np.eye(3)

for jname in chain:
    joint = root.find(f".//joint[@name='{jname}']")
    if joint is None:
        print(f"  {jname}: NOT FOUND")
        continue
    jtype = joint.get('type')
    parent = joint.find('parent').get('link')
    child = joint.find('child').get('link')
    origin = joint.find('origin')
    xyz, rpy = parse_origin(origin)
    axis = np.array([float(v) for v in joint.find('axis').get('xyz').split()])
    limit = joint.find('limit')
    lo = float(limit.get('lower'))
    hi = float(limit.get('upper'))
    effort = float(limit.get('effort'))

    R_joint = rpy_to_R(*rpy)
    world_axis = cumulative_R @ R_joint @ axis
    world_xyz = cumulative_pos + cumulative_R @ xyz

    print(f"\n  {jname} ({jtype})")
    print(f"    {parent} -> {child}")
    print(f"    local origin: xyz={xyz}  rpy={np.degrees(rpy)}")
    print(f"    local axis:   {axis}")
    print(f"    world pos:    {world_xyz}")
    print(f"    world axis:   {world_axis.round(4)}")
    print(f"    limits:       [{np.degrees(lo):.1f}, {np.degrees(hi):.1f}] deg")
    print(f"    effort:       {effort}")

    cumulative_pos = world_xyz
    cumulative_R = cumulative_R @ R_joint

# Also compute gripper_frame (TCP) position
gf = root.find(".//joint[@name='gripper_frame_joint']")
if gf is not None:
    xyz, rpy = parse_origin(gf.find('origin'))
    print(f"\n  gripper_frame_joint (fixed)")
    print(f"    local origin: xyz={xyz}  rpy={np.degrees(rpy)}")

# Compute approximate link lengths between consecutive pitch axes
print("\n" + "=" * 70)
print("APPROXIMATE LINK LENGTHS (between consecutive joint origins)")
print("=" * 70)

positions = {}
cumulative_pos = np.zeros(3)
cumulative_R = np.eye(3)

for jname in chain:
    joint = root.find(f".//joint[@name='{jname}']")
    origin = joint.find('origin')
    xyz, rpy = parse_origin(origin)
    R_joint = rpy_to_R(*rpy)
    world_xyz = cumulative_pos + cumulative_R @ xyz
    positions[jname] = world_xyz
    cumulative_pos = world_xyz
    cumulative_R = cumulative_R @ R_joint

for i in range(len(chain) - 1):
    a, b = chain[i], chain[i + 1]
    dist = np.linalg.norm(positions[b] - positions[a])
    print(f"  {a:20s} -> {b:20s}: {dist*1000:.1f} mm ({dist:.4f} m)")

# Total reach
total = sum(np.linalg.norm(positions[chain[i+1]] - positions[chain[i]]) for i in range(len(chain)-1))
print(f"\n  Total chain length: {total*1000:.1f} mm ({total:.4f} m)")

print("\n" + "=" * 70)
print("COMPARISON WITH ROMAN's 4R ARM")
print("=" * 70)
print(f"  Roman's links:  L1=1.000  L2=0.850  L3=0.650  L4=0.350  total=2.850 m")
print(f"  SO-101 total reach: ~{total:.3f} m")
print(f"  Scale factor: ~{total/2.850:.3f}")
