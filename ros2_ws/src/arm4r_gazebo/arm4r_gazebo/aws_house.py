"""AWS RoboMaker Small House World -> planner scene (`house` scenario).

Loads the packaged 2-D SLAM map (`output/aws_small_house/maps/.../map.pgm`) and
builds a coarse whole-house occupancy (`occ2d`, RES 0.10) for the planner, plus
two reach targets on real furniture:

    shelf = ShoeRack_01  (4.298, -5.174)      reach point on top
    table = CoffeeTable_01 (1.512, -1.733)    reach point above the top

The two target pieces are carved out of the map occupancy and re-added as 3-D
boxes (so the arm can reach onto them); everything else in the map is extruded
full height. The base route is prescribed (2-D A*, see base_route.py): the robot
spawns at the arm base pose, drives to the ShoeRack colocation, dwells, drives to
the CoffeeTable colocation, dwells; only the arm is optimised.
"""

import os

import numpy as np

from .arm_model import ARM

# --- map -> world -------------------------------------------------------
MAP_RES = 0.05
MAP_ORIGIN = (-12.5, -12.5)
RES = 0.10                     # planner resolution (map downsampled x2)
CROP_MARGIN = 0.5              # m around the occupied bbox

# Real furniture (from small_house.world) + approximate AABB sizes (x,y,z).
SHERACK = dict(name='ShoeRack_01', xy=(4.298, -5.174), size=(0.9, 0.5, 0.5))
COFFEE = dict(name='CoffeeTable_01', xy=(1.512, -1.733), size=(1.1, 0.6, 0.42))

# Base colocation poses (reach-scan-derived: free cells inside the robot's
# connected region, with a clearance-feasible reach approach to each target).
# Shelf approach ~+135 deg (env +0.29, self +0.37); table approach ~-45 deg
# (env +0.23, self +0.37).  The handover's (3.45,-4.85)/(1.05,-0.95) clipped
# (shelf self +0.01, table env -0.13).
SHELF_COLOC = (3.31, -4.18)
TABLE_COLOC = (2.50, -2.72)

# House planning overrides (the route is long: TAU_F ~ 43 s, so the arm needs
# many modes to represent a dwell reach; and the arm must retract compactly or
# it clips the full-height extruded map during transit).
HOUSE_K_MODES = 24
HOUSE_T_DWELL = 1.5
HOUSE_RET_Q = np.array([0.0, 1.1345, 1.7453, -1.5708])   # deg [0, 65, 100, -90]

HOUSE_DIR = ('ARM4R_DATA_DIR', 'aws_small_house')


def _house_dir():
    d = os.environ.get('ARM4R_DATA_DIR')
    if not d:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(__file__))))), 'output')
    return os.path.join(d, 'aws_small_house')


def _read_pgm(path):
    data = open(path, 'rb').read()
    i, toks = 0, []
    while len(toks) < 4:
        while i < len(data) and data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b'#':
            while i < len(data) and data[i:i + 1] not in (b'\n', b'\r'):
                i += 1
            continue
        j = i
        while j < len(data) and not data[j:j + 1].isspace():
            j += 1
        toks.append(data[i:j])
        i = j
    w, h = int(toks[1]), int(toks[2])
    i += 1
    return np.frombuffer(data[i:i + w * h], dtype=np.uint8).reshape(h, w)


def _load_occ():
    pgm = _read_pgm(os.path.join(_house_dir(), 'maps', 'turtlebot3_waffle_pi',
                                 'map.pgm'))
    h, w = pgm.shape
    occupied = pgm < 200                       # 0 = occupied; 254 free; 205 unknown
    # downsample x2 (0.05 -> 0.10); a coarse cell is occupied if any sub-cell is
    h2, w2 = h // 2, w // 2
    occ = occupied[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2).any(axis=(1, 3))
    # full-grid transform: cell (r,c) covers x in [X0+c*RES, +RES),
    # y in [Y_TOP-(r+1)*RES, Y_TOP-r*RES)  (ROS map: row 0 = top = +y)
    X0 = MAP_ORIGIN[0]
    Y_TOP = MAP_ORIGIN[1] + h * MAP_RES
    m = CROP_MARGIN
    cells = np.argwhere(occ)
    r0, c0 = cells.min(0)
    r1, c1 = cells.max(0)
    x_lo, x_hi = X0 + c0 * RES - m, X0 + (c1 + 1) * RES + m
    y_hi, y_lo = Y_TOP - r0 * RES + m, Y_TOP - (r1 + 1) * RES - m
    cc0 = max(0, int((x_lo - X0) / RES))
    cc1 = min(w2, int(np.ceil((x_hi - X0) / RES)))
    cr0 = max(0, int((Y_TOP - y_hi) / RES))
    cr1 = min(h2, int(np.ceil((Y_TOP - y_lo) / RES)))
    occ = occ[cr0:cr1, cc0:cc1]
    meta = dict(res=RES, x0=X0 + cc0 * RES, y1=Y_TOP - cr0 * RES,
                ncols=occ.shape[1], nrows=occ.shape[0])
    return occ, meta


def _xy_to_rc(meta, x, y):
    c = int((x - meta['x0']) / meta['res'])
    r = int((meta['y1'] - y) / meta['res'])
    return r, c


def _box_rect(box):
    (cx, cy), (sx, sy, sz) = box
    return (cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2, 0.0, sz)


def load_house_scene(difficulty='house', seed=1):
    occ, meta = _load_occ()
    shoe = (SHERACK['xy'], SHERACK['size'])
    coffee = (COFFEE['xy'], COFFEE['size'])
    # carve the two target footprints out of the map (they become 3-D boxes)
    for (cx, cy), (sx, sy, _sz) in (shoe, coffee):
        r0, c0 = _xy_to_rc(meta, cx - sx / 2, cy + sy / 2)
        r1, c1 = _xy_to_rc(meta, cx + sx / 2, cy - sy / 2)
        occ[max(0, r0):r1 + 1, max(0, c0):c1 + 1] = False
    boxes = [_box_rect(shoe), _box_rect(coffee)]
    targets = np.array([[SHERACK['xy'][0], SHERACK['xy'][1], 0.55],
                        [COFFEE['xy'][0], COFFEE['xy'][1], 0.55]])
    box = dict(x=(meta['x0'], meta['x0'] + meta['ncols'] * meta['res']),
               y=(meta['y1'] - meta['nrows'] * meta['res'], meta['y1']),
               z=(0.0, 2.5))
    # TCP start: near the robot home (arm base), so phase A is a real whole-house
    # reach from the start to the ShoeRack.
    start = np.array([ARM['base'][0] + 0.7, ARM['base'][1], 0.85])
    return dict(seed=seed, difficulty='house', res=RES,
                start=start, goal=targets[1].copy(),
                obstacles=[], walls=[], boxes=boxes, targets=list(targets),
                occ2d=occ, occ2d_meta=meta, box=box,
                cfg=dict(k_modes=HOUSE_K_MODES, ret_q=HOUSE_RET_Q.tolist(),
                         base_envelope=False),
                route=dict(home=(float(ARM['base'][0]), float(ARM['base'][1])),
                           colocs=[SHELF_COLOC, TABLE_COLOC],
                           targets=targets, t_dwell=HOUSE_T_DWELL))
