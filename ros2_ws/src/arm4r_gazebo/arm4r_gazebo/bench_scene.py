"""Moving AI Lab room-map benchmark scenes: shelf -> table reach tasks.

Reuses the existing scene dict shape (``seed/difficulty/start/goal/obstacles``)
and adds:

* ``walls``  : axis-aligned wall rectangles ``(x0, y0, x1, y1)`` in world XY,
  extruded full height; derived from a Moving AI ``.map`` crop plus a closed
  boundary. Kept separate from the sphere ``obstacles``.
* ``targets``: the two ordered TCP reach targets ``[shelf, table]`` (world xyz).
* ``box``    : the per-scene SDF/plot bounds.
* ``cfg``    : per-scene base-envelope overrides (so ``easy/medium/hard`` keep
  their current constants).
* ``map``    : provenance (benchmark name, cell size, crop).

Scene layout (world metres): a 2-room crop of ``8room_000`` at ``CELL`` m/cell;
room A holds the robot start, room B holds the table; the rooms are joined by a
1-cell doorway in the dividing wall, so the base must navigate through it.
Coordinates: map origin is top-left, so world ``y`` is flipped.
"""

import os

import numpy as np

from .arm_model import ARM

_HERE = os.path.dirname(__file__)

# --- map -> world mapping -------------------------------------------------
CELL = 0.60                     # m per map cell (doorway = 1 cell = 0.6 m)
CROP = dict(c0=0, r0=0, w=17, h=9)
X_EDGE, Y_EDGE = -3.3, 1.95     # world position of the crop's top-left corner

# chosen reach targets (map cell -> world centre), at shelf / table heights
SHELF_CELL, SHELF_Z = (4, 1), 0.95
TABLE_CELL, TABLE_Z = (12, 5), 0.50

# base-envelope overrides for the shelf family (easy/medium/hard keep defaults)
BASE_CFG = dict(off_max=6.0, yaw_max=np.radians(60.0),
                a_bound_base_t=2.0, a_bound_base_yaw=np.radians(40.0),
                g_inf_base_t=0.60, g_inf_base_yaw=np.radians(20.0))


def _map_path(name='8room_000'):
    return os.path.join(_HERE, 'bench_maps', f'{name}.map')


def _parse_map(path):
    with open(path) as f:
        lines = f.read().splitlines()
    if not lines[0].startswith('type'):
        raise ValueError(f'not a Moving AI map: {path}')
    h = int(lines[1].split()[1])
    w = int(lines[2].split()[1])
    if lines[3].strip() != 'map':
        raise ValueError('missing "map" header line')
    grid = lines[4:4 + h]
    occ = np.array([[ch not in '.G' for ch in row] for row in grid], dtype=bool)
    return occ


def _cell_center(c, r):
    return X_EDGE + (c + 0.5) * CELL, Y_EDGE - (r + 0.5) * CELL


def _widen_doorways(sub):
    """Widen 1-cell doorways to 3 cells so the base footprint (a 0.30 m box with
    ~0.22 m clearance) can pass. Leaves rooms and wall thickness otherwise."""
    h, w = sub.shape
    out = sub.copy()
    for j in range(h):
        for i in range(w):
            if sub[j, i]:
                continue
            if 0 < i < w - 1 and sub[j, i - 1] and sub[j, i + 1]:
                for jj in (j - 1, j + 1):
                    if 0 <= jj < h and sub[jj, i]:
                        out[jj, i] = False
            if 0 < j < h - 1 and sub[j - 1, i] and sub[j + 1, i]:
                for ii in (i - 1, i + 1):
                    if 0 <= ii < w and sub[j, ii]:
                        out[j, ii] = False
    return out


def _walls(occ):
    """Merge the crop's obstacle cells into rectangles and close the boundary."""
    c0, r0, w, h = CROP['c0'], CROP['r0'], CROP['w'], CROP['h']
    sub = _widen_doorways(occ[r0:r0 + h, c0:c0 + w])
    rects = []
    for j in range(h):
        i = 0
        while i < w:
            if not sub[j, i]:
                i += 1
                continue
            k = i
            while k + 1 < w and sub[j, k + 1]:
                k += 1
            rects.append((X_EDGE + i * CELL, Y_EDGE - (j + 1) * CELL,
                          X_EDGE + (k + 1) * CELL, Y_EDGE - j * CELL))
            i = k + 1
    # thin solid frame so the crop boundary (including its doorways) is closed
    xlo, xhi = X_EDGE, X_EDGE + w * CELL
    yhi, ylo = Y_EDGE, Y_EDGE - h * CELL
    t = CELL
    rects += [(xlo - t, ylo - t, xhi + t, ylo),
              (xlo - t, yhi, xhi + t, yhi + t),
              (xlo - t, ylo - t, xlo, yhi + t),
              (xhi, ylo - t, xhi + t, yhi + t)]
    return rects


def load_bench_scene(difficulty, seed):
    from .plan_offline import START
    occ = _parse_map(_map_path())
    walls = _walls(occ)
    shelf = np.array([*_cell_center(*SHELF_CELL), SHELF_Z])
    table = np.array([*_cell_center(*TABLE_CELL), TABLE_Z])
    spheres = {
        'shelf_easy': [],
        'shelf_medium': [((1.0, -1.15, 0.35), 0.18)],
        'shelf_hard': [((0.8, -0.20, 0.35), 0.16),
                       ((3.0, -1.00, 0.35), 0.16)],
    }[difficulty]
    xlo = min(r[0] for r in walls) - 0.20
    xhi = max(r[2] for r in walls) + 0.20
    ylo = min(r[1] for r in walls) - 0.20
    yhi = max(r[3] for r in walls) + 0.20
    box = dict(x=(xlo, xhi), y=(ylo, yhi), z=(-0.2, 1.6))
    return dict(seed=seed, difficulty=difficulty, start=START.copy(),
                goal=table.copy(), obstacles=spheres, walls=walls,
                targets=[shelf, table], box=box, cfg=dict(BASE_CFG),
                map=dict(name='8room_000', cell=CELL, crop=dict(CROP)))
