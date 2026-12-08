"""3D-printable test objects sized for the home kit, so you know their exact size and colour.

All are upright cylinders or boxes the kit can model, narrow enough for the SO-101 gripper (under 4.5 cm on the
side it closes on works best), 5-7.2 cm tall, and 20-40 g printed in PLA. The open cups have 2.4 mm walls and a
5 mm floor so the jaws can't crush them and they don't tip easily.

    python -m home.printables.make          # writes the STL files to home/printables/stl/

Sizes are in millimetres. Each design has the step-4 command that teaches it.
"""
import numpy as np

PLA_DENSITY = 1.24e-3        # g / mm^3
DESIGNS = {
    'cup_36x50': dict(kind='cup', d=36.0, h=50.0),
    'cup_40x60': dict(kind='cup', d=40.0, h=60.0),
    'cup_42x72': dict(kind='cup', d=42.0, h=72.0),
    'peg_32x60': dict(kind='peg', d=32.0, h=60.0),
    'block_30x40x55': dict(kind='block', w=30.0, l=40.0, h=55.0),
}
CUP_WALL, CUP_FLOOR = 2.4, 5.0          # mm: printed solid (6 perimeters of 0.4 mm)
SHELL, INFILL = 1.2, 0.30               # peg and block: 3 perimeters, 30% infill (for weight)


def _cup(d, h, sections=128):
    import trimesh
    R, t, b = d / 2, CUP_WALL, CUP_FLOOR
    # half profile (radius, z), from the bottom centre round to the floor centre; revolved about z
    prof = [(0, 0), (R - 0.8, 0), (R, 0.8), (R, h - 0.5), (R - 0.5, h), (R - t + 0.4, h), (R - t, h - 0.4),
            (R - t, b + 1.5), (R - t - 1.5, b), (0, b)]
    m = trimesh.creation.revolve(np.array(prof, float), sections=sections)
    if m.volume < 0:
        m.invert()
    return m


def _peg(d, h, c=1.0, sections=128):
    import trimesh
    a = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    ring = lambda r, z: np.c_[r * np.cos(a), r * np.sin(a), np.full(sections, z)]
    R = d / 2
    return trimesh.convex.convex_hull(np.r_[ring(R - c, 0), ring(R, c), ring(R, h - c), ring(R - c, h)])


def _block(w, l, h, c=1.0):
    import trimesh
    P = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z, sz in ((0, 1), (h, -1)):
                x, y = sx * l / 2, sy * w / 2
                P += [(x - sx * c, y, z), (x, y - sy * c, z), (x, y, z + sz * c)]
    return trimesh.convex.convex_hull(np.array(P))


def mesh(name):
    """The design as a trimesh in millimetres, standing on z = 0, centred on the z axis."""
    g = DESIGNS[name]
    if g['kind'] == 'cup':
        return _cup(g['d'], g['h'])
    if g['kind'] == 'peg':
        return _peg(g['d'], g['h'])
    return _block(g['w'], g['l'], g['h'])


def size_m(name):
    """(shape, height, width, length) in metres, as the kit models it."""
    g = DESIGNS[name]
    if g['kind'] == 'block':
        return 'box', g['h'] / 1000, g['w'] / 1000, g['l'] / 1000
    return 'cylinder', g['h'] / 1000, g['d'] / 1000, g['d'] / 1000


def printed_mass_g(name):
    """Estimated PLA mass: cups solid, peg and block a shell plus 30% infill."""
    g, m = DESIGNS[name], mesh(name)
    if g['kind'] == 'cup':
        return m.volume * PLA_DENSITY
    s = SHELL
    if g['kind'] == 'peg':
        inner = np.pi * (g['d'] / 2 - s) ** 2 * (g['h'] - 2 * s)
    else:
        inner = (g['w'] - 2 * s) * (g['l'] - 2 * s) * (g['h'] - 2 * s)
    return ((m.volume - inner) + INFILL * inner) * PLA_DENSITY


def step4_command(name):
    shape, h, w, l = size_m(name)
    if shape == 'box':
        return (f'python -m home.step4_detect --camera 0 --shape box --height-cm {h * 100:g} --width-cm {w * 100:g} '
                f'--length-cm {l * 100:g}')
    return f'python -m home.step4_detect --camera 0 --shape cylinder --height-cm {h * 100:g} --width-cm {w * 100:g}'
