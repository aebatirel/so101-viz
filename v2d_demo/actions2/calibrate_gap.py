"""Jaw-gap calibration (a property of the robot, measured once, like checking the jaw with calipers): close the
gripper with r.grasp on parts of known width standing on the table, and compare the jaw encoder's gap with the width.

The encoder gap is biased: the moving jaw turns as it opens and the pads give a little under the squeeze. From the
task programs' logs (results/library, true sizes from the scene): +5.7 mm on 42-50 mm cups, -1.4 mm on 18-26 mm
knobs, +1.8 mm on 7 mm boards. This script measures the bias over 6-100 mm on boxes (flat faces) and cylinders,
at a few positions, and writes actions2/gap_calibration.json (used by actions2.skills: in-hand position of a part).
Only this calibration reads the simulator's object state; programs use the table it writes.

    MUJOCO_GL=egl PYTHONPATH=. python actions2/calibrate_gap.py
"""
import json
import os

import mujoco
import numpy as np

from actions import Robot, topdown_R, PAD_HALF_H
from sim.pick_place import HOME
from sim.scene import add_cameras, add_ring, base_spec
from sim.tasks_common import start_sim

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTHS_MM = [6, 8, 10, 14, 18, 22, 26, 30, 36, 42, 48, 56, 64, 72, 80, 90]
POSITIONS = [(0.17, -0.06, 0.0), (0.20, 0.02, 0.0), (0.15, -0.12, 0.0)]     # xy, closing azimuth offset


def build(kind, w, xy, h=0.05):
    spec = base_spec(center=(0.17, 0.0, 0.05))
    b = spec.worldbody.add_body(name='part', pos=[xy[0], xy[1], 0])
    b.add_freejoint(name='part')
    if kind == 'box':          # w along x (the closing axis is set along x below), 40 mm along y
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[w / 2, 0.02, h / 2], pos=[0, 0, h / 2],
                   friction=[0.8, 0.005, 0.0001], condim=4)
    else:
        add_ring(b, 'part', w / 2, h, min(0.0025, w / 2 * 0.9), n_seg=28, friction=0.8)
    b.explicitinertial = True              # the base scene takes no inertia from geoms
    b.mass, b.ipos = 0.06, [0, 0, 0.4 * h]
    b.inertia = [0.06 * (w ** 2 + h ** 2) / 12] * 3
    add_cameras(spec, (0.20, -0.30, 0.52), (0.19, -0.03, 0.0), 55.0)
    return spec.compile()


def one(kind, w, xy, h=0.05):
    m = build(kind, w, xy, h)
    d, rb, cam = start_sim(m)
    r = Robot(rb, cam, d, np.random.default_rng(0))
    rb.hold(0.3, jaw=HOME[5])
    c = np.array(xy)
    az = 0.0 if kind == 'box' else np.arctan2(c[1], c[0]) + np.pi / 2
    cv = np.array([np.cos(az), np.sin(az)])
    z = max(0.5 * h, PAD_HALF_H + 0.006)
    at = np.r_[c - cv * (w / 2 + 0.006), z]
    ok1, q = r.reach(at, topdown_R(az), r.seed(at))
    ok2, qp = r.reach(at + [0, 0, h - z + PAD_HALF_H + 0.008], topdown_R(az), q)
    if not (ok1 and ok2):
        return None
    g = r.grasp(qp, at, at + np.r_[cv * 0.006, 0], topdown_R(az), w, w + 0.026, track_max=None)
    held_gap = r.gap()
    pos = d.xpos[m.body('part').id][:2].copy()
    # where the part's centre ended up across the closing axis, from the TCP (true): the in-hand offset
    tcp = r.tcp_measured()
    off = float((pos - tcp[:2]) @ cv)
    return dict(kind=kind, w_mm=w * 1000, gap_mm=round(held_gap * 1000, 2), bias_mm=round((held_gap - w) * 1000, 2),
                centre_from_tcp_mm=round(off * 1000, 2), half_w_mm=w * 500, closed=bool(g.closed))


def summarise(rows):
    """Per width: mean encoder gap and mean in-hand centre over boxes and cylinders and the positions (closed
    grasps only), written to gap_calibration.json for actions2.skills."""
    out = []
    for w in sorted({x['w_mm'] for x in rows}):
        g = [x for x in rows if x['w_mm'] == w and x['closed']]
        if not g:
            continue
        out.append(dict(width_mm=w, gap_mm=round(float(np.mean([x['gap_mm'] for x in g])), 2),
                        centre_from_tcp_mm=round(float(np.mean([x['centre_from_tcp_mm'] for x in g])), 2),
                        box_vs_cyl_gap_mm=round(float(np.mean([x['gap_mm'] for x in g if x['kind'] == 'box'])
                                                      - np.mean([x['gap_mm'] for x in g if x['kind'] == 'cyl'])), 2)))
    json.dump(dict(note='r.grasp with SQUEEZE on boxes and cylinders standing on the table, mid-height grasp; '
                        'see calibrate_gap.py', not_closed_from_width_mm=min([x['w_mm'] for x in rows if not x['closed']]
                                                                         or [None]), table=out),
              open(os.path.join(HERE, 'gap_calibration.json'), 'w'), indent=1)


if __name__ == '__main__':
    rows = []
    for kind in ('box', 'cyl'):
        for wmm in WIDTHS_MM:
            for x, y, _ in POSITIONS:
                o = one(kind, wmm / 1000, (x, y))
                if o:
                    rows.append(o)
                    print(o, flush=True)
    json.dump(rows, open(os.path.join(HERE, 'gap_calibration_raw.json'), 'w'), indent=1)
    summarise(rows)
