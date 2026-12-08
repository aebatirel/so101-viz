"""Which geoms touch board B, phase by phase (diagnostic only: reads the simulator's contacts).

Wraps sim.control.Robot.tick to record, every 5 ticks, the contacts between board B and anything else, and B's true
crossing angle against A; prints them between the program's logged phases. The program is unchanged.

    python results/slot_twist/trace_contacts.py 7797 [--from opened]
"""
import argparse

import mujoco
import numpy as np

import sim.control as sc
from programs.harness import _cross_signed, run_trial

STATE = dict(on=False, rows=[], k=0)
_tick = sc.Robot.tick


def tick(self, q_arm_des, jaw_des):
    _tick(self, q_arm_des, jaw_des)
    if not STATE['on']:
        return
    STATE['k'] += 1
    if STATE['k'] % 5:
        return
    m, d = self.m, self.d
    b, a = m.body('board_b').id, m.body('board_a').id
    pairs = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b in (b1, b2):
            other = c.geom2 if b1 == b else c.geom1
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            pairs.add((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or f'geom{other}', round(abs(f[0]), 2)))
    Ra, Rb = d.xmat[a].reshape(3, 3), d.xmat[b].reshape(3, 3)
    STATE['rows'].append((round(d.time, 2), round(_cross_signed(Ra[:2, 0], Rb[:2, 0]), 2),
                          sorted(pairs, key=lambda x: -x[1])[:6]))


sc.Robot.tick = tick

ap = argparse.ArgumentParser()
ap.add_argument('seed', type=int)
ap.add_argument('--from', dest='start', default='opened')
ap.add_argument('--to', default='lifted')
args = ap.parse_args()

import actions.robot as ar                       # noqa: E402
_log = ar.Robot.log


def log(self, ev, **kw):
    _log(self, ev, **kw)
    if ev == args.start:
        STATE['on'] = True
    print(f'--- {ev} t={self.t:.2f} ' + ' '.join(f'{k}={v}' for k, v in self.events[-1].items()
                                                  if k in ('b_cross_deg', 'b_in_hand_deg', 'b_tilt_deg')))
    for row in STATE['rows']:
        print('   ', row)
    STATE['rows'].clear()
    if ev == args.to:
        STATE['on'] = False


ar.Robot.log = log
res = run_trial('slot', args.seed)
print('result:', res['success'], res['failure'], res.get('cross_err_deg'))
