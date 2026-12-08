"""Trace the slot program's descent, tick by tick, for chosen seeds (diagnostic only: reads B's true pose).

Wraps Robot.descend_compliant with an identical copy that also records, every 10 ticks: the commanded TCP height
above the final target, the tracking error (measured - commanded TCP, mm), and B's true pitch, lean and height. The
program and its results are unchanged.

    python results/slot_twist/trace_descent.py 7685 7560 7500 > results/slot_twist/trace_descent.txt
"""
import sys

import numpy as np

import actions.robot as ar
from programs.harness import run_trial

TRACE = []


def descend_traced(self, xy, z_from, z_to, T, R, h_fn, admittance=True):
    rb, m, d = self._arm, self._arm.m, self._d
    bid = m.body('board_b').id
    worst, off, held_up = 0.0, np.zeros(2), 0
    n = max(1, int(round(T / rb.ctrl_dt)))
    q = rb.q_des.copy()
    p = np.r_[xy, z_from]
    for i in range(1, n + 1):
        p = np.r_[xy + off, z_to + (z_from - z_to) * h_fn(i / n)]
        q, ep, er = rb.ik(p, R, q)
        rb.tick(q[:5].copy(), rb.q_des[5])
        e = rb.fk(d.qpos[:6].copy())[0] - rb.fk(rb.q_des)[0]
        worst = max(worst, float(np.linalg.norm(e)))
        e_xy = e[:2]
        if admittance and np.linalg.norm(e_xy) > ar.ADMIT_DEADBAND:
            off = off + ar.ADMIT_GAIN * e_xy * (1 - ar.ADMIT_DEADBAND / np.linalg.norm(e_xy))
            if np.linalg.norm(off) > ar.ADMIT_MAX:
                off = off * ar.ADMIT_MAX / np.linalg.norm(off)
        held_up = held_up + 1 if e[2] > ar.JAM_Z else 0
        if i % 10 == 0 or i == n:
            Rb = d.xmat[bid].reshape(3, 3)
            TRACE.append(dict(u=i / n, cmd_above_target_mm=(p[2] - z_to) * 1000, err_mm=e * 1000,
                              pitch=np.degrees(np.arcsin(np.clip(Rb[2, 0], -1, 1))),
                              lean=np.degrees(np.arcsin(np.clip(Rb[2, 1], -1, 1))), b_z_mm=d.xpos[bid][2] * 1000))
        if held_up * rb.ctrl_dt > ar.JAM_T and p[2] > z_to + 0.003:
            return False, p + np.r_[0, 0, e[2]], off, worst
    return True, p, off, worst


ar.Robot.descend_compliant = descend_traced

for seed in map(int, sys.argv[1:]):
    TRACE.clear()
    res = run_trial('slot', seed)
    print(f'\nseed {seed}: {"OK" if res["success"] else res["failure"]}, cross {res.get("cross_err_deg")} deg')
    print('   u   cmd above target mm   err x/y/z mm          |err|   B pitch  lean   B z mm (0 = on the table)')
    last = None
    for t in TRACE:
        row = (f"{t['u']:5.2f}  {t['cmd_above_target_mm']:8.1f}   {t['err_mm'][0]:+6.2f} {t['err_mm'][1]:+6.2f} "
               f"{t['err_mm'][2]:+6.2f}   {np.linalg.norm(t['err_mm']):5.2f}   {t['pitch']:+6.2f} {t['lean']:+6.2f}  "
               f"{t['b_z_mm']:6.2f}")
        if t['u'] > 0.5 or abs(t['pitch']) > 0.5 or np.linalg.norm(t['err_mm']) > 1.5:
            if last is None or int(t['u'] * 50) != last:
                print(row)
                last = int(t['u'] * 50)
