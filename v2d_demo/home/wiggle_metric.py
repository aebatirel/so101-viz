"""The arm's wiggle in one number: how much the gripper (TCP, from the joint angles) shakes around its own smooth
path while the arm moves. High-pass = position minus a 1 s Savitzky-Golay fit (keeps about 2-15 Hz at 30 Hz).
Checked against a side-view phone video of run 224859: the TCP height from the encoders matches the gripper height
tracked in the video (correlation 0.83 during the carry; 0.34 vs 0.39 mm standard deviation)."""
import numpy as np
from scipy.signal import savgol_filter

from home.rig import Kin

_KIN = None


def tcp_mm(Q):
    global _KIN
    if _KIN is None:
        _KIN = Kin()
    return np.array([_KIN.tcp(q)[0] for q in Q]) * 1000


def wiggle(t, Q, t_plan, Q_plan, min_speed_mm_s=5.0, win=31):
    """Q: joint angles (k x 6) at times t, resampled to 30 Hz. Returns (std of the high-pass TCP position, mm, over
    the samples where the planned TCP moves faster than min_speed; the high-pass signal; the mask)."""
    tg = np.arange(t[0], t[-1], 1 / 30)
    Qg = np.stack([np.interp(tg, t, Q[:, j]) for j in range(6)], 1)
    P = tcp_mm(Qg)
    hp = P - savgol_filter(P, win, 2, axis=0)
    Pp = tcp_mm(np.stack([np.interp(tg, t_plan, Q_plan[:, j]) for j in range(6)], 1))
    v = np.linalg.norm(np.gradient(Pp, tg, axis=0), axis=1)
    k = v > min_speed_mm_s
    k[:win] = k[-win:] = False
    return float(np.sqrt((hp[k] ** 2).sum(1).mean())), hp, k
