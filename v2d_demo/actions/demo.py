"""Using the numbers taken from the human video (the skill files, skill_<task>.json)."""
import numpy as np

from sim.control import min_jerk
from sim.tasks_common import load_skill    # noqa: F401  (re-exported)

TIME_SCALE = 2.0      # the small arm runs the video's phases at half the human's speed


def video_path(s, progress, rise, xy0, xy1, z_ref, k_up, k_down, z0, z1):
    """Robot path from a path shape in the video: s (phase, 0-1), progress (horizontal, 0 at the start, last value
    at the end), rise (height above a reference, video metres). The robot's path runs xy0 -> xy1 in proportion to
    progress; heights are z_ref + k_up * rise (above the reference) or k_down * rise (below), with a smooth
    correction so the path starts at z0 and ends at z1. Returns (s, points k x 3)."""
    pr = np.clip(progress / progress[-1], 0, 1)
    z = z_ref + np.where(rise > 0, k_up * rise, k_down * rise)
    w = min_jerk(s)
    z = z + (z0 - z[0]) * (1 - w) + (z1 - z[-1]) * w
    xy = xy0 + pr[:, None] * (np.asarray(xy1) - xy0)
    return s, np.c_[xy, z]
