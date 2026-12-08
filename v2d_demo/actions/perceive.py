"""Point-cloud primitives for task programs. Input: the points from Robot.look() (x, y in the robot's frame, z the
height above the table, metres). Nothing here reads simulator state."""
import numpy as np

from sim.tasks_common import clusters, principal_axis       # noqa: F401  (re-exported)
from sim.tasks_common import rim as fit_rim                  # noqa: F401
from sim.tasks_common import top_disc as top_face            # noqa: F401

ARM_BASE_CLEAR = 0.09     # objects whose centre is closer than this to the arm's base axis are the arm itself


def find_open_containers(P, rng, r_range=(0.015, 0.05), max_top=0.12):
    """Open containers (cups, bowls) standing on the table: clusters with a circular rim of radius in r_range
    whose points all lie inside that rim. Returns rim dicts (center, radius, outer, height, n), in cluster order
    (largest first)."""
    out = []
    for cl in clusters(P):
        # not part of the arm (which rises near the base), not taller than max_top
        if np.linalg.norm(cl[:, :2].mean(0)) < ARM_BASE_CLEAR or np.percentile(cl[:, 2], 98) > max_top:
            continue
        c_ = fit_rim(cl, rng, r_range)
        if c_ is not None and np.percentile(np.linalg.norm(cl[:, :2] - c_['center'], axis=1), 95) < c_['outer'] + 0.006:
            out.append(c_)
    return out


def edge_line(xy):
    """A straight thin edge seen from above (a board's top edge, a rim seen edge-on). Returns dict:
    axis (unit, along the edge), normal (unit, across), center (on the edge's mid-line, at the middle of its
    extent), u (sorted positions of the points along the axis, from the mid-line point before centring),
    extent (2nd-98th percentile along the axis), width (5th-95th percentile across, from the first centroid)."""
    a, c, (u0, u1), (v0, v1) = principal_axis(xy)
    n = np.array([-a[1], a[0]])
    v = (xy - c) @ n
    c = c + n * (np.percentile(v, 5) + np.percentile(v, 95)) / 2     # the edge's mid-line (not the seen face)
    u = np.sort((xy - c) @ a)
    mid = (u0 + u1) / 2
    return dict(axis=a, normal=n, line_point=c, center=c + a * mid, u=u, mid=mid, extent=(u0, u1), width=(v0, v1),
                length=float(u1 - u0))


def largest_gap(u):
    """The widest gap between consecutive sorted positions u: (index k, gap width, gap middle)."""
    gaps = np.diff(u)
    k = int(np.argmax(gaps))
    return k, float(gaps[k]), (u[k] + u[k + 1]) / 2
