"""Generic object finders for v2 task programs, on the points from r.look() (x, y in the robot's frame, z = height
above the table, metres). They generalise the detections of the v1 reference programs (lid: a knob on a plate;
slot: thin upright boards with a gap in the top edge) so that a program only adds its task's own checks. Nothing
here reads simulator state."""
import numpy as np

from actions import clusters, edge_line, largest_gap, principal_axis, top_face

ARM_BASE_CLEAR = 0.09     # objects whose centre is closer than this to the arm's base axis are the arm itself


def objects(P, cell=0.004, min_pts=80, max_top=0.2):
    """Every object on the table, largest first: dict center (xy, median), top (height of its highest 3 %),
    axis (unit xy, direction of largest spread), length and width (spread along / across the axis, 2nd-98th
    percentile), n (points) and P (its points). Skips the arm (centre within 9 cm of the base axis) and anything
    taller than max_top."""
    out = []
    for cl in clusters(P, cell=cell, min_pts=min_pts):
        c = np.median(cl[:, :2], axis=0)
        top = float(np.percentile(cl[:, 2], 97))
        if np.linalg.norm(c) < ARM_BASE_CLEAR or top > max_top:
            continue
        a, _, (u0, u1), (v0, v1) = principal_axis(cl[:, :2])
        out.append(dict(center=c, top=top, axis=a, length=float(u1 - u0), width=float(v1 - v0), n=int(len(cl)),
                        P=cl))
    return out


def nearest(objs, xy, max_dist=None):
    """The object (dict with 'center') nearest to xy, or None (also if it is further than max_dist)."""
    if not objs:
        return None
    d = [np.linalg.norm(np.asarray(o['center'])[:2] - np.asarray(xy)[:2]) for o in objs]
    k = int(np.argmin(d))
    return objs[k] if max_dist is None or d[k] <= max_dist else None


def top_feature(P, band=0.004, min_rise=0.006, r_range=(0.004, 0.03), min_rest=100):
    """A small part standing on top of a larger one (a knob on a lid, a handle on a box), seen from above.
    P: one object's points. Returns dict center (xy of the top part), radius (its radius, 92nd percentile of the
    top face's points), top (its height), base_top (height of the larger part's top face around it), base_radius
    (97th percentile distance of that face from the center), rise (top - base_top); or None if the top part is not
    min_rise above the rest or its radius is outside r_range."""
    F, kc, ktop = top_face(P, band=band)
    kr = float(np.percentile(np.linalg.norm(F[:, :2] - kc, axis=1), 92))
    rest = P[np.linalg.norm(P[:, :2] - kc, axis=1) > kr + 0.008]
    if len(rest) < min_rest or not r_range[0] < kr < r_range[1]:
        return None
    top = np.percentile(rest[:, 2], 97)
    base_top = float(np.median(rest[rest[:, 2] > top - 0.005, 2]))
    face = rest[np.abs(rest[:, 2] - base_top) < 0.004]
    base_r = float(np.percentile(np.linalg.norm(face[:, :2] - kc, axis=1), 97))
    if ktop - base_top < min_rise:
        return None
    return dict(center=np.asarray(kc), radius=kr, top=float(ktop), base_top=base_top, base_radius=base_r,
                rise=float(ktop - base_top), n=int(len(P)))


def find_boards(P, z_max=0.075, top_range=(0.025, 0.07), length_range=(0.04, 0.12), thick_max=0.012,
                slot_min=0.004, slot_near_mid=0.015):
    """Thin boards standing on an edge, seen from above as a thin straight top edge. Returns, largest first,
    dicts: axis (unit xy along the top edge), normal (across it), center (xy, middle of the edge), top (height),
    length, gap (widest gap in the top edge, m), gap_at (xy of that gap's middle), slot (gap_at if the gap is wider
    than slot_min and within slot_near_mid of the middle, else None), n. Points above z_max are dropped first (the
    arm above the boards)."""
    out = []
    P = P[P[:, 2] < z_max]
    for cl in clusters(P, cell=0.003, min_pts=60):
        top = float(np.percentile(cl[:, 2], 98))
        if not top_range[0] < top < top_range[1]:
            continue
        band = cl[cl[:, 2] > top - 0.0025]
        if len(band) < 30:
            continue
        e = edge_line(band[:, :2])
        (u0, u1), (v0, v1) = e['extent'], e['width']
        if not length_range[0] < u1 - u0 < length_range[1] or v1 - v0 > thick_max:
            continue
        _, gap, mid_gap = largest_gap(e['u'])
        gap_at = e['line_point'] + e['axis'] * mid_gap
        slot = gap_at if gap > slot_min and abs(mid_gap - e['mid']) < slot_near_mid else None
        out.append(dict(axis=e['axis'], normal=e['normal'], center=e['center'], top=top, length=e['length'],
                        gap=gap, gap_at=gap_at, slot=slot, n=len(cl)))
    return sorted(out, key=lambda b: -b['n'])
