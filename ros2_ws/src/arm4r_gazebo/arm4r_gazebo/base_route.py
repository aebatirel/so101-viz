"""2-D A* base route over the house occupancy + a time/speed profile.

Produces the prescribed base plan `off(t) = p_b(t) - ARM['base']` and `psi(t)`
for the `house` scenario (the base is not optimised). Paths are A* on the
inflated `occ2d`, shortcut by line-of-sight, then time-parameterised to match
the DS reference's phase structure (move / dwell / move / dwell).
"""

import heapq

import numpy as np

from .arm_model import ARM


def inflate(occ, rad_cells):
    o = occ.copy()
    r = int(round(rad_cells))
    for _ in range(r):
        p = np.pad(o, 1, constant_values=True)
        o = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] |
             p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | p[1:-1, 1:-1])
    return o


def _neighbors(r, c):
    return ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1),
            (r - 1, c - 1), (r - 1, c + 1), (r + 1, c - 1), (r + 1, c + 1))


def astar(occ_infl, start, goal):
    h, w = occ_infl.shape
    if occ_infl[start] or occ_infl[goal]:
        return None
    openq = [(0.0, start)]
    came = {}
    g = {start: 0.0}
    while openq:
        _f, cur = heapq.heappop(openq)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for nb in _neighbors(*cur):
            r, c = nb
            if not (0 <= r < h and 0 <= c < w) or occ_infl[r, c]:
                continue
            step = 1.41421356 if (r != cur[0] and c != cur[1]) else 1.0
            ng = g[cur] + step
            if ng < g.get(nb, 1e18):
                g[nb] = ng
                came[nb] = cur
                hr = abs(r - goal[0]); hc = abs(c - goal[1])
                heuristic = (hr + hc) + (1.41421356 - 2) * min(hr, hc)
                heapq.heappush(openq, (ng + heuristic, nb))
    return None


def _los(occ_infl, a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
    rr = np.linspace(a[0], b[0], n).round().astype(int)
    cc = np.linspace(a[1], b[1], n).round().astype(int)
    return not occ_infl[rr, cc].any()


def shortcut(occ_infl, path):
    if path is None or len(path) <= 2:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _los(occ_infl, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def _to_world(meta, rc):
    r, c = rc
    x = meta['x0'] + (c + 0.5) * meta['res']
    y = meta['y1'] - (r + 0.5) * meta['res']
    return np.array([x, y])


def _polyline(occ_infl, meta, p_from, p_to):
    r0, c0 = _xy_to_rc(meta, *p_from)
    r1, c1 = _xy_to_rc(meta, *p_to)
    path = shortcut(occ_infl, astar(occ_infl, (r0, c0), (r1, c1)))
    if path is None:
        return np.array([p_from, p_to], float)
    pts = np.array([_to_world(meta, rc) for rc in path])
    # prepend/append the exact endpoints
    return np.vstack([p_from, pts, p_to])


def _xy_to_rc(meta, x, y):
    c = int((x - meta['x0']) / meta['res'])
    r = int((meta['y1'] - y) / meta['res'])
    return r, c


def _sample_polyline(pts, s):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    if L <= 1e-9:
        return pts[0], 0.0
    t = s * L
    i = int(np.searchsorted(cum, t, side='right') - 1)
    i = max(0, min(i, len(seg) - 1))
    f = (t - cum[i]) / max(seg[i], 1e-9)
    p = pts[i] + f * (pts[i + 1] - pts[i])
    ang = np.arctan2(pts[i + 1, 1] - pts[i, 1], pts[i + 1, 0] - pts[i, 0])
    return p, ang


def _angle_wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# Retracted arm pose held during base transit (comfortably inside limits).
RET_Q = np.array([0.0, -0.80, 1.50, -0.70])


def route_lengths(scene, v=0.35):
    """(t_a, t_b): travel times (s) for home->shelf and shelf->table."""
    meta = scene['occ2d_meta']
    occi = inflate(scene['occ2d'], rad_cells=0.30 / meta['res'])
    r = scene['route']

    def seg_len(a, b):
        p = shortcut(occi, astar(occi, _xy_to_rc(meta, *a), _xy_to_rc(meta, *b)))
        if p is None:
            raise RuntimeError(f'no base route {a} -> {b}')
        pts = np.array([_to_world(meta, rc) for rc in p])
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    return seg_len(r['home'], r['colocs'][0]) / v, seg_len(r['colocs'][0], r['colocs'][1]) / v


def build_arm_reference(scene, phases, tau):
    """Arm (TCP, phi) reference for a prescribed base: retracted during transit,
    reaching the target during each dwell. Base-relative, so always reachable."""
    from .plan_offline import Rz, PHI_GOAL
    from .arm_model import tcp_pos
    off, psi = build_profile(scene, phases, tau)
    t_a, t_dw, t_b, _t_dw2 = phases
    ret_q = np.asarray(scene.get('cfg', {}).get('ret_q', RET_Q), float)
    ret_rel = tcp_pos(ret_q, ARM) - ARM['base']
    tg = [np.asarray(t, float) for t in scene['route']['targets']]

    def sm(u):
        u = np.clip(u, 0.0, 1.0)
        return u * u * (3 - 2 * u)

    x = np.zeros((len(np.atleast_1d(tau)), 3))
    phi = np.full(len(np.atleast_1d(tau)), PHI_GOAL)
    for i, t in enumerate(np.atleast_1d(tau)):
        p_b = ARM['base'] + off[i]
        ret = p_b + Rz(psi[i]) @ ret_rel
        if t <= t_a:
            p = ret
        elif t <= t_a + t_dw:
            w = sm(((t - t_a) / t_dw - 0.5) / 0.4)          # reach in 2nd half
            p = (1 - w) * ret + w * tg[0]
        elif t <= t_a + t_dw + t_b:
            w = sm((t - t_a - t_dw) / t_b / 0.25)           # retract near start
            p = (1 - w) * tg[0] + w * ret
        else:
            w = sm(((t - t_a - t_dw - t_b) / t_dw - 0.5) / 0.4)
            p = (1 - w) * ret + w * tg[1]
        x[i] = p
    return x, phi


def build_profile(scene, phases, tau):
    """Return (off[N,3], psi[N]) for `tau` (N,) given the DS phase durations.

    `phases = (t_a, t_dwell, t_b, t_dwell)` in seconds (tau axis = [0, sum]).
    Route: home -> colocs[0] (dwell, facing targets[0]) -> colocs[1]
    (dwell, facing targets[1]).
    """
    meta = scene['occ2d_meta']
    route = scene['route']
    occ_infl = inflate(scene['occ2d'], rad_cells=0.30 / meta['res'])
    home = np.asarray(route['home'], float)
    c0 = np.asarray(route['colocs'][0], float)
    c1 = np.asarray(route['colocs'][1], float)
    t0 = np.asarray(route['targets'][0][:2], float)
    t1 = np.asarray(route['targets'][1][:2], float)
    poly1 = _polyline(occ_infl, meta, home, c0)
    poly2 = _polyline(occ_infl, meta, c0, c1)

    t_a, t_dw, t_b, _ = phases
    off = np.zeros((len(tau), 3))
    psi = np.zeros(len(tau))
    for i, t in enumerate(np.atleast_1d(tau)):
        if t <= t_a:
            s = t / max(t_a, 1e-9)
            ss = s * s * (3 - 2 * s)
            p, ang = _sample_polyline(poly1, ss)
            face = np.arctan2(t0[1] - p[1], t0[0] - p[0])
            w = np.clip((s - 0.7) / 0.3, 0, 1)      # blend to target-facing
            psi[i] = np.arctan2(np.sin((1 - w) * ang + w * face),
                                np.cos((1 - w) * ang + w * face))
        elif t <= t_a + t_dw:
            p = c0
            psi[i] = np.arctan2(t0[1] - p[1], t0[0] - p[0])
        elif t <= t_a + t_dw + t_b:
            s = (t - t_a - t_dw) / max(t_b, 1e-9)
            ss = s * s * (3 - 2 * s)
            p, ang = _sample_polyline(poly2, ss)
            face = np.arctan2(t1[1] - p[1], t1[0] - p[0])
            w = np.clip((s - 0.7) / 0.3, 0, 1)
            psi[i] = np.arctan2(np.sin((1 - w) * ang + w * face),
                                np.cos((1 - w) * ang + w * face))
        else:
            p = c1
            psi[i] = np.arctan2(t1[1] - p[1], t1[0] - p[0])
        off[i, 0] = p[0] - ARM['base'][0]
        off[i, 1] = p[1] - ARM['base'][1]
    # bound the base yaw rate: the A* heading jumps at corners, so smooth the
    # unwrapped heading over ~1.0 s (finite psid -> the replay can hold the arm).
    if len(tau) > 4:
        dt = float(abs(tau[-1] - tau[0])) / (len(tau) - 1)
        w = max(3, int(round(1.0 / max(dt, 1e-6))))
        if w % 2 == 0:
            w += 1
        if w >= 3 and len(tau) > w:
            ker = np.hanning(w)
            ker /= ker.sum()
            pad = np.pad(np.unwrap(psi), w // 2, mode='edge')
            psi = np.convolve(pad, ker, mode='valid')
    return off, psi
