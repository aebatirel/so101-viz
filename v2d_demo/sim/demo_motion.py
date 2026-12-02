"""Objective 4: a motion model learned from the one human demonstration, used to carry the cup.

What is learned, from the video only (`demo_ep11.json`, the cup's path from the lift to the set-down):
  - the shape of the path, as three profiles over the phase s in [0, 1] (time-uniform):
      a(s): progress towards the container, as a fraction of the start-to-container distance
      l(s): sideways deviation, as a fraction of that distance
      z(s): height of the cup above its start, in metres
  - the timing: the phase is uniform in the human's time, so fast and slow parts keep their ratio.
  Each profile is fitted by ridge regression on Gaussian basis functions of s, as in dynamic movement primitives
  (Ijspeert et al., Neural Computation 2013). The fit also smooths the jitter of the video tracks.

How it generalises to a new cup, start and container:
  - the horizontal profiles follow a route from the start to the container: the straight line, or, when the scene
    has obstacles the human did not face (the robot's own base), the route from Roman Klis's planner. Progress a(s)
    is measured along the route and the sideways drift l(s) across it, both scaled by the route length. The robot
    leaves out the drift by default (lateral=False): the human's 2 cm drift is incidental, and added to a route that
    already passes close to the robot's base it pushes the cup into the base;
  - heights are measured from the container rim: below the rim they scale with the rim height; above the rim
    they scale with the cup height (so the cup clears the rim by the same fraction of its height as in the video);
  - the start and end are pinned to the new start and goal (the DMP goal property).

How the robot runs it: as a dynamical system, the phase advances with time but waits when the cup falls behind
(phase stopping), and the velocity pulls the cup back onto the learned path:
      v = dp/ds * ds/dt + K (p(s) - x)
  then the same control-barrier term as Roman Klis's planner (plan_offline.plan_reference, alpha = 5) removes any
  velocity component that would bring the cup's footprint into an obstacle (basket walls, robot base).
  The time is scaled so that the cup never moves faster than v_max (the arm's tracking limit).

Baseline `copy`: the human's path in metres, placed at the cup and turned towards the container, with no
generalisation (same speed cap and barrier).
"""
import numpy as np

BASIS_N, RIDGE = 25, 1e-4


def _basis(s, n=BASIS_N):
    c = np.linspace(0, 1, n)
    w = 1.0 / (n - 1)
    s = np.atleast_1d(s)[:, None]
    g = np.exp(-0.5 * ((s - c) / w) ** 2)
    dg = -g * (s - c) / w ** 2
    return np.c_[np.ones(len(s)), s[:, 0], g], np.c_[np.zeros(len(s)), np.ones(len(s)), dg]


class DemoMotion:
    def __init__(self, demo):
        P, H = demo['path_task_frame_over_H'], demo['cup_height_m']
        fps = demo['fps']
        cup = np.array(P['cup']) * H                            # metres, relative to the cup's start
        cont = np.array(P['container']) * H                     # container at rest, same frame
        i0, i1 = demo['events_frame']['grasp'] - 1, demo['events_frame']['set_down']   # from the cup at rest
        rest = cup[max(0, i0 - 4):i0 + 1].mean(0)
        seg = cup[i0:i1 + 1] - rest
        d = (cont - rest)[:2]
        self.L = float(np.linalg.norm(d))                       # start-to-container distance in the video
        e = d / self.L
        n = np.array([-e[1], e[0]])
        self.T = (i1 - i0) / fps                                # duration of lift -> set-down in the video
        self.H, self.rim = H, demo['container_height_m']
        s = np.linspace(0, 1, len(seg))
        prof = np.c_[seg[:, :2] @ e / self.L, seg[:, :2] @ n / self.L, seg[:, 2]]
        Phi, _ = _basis(s)
        A = Phi.T @ Phi + RIDGE * np.eye(Phi.shape[1])
        self.W = np.linalg.solve(A, Phi.T @ prof)              # the learned weights (basis x 3 profiles)
        res = Phi @ self.W - prof
        self.fit_rms_mm = (np.sqrt((res ** 2).mean(0)) * [self.L * 1e3, self.L * 1e3, 1e3]).round(1).tolist()
        self.demo_profile = (s, prof)

    def profile(self, s):
        Phi, dPhi = _basis(np.clip(s, 0, 1))
        return Phi @ self.W, dPhi @ self.W                    # (a, l, z) and d/ds

    # ------------------------------------------------------------------------------------------------------
    def mapped(self, s, start, goal, rim, H, mode, route=None, lateral=True):
        """Path p(s) of the cup bottom for a new start, goal, rim height and cup height, on a grid of phases s.
        route: optional polyline (k x 2) from the start to the goal; default the straight line."""
        s = np.atleast_1d(np.asarray(s, float))
        pr, _ = self.profile(s)
        a, l, zh = pr.T
        if mode == 'copy':                                   # the human's path in metres, no generalisation
            d = (goal - start)[:2]
            e = d / np.linalg.norm(d)
            n = np.array([-e[1], e[0]])
            xy = start[:2] + self.L * (a[:, None] * e + l[:, None] * n)
            return np.c_[xy, start[2] + zh]
        route = np.array([start[:2], goal[:2]]) if route is None else np.asarray(route, float)
        if not lateral:
            pr = pr * [1, 0, 1]
        p = self._along_route(pr, start, rim, H, route)
        e0, e1 = self._along_route(self.profile(np.array([0.0, 1.0]))[0] * [1, lateral, 1], start, rim, H, route)
        w = np.clip(s, 0, 1)[:, None]                        # pin the ends to the new start and goal
        return p + (1 - w) * (start - e0) + w * (goal - e1)

    def _along_route(self, pr, start, rim, H, route):
        a, l, zh = pr.T
        seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
        cum = np.r_[0, np.cumsum(seg)]
        Lr = cum[-1]
        u = a * Lr                                           # distance along the route
        xy = np.c_[np.interp(u, cum, route[:, 0]), np.interp(u, cum, route[:, 1])]
        tang = np.gradient(route, cum, axis=0) if len(route) > 2 else np.repeat(np.diff(route, axis=0), 2, 0)
        tang = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        t_u = np.c_[np.interp(u, cum, tang[:, 0]), np.interp(u, cum, tang[:, 1])]
        t_u /= np.maximum(np.linalg.norm(t_u, axis=1, keepdims=True), 1e-9)
        xy = xy + (u - np.clip(u, 0, Lr))[:, None] * t_u     # beyond the ends: continue along the end tangent
        xy = xy + (l * Lr)[:, None] * np.c_[-t_u[:, 1], t_u[:, 0]]
        z = np.where(zh <= self.rim, zh * rim / self.rim, rim + (zh - self.rim) * H / self.H)
        return np.c_[xy, start[2] + z]

    # ------------------------------------------------------------------------------------------------------
    def plan(self, start, goal, rim, H, boxes, mode='learned', v_max=0.2, dt=0.01, K=5.0, alpha=5.0,
             stop_gain=2.0, route=None, lateral=True):
        """Roll out the dynamical system from `start`. boxes: obstacles for the cup's bottom point, each a box
        (x0, y0, z0, x1, y1, z1) already grown by the cup's footprint, or a signed-distance function.
        Returns positions every dt and the phase at each step."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        sg = np.linspace(0, 1, 2001)
        p_g = self.mapped(sg, start, goal, rim, H, mode, route, lateral)
        dp_g = np.gradient(p_g, sg, axis=0)
        speed = np.linalg.norm(dp_g, axis=1) / self.T          # speed at the human's timing
        T = self.T * max(1.0, speed.max() / v_max)             # slow down uniformly to the arm's limit
        end = p_g[-1]
        sdfs = [b if callable(b) else (lambda x, b=b: _box_sdf(x, b)) for b in boxes]
        B = lambda x: min(f(x) for f in sdfs) if sdfs else 1.0
        x, s, xs, ss, n_cbf = start.copy(), 0.0, [start.copy()], [0.0], 0
        for k in range(int(4 * T / dt) + 400):
            p = np.array([np.interp(s, sg, p_g[:, k]) for k in range(3)])
            dp = np.array([np.interp(s, sg, dp_g[:, k]) for k in range(3)])
            err = np.linalg.norm(p - x)
            # the phase slows down when the cup falls behind (never below 30 % speed, so the target keeps moving
            # and cannot park inside an obstacle)
            sdot = (1.0 / T) * max(0.3, 1.0 / (1.0 + stop_gain * err / 0.01)) if s < 1 else 0.0
            v = dp * sdot + K * (p - x)
            # Roman's control-barrier term (plan_offline.plan_reference), applied to each obstacle:
            # keep d/dt B_i >= -alpha B_i
            near = [(f(x), f) for f in sdfs]
            near = [(b, f) for b, f in near if b < 0.05]
            hit = False
            for _ in range(3):
                for b, f in near:
                    gB = np.array([(f(x + 1e-3 * u) - f(x - 1e-3 * u)) / 2e-3 for u in np.eye(3)])
                    if np.linalg.norm(gB) > 1e-6:
                        viol = -(gB @ v + alpha * b)
                        if viol > 0:
                            v = v + viol / (gB @ gB) * gB
                            hit = True
            n_cbf += hit
            x = x + dt * v
            s = min(1.0, s + dt * sdot)
            xs.append(x.copy())
            ss.append(s)
            if s >= 1.0 and (np.linalg.norm(x - end) < 0.001 or (k > 150 and np.linalg.norm(x - xs[-150]) < 0.001)):
                break                                   # arrived, or stopped by an obstacle
        X = np.array(xs)
        iz = int(np.argmax(X[:, 2]))
        zpk, zend = X[iz, 2], X[-1, 2]
        i_check = int(np.argmax(X[:, 2] >= 0.8 * zpk))
        after = np.where(X[iz:, 2] <= zend + 0.75 * (zpk - zend))[0]
        i_lower = iz + int(after[0]) if len(after) else len(X) - 1
        i_lower = max(i_lower, i_check + 1)
        clear = min(B(xx) for xx in X[::5]) if boxes else None
        return dict(x=X, s=np.array(ss), T=T, i_check=i_check, i_lower=i_lower, i_peak=iz, mode=mode,
                    cbf_steps=n_cbf, min_clearance=clear, end=X[-1])


def _box_sdf(p, b):
    lo, hi = np.asarray(b[:3]), np.asarray(b[3:])
    q = np.maximum(lo - p, p - hi)
    return float(np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0.0))


def path_features(X, start, goal, dt=0.01):
    """Shape features of a cup path, for comparing the robot's motion with the demonstration's."""
    d = (goal - start)[:2]
    L = np.linalg.norm(d)
    e, n = d / L, np.array([-d[1], d[0]]) / L
    rel = X[:, :2] - start[:2]
    a, l = rel @ e / L, rel @ n / L
    z = X[:, 2] - start[2]
    ip = int(np.argmax(z))
    return dict(peak_z_m=round(float(z[ip]), 4), progress_at_peak=round(float(a[ip]), 3),
                max_side_frac=round(float(l[np.argmax(np.abs(l))]), 3),
                time_to_peak_frac=round(ip / max(len(X) - 1, 1), 3), duration_s=round((len(X) - 1) * dt, 2))


def demo_features(dm):
    s, prof = dm.demo_profile
    a, l, z = prof.T
    ip = int(np.argmax(z))
    return dict(peak_z_m=round(float(z[ip]), 4), progress_at_peak=round(float(a[ip]), 3),
                max_side_frac=round(float(l[np.argmax(np.abs(l))]), 3), time_to_peak_frac=round(float(s[ip]), 3),
                duration_s=round(dm.T, 2))
