"""Robot2: the robot of actions/API.md with forgiving inputs and clear errors, for v2 task programs.

It wraps any robot with the v1 API (the simulator's Robot, or the harness's PublicRobot proxy) and only uses that
API, so it adds no access. Valid calls behave exactly as in v1. What changes:
- r.log / r.report never raise on their values: `t=` and `ev=` are kept as `t_prog` / `ev_prog`, positional
  values go to `args`, and anything that is not plain data (arrays, numpy numbers, dataclasses, nested lists) is
  converted for the log.
- Points must be 3 numbers (x, y, z). A 2-number point, NaN or a wrong shape raises ValueError with a message that
  says what was wrong, at the call that received it (not deep inside the kinematics).
- An orientation may be a 3x3 matrix or a number (taken as topdown_R(az)).
- r.follow accepts a constant orientation (a matrix or a number) as well as a function.
- Durations: hold(T <= 0) does nothing; moves take at least 0.05 s.
"""
import dataclasses

import numpy as np

from actions import topdown_R

MIN_T = 0.05


def _plain(v, depth=0):
    """JSON-safe copy of a logged value (arrays rounded to 0.1 mm as in v1)."""
    if depth > 6:
        return str(v)
    if isinstance(v, np.ndarray):
        return v.round(4).tolist() if v.dtype.kind in 'fiub' else v.tolist()
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else str(f)
    if v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, dict):
        return {str(k): _plain(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_plain(x, depth + 1) for x in v]
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: _plain(getattr(v, f.name), depth + 1) for f in dataclasses.fields(v)}
    return str(v)


def _loggable(v):
    """Arrays and numbers as they are (the log rounds them, the harness may compare them); anything else plain."""
    if isinstance(v, (np.ndarray, np.generic, int, float, str, bool)) or v is None:
        return v
    return _plain(v)


def point(p, name='p'):
    """p as a float array of 3 numbers, or ValueError saying what is wrong."""
    try:
        a = np.asarray(p, dtype=float).ravel()
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a 3-D point (x, y, z) in metres; got {p!r}') from None
    if a.size == 2:
        raise ValueError(f'{name} must be a 3-D point (x, y, z); got 2 numbers {a.round(4).tolist()}: add a height '
                         f'(e.g. np.r_[xy, z])')
    if a.size != 3:
        raise ValueError(f'{name} must be a 3-D point (x, y, z); got shape {np.shape(p)}')
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} has NaN or inf: {a.tolist()}')
    return a


def orientation(R, name='R'):
    """R as a 3x3 rotation matrix; a number is taken as topdown_R(az)."""
    if np.ndim(R) == 0:
        try:
            return topdown_R(float(R))
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be a 3x3 rotation matrix or an azimuth (rad); got {R!r}') from None
    a = np.asarray(R, dtype=float)
    if a.shape != (3, 3):
        raise ValueError(f'{name} must be a 3x3 rotation matrix (e.g. topdown_R(az)); got shape {a.shape}')
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} has NaN or inf')
    return a


def duration(T, name='T'):
    try:
        T = float(T)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a duration in seconds; got {T!r}') from None
    if not np.isfinite(T):
        raise ValueError(f'{name} is {T}')
    return max(MIN_T, T)


def joints(q, name='q'):
    a = np.asarray(q, dtype=float).ravel()
    if a.size not in (5, 6) or not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be a joint vector (5 arm joints, optionally + jaw); got {np.shape(q)}')
    return a


class Robot2:
    """See the module docstring. Every name of the v1 API is available; the ones below add input checks."""

    def __init__(self, r):
        self._r = r

    def __getattr__(self, name):
        return getattr(self._r, name)

    # ------------------------------------------------------------------ reporting
    def log(self, ev, *args, **kw):
        out = {}
        for k, v in kw.items():
            out[k + '_prog' if k in ('t', 'ev') else k] = _loggable(v)
        if args:
            out['args'] = _plain(list(args))
        self._r.log(str(ev), **out)

    def report(self, **kw):
        self._r.report(**{k: _plain(v) for k, v in kw.items()})

    def checkpoint(self, name, **kw):
        kw = {k: (np.asarray(v, float)[:2] if k == 'target' and np.size(v) >= 2 else v) for k, v in kw.items()}
        self._r.checkpoint(str(name), **kw)

    # ------------------------------------------------------------------ kinematics
    def ik(self, p, R, q0, iters=80, w_rot=0.25):
        return self._r.ik(point(p), orientation(R), joints(q0, 'q0'), iters=iters, w_rot=w_rot)

    def reach(self, p, R, q0=None, loose=False):
        p = point(p)
        return self._r.reach(p, orientation(R), self._r.seed(p) if q0 is None else joints(q0, 'q0'), loose=loose)

    def seed(self, p):
        return self._r.seed(point(p))

    # ------------------------------------------------------------------ motion
    def hold(self, T, jaw=None):
        T = float(T)
        if T > 0:
            self._r.hold(T, jaw)

    def move_joints(self, q, T, jaw=None):
        self._r.move_joints(joints(q), duration(T), jaw)

    def move_line(self, p, R, T, jaw_fn=None, w_rot=0.25):
        return self._r.move_line(point(p), orientation(R), duration(T), jaw_fn, w_rot=w_rot)

    def follow(self, p_fn, R_fn, T, jaw_fn=None, max_pos_err=0.004, w_rot=0.25):
        if not callable(p_fn):
            raise ValueError('p_fn must be a function of u in [0, 1] returning a point (x, y, z); for a fixed point '
                             'use r.move_line')
        Rc = None if callable(R_fn) else orientation(R_fn, 'R_fn')
        pf = lambda u: point(p_fn(u), 'p_fn(u)')
        Rf = (lambda u: Rc) if Rc is not None else (lambda u: orientation(R_fn(u), 'R_fn(u)'))
        return self._r.follow(pf, Rf, duration(T), jaw_fn, max_pos_err=max_pos_err, w_rot=w_rot)

    def follow_points(self, s, X, T, R, w_rot=0.08):
        s = np.asarray(s, float).ravel()
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != 3:
            raise ValueError(f'X must be k x 3 points; got shape {X.shape}')
        if len(s) != len(X):
            raise ValueError(f's has {len(s)} phases but X has {len(X)} points')
        return self._r.follow_points(s, X, duration(T), orientation(R), w_rot=w_rot)

    def lift(self, dz, R, T, w_rot=0.25):
        return self._r.lift(float(dz), orientation(R), duration(T), w_rot=w_rot)

    def open(self, gap, T=0.3):
        self._r.open(float(gap), duration(T))

    def release(self, R, gap_open, up=0.03, to=None, T_up=0.8):
        self._r.release(orientation(R), float(gap_open), up=up, to=None if to is None else point(to, 'to'),
                        T_up=duration(T_up))

    def relax(self, R, effort=None, T=0.3):
        self._r.relax(orientation(R), effort=effort, T=duration(T))

    def grasp(self, q_pre, at, closed_at, R, width, gap_open, **kw):
        return self._r.grasp(joints(q_pre, 'q_pre'), point(at, 'at'), point(closed_at, 'closed_at'), orientation(R),
                             float(width), float(gap_open), **kw)

    def descend_compliant(self, xy, z_from, z_to, T, R, h_fn, admittance=True, push_max=None):
        xy = np.asarray(xy, float).ravel()[:2]
        return self._r.descend_compliant(xy, float(z_from), float(z_to), duration(T), orientation(R), h_fn,
                                         admittance, push_max)

    def insert(self, xy, z_from, z_to, T, R, h_fn, search_axis, **kw):
        xy = np.asarray(xy, float).ravel()[:2]
        ax = np.asarray(search_axis, float).ravel()[:2]
        return self._r.insert(xy, float(z_from), float(z_to), duration(T), orientation(R), h_fn,
                              ax / max(np.linalg.norm(ax), 1e-9), **kw)
