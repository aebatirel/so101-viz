"""Watching what happens: step records and sensor checks for v2 task programs, so that a program can notice its own
failures (and retry), and so that whoever improves it (a person or an LLM) sees where a run went wrong.

Everything here uses the robot's own sensors: the camera (r.look), the joint encoders and the jaw encoder. Nothing
reads the simulator, so the same checks work on the real arm.

    with step(r, 'grasp the knob') as s:        # logs the step's start, end, duration and the sensors at its end;
        held, why = pick(r, find)               # an exception inside is logged with the step's name
        if held is None:
            return s.fail(why)                  # the step's failure label, logged, and returned by the program

    ok = check_holding(r, held)['ok']           # still in the jaw? (the jaw closes further if the part slips out)
    before = objects(r.look()[1])
    ...
    diff = compare(before, objects(r.look()[1]))     # what moved, what is gone, what is new
    placed = check_placed(objects(r.look()[1]), target_xy, top=0.05)   # is a part there, at that height?

summary(events) turns a run's logged events into a short trace (used by the LLM test's feedback).
"""
import numpy as np

from actions import SQUEEZE

GRASP_MARGIN = 0.0015      # as r.grasp: the jaw stopped this far short of its target = it closed on the part


def sensors(r):
    """The robot's state from its own sensors: time, measured TCP, tracking error (mm), jaw gap (mm)."""
    return dict(t=round(float(r.t), 2), tcp=np.round(r.tcp_measured(), 4),
                track_mm=round(r.tracking_error() * 1000, 1), gap_mm=round(r.gap() * 1000, 1))


class step:
    """A named phase of a task program, as a context manager. Logs ('step', name=..., phase='begin'), then at the
    end ('step', phase='end', dt=..., failed=label or None, the notes, and sensors(r)); if the block raises, logs
    phase='error' with the exception and re-raises it (the harness still reports the crash). s.note(**values) adds
    values to the end record; s.fail(label, **values) records a failure label and returns it."""

    def __init__(self, r, name, **info):
        self.r, self.name, self.info = r, str(name), info
        self.notes, self.failure, self.t0 = {}, None, None

    def __enter__(self):
        self.t0 = self.r.t
        self.r.log('step', name=self.name, phase='begin', **self.info)
        return self

    def note(self, **values):
        self.notes.update(values)

    def fail(self, label, **values):
        self.failure = str(label)
        self.notes.update(values)
        return self.failure

    def __exit__(self, et, ev, tb):
        s = {k: v for k, v in sensors(self.r).items() if k != 't'}     # the event has its own t
        if et is not None:
            self.r.log('step', name=self.name, phase='error', error=f'{et.__name__}: {ev}'[:300],
                       dt=round(float(self.r.t - self.t0), 2), **self.notes, **s)
            return False
        self.r.log('step', name=self.name, phase='end', dt=round(float(self.r.t - self.t0), 2), failed=self.failure,
                   **self.notes, **s)
        return False


def check_holding(r, held, log=True):
    """Is the part still in the jaw? The jaw is commanded SQUEEZE inside the part's planned width (its target), so
    it stops on the part; if the part slips out, the jaw closes on to the target. While a part is carried the gap
    creeps down 1-2 mm (measured over 150 mug carries), so the test is relative to the grasp: ok while the gap is
    more than half-way from the target back to the gap measured at the grasp (and at least 0.5 mm over the
    target). Also reports the arm's tracking error (large = caught or dragging).
    Returns dict(ok, gap_mm, gap_at_grasp_mm, margin_mm (gap - target), track_mm)."""
    gap = r.gap()
    target = held.plan.width - SQUEEZE
    need = max(0.0005, 0.5 * (held.grasp.gap - target))
    out = dict(ok=bool(gap - target > need), gap_mm=round(gap * 1000, 1),
               gap_at_grasp_mm=round(held.grasp.gap * 1000, 1), margin_mm=round((gap - target) * 1000, 1),
               track_mm=round(r.tracking_error() * 1000, 1))
    if log:
        r.log('check_holding', **out)
    return out


def compare(before, after, match=0.03, moved=0.004):
    """What changed between two looks, as lists of objects (actions2.objects). Objects are matched by the nearest
    centre within `match` m. Returns dict(moved=[dict(before=xy, after=xy, shift_mm, top_before, top_after)],
    gone=[xy], new=[xy], unchanged=k): moved = matched but shifted more than `moved` m or its top changed more."""
    used = set()
    out = dict(moved=[], gone=[], new=[], unchanged=0)
    for b in before:
        d = [np.linalg.norm(a['center'] - b['center']) if i not in used else np.inf for i, a in enumerate(after)]
        if not d or min(d) > match:
            out['gone'].append(np.round(b['center'], 4))
            continue
        i = int(np.argmin(d))
        used.add(i)
        a = after[i]
        if d[i] > moved or abs(a['top'] - b['top']) > moved:
            out['moved'].append(dict(before=np.round(b['center'], 4), after=np.round(a['center'], 4),
                                     shift_mm=round(float(d[i]) * 1000, 1), top_before=round(b['top'], 4),
                                     top_after=round(a['top'], 4)))
        else:
            out['unchanged'] += 1
    out['new'] = [np.round(a['center'], 4) for i, a in enumerate(after) if i not in used]
    return out


def check_placed(objs, xy, top=None, radius=0.02, top_tol=0.006, r=None):
    """Is there an object at xy (its centre within `radius`; with `top`, its top within top_tol of that height)?
    objs: from actions2.objects(P), looked at with the arm out of the camera's view. Returns dict(ok, offset_mm,
    top, found); logs it if r is given."""
    xy = np.asarray(xy, float)[:2]
    best = min(objs, key=lambda o: np.linalg.norm(o['center'] - xy), default=None)
    if best is None:
        out = dict(ok=False, found=False, offset_mm=None, top=None)
    else:
        off = float(np.linalg.norm(best['center'] - xy))
        ok = off < radius and (top is None or abs(best['top'] - top) < top_tol)
        out = dict(ok=bool(ok), found=off < radius, offset_mm=round(off * 1000, 1), top=round(best['top'], 4))
    if r is not None:
        r.log('check_placed', target=xy, **out)
    return out


def _fmt(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        return [_fmt(x) for x in v]
    if isinstance(v, dict):
        return {k: _fmt(x) for k, x in v.items()}
    return v


def summary(events, max_lines=40):
    """A short text trace of a run from its logged events: the steps (begin/end/error, duration, failure label),
    the library's own events (pick, grab, lower, let_go, warnings) and the checks; other events as they are."""
    lines = []
    for e in events:
        ev = e.get('ev')
        t = e.get('t')
        rest = {k: _fmt(v) for k, v in e.items() if k not in ('t', 'ev')}
        if ev == 'step':
            ph = rest.pop('phase', '')
            name = rest.pop('name', '?')
            if ph == 'begin':
                lines.append(f't={t:.1f} step "{name}" begins' + (f' {rest}' if rest else ''))
            elif ph == 'error':
                lines.append(f't={t:.1f} step "{name}" RAISED {rest.pop("error", "")}; sensors {rest}')
            else:
                failed = rest.pop('failed', None)
                lines.append(f't={t:.1f} step "{name}" ' + (f'FAILED: {failed}' if failed else 'done') + f' {rest}')
        else:
            lines.append(f't={t:.1f} {ev} {rest}')
    if len(lines) > max_lines:
        lines = lines[:max_lines // 4] + [f'... ({len(lines) - max_lines} events left out) ...'] + \
            lines[-(max_lines - max_lines // 4):]
    return '\n'.join(lines)
