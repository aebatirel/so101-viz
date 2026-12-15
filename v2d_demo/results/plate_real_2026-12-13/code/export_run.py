"""Export one real-arm plate run: the arm as run (from the log's executor entries) and, if the offline re-plan at a
given code commit reproduces the logged plan, the plan. Read-only: no hardware, no writes outside --out.

  python export_run.py --code <dir with the repo at the commit> --log <runs/<id>_plate.json> --out <dir>
                       [--captions <runs/<id>_plate/captions.json>] [--joint-map <joint_map.json>]
Writes run_<id>_arm.csv, (if the re-plan matches) run_<id>_plan.csv, and run_<id>_metrics.json.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--log', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--captions', default=None)
ap.add_argument('--joint-map', default=None)
ap.add_argument('--tag', default='')
a = ap.parse_args()

LOG = json.load(open(a.log))
RID = os.path.basename(a.log).replace('_plate.json', '')
OUT = os.path.abspath(a.out)
os.makedirs(OUT, exist_ok=True)
CAP = json.load(open(a.captions)) if a.captions and os.path.exists(a.captions) else None
JMP = os.path.abspath(a.joint_map) if a.joint_map else None

V2D = os.path.join(os.path.abspath(a.code), 'v2d_demo')
os.chdir(V2D)
sys.path.insert(0, V2D)
from home.rig import JointMap, Kin  # noqa: E402
from home import plateplan  # noqa: E402
from home.plateplan import PlateSpec, RackSpec, load_skill, plan_plate  # noqa: E402
try:
    from home import sideplan  # noqa: E402
except ImportError:
    sideplan = None

HZ = 30.0
args = LOG['args']
SPEED = float(args.get('speed', 0.5))


def spec(cls, d):
    names = set(cls.__dataclass_fields__)
    extra = sorted(set(d) - names)
    return cls(**{k: v for k, v in d.items() if k in names}), extra


ps, ps_extra = spec(PlateSpec, LOG['plate_spec'])
rs, rs_extra = spec(RackSpec, LOG.get('rack_used') or LOG['rack_spec'])
side = getattr(rs, 'slots', 'across') == 'along'
jm = JointMap.load(JMP)
kin = Kin()
ex = LOG.get('executor') or []
meta = dict(run=RID, t=LOG.get('t'), result=LOG.get('result'), grip='side pinch (sideplan.py, slots "along")' if side
            else 'brim grasp (plateplan.py, slots "across")', speed=SPEED, code=a.tag,
            plate_spec_fields_unknown_to_code=ps_extra, rack_fields_unknown_to_code=rs_extra)

# ------------------------------------------------------------------ the plate in the hand
lp = LOG.get('plan') or {}
loc = np.array(lp['loc']) if lp.get('loc') is not None else None
if side:
    n_hand = np.array([1.0, 0.0, 0.0])           # sideplan.plate_local: the plate's plane is the hand's y-z plane
    pts_hand = (sideplan.plate_local(ps)[1] if sideplan is not None and hasattr(sideplan, 'plate_local') else None)
    if pts_hand is not None:
        pts_hand = pts_hand - sideplan.plate_local(ps)[0] + loc   # outline relative to the logged centre
else:
    n_hand = np.array([0.0, 0.0, 1.0])           # plateplan: the plate lies in the hand's x-y plane
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts_hand = None if loc is None else loc[None] + ps.R * np.c_[np.cos(th), np.sin(th), np.zeros_like(th)]
if side and pts_hand is None and loc is not None:
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts_hand = loc[None] + ps.R * np.c_[np.zeros_like(th), np.cos(th), np.sin(th)]


def pose(q):
    p, R = kin.tcp(np.asarray(q, float))
    out = dict(tcp=np.asarray(p, float), R=np.asarray(R, float))
    if loc is not None:
        out['plate'] = out['tcp'] + out['R'] @ loc
        nz = float((out['R'] @ n_hand)[2])
        out['tilt'] = math.degrees(math.asin(min(1.0, abs(nz))))     # 0 = standing on edge, 90 = lying flat
        out['low'] = float((out['tcp'] + pts_hand @ out['R'].T)[:, 2].min())
    return out


IN_HAND = {'turn_up', 'carry', 'hover', 'shift', 'insert'}

# ------------------------------------------------------------------ film times of the segment starts
CAP_KEYS = [('approach', lambda s: s == 'approach'),
            ('grasp', lambda s: s.startswith('grasp the brim') or s.startswith('slide under the rim')),
            ('abort', lambda s: s.startswith('the jaws stopped at')),
            ('turn_up', lambda s: s.startswith('holding the')),
            ('carry', lambda s: s.startswith('carry over the rack')),
            ('insert', lambda s: s == 'into the slot'),
            ('release', lambda s: s == 'let go'),
            ('return', lambda s: s == 'back to rest')]
seg_start = {}
if CAP is not None:
    for t, s in CAP['captions']:
        for name, f in CAP_KEYS:
            if name not in seg_start and f(s):
                seg_start[name] = float(t)

# ------------------------------------------------------------------ re-plan offline
replan = dict(ok=None)
plan = None
q0 = np.array(ex[0]['q_des']) if ex else None
if q0 is not None and LOG.get('plate') and lp:
    c = np.asarray(LOG['plate']['center'], float)
    sk = load_skill()
    planner = sideplan.plan_side if side else plan_plate
    import time
    t0 = time.time()
    try:
        plan = planner(kin, jm, q0, ps, c, rs, sk, robot_id=args.get('robot_id'), limits=None)
    except Exception as e:                                   # the code at this commit cannot take these inputs
        plan = dict(ok=False, reason=f'{type(e).__name__}: {e}')
    replan['seconds'] = round(time.time() - t0, 1)
    lc, rc = lp.get('checks') or {}, (plan.get('checks') or {})
    diffs = {}

    def cmp(path, x, y, tol):
        if isinstance(x, dict):
            for k in x:
                cmp(path + [k], x[k], (y or {}).get(k) if isinstance(y, dict) else None, tol)
            return
        if isinstance(x, list) and x and not isinstance(x[0], (int, float)):
            if x != y:
                diffs['.'.join(path)] = [x, y]
            return
        if isinstance(x, list):
            if y is None or len(x) != len(y) or max(abs(u - v) for u, v in zip(x, y)) > tol:
                diffs['.'.join(path)] = [x, y]
            return
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            if y is None or abs(x - y) > tol:
                diffs['.'.join(path)] = [x, y]
            return
        if x != y:
            diffs['.'.join(path)] = [x, y]

    replan['plan_ok'] = bool(plan.get('ok'))
    replan['reason'] = plan.get('reason')
    if plan.get('ok'):
        cmp(['checks'], lc, rc, 0.15)
        for k in ('carry_clearance_mm', 'turn_up_out_mm', 'expected_gap_mm', 'insert_tilt_deg', 'phi_grasp_deg',
                  'phi_carry_deg', 'roll_deg', 'skew_deg', 'q_pinch'):
            if k in lp:
                cmp([k], lp[k], plan.get(k), 0.15 if k != 'q_pinch' else 1e-4)
        if lp.get('loc') is not None:
            cmp(['loc'], lp['loc'], list(plan.get('loc') or []), 1e-4)
        if 'tilts_tried' in lp:
            cmp(['tilts_tried'], lp['tilts_tried'], plan.get('tilts_tried'), 0)
        # the plan's first segments must match the commanded joints of the run (interpolated at the logged times)
        segs = dict(plan['segments'])
        if plan.get('abort'):
            segs.update(dict(plan['abort']))
        # exact executor ticks: the log keeps every 5th tick (global index 5j); a segment of n plan steps takes
        # K + 1 ticks, K = ceil((n - 1) * 0.01 * HZ / SPEED)
        order_ = []
        for e in ex:
            if not order_ or order_[-1] != e['seg']:
                order_.append(e['seg'])
        g0, start_tick = 0, {}
        for sname in order_:
            start_tick[sname] = g0
            if sname not in segs:
                break
            g0 += math.ceil((len(segs[sname]) - 1) * 0.01 * HZ / SPEED - 1e-9) + 1
        worst, worst_at, tick_t_err = 0.0, None, 0.0
        for j, e in enumerate(ex):
            Q = segs.get(e['seg'])
            if Q is None or e['seg'] not in start_tick:
                continue
            k = 5 * j - start_tick[e['seg']]
            tick_t_err = max(tick_t_err, abs(e['t'] - k / HZ))
            i = min(k / HZ * SPEED / 0.01, len(Q) - 1)
            i0 = int(math.floor(i))
            i1 = min(i0 + 1, len(Q) - 1)
            qd = Q[i0] + (i - i0) * (Q[i1] - Q[i0])
            d = float(np.abs(qd[:5] - np.array(e['q_des'][:5])).max())
            if d > worst:
                worst, worst_at = d, (e['seg'], e['t'], k)
        replan['worst_cmd_joint_diff_deg'] = round(math.degrees(worst), 3)
        replan['worst_at'] = worst_at
        replan['max_tick_time_jitter_s'] = round(tick_t_err, 3)
        if worst > math.radians(0.05):
            diffs['commanded joints vs re-plan (deg)'] = round(math.degrees(worst), 2)
    replan['diffs'] = diffs
    replan['ok'] = bool(plan.get('ok')) and not diffs
else:
    replan['reason'] = 'no executor entries (q0 unknown) or no plan in the log'

meta['replan'] = replan

# ------------------------------------------------------------------ arm as run
JN = ['pan', 'lift', 'elbow', 'wflex', 'wroll', 'jaw']
rows = []
seg_n = {}
if plan is not None and plan.get('ok'):
    seg_n = {n: len(Q) for n, Q in plan['segments']}
    if plan.get('abort'):
        seg_n.update({n: len(Q) for n, Q in plan['abort']})


def seg_duration(name):
    """Seconds the executor took for a whole segment: ticks until the plan index reaches its end."""
    n = seg_n.get(name)
    if n is None:
        return None
    k = math.ceil((n - 1) * 0.01 * HZ / SPEED - 1e-9)
    return k / HZ


# film start of segments without a caption (hover follows carry at once)
order = [e['seg'] for e in ex]
seen = []
for s in order:
    if not seen or seen[-1] != s:
        seen.append(s)
for i, s in enumerate(seen):
    if s not in seg_start and i > 0 and seen[i - 1] in seg_start:
        d = seg_duration(seen[i - 1])
        if d is None:
            last = max(e['t'] for e in ex if e['seg'] == seen[i - 1])
            d = last + 2.0 / HZ
            meta.setdefault('film_time_notes', []).append(f'{s}: start estimated from the last logged tick of '
                                                          f'{seen[i - 1]} (+/- 0.1 s)')
        seg_start[s] = seg_start[seen[i - 1]] + d
meta['segment_film_start_s'] = {k: round(v, 3) for k, v in seg_start.items()}

for e in ex:
    cmd, mea = pose(e['q_des']), pose(e['q'])
    t_film = seg_start.get(e['seg'])
    r = dict(t_s=None if t_film is None else round(t_film + e['t'], 3), t_seg_s=e['t'], segment=e['seg'])
    for j, n in enumerate(JN):
        r[f'q_cmd_{n}_rad'] = e['q_des'][j]
    for j, n in enumerate(JN):
        r[f'q_meas_{n}_rad'] = e['q'][j]
    for tag, P in (('cmd', cmd), ('meas', mea)):
        for k, v in zip('xyz', P['tcp']):
            r[f'tcp_{tag}_{k}_m'] = round(float(v), 5)
    for tag, P in (('cmd', cmd), ('meas', mea)):
        if 'plate' in P:
            for k, v in zip('xyz', P['plate']):
                r[f'plate_{tag}_{k}_m'] = round(float(v), 5)
            r[f'plate_{tag}_tilt_deg'] = round(P['tilt'], 2)
            r[f'plate_{tag}_lowest_z_m'] = round(P['low'], 5)
    r['plate_in_hand'] = int(e['seg'] in IN_HAND)
    rows.append(r)

if rows:
    with open(os.path.join(OUT, f'run_{RID}_arm.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

# ------------------------------------------------------------------ plan samples
prow = []
if replan.get('ok'):
    t = 0.0
    k = 0
    for name, Q in plan['segments']:
        for q in Q:
            P = pose(q)
            prow.append(dict(t_s=round(k * 0.01, 2), t_at_run_speed_s=round(k * 0.01 / SPEED, 3), segment=name,
                             tcp_x_m=round(float(P['tcp'][0]), 5), tcp_y_m=round(float(P['tcp'][1]), 5),
                             tcp_z_m=round(float(P['tcp'][2]), 5),
                             plate_x_m=round(float(P['plate'][0]), 5), plate_y_m=round(float(P['plate'][1]), 5),
                             plate_z_m=round(float(P['plate'][2]), 5), plate_tilt_deg=round(P['tilt'], 2),
                             plate_lowest_z_m=round(P['low'], 5), plate_in_hand=int(name in IN_HAND),
                             q_jaw_rad=round(float(q[5]), 4)))
            k += 1
    with open(os.path.join(OUT, f'run_{RID}_plan.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(prow[0].keys()))
        w.writeheader()
        w.writerows(prow)


# ------------------------------------------------------------------ numbers in the page's units
def numbers(samples, tkey, seat_z, pause=0.0):
    """samples: list of dicts with t, segment, z (plate centre), tilt, tcp_z, low, jaw (commanded jaw), moving (the
    commanded arm still changes). Lift = first turn_up sample; set-down = last insert sample at which the commanded
    arm still moves (the end of the descent, before the wait)."""
    lift = next((s for s in samples if s['segment'] == 'turn_up'), None)
    ins = [s for s in samples if s['segment'] == 'insert']
    if lift is None or not ins:
        return None
    moving = [s for s in ins if s['moving']]
    down = moving[-1] if moving else ins[0]
    T0, T1 = lift[tkey], down[tkey]
    carry_s = T1 - T0 - pause
    win = [s for s in samples if T0 <= s[tkey] <= T1 and s['segment'] in IN_HAND]

    def share(s):
        t = s[tkey] - T0
        if s['segment'] in ('insert', 'shift') and pause:
            t -= pause
        return t / carry_s
    D = ps.diameter
    peak = max(win, key=lambda s: s['z'])
    tilt0, tilt1 = 90.0, down['tilt']                   # the plate lies flat on the table before the lift
    up90 = next((s for s in win if (tilt0 - s['tilt']) >= 0.9 * (tilt0 - tilt1)), None)
    valid = next((s for s in win if s['low'] >= -0.001), None)   # in-hand model clear of the table from here
    hov = [s for s in samples if s['segment'] == 'hover']
    rel = [s for s in samples if s['segment'] == 'release']
    out = dict(carry_s=round(carry_s, 2), peak_height_D=round((peak['z'] - seat_z) / D, 3),
               peak_at_share=round(share(peak), 3),
               turned_up_90pct_at_share=None if up90 is None else round(share(up90), 3),
               tilt_in_hand_model_at_lift_deg=round(lift['tilt'], 1), tilt_at_setdown_deg=round(tilt1, 1),
               in_hand_model_clear_of_table_from_share=None if valid is None else round(share(valid), 3),
               hover_height_D=round((hov[-1]['z'] - seat_z) / D, 3) if hov else None,
               setdown_height_D=round((down['z'] - seat_z) / D, 3))
    jaw1 = down['jaw']
    opening = [s for s in samples if s[tkey] > T1 and s['jaw'] - jaw1 > 0.02]
    if opening:
        r0 = opening[0]
        out['tcp_z_at_jaws_open_mm'] = round(r0['tcp_z'] * 1000, 1)
        out['plate_lowest_minus_floor_at_release_mm'] = round((r0['low'] - rs.floor) * 1000, 1)
        out['jaws_open_t'] = round(r0[tkey], 3)
    out['lift_t'] = round(T0, 3)
    out['setdown_t'] = round(T1, 3)
    return out


res = dict(planned=None, as_run=None)
seat_z = None
if replan.get('ok'):
    S = []
    prevq = None
    for (name, Q) in plan['segments']:
        for q in Q:
            S.append(dict(segment=name, q=q))
    samples = []
    for i, s in enumerate(prow):
        mv = i + 1 < len(S) and float(np.abs(S[i + 1]['q'][:5] - S[i]['q'][:5]).max()) > 1e-7
        samples.append(dict(t=s['t_s'], segment=s['segment'], z=s['plate_z_m'], tilt=s['plate_tilt_deg'],
                            tcp_z=s['tcp_z_m'], low=s['plate_lowest_z_m'], moving=mv, jaw=s['q_jaw_rad']))
    ins = [x for x in samples if x['segment'] == 'insert']
    mv = [x for x in ins if x['moving']]
    seat_z = (mv[-1] if mv else ins[-1])['z']
    res['planned'] = numbers(samples, 't', seat_z)
    if res['planned']:
        res['planned']['carry_s_at_run_speed'] = round(res['planned']['carry_s'] / SPEED, 2)
        res['planned']['seat_centre_z_mm'] = round(seat_z * 1000, 1)

if rows and any(r['segment'] == 'insert' for r in rows) and loc is not None:
    samples = []
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        mv = nxt is not None and nxt['segment'] == r['segment'] and max(
            abs(nxt[f'q_cmd_{n}_rad'] - r[f'q_cmd_{n}_rad']) for n in JN[:5]) > 1e-6
        samples.append(dict(t=r['t_s'], segment=r['segment'], z=r['plate_meas_z_m'], tilt=r['plate_meas_tilt_deg'],
                            tcp_z=r['tcp_meas_z_m'], low=r['plate_meas_lowest_z_m'], moving=mv,
                            zc=r['plate_cmd_z_m'], jaw=r['q_cmd_jaw_rad'], tcp_zc=r['tcp_cmd_z_m'],
                            lowc=r['plate_cmd_lowest_z_m'], jaw_meas=r['q_meas_jaw_rad']))
    # the planned seat: the commanded plate centre at the end of the descent
    ins = [x for x in samples if x['segment'] == 'insert']
    mvs = [x for x in ins if x['moving']]
    seat_cmd = (mvs[-1] if mvs else ins[-1])['zc']
    if seat_z is None:
        seat_z = seat_cmd
    hov = [x for x in samples if x['segment'] == 'hover']
    pause = 0.0
    if hov and 'insert' in seg_start:
        hover_end = seg_start['hover'] + (seg_duration('hover') or (hov[-1]['t'] - seg_start['hover'] + 2 / HZ))
        pause = max(0.0, seg_start['insert'] - hover_end)
    res['as_run'] = numbers(samples, 't', seat_z, pause=pause)
    if res['as_run']:
        res['as_run']['operator_pause_at_hover_s'] = round(pause, 2)
        res['as_run']['seat_used_mm'] = round(seat_z * 1000, 1)
        res['as_run']['seat_commanded_mm'] = round(seat_cmd * 1000, 1)
        # the commanded heights too (same ticks), to tell lag from plan
        sc = [dict(s, z=s['zc']) for s in samples]
        nc = numbers(sc, 't', seat_z, pause=pause)
        res['as_run']['commanded_peak_height_D'] = nc['peak_height_D'] if nc else None
        if nc and 'jaws_open_t' in nc:
            o = next(s for s in samples if s['t'] == nc['jaws_open_t'])
            res['as_run']['tcp_z_commanded_at_jaws_open_mm'] = round(o['tcp_zc'] * 1000, 1)
            res['as_run']['plate_lowest_minus_floor_commanded_at_release_mm'] = round((o['lowc'] - rs.floor) * 1000, 1)
            res['as_run']['jaw_cmd_vs_meas_at_jaws_open_rad'] = [o['jaw'], o['jaw_meas']]
meta['numbers'] = res
meta['rack_used'] = {k: getattr(rs, k) for k in rs.__dataclass_fields__}
meta['plate_spec'] = {k: getattr(ps, k) for k in ps.__dataclass_fields__}
meta['loc_m'] = None if loc is None else loc.tolist()
meta['plate_normal_in_hand'] = n_hand.tolist()
json.dump(meta, open(os.path.join(OUT, f'run_{RID}_metrics.json'), 'w'), indent=1,
          default=lambda o: np.asarray(o).tolist())
print(json.dumps(dict(run=RID, replan=replan, numbers=res), default=lambda o: np.asarray(o).tolist())[:3000])
