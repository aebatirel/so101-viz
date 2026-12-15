"""Tables and plots for the real-arm plate runs, from export_run.py's outputs and the run logs (read-only).

  python3 summarize.py --runs <home_calib/runs> --out <results dir>
Writes runs.csv (every plate log of 12-13 Dec), numbers.csv (page units, planned vs as run), events.csv (film times),
run_<id>_height.png (height in D vs share of the carry, plan vs as run) and side_view.png.
"""
import argparse
import csv
import glob
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--runs', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
OUT = a.out

# reference palette (dataviz skill, light mode), fixed order; text and grid in neutral inks
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e7e7e7'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

# ------------------------------------------------------------------ what the logs and the films say (run numbers as
# the lead session counted them to the owner; outcomes from the lead session's transcript and the webcam frames)
LABEL = {'20261212_224539': 'run 1', '20261212_230613': 'run 2', '20261212_232042': 'run 3',
         '20261213_001523': 'run 4', '20261213_002036': 'run 5', '20261213_003942': 'run 6',
         '20261213_004659': 'run 7', '20261213_004945': 'run 8'}
CODE = {  # code the run used (see README: how each was established)
    '20261212': 'd16216b (planner as committed; plate.py had uncommitted pause-prompt edits)',
    '20261213_001430': 'uncommitted (between d16216b and 0ff62ec); not re-planned',
    '20261213_001523': '0ff62ec + patch rec_2115 (uncommitted at run time)',
    '20261213_002036': '0ff62ec + patch rec_2115 (uncommitted at run time)',
    '20261213_002604': 'uncommitted (rec_2115 + the 21:24 UTC side_roll edit); not re-planned',
    '20261213_003748': 'uncommitted (= 0ff62ec + patch rec_2139); not re-planned',
    '20261213_003942': '0ff62ec + patch rec_2139 (uncommitted at run time)',
    '20261213_004659': '0ff62ec (uncommitted at run time; planner identical to 0ff62ec)',
    '20261213_004934': '0ff62ec (uncommitted at run time); not re-planned',
    '20261213_004945': '0ff62ec (uncommitted at run time; planner identical to 0ff62ec)',
}
WHAT = {
    '20261212_224024': 'dry run (look and plan only)',
    '20261212_224539': 'brim grasp missed: the jaws stopped at 7.7 mm on a 20 mm brim ("slipped off it"); the lead '
                       'session read it as the inner jaw landing on the brim, not in the well. Let go, backed off; '
                       'the plate stayed on the table',
    '20261212_225603': 'no plan: the plate was too close to the robot (far edge out of reach pointing straight down)',
    '20261212_225846': 'dry run',
    '20261212_230559': 'dry run',
    '20261212_230613': 'brim grasp missed (closed on nothing, 6.1 mm): per the lead session\'s reading of the film the '
                       'outer jaw caught the rim and pushed the plate ~12 mm towards the robot, the inner jaw slid '
                       'over the inside. Backed off; plate on the table',
    '20261212_231403': 'dry run',
    '20261212_231944': 'dry run',
    '20261212_232042': 'brim grasp missed (closed on nothing, 6.2 mm): the jaws landed on the rim and the plate '
                       'squeezed out sideways (~11.7-12.1 s in the film). Backed off; plate on the table',
    '20261213_001430': 'stopped at the start-up camera check (RuntimeError: cannot match the table with the '
                       'calibration frame) before the arm moved',
    '20261213_001523': 'side pinch held the rim (gripper 2.07 %) but the grip check\'s threshold (2.27 %, built on '
                       'an unmeasured jaw-contact value) called it "closed on nothing": let go, backed off; the plate '
                       'stayed on the table. Threshold fixed before run 5',
    '20261213_002036': 'lifted, stood on edge, carried; 15.5 s operator pause above the slot (Enter, no correction); '
                       'let go with the plate\'s lowest point ~7 mm (model) over the floor guess; the plate tipped '
                       'over ~80.6 s in the film (~3 s after the jaws opened, as the hand backed off) and ended lying '
                       'flat on the dividers',
    '20261213_002604': 'stopped at the start-up camera check before the arm moved (the rack had been moved)',
    '20261213_003748': 'dry run (35 deg grasp tilt found)',
    '20261213_003942': 'lifted (35 deg pinch), carried; let go ~7 mm (model) over the floor guess; fell flat onto the '
                       'arches 66.0-66.3 s in the film, ~0.5 s after the jaws opened (the owner\'s side-view phone '
                       'video IMG_4241.mp4 shows the same: hanging upright, let go above the floor, tipping over)',
    '20261213_004659': 'deeper pinch (13 mm), seated 4 mm below the floor guess before opening; after the hand left, '
                       'the plate stayed in the slot leaning on the next divider (not upright, not flat). The lead '
                       'session called it standing; slot colour check 14 %',
    '20261213_004934': 'dry run (camera-only check before the last run)',
    '20261213_004945': 'same settings as run 7: let go seated, stayed in the slot leaning on the next divider; the '
                       'lead session called it standing ("leans a little against the arch"), the owner replied '
                       '"not really its kinda okay"; slot colour check 9 %',
}
FALL = {'20261213_002036': ('tips over', '80.5-80.7'), '20261213_003942': ('falls flat', '66.0-66.3'),
        '20261213_004659': ('stays leaning in the slot to the film end', ''),
        '20261213_004945': ('stays leaning in the slot to the film end', '')}
FILM = {}
for f in sorted(glob.glob(os.path.join(a.runs, '*_plate', 'captions.json'))):
    rid = os.path.basename(os.path.dirname(f)).replace('_plate', '')
    ft = json.load(open(f))['frames_t']
    FILM[rid] = (f'home_calib/runs/{rid}_plate/webcam.mp4', round(ft[-1] - ft[0] + 0.1, 1))


def rows_of(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x):
    return None if x in (None, '') else float(x)


# ------------------------------------------------------------------ runs.csv
runs = []
for f in sorted(glob.glob(os.path.join(a.runs, '*_plate.json'))):
    rid = os.path.basename(f).replace('_plate.json', '')
    if not rid.startswith(('20261212', '20261213')):
        continue
    d = json.load(open(f))
    ar = d.get('args', {})
    ex = d.get('execution') or {}
    p = d.get('plan') or {}
    side = (d.get('rack_used') or d.get('rack_spec') or {}).get('slots') == 'along'
    cmd = ('./plate --record --yes  (= python -m home.plate --execute --record --yes)' if ar.get('execute')
           else './plate --dry  (= python -m home.plate)')
    flags = f'speed {ar.get("speed")}; pause {"on" if ar.get("pause", True) else "off"}; --slot-cm {ar.get("slot_cm")}; ' \
            f'--aim n/a (plate.py has none); --check {ar.get("check")}'
    g1 = ex.get('grip_after_close') or {}
    g2 = ex.get('grip_after_turn') or {}
    exs = []
    if ex.get('firm_grip'):
        exs.append(f'firm_grip P{ex["firm_grip"].get("p_gain")} cap {ex["firm_grip"].get("cap_pct")} %')
    if g1:
        exs.append(f'after close: gripper {g1.get("pct", 0):.2f} %, gap {g1.get("gap_mm")} mm, load {g1.get("load")}, '
                   f'{g1.get("current_ma")} mA, {g1.get("temp_c")} C' + (f', "{g1["why"]}"' if g1.get('why') else ''))
    if g2:
        exs.append(f'after turn-up: gripper {g2.get("pct", 0):.2f} %, gap {g2.get("gap_mm")} mm')
    if 'hold_gripper_pct' in ex:
        exs.append(f'held at gripper target {ex["hold_gripper_pct"]} %')
    exs.append(f'shift typed at the pause: {ex["shift_mm"]} mm' if ex.get('shift_mm') else
               ('no shift typed (Enter at the pause)' if ex.get('grip_after_turn') else 'no pause reached'))
    if ex.get('reason'):
        exs.append(f'stop: {ex["reason"]}')
    ru = d.get('rack_used') or {}
    film = FILM.get(rid, ('', ''))
    code = CODE.get(rid, CODE.get(rid[:8]) if rid.startswith('20261212') else '')
    if rid.startswith('20261212') and not ar.get('execute'):
        code = 'd16216b (planner); not re-planned'
    runs.append(dict(
        run=LABEL.get(rid, ''), run_id=rid, time=d.get('t'), executed='yes' if ar.get('execute') and d.get('executor')
        else 'no', result=d.get('result') or 'stopped before looking', command=cmd, flags=flags, code=code,
        planner=('side pinch "along" (sideplan.py)' if side else 'brim grasp "across" (plateplan.py)') if p else '',
        plan_grasp_tilt_deg=p.get('phi_grasp_deg', ''), plan_roll_deg=p.get('roll_deg', ''),
        plan_insert_tilt_deg=p.get('insert_tilt_deg', ''),
        plan_duration_s=(p.get('checks') or {}).get('duration_s', ''),
        plan_carry_clearance_mm=p.get('carry_clearance_mm', ''),
        plate_centre_cm=('' if not d.get('plate') else
                         f'{d["plate"]["center"][0] * 100:.1f}, {d["plate"]["center"][1] * 100:.1f}'),
        plate_json=json.dumps(d.get('plate_spec'), separators=(',', ':')),
        rack_used=json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ru.items()},
                             separators=(',', ':')) if ru else '',
        execution='; '.join(exs) if (ex or d.get('executor')) else '',
        after_check=json.dumps(d.get('after')) if d.get('after') else '',
        film=film[0], film_s=film[1], what_happened=WHAT.get(rid, '')))
with open(os.path.join(OUT, 'runs.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
    w.writeheader()
    w.writerows(runs)

# ------------------------------------------------------------------ numbers.csv and events.csv
EXE = [r['run_id'] for r in runs if r['executed'] == 'yes']
num_rows, ev_rows = [], []
M = {rid: json.load(open(os.path.join(OUT, f'run_{rid}_metrics.json'))) for rid in EXE}
for rid in EXE:
    m = M[rid]
    for kind in ('planned', 'as_run'):
        n = m['numbers'].get(kind)
        if not n:
            continue
        num_rows.append(dict(
            run=LABEL[rid], run_id=rid, kind=kind.replace('_', ' '),
            peak_height_D=n['peak_height_D'],
            reaches_95pct_of_peak_at_share='',
            turned_up_90pct_at_share=n['turned_up_90pct_at_share'],
            hover_height_D=n['hover_height_D'],
            carry_s=n['carry_s'] if kind == 'as_run' else n['carry_s_at_run_speed'],
            carry_s_full_speed=n['carry_s'] if kind == 'planned' else '',
            operator_pause_s=n.get('operator_pause_at_hover_s', ''),
            tcp_z_at_jaws_open_mm=n.get('tcp_z_at_jaws_open_mm'),
            plate_lowest_minus_floor_at_release_mm=n.get('plate_lowest_minus_floor_at_release_mm'),
            tilt_in_hand_model_at_lift_deg=n['tilt_in_hand_model_at_lift_deg'],
            in_hand_model_clear_of_table_from_share=n['in_hand_model_clear_of_table_from_share'],
            tilt_at_setdown_deg=n['tilt_at_setdown_deg'],
            setdown_height_D=n['setdown_height_D']))
    # film events (as run), from the arm log on the film's clock
    arm = rows_of(os.path.join(OUT, f'run_{rid}_arm.csv'))
    ss = m['segment_film_start_s']
    ev = dict(run=LABEL[rid], run_id=rid, film=FILM[rid][0], film_s=FILM[rid][1],
              approach_starts=ss.get('approach'), jaws_close_on_plate=ss.get('grasp'))
    tu = [r for r in arm if r['segment'] == 'turn_up']
    if tu:
        z0 = float(tu[0]['tcp_meas_z_m'])
        up = next((r for r in tu if float(r['tcp_meas_z_m']) > z0 + 0.002), None)
        ev['plate_leaves_table'] = None if up is None else float(up['t_s'])
        hv = [r for r in arm if r['segment'] == 'hover']
        mv = [r for i, r in enumerate(hv[:-1]) if any(abs(float(hv[i + 1][f'q_cmd_{j}_rad']) -
                                                         float(r[f'q_cmd_{j}_rad'])) > 1e-6
                                                     for j in ('pan', 'lift', 'elbow', 'wflex', 'wroll'))]
        ev['above_slot'] = float(mv[-1]['t_s']) if mv else float(hv[0]['t_s'])
        ev['set_down'] = m['numbers']['as_run']['setdown_t']
        ev['jaws_start_opening_cmd'] = ss.get('release')
        rel = [r for r in arm if r['segment'] == 'release']
        j0 = float(rel[0]['q_meas_jaw_rad'])
        op = next((r for r in rel if float(r['q_meas_jaw_rad']) > j0 + 0.02), None)
        ev['jaws_open_measured'] = None if op is None else float(op['t_s'])
        ev['plate_after_release'], ev['fall_time'] = FALL.get(rid, ('', ''))
    else:
        ev['plate_leaves_table'] = 'never (grasp missed)'
        ev['abort_starts'] = ss.get('abort')
    ev_rows.append(ev)

# reaches 95 % of the peak (the carry is a near-flat plateau, so the argmax share is not meaningful)
PL, AR = {}, {}
for rid in EXE:
    m = M[rid]
    D = m['plate_spec']['diameter']
    seat = m['numbers']['planned']['seat_centre_z_mm'] / 1000 if m['numbers'].get('planned') else None
    pp = os.path.join(OUT, f'run_{rid}_plan.csv')
    if os.path.exists(pp) and m['numbers'].get('planned'):
        n = m['numbers']['planned']
        P = rows_of(pp)
        xs, ys, ok = [], [], []
        for r in P:
            t = float(r['t_s'])
            if n['lift_t'] <= t <= n['setdown_t']:
                xs.append((t - n['lift_t']) / n['carry_s'])
                ys.append((float(r['plate_z_m']) - seat) / D)
                ok.append(float(r['plate_lowest_z_m']) >= -0.001)
        PL[rid] = (xs, ys, ok)
    n = m['numbers'].get('as_run')
    if n:
        arm = rows_of(os.path.join(OUT, f'run_{rid}_arm.csv'))
        xs, ys, ok = [], [], []
        for r in arm:
            t = float(r['t_s'])
            if n['lift_t'] <= t <= n['setdown_t'] and r['plate_in_hand'] == '1':
                tt = t - n['lift_t'] - (n['operator_pause_at_hover_s'] if r['segment'] in ('insert', 'shift') else 0)
                xs.append(tt / n['carry_s'])
                ys.append((float(r['plate_meas_z_m']) - seat) / D)
                ok.append(float(r['plate_meas_lowest_z_m']) >= -0.001)
        AR[rid] = (xs, ys, ok)
for row in num_rows:
    src = PL if row['kind'] == 'planned' else AR
    if row['run_id'] in src:
        xs, ys, _ = src[row['run_id']]
        pk = max(ys)
        row['reaches_95pct_of_peak_at_share'] = round(next(x for x, y in zip(xs, ys) if y >= 0.95 * pk), 3)

for name, rows in (('numbers.csv', num_rows), ('events.csv', ev_rows)):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

# ------------------------------------------------------------------ per-run plots
for rid in EXE:
    if rid not in PL:
        continue
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=110)

    def split(xs, ys, ok):
        i = next((k for k, v in enumerate(ok) if v), len(ok))     # the model holds from the first clear sample
        return (xs[:i + 1], ys[:i + 1]), (xs[i:], ys[i:])
    pre, post = split(*PL[rid])
    note = 'plate still pivoting on the table (in-hand model not valid)'
    ax.plot(*pre, color='#b0b0b0', lw=1, ls=':', label=note if len(pre[0]) > 1 and rid not in AR else None)
    ax.plot(*post, color=C[0], lw=2, ls=(0, (4, 2)), label='plan')
    if rid in AR:
        pre, post = split(*AR[rid])
        ax.plot(*pre, color='#b0b0b0', lw=1, ls=':', label=note if len(pre[0]) > 1 else None)
        ax.plot(*post, color=C[1], lw=2, label='as run (measured joints)')
    ax.axhline(0, color=INK2, lw=0.8)
    ax.text(0.5, -0.03, 'planned seat', color=INK2, ha='center', va='top', fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel('share of the carry (lift = 0, set-down = 1; operator pause removed)')
    ax.set_ylabel('plate centre over seat (D)')
    m = M[rid]
    ax.set_title(f'{LABEL[rid]} ({rid}), {m["grip"].split(" (")[0]}, {m["result"]}'
                 + ('' if rid in AR else '\nplan only: stopped after the grasp (grasp_miss), the plate was never lifted'),
                 fontsize=9, color=INK, loc='left')
    ax.legend(loc='lower center', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'run_{rid}_height.png'))
    plt.close(fig)

# ------------------------------------------------------------------ side view of all runs
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=110, gridspec_kw=dict(width_ratios=[1.35, 1]))
for ax, which in zip(axs, ('side', 'brim')):
    ids = [r for r in EXE if (M[r]['grip'].startswith('side') == (which == 'side')) and r in PL]
    rk = M[ids[-1]]['rack_used']
    for i, rid in enumerate(ids):
        m = M[rid]
        ru = m['rack_used']
        az = math.radians(ru['slot_az_deg']) if ru.get('slot_az_deg') is not None else math.atan2(ru['slot_y'], ru['slot_x'])
        ux, uy = math.cos(az), math.sin(az)
        s0 = ru['slot_x'] * ux + ru['slot_y'] * uy

        def along(rows, kx, ky):
            return [float(r[kx]) * ux + float(r[ky]) * uy - s0 for r in rows]
        col = C[i % len(C)]
        P = [r for r in rows_of(os.path.join(OUT, f'run_{rid}_plan.csv')) if r['plate_in_hand'] == '1']
        P = P[next(k for k, r in enumerate(P) if float(r['plate_lowest_z_m']) >= -0.001):]
        ax.plot([x * 100 for x in along(P, 'plate_x_m', 'plate_y_m')], [float(r['plate_z_m']) * 100 for r in P],
                color=col, lw=1.2, ls=(0, (4, 2)))
        if rid in AR:
            A = [r for r in rows_of(os.path.join(OUT, f'run_{rid}_arm.csv')) if r['plate_in_hand'] == '1']
            A = A[next(k for k, r in enumerate(A) if float(r['plate_meas_lowest_z_m']) >= -0.001):]
            xa = [x * 100 for x in along(A, 'plate_meas_x_m', 'plate_meas_y_m')]
            za = [float(r['plate_meas_z_m']) * 100 for r in A]
            ax.plot(xa, za, color=col, lw=2, label=LABEL[rid])
            ax.plot([xa[-1]], [za[-1]], 'o', ms=5, color=col, mec='white', mew=1.5)
            ax.annotate(LABEL[rid].replace('run ', ''), (xa[0], za[0]), textcoords='offset points', xytext=(-8, 0),
                        fontsize=8, color=INK, ha='right', va='center')
        else:
            ax.plot([], [], color=col, lw=1.2, ls=(0, (4, 2)), label=f'{LABEL[rid]} (plan only)')
    # the rack (the last run's rack_used), relative to the slot's centre along the slot line
    az = math.radians(rk['slot_az_deg']) if rk.get('slot_az_deg') is not None else math.atan2(rk['slot_y'], rk['slot_x'])
    s0 = rk['slot_x'] * math.cos(az) + rk['slot_y'] * math.sin(az)
    n_, f_ = (rk['near'] - s0) * 100, (rk['far'] - s0) * 100
    ax.plot([n_, f_], [rk['floor'] * 100] * 2, color=INK, lw=1.2)
    ax.text(f_, rk['floor'] * 100 - 0.3, 'floor', fontsize=7, color=INK2, ha='right', va='top')
    for x in (n_, f_):
        ax.plot([x, x], [0, rk['wall_top'] * 100], color=INK, lw=1.2)
    if which == 'side':          # dividers run along the slot line: their top is a line over the whole rack
        ax.plot([n_, f_], [rk['fin_top'] * 100] * 2, color=INK2, lw=1, ls=(0, (2, 2)))
        ax.text(f_, rk['fin_top'] * 100 + 0.2, 'fin top', fontsize=7, color=INK2, ha='right', va='bottom')
    else:                        # dividers across the row: the slot's two fins
        for x in (-rk['slot_gap'] / 2 * 100, rk['slot_gap'] / 2 * 100):
            ax.plot([x, x], [rk['floor'] * 100, rk['fin_top'] * 100], color=INK, lw=1.2)
        ax.text(rk['slot_gap'] / 2 * 100 + 0.3, rk['fin_top'] * 100, 'fins', fontsize=7, color=INK2, va='top')
    ax.plot([n_, f_], [rk['top'] * 100] * 2, color=INK2, lw=0.8, ls=':')
    ax.text(n_ + 0.3, rk['top'] * 100 + 0.2, 'rack top', fontsize=7, color=INK2, va='bottom')
    ax.plot([n_, f_], [0, 0], color=INK2, lw=0.8)
    ax.set_xlabel('along the slot line from the slot centre (cm; + away from the robot)')
    ax.set_ylabel('plate centre height (cm)')
    ax.set_title(('13 Dec, side pinch: solid = as run (measured), dashed = plan; dot = jaws open.\n'
                  'Drawn from where the in-hand model clears the table'
                  if which == 'side' else '12 Dec, brim grasp: plan only (all 3 missed the grasp)'),
                 fontsize=9, color=INK, loc='left')
    ax.legend(fontsize=7, loc='upper left' if which == 'side' else 'upper right')
    ax.set_aspect('equal', adjustable='datalim')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'side_view.png'))
plt.close(fig)
print('wrote', len(runs), 'runs,', len(num_rows), 'number rows,', len(ev_rows), 'event rows')

# ------------------------------------------------------------------ the two runs that left the plate in the slot
OK_RUNS = ['20261213_004659', '20261213_004945']
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=110, gridspec_kw=dict(width_ratios=[1, 1.25]))
for i, rid in enumerate(OK_RUNS):
    col = C[i]
    xs, ys, ok = PL[rid]
    k = next(j for j, v in enumerate(ok) if v)
    axs[0].plot(xs[k:], ys[k:], color=col, lw=1.2, ls=(0, (4, 2)))
    xs, ys, ok = AR[rid]
    k = next(j for j, v in enumerate(ok) if v)
    axs[0].plot(xs[k:], ys[k:], color=col, lw=2, label=f'{LABEL[rid]} ({rid[9:11]}:{rid[11:13]})')
    m = M[rid]
    ru = m['rack_used']
    az = math.radians(ru['slot_az_deg'])
    ux, uy = math.cos(az), math.sin(az)
    s0 = ru['slot_x'] * ux + ru['slot_y'] * uy
    for path, kx, ky, kz, kl, style in ((f'run_{rid}_plan.csv', 'plate_x_m', 'plate_y_m', 'plate_z_m', 'plate_lowest_z_m',
                                         dict(lw=1.2, ls=(0, (4, 2)))),
                                        (f'run_{rid}_arm.csv', 'plate_meas_x_m', 'plate_meas_y_m', 'plate_meas_z_m',
                                         'plate_meas_lowest_z_m', dict(lw=2))):
        R_ = [r for r in rows_of(os.path.join(OUT, path)) if r['plate_in_hand'] == '1']
        R_ = R_[next(j for j, r in enumerate(R_) if float(r[kl]) >= -0.001):]
        xa = [(float(r[kx]) * ux + float(r[ky]) * uy - s0) * 100 for r in R_]
        za = [float(r[kz]) * 100 for r in R_]
        axs[1].plot(xa, za, color=col, **style)
    axs[1].plot([xa[-1]], [za[-1]], 'o', ms=5, color=col, mec='white', mew=1.5)
    axs[1].annotate(LABEL[rid].replace('run ', ''), (xa[0], za[0]), textcoords='offset points', xytext=(-8, 0),
                    fontsize=8, color=INK, ha='right', va='center')
axs[0].axhline(0, color=INK2, lw=0.8)
axs[0].text(0.5, -0.03, 'planned seat', color=INK2, ha='center', va='top', fontsize=8)
axs[0].set_xlim(0, 1.02)
axs[0].set_xlabel('share of the carry (lift = 0, set-down = 1; pause removed)')
axs[0].set_ylabel('plate centre over seat (D)')
axs[0].set_title('Height over the seat: solid = as run, dashed = plan', fontsize=9, color=INK, loc='left')
axs[0].legend(fontsize=8, loc='lower center')
rk = M[OK_RUNS[-1]]['rack_used']
az = math.radians(rk['slot_az_deg'])
s0 = rk['slot_x'] * math.cos(az) + rk['slot_y'] * math.sin(az)
n_, f_ = (rk['near'] - s0) * 100, (rk['far'] - s0) * 100
ax = axs[1]
ax.plot([n_, f_], [rk['floor'] * 100] * 2, color=INK, lw=1.2)
ax.text(f_, rk['floor'] * 100 - 0.3, 'floor', fontsize=7, color=INK2, ha='right', va='top')
for x in (n_, f_):
    ax.plot([x, x], [0, rk['wall_top'] * 100], color=INK, lw=1.2)
ax.plot([n_, f_], [rk['fin_top'] * 100] * 2, color=INK2, lw=1, ls=(0, (2, 2)))
ax.text(f_, rk['fin_top'] * 100 + 0.2, 'fin top', fontsize=7, color=INK2, ha='right', va='bottom')
ax.plot([n_, f_], [rk['top'] * 100] * 2, color=INK2, lw=0.8, ls=':')
ax.text(n_ + 0.3, rk['top'] * 100 + 0.2, 'rack top', fontsize=7, color=INK2, va='bottom')
ax.plot([n_, f_], [0, 0], color=INK2, lw=0.8)
ax.set_aspect('equal', adjustable='datalim')
ax.set_xlabel('along the slot line from the slot centre (cm; + away from the robot)')
ax.set_ylabel('plate centre height (cm)')
ax.set_title('Side view; dot = jaws open', fontsize=9, color=INK, loc='left')
fig.suptitle('The two runs that left the plate in the slot (13 Dec, side pinch, 13 mm pinch, seat 4 mm below the floor guess)',
             fontsize=9.5, color=INK, x=0.01, ha='left')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'successful_runs_7_8.png'))
plt.close(fig)
