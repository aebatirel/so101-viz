"""Objective 4 comparison: the motion learned from the video vs Roman's planner vs copying the human's hand,
and the robot's motion under edited demonstrations.

Reads (all produced beforehand, nothing is re-run here):
  results/carry_{planner,learned,copy}/        python -m sim.run_trials --carry <mode> --n 100 --seed0 8000
  results/demo_edits/{straight,fast_lower}/    the same with --carry learned --demo demos_edited/<file> --n 30
  results/carry_traces/*.jsonl                 python trace_carry.py --n 20 --seed0 8000 (true cup path, diagnostics)
Writes results/carry_comparison.json, results/carry_comparison.md, results/fig_carry_modes.png,
results/fig_demo_edits.png.

Shape features of a cup path (the same definition for the demonstration and the robot):
  peak         highest point above the cup's start
  rise_prog    progress towards the container when the cup first reaches 90 % of its peak height
               (progress = fraction of the straight-line distance from the cup's start to the container)
  rise_time    time from lift-off to that moment, as a fraction of the carry (lift-off to set-down)
  lower_time   time from the last moment at 90 % of the peak to the set-down, as a fraction of the carry
Lift-off and set-down: the first and last moments the cup is more than 5 % of its peak above its start and end.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'


def dark_theme():
    """Switch the figure colours to the dark surface (used by make_explainer.py)."""
    global INK, INK2, GRID, SURF
    INK, INK2, GRID, SURF = '#efefef', '#9c9c9c', '#3a3c42', '#111214'
    COL['learned'] = '#e76624'
COL = {'planner': '#257de0', 'learned': '#f47230', 'copy': '#00b894'}
NAMES = {'planner': "Roman's planner", 'learned': 'learned from the video', 'copy': "copy the human's path"}
DEMOS = {'original': 'demo_ep11.json', 'straight': 'demos_edited/demo_edit_straight.json',
         'fast_lower': 'demos_edited/demo_edit_fast_lower.json'}
DEMO_TITLES = {'original': 'Real video (episode 11)', 'straight': 'Edit: straight up, across, down',
               'fast_lower': 'Edit: set-down 3x faster'}
TRACE_OF = {'original': 'learned', 'straight': 'learned_edit_straight', 'fast_lower': 'learned_edit_fast_lower'}


# ---------------------------------------------------------------------------------------------------------
def features(t, X, goal_xy):
    """Shape features (see the module docstring) of a path X (n x 3) sampled at times t."""
    t, X = np.asarray(t, float), np.asarray(X, float)
    d = goal_xy - X[0, :2]
    L = np.linalg.norm(d)
    prog = (X[:, :2] - X[0, :2]) @ d / L ** 2
    z = X[:, 2] - X[0, 2]
    ipk = int(np.argmax(z))
    pk = z[ipk]
    z_end = X[-1, 2] - X[0, 2]
    up = np.where(z[:ipk + 1] <= 0.05 * pk)[0]
    i_lo = int(up[-1]) if len(up) else 0
    down = np.where(z[ipk:] <= z_end + 0.05 * pk)[0]
    i_sd = ipk + int(down[0]) if len(down) else len(z) - 1
    hi = np.where(z >= 0.9 * pk)[0]
    i90a, i90b = int(hi[0]), int(hi[-1])
    T = t[i_sd] - t[i_lo]
    return dict(peak_cm=round(100 * pk, 2), rise_prog=round(float(prog[i90a]), 3),
                rise_time=round(float((t[i90a] - t[i_lo]) / T), 3),
                lower_time=round(float((t[i_sd] - t[i90b]) / T), 3), carry_s=round(float(T), 2),
                window=(i_lo, i_sd))


def pct(x):
    return '%.0f %%' % (round(100 * x) + 0.0)        # + 0.0 turns -0 into 0


def demo_path(name):
    """Cup path of a demonstration in metres, from the cup at rest to a little after the set-down."""
    demo = json.load(open(os.path.join(HERE, DEMOS[name])))
    P, H = demo['path_task_frame_over_H'], demo['cup_height_m']
    cup, cont = np.array(P['cup']) * H, np.array(P['container']) * H
    ev = demo['events_frame']
    i0, i1 = ev['grasp'] - 1, min(len(cup) - 1, ev['set_down'] + 6)
    rest = cup[max(0, i0 - 4):i0 + 1].mean(0)
    X = np.vstack([rest, cup[i0 + 1:i1 + 1]])
    t = np.arange(len(X)) / demo['fps']
    return t, X, cont[:2]


def load_traces(cfg):
    p = os.path.join(RES, 'carry_traces', cfg + '.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def trace_path(r):
    """The carry part of a traced trial: from the last grasp to the end, as (t, X, goal)."""
    tr = np.array(r['trace'])
    t_grasp = [e['t'] for e in r['events'] if e['ev'] == 'closed'][-1]
    k = tr[:, 0] >= t_grasp - 0.1
    return tr[k, 0], tr[k, 1:], np.array(r['basket_xy'])


def normalised(t, X, goal, f):
    """Progress, height / peak and time fraction over the carry window."""
    i_lo, i_sd = f['window']
    sl = slice(max(0, i_lo - 2), min(len(t), i_sd + 3))
    d = goal - X[0, :2]
    prog = (X[sl, :2] - X[0, :2]) @ d / (d @ d)
    z = (X[sl, 2] - X[0, 2]) / (f['peak_cm'] / 100)
    tau = (t[sl] - t[i_lo]) / (t[i_sd] - t[i_lo])
    return prog, z, tau


# ---------------------------------------------------------------------------------------------------------
def load_run(path):
    s = json.load(open(os.path.join(path, 'summary.json')))
    R = [json.loads(l) for l in open(os.path.join(path, 'trials.jsonl'))]
    carry = [next((e for e in r['log'].get('events', []) if e['ev'] == 'carry'), None) for r in R]
    ik = [c['worst_ik_err_mm'] for c in carry if c]
    return dict(n=s['n'], successes=s['successes'], wilson95=s['wilson95'],
                failures={k: v for k, v in s['failures'].items() if v},
                failed_seeds={r['seed']: r['failure'] for r in R if not r['success']},
                place_err_mm_median=s['place_err_mm']['median'], place_err_mm_p95=round(s['place_err_mm']['p95'], 1),
                handle_err_deg_median=s['handle_err_deg']['median'], cycle_s_median=round(s['sim_time_s_median'], 2),
                ik_err_mm_median=round(float(np.median(ik)), 1) if ik else None,
                ik_err_mm_max=round(float(np.max(ik)), 1) if ik else None)


def trace_stats(cfg, runs):
    """Median shape features over the traced trials that succeeded, plus a check against the batch run."""
    T = load_traces(cfg)
    F = [features(*trace_path(r)) for r in T if r['success']]
    out = {k: round(float(np.median([f[k] for f in F])), 3) for k in ('peak_cm', 'rise_prog', 'rise_time',
                                                                       'lower_time', 'carry_s')} if F else {}
    out['n_traced_ok'] = len(F)
    out['n_traced'] = len(T)
    if runs is not None and T:     # the traced trial must be the same trial as in the batch run
        bad = [r['seed'] for r in T if (r['seed'] in runs['failed_seeds']) == r['success']]
        out['mismatch_with_batch'] = bad
    return out


# ---------------------------------------------------------------------------------------------------------
def style(ax, xlabel, ylabel):
    ax.set_facecolor(SURF)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def fig_modes(stats):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), facecolor=SURF)
    td, Xd, gd = demo_path('original')
    fd = features(td, Xd, gd)
    pd_, zd, taud = normalised(td, Xd, gd, fd)
    for mode in ('planner', 'learned'):
        for r in load_traces(mode):
            if not r['success']:
                continue
            t, X, g = trace_path(r)
            f = features(t, X, g)
            p, z, tau = normalised(t, X, g, f)
            axs[0].plot(100 * p, z, color=COL[mode], lw=1.0, alpha=0.45)
            axs[1].plot(tau, z, color=COL[mode], lw=1.0, alpha=0.45)
    for ax, x in ((axs[0], 100 * pd_), (axs[1], taud)):
        ax.plot(x, zd, color=INK, lw=2.2, ls=(0, (4, 2)))
    style(axs[0], 'progress towards the basket (% of the straight-line distance)', 'height / peak height')
    style(axs[1], 'time / carry duration', 'height / peak height')
    axs[0].set_title('Path shape (20 cups each)', color=INK, fontsize=11, loc='left')
    axs[1].set_title('Timing (20 cups each)', color=INK, fontsize=11, loc='left')
    for ax in axs[:2]:
        ax.set_ylim(-0.05, 1.12)
    # copy: the human's path in metres vs what the arm did
    for r in load_traces('copy'):
        t, X, g = trace_path(r)
        t_end = [e['t'] for e in r['events'] if e['ev'] == 'carry'][-1]     # end of the lowering, before release
        X = X[t <= t_end + 0.2]
        d = g - X[0, :2]
        p = (X[:, :2] - X[0, :2]) @ d / (d @ d)
        axs[2].plot(100 * p, 100 * (X[:, 2] - X[0, 2]), color=COL['copy'], lw=1.0, alpha=0.45)
    axs[2].plot(100 * (Xd[:, :2] - Xd[0, :2]) @ (gd - Xd[0, :2]) / np.sum((gd - Xd[0, :2]) ** 2),
                100 * (Xd[:, 2] - Xd[0, 2]), color=INK, lw=2.2, ls=(0, (4, 2)))
    style(axs[2], 'progress towards the basket (% of the straight-line distance)', 'height above the start (cm)')
    axs[2].set_title("Copy: the human's path in metres (20 cups)", color=INK, fontsize=11, loc='left')
    axs[2].text(0.98, 0.03, "the human's 21 cm lift is out of reach with the\ngripper vertical: the arm tilts it, "
                "the cup turns\non its side and swings up; the path ends 17.5 cm\nfrom the start, where the "
                "human's container was", transform=axs[2].transAxes, ha='right', va='bottom', fontsize=8.5,
                color=INK, bbox=dict(boxstyle='square,pad=0.3', fc=SURF, ec='none', alpha=0.85))
    h = [plt.Line2D([], [], color=COL['planner'], lw=2), plt.Line2D([], [], color=COL['learned'], lw=2),
         plt.Line2D([], [], color=COL['copy'], lw=2), plt.Line2D([], [], color=INK, lw=2.2, ls=(0, (4, 2)))]
    fig.legend(h, ["robot, Roman's planner", 'robot, motion learned from the video', "robot, copying the human's path",
                   'the human in the video'], loc='upper center', ncol=4, frameon=False, fontsize=10,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = os.path.join(RES, 'fig_carry_modes.png')
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)
    return out


def fig_edits(out=None):
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.6), facecolor=SURF, sharey=True)
    for j, name in enumerate(DEMOS):
        td, Xd, gd = demo_path(name)
        fd = features(td, Xd, gd)
        pd_, zd, taud = normalised(td, Xd, gd, fd)
        F = []
        for r in load_traces(TRACE_OF[name]):
            if not r['success']:
                continue
            t, X, g = trace_path(r)
            f = features(t, X, g)
            F.append(f)
            p, z, tau = normalised(t, X, g, f)
            axs[0, j].plot(100 * p, z, color=COL['learned'], lw=1.0, alpha=0.45)
            axs[1, j].plot(tau, z, color=COL['learned'], lw=1.0, alpha=0.45)
        axs[0, j].plot(100 * pd_, zd, color=INK, lw=2.2, ls=(0, (4, 2)))
        axs[1, j].plot(taud, zd, color=INK, lw=2.2, ls=(0, (4, 2)))
        med = lambda k: np.median([f[k] for f in F]) if F else np.nan
        axs[0, j].set_title(DEMO_TITLES[name], color=INK, fontsize=11, loc='left')
        axs[0, j].text(0.5, 0.04, 'reaches 90 %% height at\nhuman %s / robot %s of the way'
                       % (pct(fd['rise_prog']), pct(med('rise_prog'))), transform=axs[0, j].transAxes,
                       ha='center', va='bottom', fontsize=9, color=INK)
        axs[1, j].text(0.5, 0.04, 'set-down takes\nhuman %.0f %% / robot %.0f %% of the carry'
                       % (100 * fd['lower_time'], 100 * med('lower_time')), transform=axs[1, j].transAxes,
                       ha='center', va='bottom', fontsize=9, color=INK)
        style(axs[0, j], 'progress towards the container (%)', 'height / peak height' if j == 0 else '')
        style(axs[1, j], 'time / carry duration', 'height / peak height' if j == 0 else '')
        axs[0, j].set_ylim(-0.05, 1.12)
    h = [plt.Line2D([], [], color=INK, lw=2.2, ls=(0, (4, 2))), plt.Line2D([], [], color=COL['learned'], lw=2)]
    fig.legend(h, ['the demonstration the robot learned from', 'robot, 20 new cups (same cups in every column)'],
               loc='upper center', ncol=2, frameon=False, fontsize=10, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = out or os.path.join(RES, 'fig_demo_edits.png')
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    table = {}
    for mode in ('planner', 'learned', 'copy'):
        runs = load_run(os.path.join(RES, 'carry_' + mode))
        runs['shape'] = trace_stats(mode, runs)
        table[mode] = runs
    edits = {}
    for name in ('original', 'straight', 'fast_lower'):
        td, Xd, gd = demo_path(name)
        fd = features(td, Xd, gd)
        fd.pop('window')
        path = os.path.join(RES, 'carry_learned') if name == 'original' else os.path.join(RES, 'demo_edits', name)
        runs = load_run(path) if os.path.exists(os.path.join(path, 'summary.json')) else None
        edits[name] = dict(demo=fd, robot_shape=trace_stats(TRACE_OF[name], runs), runs=runs)
    out = dict(carry_modes=table, demo_edits=edits)
    json.dump(out, open(os.path.join(RES, 'carry_comparison.json'), 'w'), indent=1)

    L = ['| | ' + ' | '.join(NAMES[m] for m in table) + ' |', '|---|' + '---|' * len(table)]
    row = lambda lab, f: L.append('| %s | %s |' % (lab, ' | '.join(f(table[m]) for m in table)))
    row('cups placed (of 100)', lambda r: '%d (95 %% CI %.0f-%.0f %%)' % (r['successes'], 100 * r['wilson95'][0],
                                                                          100 * r['wilson95'][1]))
    row('failures', lambda r: ', '.join('%s %d' % kv for kv in r['failures'].items()) or 'none')
    row('placement error, median / p95 (mm)', lambda r: '%.1f / %.1f' % (r['place_err_mm_median'], r['place_err_mm_p95']))
    row('handle direction error, median (deg)', lambda r: '%.1f' % r['handle_err_deg_median'])
    row('cycle time, median (s)', lambda r: '%.1f' % r['cycle_s_median'])
    row('arm tracking error in the carry, median / max (mm)',
        lambda r: '%.1f / %.1f' % (r['ik_err_mm_median'], r['ik_err_mm_max']) if r['ik_err_mm_median'] else 'n/a')
    row('peak height above the start, median (cm)', lambda r: '%.1f' % r['shape'].get('peak_cm', np.nan))
    row('progress when at 90 % height, median', lambda r: '%.0f %%' % (100 * r['shape'].get('rise_prog', np.nan)))
    row('time to 90 % height, median', lambda r: '%.0f %%' % (100 * r['shape'].get('rise_time', np.nan)))
    row('set-down share of the carry, median', lambda r: '%.0f %%' % (100 * r['shape'].get('lower_time', np.nan)))
    L += ['', 'Shape rows: median over the traced cups that were placed (20 each; copy: 6). The human in the video: peak '
          '%.1f cm, 90 %% height at %.0f %% of the way and %.0f %% of the time, set-down %.0f %% of the carry.'
          % tuple([edits['original']['demo']['peak_cm']] + [100 * edits['original']['demo'][k] for k in
                                                            ('rise_prog', 'rise_time', 'lower_time')]), '',
          'Edited demonstrations (robot: median over the 20 traced cups, seeds 8000-8019; demo / robot):', '',
          '| demonstration | progress at 90 % height | time to 90 % height | set-down share of the carry '
          '| robot cups placed |', '|---|---|---|---|---|']
    for name, e in edits.items():
        r, d = e['robot_shape'], e['demo']
        ok = '%d / %d' % (e['runs']['successes'], e['runs']['n']) if e['runs'] else 'n/a'
        pair = lambda k: '%s / %s' % (pct(d[k]), pct(r.get(k, np.nan)))
        L.append('| %s | %s | %s | %s | %s |' % (DEMO_TITLES[name], pair('rise_prog'), pair('rise_time'),
                                                 pair('lower_time'), ok))
    md = '\n'.join(L) + '\n'
    open(os.path.join(RES, 'carry_comparison.md'), 'w').write(md)
    print(md)
    print(fig_modes(table))
    print(fig_edits())
