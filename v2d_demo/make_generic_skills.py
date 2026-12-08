"""Write "no video" versions of the pour, lid and slot skills, to measure how much the demonstration matters.

Every number the robot takes from the human video is replaced by a round value an engineer might pick without the
video. The values were fixed before any run with them, and the scene measurements used only for scaling
(pot diameter, board width, the lid's drop onto the table) are kept: the generic values are written in the same
units, so the video's sizes cancel out.

    python make_generic_skills.py            # writes demos_generic/skill_{pour,lid,slot}_generic.json

Then run a task with one of them (the same fresh seeds as the published results):

    python -m sim.run_trials --task pour --n 100 --seed0 16000 --workers 4 --out results/demo_effect/pour_generic \
        --opt "skill=$(cat demos_generic/skill_pour_generic.json)"
"""
import copy
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'demos_generic')


def min_jerk(x):
    x = np.clip(x, 0, 1)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def ramp(s, a, b):
    """0 before a, min-jerk up to 1 at b, 1 after."""
    return min_jerk((s - a) / (b - a))


def pour():
    sk = json.load(open(os.path.join(HERE, 'skill_pour.json')))
    m = sk['main']
    s = np.linspace(0, 1, 41)
    # tilt up over the first 40 %, hold 20 %, tilt back over the last 40 % (video: its own measured shape)
    prof = ramp(s, 0.0, 0.4) * (1 - ramp(s, 0.6, 1.0))
    m['tilt_profile'] = dict(note='generic: min-jerk up 40 %, hold 20 %, min-jerk back 40 %', s=s.round(4).tolist(),
                             tilt_over_peak=prof.round(4).tolist())
    m['frame_tilt_start'], m['frame_tilt_end'] = 0, int(round(2.0 * m['fps']))   # 2.0 s (video: 2.5 s)
    return sk, {'tilt profile': 'min-jerk up/hold/back (40/20/40 %)', 'tilt duration': '2.0 s (video 2.5 s)'}


def lid():
    sk = json.load(open(os.path.join(HERE, 'skill_lid.json')))
    m = sk['main']
    D = m['pot_diameter_m']
    m['aside_distance_over_pot_d'] = 1.5                       # video 1.31
    m['lift_max_m'] = 0.25 * D                                 # video 0.305 D
    m['hover_above_seat_m'] = 0.10 * D                         # video 0.13 D
    m['final_descent_speed_mps'] = 0.15 * D                    # per s; video 0.20 D/s
    m['remove_s'] = 2.0                                        # video 1.4 s
    m['frames_events']['over_pot'] = m['frames_events']['re_pick'] + int(round(1.5 * m['fps']))   # video 1.0 s
    s = np.linspace(0, 1, 31)
    lift, table, hover = m['lift_max_m'], m['lid_on_table_rise_m'], m['hover_above_seat_m']
    across = ramp(s, 0.3, 0.7)                                 # up 30 %, across 40 %, down 30 % (video: its own path)
    up, down = ramp(s, 0.0, 0.3), ramp(s, 0.7, 1.0)
    m['paths'] = dict(
        note='generic: straight up, across at the top, straight down (min-jerk segments)', s=s.round(4).tolist(),
        remove=dict(progress=across.round(4).tolist(), rise=(lift * up + (table - lift) * down).round(4).tolist()),
        replace=dict(progress=across.round(4).tolist(),
                     rise=(table + (lift - table) * up + (hover - lift) * down).round(4).tolist()))
    return sk, {'set-aside distance': '1.5 pot diameters (video 1.31)', 'lift': '0.25 D (video 0.31 D)',
                'hover over the seat': '0.10 D (video 0.13 D)', 'final descent': '0.15 D/s (video 0.20 D/s)',
                'paths': 'straight up, across, down (video: its own path shapes)',
                'remove / replace time': '2.0 / 1.5 s (video 1.4 / 1.0 s)'}


def slot():
    sk = json.load(open(os.path.join(HERE, 'skill_slot.json')))
    m = sk['main']
    m['align_height_over_board_width'] = 1.1                   # video 1.24
    s = np.linspace(0, 1, 21)
    m['descent_profile'] = dict(note='generic: constant speed', s=s.round(4).tolist(), h_over_h0=(1 - s).round(4).tolist())
    m['descent_s'] = 2.0                                       # video 3.4 s
    return sk, {'line-up height': '1.1 board heights (video 1.24)', 'descent': 'constant speed (video: its own shape)',
                'descent time': '2.0 s (video 3.4 s)'}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (('pour', pour), ('lid', lid), ('slot', slot)):
        sk, changes = fn()
        sk = copy.deepcopy(sk)
        sk['generic'] = dict(note='every number taken from the video replaced; see make_generic_skills.py', changes=changes)
        path = os.path.join(OUT, f'skill_{name}_generic.json')
        json.dump(sk, open(path, 'w'), indent=1)
        print(path)
        for k, v in changes.items():
            print(f'   {k}: {v}')


if __name__ == '__main__':
    main()
