#!/usr/bin/env python3
"""Video -> one-shot demonstration, from a V2D Challenge Track 3 episode.

Input: what our challenge pipeline extracted from the head-camera videos of public episode 11
("Cup_Stack": the right hand picks up the beige cup and sets it into the blue cup), stored in
data/ep11_video_outputs.npz (see data/ep11_provenance.json). No motion-capture data is read here.

Output: demo_ep11.json, a robot-independent description of the task in object-relative units:
  * events (approach, grasp, lift, peak, set down, release) found automatically from the cup and
    hand tracks;
  * where the hand grasps the cup, relative to the cup (height on the cup, approach elevation);
  * how high the cup is lifted (in cup heights), where it is set down relative to the container,
    and the timing of each phase;
  * the cup and hand paths in a task frame (origin at the container, z up, x from the cup's start
    towards the container), in cup heights.
plus demo_ep11.png (plots) for a human check.

Usage: python3 extract_demo.py [--data data/ep11_video_outputs.npz] [--out demo_ep11.json]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Our own reconstructed cup meshes (aebatirel/v2d-track3 meshes/library_v2), origin at mid-height,
# z along the cup axis. Heights in metres; used only to express the demo in cup units.
CUP_H = {'beige_cup': 0.174, 'blue_cup': 0.167}
CUP_D = {'beige_cup': 0.099, 'blue_cup': 0.095}
PALM = [0, 5, 9, 13, 17]


def task_frame(blue, beige, n_rest=15):
    """Container-centred frame: z = up (mean cup axis at rest), x = horizontal direction from the
    picked cup's start to the container, y = z cross x. Returns (R, o): p_task = R.T @ (p - o)."""
    axes = np.concatenate([blue[:n_rest, :3, 2], beige[:n_rest, :3, 2]])
    up = axes.mean(0)
    up /= np.linalg.norm(up)
    if up[1] > 0:                       # OpenCV world: y points down, so 'up' has negative y
        up = -up
    o = blue[:n_rest, :3, 3].mean(0)
    d = o - beige[:n_rest, :3, 3].mean(0)
    x = d - (d @ up) * up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    return np.stack([x, y, up], 1), o


def first(cond, start=0):
    idx = np.nonzero(cond[start:])[0]
    return int(idx[0] + start) if len(idx) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=os.path.join(HERE, 'data', 'ep11_video_outputs.npz'))
    ap.add_argument('--out', default=os.path.join(HERE, 'demo_ep11.json'))
    ap.add_argument('--pick', default='beige_cup')
    ap.add_argument('--place', default='blue_cup')
    a = ap.parse_args()

    z = np.load(a.data)
    fps = float(z['fps'])
    pick, place = z[a.pick], z[a.place]
    J = z['right_joints']
    T = len(pick)
    R, o = task_frame(place, pick)
    to_task = lambda p: (p - o) @ R
    H = CUP_H[a.pick]

    cup = to_task(pick[:, :3, 3])                       # picked-cup centre, task frame
    box = to_task(place[:, :3, 3])                      # container centre
    tip = to_task(0.5 * (J[:, 4] + J[:, 8]))            # thumb-tip / index-tip midpoint = "gripper"
    palm = to_task(J[:, PALM].mean(1))
    h_rel = cup[:, 2] - cup[:15, 2].mean()
    speed = np.r_[0, np.linalg.norm(np.diff(cup, axis=0), axis=1) * fps]
    d_hand = np.linalg.norm(tip - cup, axis=1)

    # ---- events (automatic rules, written before looking at the robot side) ----
    lift = first((h_rel > 0.01) & (speed > 0.1))                    # cup leaves the table
    grasp = lift - 1
    d_hold = np.median(d_hand[grasp:grasp + 30])
    approach_end = first(d_hand < d_hold + 0.01)                    # hand arrives at the cup
    approach_start = first(z['right_valid'])                        # hand already moving when first seen
    peak = int(np.argmax(h_rel))
    slow = speed < 0.05
    settled = next(k for k in range(peak, T - 5) if slow[k:k + 5].all())
    release = first(d_hand > d_hold + 0.015, settled)               # hand moves away from the cup
    end = T - 1
    ev = dict(approach_start=approach_start, approach_end=approach_end, grasp=grasp, lift=lift, peak=peak,
              set_down=settled, release=release, end=end)

    # ---- grasp, relative to the cup ----
    g = tip[grasp] - cup[grasp]
    radial = np.hypot(g[0], g[1])
    app = palm[grasp] - tip[grasp]                                  # from grasp point back to the palm
    elev = np.degrees(np.arctan2(app[2], np.hypot(app[0], app[1])))
    azim = np.degrees(np.arctan2(g[1], g[0]))                       # 0 deg = side facing the container

    # ---- place, relative to the container ----
    # The container's track is measured at rest (first 15 frames): while the beige cup sits inside it, occlusion
    # pulls the blue cup's estimate up by up to ~5 cm although the real cup does not move.
    box0 = box[:15].mean(0)
    off = cup[settled] - box0
    nested_h = cup[end - 10:end + 1, 2].mean() - cup[:15, 2].mean()

    demo = dict(
        source=json.load(open(os.path.join(os.path.dirname(a.data), 'ep11_provenance.json')))['episode'],
        fps=fps, frames=T, pick_object=a.pick, container=a.place,
        cup_height_m=H, cup_diameter_m=CUP_D[a.pick], container_height_m=CUP_H[a.place],
        events_frame=ev, events_s={k: round(v / fps, 2) for k, v in ev.items()},
        grasp=dict(
            height_on_cup_over_H=round(float(g[2] / H + 0.5), 3),   # 0 = cup bottom, 1 = rim
            radial_offset_over_D=round(float(radial / CUP_D[a.pick]), 3),
            approach_elevation_deg=round(float(elev), 1),           # 0 = from the side, 90 = from above
            azimuth_deg_from_container_side=round(float(azim), 1),
            hand_to_cup_hold_m=round(float(d_hold), 3)),
        lift=dict(peak_over_H=round(float(h_rel[peak] / H), 3), peak_m=round(float(h_rel[peak]), 3),
                  # the human lifted just enough for the cup bottom to clear the container's rim
                  clearance_over_container_rim_over_H=round(float((h_rel[peak] - CUP_H[a.place]) / H), 3),
                  horizontal_progress_at_peak=round(float((cup[peak, 0] - cup[0, 0]) / (box[0, 0] - cup[0, 0])), 3)),
        place=dict(offset_xy_over_D=[round(float(v / CUP_D[a.pick]), 3) for v in off[:2]],
                   nested_rest_height_m=round(float(nested_h), 3),        # cup bottom above the table when nested
                   descent_speed_mps_last_5cm=round(float(np.median(speed[peak:settled][h_rel[peak:settled] < h_rel[settled] + 0.05])), 3)),
        phases_s=dict(reach=round((approach_end - approach_start) / fps, 2), close=round((lift - approach_end) / fps, 2),
                      lift_and_carry=round((peak - lift) / fps, 2), lower=round((settled - peak) / fps, 2),
                      release_wait=round((release - settled) / fps, 2)),
        path_task_frame_over_H=dict(
            t=np.round(np.arange(T) / fps, 3).tolist(),
            cup=np.round((cup - cup[0]) / H, 4).tolist(),
            hand=np.round((tip - cup[0]) / H, 4).tolist(),
            container=np.round((box0 - cup[0]) / H, 4).tolist()),
        notes=[
            'The container track rises up to ~5 cm while the cup is inside it (occlusion); the place is measured '
            'against the container at rest.',
            'All positions are in the task frame: origin at the container, z up, x from the cup start to the container.',
            'The gripper point is the midpoint of the right thumb tip and index tip (MediaPipe landmarks 4 and 8).',
            'A 5-DoF arm like the SO-101 can only approach radially from its base, so the grasp azimuth is recorded '
            'but not transferred; height on the cup, approach elevation, lift clearance, place-from-above and timing are.'])
    json.dump(demo, open(a.out, 'w'), indent=1)
    print(json.dumps({k: demo[k] for k in ('events_s', 'grasp', 'lift', 'place', 'phases_s')}, indent=1))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        t = np.arange(T) / fps
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        ax[0].plot(t, h_rel * 100, label='cup height above start (cm)')
        ax[0].plot(t, d_hand * 100, label='hand-to-cup distance (cm)')
        ax[0].plot(t, speed * 100, label='cup speed (cm/s)', alpha=.5)
        for k, v in ev.items():
            ax[0].axvline(v / fps, color='k', ls=':', lw=.8)
            ax[0].text(v / fps, ax[0].get_ylim()[1] * .95, k, rotation=90, fontsize=7, va='top')
        ax[0].set_xlabel('time (s)'); ax[0].legend(fontsize=8); ax[0].set_title('Events found in the video tracks')
        ax[1].plot(cup[:, 0] * 100, cup[:, 2] * 100, label='beige cup centre')
        ax[1].plot(tip[:, 0] * 100, tip[:, 2] * 100, label='thumb/index midpoint', alpha=.7)
        ax[1].plot(box0[0] * 100, box0[2] * 100, 's', label='blue cup (container)')
        ax[1].plot(cup[grasp, 0] * 100, cup[grasp, 2] * 100, 'o', label='grasp')
        ax[1].plot(cup[release, 0] * 100, cup[release, 2] * 100, 'x', ms=9, label='release')
        ax[1].set_xlabel('x towards container (cm)'); ax[1].set_ylabel('up (cm)'); ax[1].axis('equal')
        ax[1].legend(fontsize=8); ax[1].set_title('Side view in the task frame')
        fig.tight_layout()
        fig.savefig(os.path.splitext(a.out)[0] + '.png', dpi=110)
    except ImportError:
        pass


if __name__ == '__main__':
    main()
