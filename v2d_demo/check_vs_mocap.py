#!/usr/bin/env python3
"""Diagnostic only: compare the video-derived demo (demo_ep11.json) with the episode's motion capture.

The demo extraction never reads motion capture. This script runs afterwards and reads the `pose` field of
observation.objects in the public episode parquet (V2D Challenge Track 3, CC-BY-4.0) to measure how far the
video-derived keyframes are from ground truth. Only frame-independent quantities are compared: heights along
the vertical, horizontal distances, and event times.

Usage: python3 check_vs_mocap.py --parquet <dataset>/data/chunk-000/episode_000011.parquet
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet', required=True)
    ap.add_argument('--demo', default=os.path.join(HERE, 'demo_ep11.json'))
    ap.add_argument('--out', default=os.path.join(HERE, 'check_vs_mocap_ep11.json'))
    a = ap.parse_args()
    demo = json.load(open(a.demo))
    df = pd.read_parquet(a.parquet)
    P = {n: np.stack([[o['pose'][:3] for o in objs if o['name'] == n][0] for objs in df['observation.objects']])
         for n in (demo['pick_object'], demo['container'])}
    cup, box = P[demo['pick_object']], P[demo['container']]   # mocap world: z up (both cups rest at the same z)
    fps = demo['fps']
    h = cup[:, 2] - cup[:15, 2].mean()
    v = np.r_[0, np.linalg.norm(np.diff(cup, axis=0), axis=1) * fps]
    lift = int(np.nonzero((h > 0.01) & (v > 0.1))[0][0])
    peak = int(np.argmax(h))
    settled = next(k for k in range(peak, len(h) - 5) if (v[k:k + 5] < 0.05).all())
    box0 = box[:15].mean(0)
    rows = {
        'lift_start_s': (demo['events_s']['lift'], lift / fps),
        'peak_s': (demo['events_s']['peak'], peak / fps),
        'set_down_s': (demo['events_s']['set_down'], settled / fps),
        'lift_peak_m': (demo['lift']['peak_m'], float(h[peak])),
        'nested_rest_height_m': (demo['place']['nested_rest_height_m'], float(h[-11:].mean())),
        'pick_to_place_distance_m': (float(np.linalg.norm(demo['path_task_frame_over_H']['container'][:2])) *
                                     demo['cup_height_m'],
                                     float(np.linalg.norm((box0 - cup[:15].mean(0))[:2]))),
        'place_offset_xy_m': (float(np.linalg.norm(demo['place']['offset_xy_over_D'])) * demo['cup_diameter_m'],
                              float(np.linalg.norm((cup[settled] - box0)[:2]))),
        'container_moved_m': (None, float(np.linalg.norm(box - box0, axis=1).max())),
    }
    out = {k: dict(video=None if a_ is None else round(a_, 3), mocap=round(b_, 3),
                   error=None if a_ is None else round(a_ - b_, 3)) for k, (a_, b_) in rows.items()}
    json.dump(dict(note='Diagnostic only, run after extraction. Video = demo_ep11.json; mocap = parquet poses.',
                   comparison=out), open(a.out, 'w'), indent=1)
    w = max(map(len, out))
    print(f"{'quantity':{w}}  {'video':>8} {'mocap':>8} {'error':>8}")
    for k, r in out.items():
        f = lambda x: f'{x:8.3f}' if x is not None else f"{'-':>8}"
        print(f'{k:{w}}  {f(r["video"])} {f(r["mocap"])} {f(r["error"])}')


if __name__ == '__main__':
    main()
