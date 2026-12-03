#!/usr/bin/env python3
"""Charts, stills and their data from the short video (make_promo.py), for redrawing in another style.

Writes to --out:
  motion_model.png (+ _transparent), motion_model_video_points.csv, motion_model_fit.csv   learned motion (ep11)
  latency_chart.png, latency.json                                                          control-step timing
  depth_look.png, camera_look_rgb.png, pointcloud_boards.png, pointcloud.ply               one robot camera look
  edits_paths.csv, edits_<name>.png                                                        edited demonstrations
  stills/*.png                       head-camera frames with the reconstruction, the 3-D view, a robot frame

Usage: MUJOCO_GL=egl python export_graphics.py --look <capture_look.py npz> --run <ep11 run> --run2 <run, ep2/21/24>
           --ego <dir with episode_0000NN.mp4, including 11> --meshes <library_v2> --clip <clean/cup_learned_8000/view.mp4> --out <dir>
"""
import argparse
import csv
import json
import os
import shutil

import imageio.v2 as iio
import numpy as np
from PIL import Image

from explainer_parts import Recon
from make_explainer import paths_for
from make_promo import mini_plot, vis_depth, vis_latency
from promo_parts import EgoRecon, MotionAnim

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    for k in ('look', 'run', 'run2', 'ego', 'meshes', 'clip', 'out'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    o = a.out
    os.makedirs(os.path.join(o, 'stills'), exist_ok=True)

    # learned motion model
    ma = MotionAnim(os.path.join(HERE, 'demo_ep11.json'), size=(1760, 700))
    ma.frame(1, 1)
    ma.fig.savefig(os.path.join(o, 'motion_model.png'), dpi=200, facecolor=ma.fig.get_facecolor())
    ma.fig.savefig(os.path.join(o, 'motion_model_transparent.png'), dpi=200, transparent=True)
    (sc_h, P_h), (sc_p, P_p) = ma.sc
    (_, xg, yh), (_, _, yp) = ma.ln
    with open(os.path.join(o, 'motion_model_video_points.csv'), 'w', newline='') as fh:
        cw = csv.writer(fh)
        cw.writerow(['t_from_pickup_s', 'cup_height_cm', 'progress_to_container_pct'])
        for (t, h), (_, p) in zip(P_h, P_p):
            cw.writerow([round(t, 4), round(h, 3), round(p, 3)])
    with open(os.path.join(o, 'motion_model_fit.csv'), 'w', newline='') as fh:
        cw = csv.writer(fh)
        cw.writerow(['t_from_pickup_s', 'cup_height_cm', 'progress_to_container_pct'])
        for t, h, p in zip(xg, yh, yp):
            cw.writerow([round(t, 4), round(h, 3), round(p, 3)])

    # latency
    shutil.copy(os.path.join(HERE, 'results', 'latency.json'), os.path.join(o, 'latency.json'))
    lat = json.load(open(os.path.join(HERE, 'results', 'latency.json')))['tasks']
    vis_latency(lat).resize((1160, 520), Image.LANCZOS).save(os.path.join(o, 'latency_chart.png'))

    # one robot camera look: depth, RGB, point cloud
    z = np.load(a.look)
    from matplotlib import colormaps
    d = z['depth'].astype(float)
    ok = d > 0
    lo, hi = np.percentile(d[ok], 1), np.percentile(d[ok], 99)
    rgbd = (colormaps['turbo'](np.clip((d - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    rgbd[~ok] = 0
    Image.fromarray(rgbd).save(os.path.join(o, 'depth_look.png'))
    Image.fromarray(z['rgb']).save(os.path.join(o, 'camera_look_rgb.png'))
    vis_depth(a.look).resize((1160, 520), Image.LANCZOS).save(os.path.join(o, 'pointcloud_boards.png'))
    from sim.tasks_common import clusters
    cl = clusters(z['P'])
    cols = [(150, 150, 150), (245, 130, 58), (60, 200, 255)]
    with open(os.path.join(o, 'pointcloud.ply'), 'w') as fh:
        n = sum(len(c) for c in cl)
        fh.write('ply\nformat ascii 1.0\ncomment one look of the robot camera, slot seed 17000; metres, z = height '
                 'above the table; colour by object (grey: arm, orange / blue: boards)\nelement vertex %d\n'
                 'property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\n'
                 'property uchar blue\nend_header\n' % n)
        for k, c in enumerate(cl):
            r, g, b = cols[min(k, 2)]
            for x, y, zz in c:
                fh.write('%.5f %.5f %.5f %d %d %d\n' % (x, y, zz, r, g, b))

    # edited demonstrations: side views of the cup path
    sets = [('real_video', ('learned', 8000), 'original'), ('edit_straight', ('learned_edit_straight', 8000), 'straight'),
            ('edit_fast_lower', ('learned_edit_fast_lower', 8000), 'fast_lower')]
    with open(os.path.join(o, 'edits_paths.csv'), 'w', newline='') as fh:
        cw = csv.writer(fh)
        cw.writerow(['case', 'series', 'progress_to_basket_pct', 'height_over_peak'])
        for name, cfg, demo in sets:
            ser = paths_for(cfg, demo)
            Image.fromarray(mini_plot(ser, (1160, 400))).save(os.path.join(o, 'edits_%s.png' % name))
            for x, zz, st in ser:
                for xi, zi in zip(x, zz):
                    cw.writerow([name, 'demonstration' if st == 'demo' else 'robot', round(float(xi), 3),
                                 round(float(zi), 4)])

    # stills
    vid = lambda ep: os.path.join(a.ego, 'episode_%06d.mp4' % int(ep[2:]))
    rc = Recon(a.run)
    r = iio.get_reader(vid('ep11'))
    Image.fromarray(r.get_data(rc.a_off + 70)).save(os.path.join(o, 'stills', 'ep11_raw_f70.png'))
    img = np.ascontiguousarray(r.get_data(rc.a_off + 100)).copy()
    Image.fromarray(rc.overlay(img, 100, trail_from=24, scale=2.0)).save(os.path.join(o, 'stills', 'ep11_recon_f100.png'))
    Image.fromarray(rc.render3d(100, size=(1280, 960), trail_from=24)).save(os.path.join(o, 'stills', 'ep11_recon3d_f100.png'))
    for ep, objs, f in (('ep21', ('water_pitcher', 'blue_cup'), 110), ('ep2', ('white_pot_lid', 'white_pot'), 120),
                        ('ep24', ('wooden_piece_2', 'wooden_piece_1'), 150)):
        rec = EgoRecon(a.run2, ep, objs, a.meshes)
        img = np.ascontiguousarray(iio.get_reader(vid(ep)).get_data(f + rec.a_off)).copy()
        Image.fromarray(rec.overlay(img, f)).save(os.path.join(o, 'stills', '%s_recon_f%d.png' % (ep, f)))
    Image.fromarray(iio.get_reader(a.clip).get_data(200)).save(os.path.join(o, 'stills', 'robot_cup_learned_t6.7s.png'))
    print('done', o)


if __name__ == '__main__':
    main()
