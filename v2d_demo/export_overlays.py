#!/usr/bin/env python3
"""Our 3-D reconstruction as separate layers over each head-camera video, for compositing in any editor.

For every frame of the raw video (same size and frame count, 20 fps) it writes:
  <ep>_overlay_fill.mp4   the drawing (object silhouettes and outlines, the moved object's path, both hands) on black
  <ep>_overlay_matte.mp4  its opacity as grey levels (white = opaque); use as a luma matte for the fill
  <ep>_overlay_burned.mp4 a 1440 x 1080 preview with the drawing over the video, as in the short video
and for episode 11 also ep11_recon3d.mp4, the same reconstruction in a 3-D view (1280 x 960).

Fill and matte come from difference matting: the drawing is made once over black and once over white, which gives
each pixel's opacity and colour exactly (the drawing is a linear blend).

Usage: python export_overlays.py --run <run with perc2m/ep{2,21,24}> --run11 <run with perc2m/ep11 (+refs)>
           --ego <dir with episode_0000NN.mp4, including 11> --meshes <v2d-track3 meshes/library_v2> --out <dir>
"""
import argparse
import os

import imageio.v2 as iio
import numpy as np
from PIL import Image

from explainer_parts import Recon
from promo_parts import EgoRecon

EPISODES = {'ep21': ('water_pitcher', 'blue_cup'), 'ep2': ('white_pot_lid', 'white_pot'),
            'ep24': ('wooden_piece_2', 'wooden_piece_1')}


def w(path, fps=20, crf=20):
    return iio.get_writer(path, fps=fps, codec='libx264', quality=None, pixelformat='yuv420p', macro_block_size=2,
                          ffmpeg_params=['-crf', str(crf), '-preset', 'medium'])


def layers(draw, shape):
    """draw(img) draws in place; returns (fill RGB uint8, alpha 0-1)."""
    a = draw(np.zeros(shape, np.uint8)).astype(np.float32)
    b = draw(np.full(shape, 255, np.uint8)).astype(np.float32)
    alpha = np.clip(1 - (b - a).mean(2) / 255.0, 0, 1)
    fill = np.clip(a / np.maximum(alpha, 1e-3)[..., None], 0, 255).astype(np.uint8)
    fill[alpha < 1e-3] = 0
    return fill, alpha


def export(video, out, tag, draw_for, n_pose, a_off, fps=20):
    r = iio.get_reader(video)
    wf, wm = w(os.path.join(out, tag + '_overlay_fill.mp4')), w(os.path.join(out, tag + '_overlay_matte.mp4'))
    wb = w(os.path.join(out, tag + '_overlay_burned.mp4'), crf=23)
    for k, img in enumerate(r):
        f = k - a_off
        if 0 <= f < n_pose:
            fill, alpha = layers(lambda x: draw_for(x, f), img.shape)
        else:
            fill, alpha = np.zeros_like(img), np.zeros(img.shape[:2], np.float32)
        wf.append_data(fill)
        m8 = (alpha * 255).astype(np.uint8)
        wm.append_data(np.repeat(m8[..., None], 3, 2))
        comp = (img * (1 - alpha[..., None]) + fill * alpha[..., None]).astype(np.uint8)
        wb.append_data(np.asarray(Image.fromarray(comp).resize((1440, 1080), Image.LANCZOS)))
    for x in (wf, wm, wb):
        x.close()
    print(tag, k + 1, 'frames', flush=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ('run', 'run11', 'ego', 'meshes', 'out'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vid = lambda ep: os.path.join(a.ego, 'episode_%06d.mp4' % int(ep[2:]))
    rc = Recon(a.run11)
    export(vid('ep11'), a.out, 'ep11', lambda x, f: rc.overlay(x, f, trail_from=24, scale=2.0), rc.n, rc.a_off)
    w3 = w(os.path.join(a.out, 'ep11_recon3d.mp4'))
    for f in range(rc.n):
        w3.append_data(rc.render3d(f, size=(1280, 960), trail_from=24))
    w3.close()
    for ep, objs in EPISODES.items():
        rec = EgoRecon(a.run, ep, objs, a.meshes)
        export(vid(ep), a.out, ep, lambda x, f, rec=rec: rec.overlay(x, f, 0), rec.n, rec.a_off)


if __name__ == '__main__':
    main()
