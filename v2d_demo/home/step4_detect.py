"""Step 4: teach the object and watch it being found (1 minute, the arm stays where it is).

Use one small, rigid object of a single bright colour that stands out from the table: a block, small jar or filled
cup, under 4.5 cm wide on the side the gripper closes on (5.4 cm at most), 4.5-8 cm tall, under 100 g. See the
README's "Choosing objects". Measure its height (and, if you like, its width). Click on it once; its colour is
learned and saved with the size in <calib-dir>/object.json. Then the live view shows where the robot thinks it
is (robot frame, cm). Move it around to see the estimate follow.

    python -m home.step4_detect --camera 0 --shape cylinder --height-cm 6.5
    python -m home.step4_detect --camera 0 --shape box --height-cm 5 --width-cm 3 --length-cm 4
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.cli import Rig, parser  # noqa: E402
from home.procedures import teach_object  # noqa: E402
from home.vision import CamModel, detect, draw_axes, draw_detection  # noqa: E402


def main():
    ap = parser(__doc__, arm=False)
    ap.add_argument('--shape', choices=['cylinder', 'box'], default='cylinder')
    ap.add_argument('--height-cm', type=float, default=None, help='measured height (required on hardware)')
    ap.add_argument('--width-cm', type=float, default=None, help='diameter, or the narrow side of a box (optional)')
    ap.add_argument('--length-cm', type=float, default=None, help='box only: the long side (optional)')
    a = ap.parse_args()
    rig = Rig(a, arm=False)
    try:
        cam = CamModel.load(rig.path('camera.json'))
        if rig.sim is not None:
            shape, h = rig.sim.shape, rig.sim.dims['height']
            if shape == 'box':
                a.width_cm, a.length_cm = rig.sim.dims['width'] * 100, rig.sim.dims['length'] * 100
        else:
            if a.height_cm is None:
                raise SystemExit('--height-cm is required: measure the object')
            shape, h = a.shape, a.height_cm / 100
            if shape == 'box' and (a.width_cm is None or a.length_cm is None):
                print('  tip: give --width-cm and --length-cm for a box; fitting all sides from one view is fragile')
        cm = lambda v: None if v is None else v / 100
        img = rig.cam.read()
        if (img.shape[1], img.shape[0]) != tuple(cam.size):
            raise SystemExit(f'the camera gives {img.shape[1]}x{img.shape[0]} but was calibrated at {cam.size}')
        obj, det = teach_object(img, cam, rig.user, shape, h, cm(a.width_cm), cm(a.length_cm))
        obj.save(rig.path('object.json'))
        c = obj.colour
        print(f'saved {rig.path("object.json")}: hue {c.hue:.0f}, saturation >= {c.s_min:.0f}, value >= {c.v_min:.0f}')
        if c.s_min < 70:
            print('  the colour is pale: detection works best with a strongly coloured object')
        if rig.sim is not None:
            if det:
                print(f'found at x {det["center"][0] * 100:.1f} cm, y {det["center"][1] * 100:.1f} cm, '
                      f'width {det["width"] * 100:.1f} cm, outline fit {det["iou"]:.2f}')
            rig.show('detect.jpg', draw_axes(draw_detection(img, det, cam), cam))
            return
        print('Live view: q to quit.')
        while True:
            img = rig.cam.read()
            det = detect(img, cam, obj)
            vis = draw_axes(draw_detection(img, det, cam), cam)
            cv2.imshow('detect', vis)
            if det:
                print(f'\r  x {det["center"][0] * 100:6.1f}  y {det["center"][1] * 100:6.1f} cm   width '
                      f'{det["width"] * 100:4.1f} cm   fit {det["iou"]:.2f}   ', end='', flush=True)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                cv2.imwrite(rig.path('detect.jpg'), vis)
                break
        print()
    finally:
        rig.close()


if __name__ == '__main__':
    main()
