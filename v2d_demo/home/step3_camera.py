"""Step 3: find where the webcam is, relative to the robot (about 5 minutes, arm limp).

Put 6-10 small flat markers (white paper dots or stickers about 1 cm across) on the table, spread over the area
where objects will stand: 10-30 cm in front of the robot, left to right. Touch the centre of each with the tip of
the fixed jaw, then fold the arm away and click the markers in the same order in the webcam image.

The fingertip positions come from the joint readings (step 1). One fit then finds the camera's position, orientation
and (without step 2) focal length, and corrects the zeros of shoulder lift, elbow and wrist flex: the tip was on the
table every time, and each touch must land on its click. The accuracy
is measured by leaving each marker out in turn. Writes <calib-dir>/camera.json and updates joint_map.json.

    python -m home.step3_camera --port /dev/ttyACM0 --camera 0 --markers 8

Keep the webcam and the robot where they are afterwards: if either moves, repeat this step.
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.cli import Rig, load_map, parser  # noqa: E402
from home.procedures import calibrate_camera_and_zeros, collect_touches  # noqa: E402
from home.vision import draw_axes, load_lens  # noqa: E402


def main():
    ap = parser(__doc__)
    ap.add_argument('--markers', type=int, default=8)
    a = ap.parse_args()
    rig = Rig(a)
    try:
        jm = load_map(rig)
        print('The arm goes limp now.')
        Q, uv, img = collect_touches(rig.arm, rig.cam, rig.user, jm, a.markers)
        raw = [jm.to_action(q) for q in Q]
        lens = load_lens(rig.path('lens.json'))
        if lens is not None and tuple(lens[2]) != (img.shape[1], img.shape[0]):
            print(f'  lens.json is for {lens[2]}, the camera gives {img.shape[1]}x{img.shape[0]}: ignoring it')
            lens = None
        # one fit: the camera, and the zeros of shoulder lift, elbow and wrist flex (the touches lie on the table
        # and must land on the clicks)
        jm2, cam, rep = calibrate_camera_and_zeros(rig.kin, jm, Q, uv, (img.shape[1], img.shape[0]), lens)
        print('\nfingertip height at the touches (mm), with the zeros of step 1 and after this step:')
        print('  step 1', rep['tip_height_before_mm'])
        print('  now   ', rep['tip_height_after_mm'])
        print('  zero changes (deg)', rep['offsets_deg'])
        if max(abs(v) for v in rep['offsets_deg'].values()) > 6:
            print('  WARNING: a zero moved by more than 6 deg; check step 1 (and that the robot stands on this table)')
        shutil.copy(rig.path('joint_map.json'), rig.path('joint_map_step1.json'))
        jm2.save(rig.path('joint_map.json'))
        P = np.array([rig.kin.tip(jm2.to_q(r)) for r in raw])
        cam.save(rig.path('camera.json'))
        i = cam.info
        print(f'\nsaved {rig.path("camera.json")}')
        print(f'  lens: {i["lens"]}, focal {i["focal_px"]} px')
        print(f'  reprojection error {i["reprojection_px_rms"]} px rms')
        print(f'  table position error, each marker left out in turn: median {i["leave_one_out_mm_median"]} mm, '
              f'worst {i["leave_one_out_mm_max"]} mm (good: below 5 mm)')
        vis = draw_axes(img, cam)
        for k, (u, p) in enumerate(zip(uv, cam.project(P))):
            import cv2
            cv2.circle(vis, (int(u[0]), int(u[1])), 6, (0, 0, 255), 2)
            cv2.drawMarker(vis, (int(p[0]), int(p[1])), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
        print('  check image: red circles = your clicks, green crosses = fingertip positions seen through the '
              'calibrated camera; red/green arrows = robot x/y, white arcs every 5 cm')
        rig.show('camera_check.jpg', vis)
    finally:
        rig.close()


if __name__ == '__main__':
    main()
