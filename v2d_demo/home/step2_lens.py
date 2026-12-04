"""Step 2 (optional, recommended): calibrate the webcam's lens with a printed checkerboard (about 3 minutes).

Print a checkerboard (for example OpenCV's 9x6 pattern), tape it flat to cardboard and measure one square. Hold it
in front of the camera at different angles and distances; a frame is captured automatically whenever the board is
seen in a new position. Writes <calib-dir>/lens.json (focal length, principal point, lens distortion).
Without it, step 3 estimates the focal length from the markers, which is less accurate.

    python -m home.step2_lens --camera 0 --board 9x6 --square-mm 25
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.cli import parser  # noqa: E402
from home.rig import Webcam  # noqa: E402


def calibrate(frames, board, square):
    """Lens calibration from frames that show the board. Returns (K, dist, rms, size, n_used)."""
    cols, rows = board
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    O, I = [], []
    for img in frames:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCorners(gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            O.append(obj)
            I.append(c)
    size = frames[0].shape[1], frames[0].shape[0]
    rms, K, dist, _, _ = cv2.calibrateCamera(O, I, size, None, None)
    return K, dist.ravel(), rms, size, len(O)


def main():
    ap = parser(__doc__, arm=False)
    ap.add_argument('--board', default='9x6', help='inner corners, columns x rows')
    ap.add_argument('--square-mm', type=float, default=25.0)
    ap.add_argument('--frames', type=int, default=18)
    a = ap.parse_args()
    if a.sim is not None:
        raise SystemExit('step 2 needs a real camera; the simulated rig uses the focal length estimate of step 3')
    board = tuple(int(x) for x in a.board.lower().split('x'))
    cam = Webcam(a.camera, a.width, a.height)
    frames, last = [], None
    print('Move the board around: tilt it, near and far, all corners of the image. q finishes early.')
    while len(frames) < a.frames:
        img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCorners(gray, board, cv2.CALIB_CB_FAST_CHECK)
        vis = img.copy()
        if ok:
            cv2.drawChessboardCorners(vis, board, c, ok)
            ctr = c.reshape(-1, 2).mean(0)
            if last is None or np.linalg.norm(ctr - last) > 0.08 * img.shape[1]:
                frames.append(img)
                last = ctr
        cv2.putText(vis, f'{len(frames)}/{a.frames} captured', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('lens', vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.close()
    cv2.destroyAllWindows()
    if len(frames) < 8:
        raise SystemExit(f'only {len(frames)} frames; need at least 8')
    K, dist, rms, size, n = calibrate(frames, board, a.square_mm / 1000)
    os.makedirs(a.calib_dir, exist_ok=True)
    p = os.path.join(a.calib_dir, 'lens.json')
    json.dump(dict(K=K.tolist(), dist=dist.tolist(), size=list(size), rms_px=rms, frames=n), open(p, 'w'), indent=1)
    print(f'saved {p}: focal {K[0, 0]:.0f} px, reprojection error {rms:.2f} px (good: below 0.5), {n} frames')


if __name__ == '__main__':
    main()
