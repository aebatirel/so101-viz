"""Video of a trial: the 'view' camera, with the fixed camera's image and the detection drawn as an inset."""
import cv2
import imageio.v2 as iio
import mujoco
import numpy as np


class Recorder:
    def __init__(self, path, fps=30, size=(960, 720), title=''):
        self.path, self.fps, self.size, self.title = path, fps, size, title
        self.frames, self.inset, self.caption = [], None, ''

    def begin(self, m, d, rb):
        self.m, self.d = m, d
        self.r = mujoco.Renderer(m, self.size[1], self.size[0])
        self.next_t = 0.0

    def camera_frame(self, rgb, det, cam, cam_pos, cam_R):
        img = np.ascontiguousarray(rgb)
        if det is not None:
            c, r, h = det['center'], det['radius'], det['height']
            ring = np.array([[c[0] + r * np.cos(a), c[1] + r * np.sin(a), h] for a in np.linspace(0, 2 * np.pi, 60)])
            uv = cam.project(ring, cam_pos, cam_R).astype(np.int32)
            cv2.polylines(img, [uv], True, (0, 255, 0), 2)
            if det['handle_az'] is not None:
                a = det['handle_az']
                p = cam.project(np.array([[c[0], c[1], h / 2], [c[0] + (r + 0.03) * np.cos(a), c[1] + (r + 0.03) * np.sin(a), h / 2]]),
                                cam_pos, cam_R).astype(int)
                cv2.arrowedLine(img, tuple(p[0]), tuple(p[1]), (255, 60, 60), 2, tipLength=0.3)
            txt = f'cup d={2 * r * 100:.1f} cm h={h * 100:.1f} cm'
        else:
            txt = 'no cup found'
        cv2.putText(img, 'fixed RGB-D camera', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, txt, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        self.inset = cv2.resize(img, (self.size[0] // 3, self.size[1] // 3))

    def hook(self, rb):
        if rb.t + 1e-9 < self.next_t:
            return
        self.next_t += 1.0 / self.fps
        self.r.update_scene(self.d, camera='view')
        f = self.r.render().copy()
        if self.inset is not None:
            h, w = self.inset.shape[:2]
            f[8:8 + h, -w - 8:-8] = self.inset
            cv2.rectangle(f, (f.shape[1] - w - 9, 7), (f.shape[1] - 8, 8 + h), (255, 255, 255), 1)
        cv2.putText(f, self.title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(f, f't = {rb.t:4.1f} s', (14, f.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if self.caption:
            cv2.putText(f, self.caption, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 120), 2)
        self.frames.append(f)

    def end(self, result):
        verdict = 'SUCCESS' if result['success'] else f"FAIL: {result['failure']}"
        if self.frames:
            last = self.frames[-1].copy()
            col = (80, 255, 80) if result['success'] else (255, 80, 80)
            msg = verdict
            if 'place_err_mm' in result:
                msg += f"   place error {result['place_err_mm']:.0f} mm, handle {result['handle_err_deg']:.0f} deg"
            cv2.putText(last, msg, (14, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            self.frames += [last] * self.fps
        iio.mimwrite(self.path, self.frames, fps=self.fps, quality=7, macro_block_size=8)
