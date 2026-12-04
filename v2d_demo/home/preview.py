"""Draw a plan on the webcam image before anything moves: the planned hand path, the object, the place target and
a "ghost" of the arm model at key poses, rendered from the calibrated camera. If the calibration is right, the
ghost at the start pose sits exactly on the real arm in the image."""
import cv2
import mujoco
import numpy as np

from .rig import arm_spec


class Ghost:
    def __init__(self, cam):
        W, H = cam.size
        spec = arm_spec()
        x_cv, y_cv = cam.R[0], cam.R[1]
        fovy = np.degrees(2 * np.arctan(0.5 * H / cam.K[1, 1]))
        spec.worldbody.add_camera(name='calib', pos=list(cam.center), xyaxes=np.r_[x_cv, -y_cv].tolist(), fovy=fovy)
        spec.visual.global_.offwidth = max(W, 1280)
        spec.visual.global_.offheight = max(H, 960)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, H, W)
        self.cam = cam
        self.shift = np.float32([[1, 0, cam.K[0, 2] - (W / 2 - 0.5)], [0, 1, cam.K[1, 2] - (H / 2 - 0.5)]])
        table = self.m.geom('table').id
        self.arm_geoms = np.array([g for g in range(self.m.ngeom) if g != table and self.m.geom_group[g] < 3])

    def mask_and_shade(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, camera='calib')
        self.r.enable_segmentation_rendering()
        seg = self.r.render()[..., 0].copy()
        self.r.disable_segmentation_rendering()
        rgb = self.r.render().astype(np.float32)
        mask = np.isin(seg, self.arm_geoms).astype(np.float32)
        W, H = self.cam.size
        mask = cv2.warpAffine(mask, self.shift, (W, H))
        rgb = cv2.warpAffine(rgb, self.shift, (W, H))
        return mask, rgb.mean(2) / 255.0

    def overlay(self, img, poses, colours):
        out = img.astype(np.float32)
        for q, col in zip(poses, colours):
            mask, shade = self.mask_and_shade(q)
            tint = np.array(col, np.float32)[None, None, :] * (0.55 + 0.45 * shade[..., None])
            a = 0.55 * mask[..., None]
            out = out * (1 - a) + tint * a
            cnt, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnt, -1, col, 1, cv2.LINE_AA)
        return np.clip(out, 0, 255).astype(np.uint8)


def plan_preview(img, cam, plan, det, kin):
    """Webcam image with the plan drawn on it."""
    from .vision import draw_detection
    vis = draw_detection(img, det, cam)
    segs = dict(plan['segments'])
    try:
        g = Ghost(cam)
        q_start = segs['approach'][0]
        q_grasp = segs['approach'][-1]
        carry = segs['carry']
        q_peak = carry[int(np.argmax([kin.tcp(q)[0][2] for q in carry[:len(carry) // 2]]))]
        q_place = carry[int(len(carry) * 0.8)]
        vis = g.overlay(vis, [q_start, q_grasp, q_peak, q_place],
                        [(200, 200, 200), (60, 200, 60), (230, 160, 40), (60, 120, 255)])
        g.r.close()
    except Exception as e:                                   # no OpenGL: the path alone is still useful
        cv2.putText(vis, f'(no ghost render: {type(e).__name__})', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    P = np.array(plan['tcp_path'])
    uv = cam.project(P).astype(np.int32)
    cv2.polylines(vis, [uv], False, (255, 255, 0), 2, cv2.LINE_AA)
    pl = np.r_[plan['place_xy'], det['table_z']]
    a = np.linspace(0, 2 * np.pi, 40)
    ring = cam.project(pl + np.c_[0.5 * det['width'] * np.cos(a), 0.5 * det['width'] * np.sin(a), np.zeros(40)])
    cv2.polylines(vis, [ring.astype(np.int32)], True, (255, 80, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, 'ghosts: start (grey), grasp (green), lift (orange), set-down (blue); cyan: hand path; '
                     'magenta: place', (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis
