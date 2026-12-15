"""The marker page (home/marker.py) in simulation: the printed page lying on the simulated table (the page image itself
as the texture), the simulated webcam put exactly where the owner's is (home_calib/camera.json: its lens and pose),
frames made webcam-like (sensor noise, a little blur, JPEG). No hardware.

    python -m home.test_marker                 # all
    python -m home.test_marker moves light     # some: page register moves scaled light occlusion unseen paper
                                               #       exposure arm real

What is checked:
  page       the printable page: A4 at actual size, the ruler 100 mm, the board found on the page image itself
  register   registration with the calibrated camera: the board's pose and printed size against the truth
  moves      the camera moved 2-5 cm and turned 2-5 deg at random: camera_from_marker against the true camera, as the
             error where workspace points (x 12-32 cm, y -20-20 cm, on the table and 8 cm up) land, in mm
  scaled     the page printed at 97 % and 103 %: measured at registration, then camera moves as above
  light      dim, bright (the paper clips), warm and cool coloured light, with camera moves
  occlusion  the arm reaching over the board, objects standing on the page, both
  unseen     no marker.json, the page gone, the camera turned away, the lights off, the page covered: None + reason
  paper      paper_reference: white and black under normal, bright and coloured light, and with part covered
  exposure   meter_exposure against a fake webcam (exposure -> brightness, clipping, a lag of two frames)
  arm        camera moved vs page moved: the arm at rest tells them apart (arm_agrees, camera_at_start)
  real       any real frame in home_calib/ (and runs/) showing the board (none is expected yet: skipped)

Targets: moved camera recovered with a median workspace error under 2 mm and the worst under 5 mm.
What it cannot tell: the real webcam's lens distortion (camera.json has none; the simulated lens has none either),
real paper (curl, gloss, a crease), real webcam compression at its worst, and the owner's printer.
"""
import glob
import os
import sys
import tempfile
import time
import traceback
import warnings

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore', message='.*encountered in matmul')      # numpy + Accelerate on macOS: spurious
from home import marker as mk  # noqa: E402
from home.rig import Kin, arm_spec  # noqa: E402
from home.vision import CamModel  # noqa: E402
from sim.control import topdown_R  # noqa: E402

CALIB = os.path.join(ROOT, 'home_calib')
CAM0 = CamModel.load(os.path.join(CALIB, 'camera.json'))       # the owner's webcam (2026-12-13)
OWNER_REST = np.array([-0.128, -1.684, 1.498, 1.434, 1.558, -0.172])   # home_calib/rest_pose.json (model radians)
PAGE_CTR, PAGE_YAW = (0.46, -0.07), 0.0     # beyond the arm's reach, in the far middle of the webcam's view
W, H = CAM0.size
LIGHTS = dict(normal=(1.0, (1, 1, 1)), dim=(0.22, (1, 1, 1)), bright=(1.9, (1, 1, 1)),
              warm=(1.0, (1.0, 0.72, 0.42)), cool=(0.9, (0.55, 0.78, 1.0)), off=(0.0, (1, 1, 1)))
TARGET_MEDIAN_MM, TARGET_WORST_MM = 2.0, 5.0


def mj_quat(R):
    """MuJoCo camera orientation from an OpenCV world -> camera rotation (MuJoCo's camera looks along -z, y up)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([R[0], -R[1], -R[2]], 1).ravel())
    return q


class Scene:
    """The table with the page on it, the arm, a few movable things and the webcam."""

    def __init__(self, scale=1.0, ctr=PAGE_CTR, yaw=PAGE_YAW, seed=0):
        spec = arm_spec()
        for t in spec.textures:
            if t.name == 'grid':                                   # the owner's black cloth
                t.rgb1, t.rgb2 = [0.06, 0.06, 0.07], [0.08, 0.08, 0.09]
        mk.add_page_to_spec(spec, ctr, yaw, scale)
        wb = spec.worldbody
        G = mujoco.mjtGeom
        for name, kw in (('box', dict(type=G.mjGEOM_BOX, size=[0.03, 0.025, 0.05], rgba=[0.8, 0.15, 0.1, 1])),
                         ('mug', dict(type=G.mjGEOM_CYLINDER, size=[0.04, 0.045, 0], rgba=[0.2, 0.35, 0.8, 1])),
                         ('sheet', dict(type=G.mjGEOM_BOX, size=[0.13, 0.17, 0.001], rgba=[0.55, 0.42, 0.3, 1]))):
            b = wb.add_body(name=name, mocap=True, pos=[0, 0, -1])
            b.add_geom(name=name, contype=0, conaffinity=0, group=1, **kw)
        wb.add_camera(name='webcam', pos=CAM0.center.tolist(), quat=mj_quat(CAM0.R).tolist(), fovy=30.0)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:6] = OWNER_REST
        self.cid = self.m.camera('webcam').id
        self.page_gid = self.m.geom('marker_page').id
        self.page0 = (self.m.geom_pos[self.page_gid].copy(), self.m.geom_quat[self.page_gid].copy())
        self.base = (self.m.light_diffuse.copy(), self.m.light_ambient.copy(), self.m.light_specular.copy(),
                     np.array(self.m.vis.headlight.diffuse), np.array(self.m.vis.headlight.ambient))
        self.truth = mk.page_pose(ctr, yaw, scale)
        self.ctr = np.r_[ctr, 0.0]
        self.rng = np.random.default_rng(seed)
        self.webcam = {}                                     # webcam_like's settings (blur, noise, JPEG quality)
        self.renderer = mujoco.Renderer(self.m, H, W)
        self.light('normal')

    def light(self, kind):
        f, tint = LIGHTS[kind]
        tint = np.asarray(tint) * f * 0.78               # 'normal': the paper reads ~200 (not clipped), as tuned
        dif, amb, spe, hd, ha = self.base
        self.m.light_diffuse[:] = dif * tint
        self.m.light_ambient[:] = amb * tint
        self.m.light_specular[:] = spe * f
        self.m.vis.headlight.diffuse = hd * tint
        self.m.vis.headlight.ambient = ha * tint

    def put(self, name, xyz):
        self.d.mocap_pos[self.m.body(name).mocapid[0]] = xyz

    def clear(self):
        for n in ('box', 'mug', 'sheet'):
            self.put(n, [0, 0, -1])
        self.d.qpos[:6] = OWNER_REST

    def page_visible(self, on):
        self.m.geom_group[self.page_gid] = 1 if on else 5

    def move_page(self, dxy=(0, 0), dyaw_deg=0.0):
        """Slide and turn the page on the table (from where it was built)."""
        pos, quat = self.page0
        a = np.radians(dyaw_deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        self.m.geom_pos[self.page_gid] = Rz @ (pos - self.ctr) + self.ctr + np.r_[dxy, 0]
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]), quat)
        self.m.geom_quat[self.page_gid] = q

    def render(self, cam, raw=False):
        self.m.cam_pos[self.cid] = cam.center
        self.m.cam_quat[self.cid] = mj_quat(cam.R)
        self.m.cam_fovy[self.cid] = np.degrees(2 * np.arctan(H / 2 / cam.K[1, 1]))
        mujoco.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera='webcam')
        img = self.renderer.render()[..., ::-1].astype(np.float32)
        if raw:
            return img
        return webcam_like(img, self.rng, **self.webcam)

    def close(self):
        self.renderer.close()


def webcam_like(img, rng, noise=2.5, blur=0.7, q=85):
    """Sensor noise, a little blur and MJPEG-like compression, as a webcam frame."""
    x = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    x = cv2.GaussianBlur(x, (0, 0), blur)
    return cv2.imdecode(cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def moved(cam, rng, dist=(0.02, 0.05), turn=(2.0, 5.0)):
    """The camera nudged: moved dist (m) and turned turn (deg) about its own centre, in random directions."""
    v = rng.normal(size=3)
    C = cam.center + v / np.linalg.norm(v) * rng.uniform(*dist)
    a = rng.normal(size=3)
    R = cv2.Rodrigues(a / np.linalg.norm(a) * np.radians(rng.uniform(*turn)))[0] @ cam.R
    return CamModel(K=cam.K.copy(), dist=np.ravel(cam.dist).copy(), R=R, t=-R @ C, size=tuple(cam.size), info={})


def board_in_view(cam, truth, margin=5):
    uv = cam.project(mk.board_to_robot(truth, mk.BOARD_XY))
    return bool(((uv > margin) & (uv < np.array([W, H]) - margin)).all())


def ws_err_mm(true_cam, est):
    """Where the workspace points (seen where the true camera sees them) land through est, in mm from the truth."""
    u = true_cam.project(mk.WORKSPACE)
    return np.array([np.linalg.norm(est.on_plane(u[k:k + 1], p[2])[0] - p) for k, p in enumerate(mk.WORKSPACE)]) * 1e3


def registered(sc, d, cam=CAM0):
    m, rep = mk.register(sc.render(cam), cam, d)
    return m, rep


def run_moves(sc, d, n, rng, label, extra=None):
    """n random camera moves; returns (errors of the recovered ones (n x 50 mm), list of reports, counts)."""
    errs, reps, none_in_view, partial, partial_ok = [], [], 0, 0, 0
    for _ in range(n):
        true = moved(CAM0, rng)
        if extra:
            extra(sc)
        new, rep = mk.camera_from_marker(sc.render(true), CAM0, d)
        reps.append(rep)
        full = board_in_view(true, sc.truth)
        if new is None:
            if full:
                none_in_view += 1
            else:
                partial += 1
            continue
        e = ws_err_mm(true, new)
        if not full:
            partial += 1
            partial_ok += 1
        errs.append(e)
    return np.array(errs), reps, dict(none_in_view=none_in_view, partial=partial, partial_ok=partial_ok)


def judge(errs, counts, label):
    if not len(errs):
        return False, f'{label}: nothing recovered'
    med, worst = float(np.median(errs)), float(errs.max())
    ok = med < TARGET_MEDIAN_MM and worst < TARGET_WORST_MM and counts['none_in_view'] == 0
    return ok, (f'{label}: {len(errs)} recovered, workspace error median {med:.2f} mm, worst {worst:.2f} mm'
                f' (95th pct {np.percentile(errs, 95):.2f}); board fully in view but no pose: {counts["none_in_view"]}'
                f'; board partly out of view: {counts["partial"]} ({counts["partial_ok"]} of them recovered)')


# ------------------------------------------------------------------------------------------------------ the tests
def t_page(ctx):
    out = tempfile.mkdtemp(prefix='marker_page_')
    pdf, png = mk.write_page(out)
    raw = open(pdf, 'rb').read().decode('latin-1')
    box = [float(v) for v in raw.split('/MediaBox [')[1].split(']')[0].split()]
    w_mm, h_mm = (box[2] - box[0]) / 72 * 25.4, (box[3] - box[1]) / 72 * 25.4
    from PIL import Image
    im = Image.open(png)
    a = np.array(im.convert('L'))
    y = int(mk.RULER_MM[2] * mk.PX_PER_MM) - 30                       # through the ticks, above the line
    xs = np.where(a[y, int(50 * mk.PX_PER_MM):int(160 * mk.PX_PER_MM)] < 128)[0] + int(50 * mk.PX_PER_MM)
    runs = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
    ends = (runs[0].mean(), runs[-1].mean())                           # the 0 and 100 mm end ticks
    ruler_mm = (ends[1] - ends[0]) / mk.PX_PER_MM
    det = mk.detect(np.array(im.convert('L')))
    bx, by = mk.BOARD_AT_MM
    exp = mk.BOARD_XY * 1000 * mk.PX_PER_MM + np.array([bx, by]) * mk.PX_PER_MM - 0.5
    e = np.linalg.norm(det['uv'] - exp[det['ids']], axis=1).max() if det['n'] else np.inf
    ok = abs(w_mm - 210) < 0.01 and abs(h_mm - 297) < 0.01 and abs(ruler_mm - 100) < 0.05 and det['n'] == 24 and e < 0.1
    ctx['page_png'] = png
    return ok, (f'{pdf}: page {w_mm:.2f} x {h_mm:.2f} mm (A4 210 x 297), ruler {ruler_mm:.2f} mm between its end ticks, '
                f'{im.size[0]}x{im.size[1]} px at {im.info.get("dpi", ("?",))[0]:.0f} dpi; the board found on the page '
                f'image: {det["n"]}/24 corners, worst {e:.3f} px from where they were drawn')


def t_register(ctx):
    sc = Scene()
    d = tempfile.mkdtemp(prefix='marker_reg_')
    try:
        m, rep = registered(sc, d)
        tr = sc.truth
        dpos = 1e3 * np.linalg.norm(np.array(m['origin'][:2]) - tr['origin'][:2])
        far = mk.board_to_robot(m, mk.BOARD_XY[[-1]])[0] - mk.board_to_robot(tr, mk.BOARD_XY[[-1]])[0]
        dyaw = np.degrees(m['yaw'] - tr['yaw'])
        dscale = 100 * (m['scale'] - tr['scale'])
        new, rep2 = mk.camera_from_marker(sc.render(CAM0), CAM0, d)
        ok = dpos < 1.0 and 1e3 * np.linalg.norm(far[:2]) < 1.0 and abs(dyaw) < 0.2 and abs(dscale) < 0.3 \
            and new is CAM0 and rep2['view_shift_px'] < 1.0
        ctx['reg_dir'] = d
        return ok, (f'board origin {dpos:.2f} mm off, far corner {1e3 * np.linalg.norm(far[:2]):.2f} mm off, turned '
                    f'{dyaw:+.3f} deg, square {m["square_mm"]:.3f} mm (true 35.000, {dscale:+.3f} %); '
                    f'{rep["corners"]}/24 corners, fit {rep["reprojection_px"]:.2f} px; warnings: {rep["warnings"]}. '
                    f'Same camera, a new frame: {"unchanged (cam returned)" if new is CAM0 else "MOVED"}, view shift '
                    f'{rep2["view_shift_px"]:.2f} px, table {rep2["table_shift_mm"]:.2f} mm, sigma {rep2["sigma_mm"]} mm')
    finally:
        sc.close()


def t_moves(ctx, n=24):
    sc = Scene()
    d = tempfile.mkdtemp(prefix='marker_mv_')
    try:
        registered(sc, d)
        errs, reps, cnt = run_moves(sc, d, n, np.random.default_rng(7), 'moves')
        ok, msg = judge(errs, cnt, f'{n} camera moves (2-5 cm, 2-5 deg)')
        good = [r for r in reps if 'reason' not in r]
        shift = np.median([r['view_shift_px'] for r in good])
        stale = np.median([r['table_shift_mm'] for r in good])
        rms = np.median([r['reprojection_px'] for r in good])
        msg += (f'; the view moved {shift:.0f} px (median; the old calibration would be {stale:.0f} mm off), corners '
                f'used {np.median([r["used"] for r in good]):.0f}, reprojection {rms:.2f} px, predicted sigma '
                f'{np.median([r["sigma_mm"] for r in good]):.2f} mm')
        # small nudges (a few mm, under a degree): the camera is followed, or kept when the view moved under 1 px
        rng = np.random.default_rng(8)
        e_n, kept = [], 0
        for _ in range(12):
            true = moved(CAM0, rng, (0.001, 0.006), (0.1, 0.8))
            new, rep = mk.camera_from_marker(sc.render(true), CAM0, d)
            kept += new is CAM0
            e_n.append(ws_err_mm(true, new) if new is not None else np.full(len(mk.WORKSPACE), np.inf))
        e_n = np.array(e_n)
        ok_n = np.median(e_n) < TARGET_MEDIAN_MM and e_n.max() < TARGET_WORST_MM
        msg += (f' | 12 small nudges (1-6 mm, 0.1-0.8 deg): workspace error median {np.median(e_n):.2f} mm, worst '
                f'{e_n.max():.2f} mm ({kept} kept as unmoved)')
        # big turns (6-10 deg): the board may leave the picture; a camera returned must be right
        e_b, nones, partial = [], 0, 0
        rng = np.random.default_rng(9)
        for _ in range(12):
            true = moved(CAM0, rng, (0.02, 0.06), (6, 10))
            new, rep = mk.camera_from_marker(sc.render(true), CAM0, d)
            partial += not board_in_view(true, sc.truth)
            if new is None:
                nones += 1
                continue
            e_b.append(ws_err_mm(true, new))
        e_b = np.array(e_b)
        worst_b = float(e_b.max()) if len(e_b) else 0.0
        ok_b = worst_b < TARGET_WORST_MM
        msg += (f' | 12 big moves (2-6 cm, 6-10 deg; board partly out of the picture in {partial}): {len(e_b)} '
                f'recovered (median {np.median(e_b) if len(e_b) else 0:.2f} mm, worst {worst_b:.2f} mm), {nones} None')
        return ok and ok_n and ok_b, msg
    finally:
        sc.close()


def t_scaled(ctx):
    oks, msgs = [], []
    for s in (0.97, 1.03):
        sc = Scene(scale=s)
        d = tempfile.mkdtemp(prefix=f'marker_s{s}_')
        try:
            m, rep = registered(sc, d)
            meas_ok = abs(m['scale'] - s) < 0.003
            errs, reps, cnt = run_moves(sc, d, 10, np.random.default_rng(int(s * 100)), 'scaled')
            ok, msg = judge(errs, cnt, '10 camera moves')
            oks.append(ok and meas_ok)
            msgs.append(f'printed at {100 * s:.0f} %: square measured {m["square_mm"]:.3f} mm (true {35 * s:.3f}, '
                        f'{100 * (m["scale"] / s - 1):+.2f} %); {msg}')
        finally:
            sc.close()
    return all(oks), ' | '.join(msgs)


def t_light(ctx):
    sc = Scene()
    d = tempfile.mkdtemp(prefix='marker_light_')
    oks, msgs = [], []
    try:
        registered(sc, d)                                     # registered in normal light
        rng = np.random.default_rng(11)
        for kind in ('dim', 'bright', 'warm', 'cool'):
            sc.light(kind)
            errs, reps, cnt = run_moves(sc, d, 6, rng, kind)
            ok, msg = judge(errs, cnt, '6 moves')
            good = [r for r in reps if 'reason' not in r]
            corners = f'{min(r["corners"] for r in good)}-{max(r["corners"] for r in good)}' if good else '-'
            oks.append(ok)
            msgs.append(f'{kind}: corners {corners}, {msg}')
        sc.light('normal')
        sc.webcam = dict(noise=4.0, blur=1.4, q=55)
        errs, reps, cnt = run_moves(sc, d, 6, rng, 'blurry')
        sc.webcam = {}
        ok, msg = judge(errs, cnt, '6 moves')
        good = [r for r in reps if 'reason' not in r]
        oks.append(ok)
        msgs.append(f'a blurrier, noisier, more compressed webcam (blur 1.4 px, noise 4, JPEG 55): corners '
                    f'{min(r["corners"] for r in good) if good else "-"}-{max(r["corners"] for r in good) if good else "-"}'
                    f', {msg}')
        return all(oks), ' | '.join(msgs)
    finally:
        sc.close()


def arm_pose(p):
    kin = Kin()
    p = np.asarray(p, float)
    q, _, _ = kin.rb.ik(p, topdown_R(np.arctan2(p[1], p[0]) + np.pi / 2),
                        np.r_[-np.arctan2(p[1], p[0]), -0.2, 0.8, 1.0, 0, 0], w_rot=0.08, iters=200)
    return q


def t_occlusion(ctx):
    """Part of the board covered: a pose is required. Most of it covered: a good pose or None, never a bad one."""
    sc = Scene()
    d = tempfile.mkdtemp(prefix='marker_occ_')
    oks, msgs = [], []
    try:
        registered(sc, d)
        rng = np.random.default_rng(13)
        q_half, q_some = arm_pose((0.30, -0.05, 0.12)), arm_pose((0.32, 0.0, 0.15))
        b = mk.board_to_robot(sc.truth, mk.BOARD_XY)

        def setup(arm=None, box=None, mug=None):
            def f(s):
                s.clear()
                if arm is not None:
                    s.d.qpos[:6] = arm
                if box is not None:
                    s.put('box', np.r_[box, 0.05])
                if mug is not None:
                    s.put('mug', np.r_[mug, 0.045])
            return f
        box_edge = b[3][:2] + [0.0, -0.02]                    # a box (6 x 5 x 10 cm) on the board's edge
        mug_front = b[0][:2] + [-0.06, 0.02]                  # a mug (8 cm wide, 9 cm tall) in front of the page
        cases = [('the arm over part of the board', setup(arm=q_some), True),
                 ('a box standing on the board\'s edge', setup(box=box_edge), True),
                 ('a mug in front of the page', setup(mug=mug_front), True),
                 ('the arm and the mug', setup(arm=q_some, mug=mug_front), True),
                 ('heavy: the arm over half the board', setup(arm=q_half), False),
                 ('heavy: a box and a mug on the board', setup(box=b[7][:2], mug=b[16][:2]), False)]
        for label, f, must in cases:
            errs, reps, cnt = run_moves(sc, d, 5, rng, label, extra=f)
            good = [r for r in reps if 'reason' not in r]
            corners = f'{min(r["used"] for r in good)}-{max(r["used"] for r in good)}' if good else '-'
            if must:
                ok, msg = judge(errs, cnt, '5 moves')
            else:                                             # None is fine; a camera returned must be right
                worst = float(errs.max()) if len(errs) else 0.0
                ok = worst < TARGET_WORST_MM
                why = sorted({r['reason'] for r in reps if 'reason' in r})
                msg = (f'5 moves: {len(errs)} recovered (worst {worst:.2f} mm), {5 - len(errs)} None '
                       f'({"; ".join(why)})')
            oks.append(ok)
            msgs.append(f'{label}: corners used {corners} of 24, {msg}')
        sc.clear()
        sc.d.qpos[:6] = q_some
        sc.put('mug', np.r_[mug_front, 0.045])
        ctx['occ_example'] = os.path.join(d, 'arm_and_mug.jpg')
        cv2.imwrite(ctx['occ_example'], sc.render(CAM0))
        sc.clear()
        return all(oks), ' | '.join(msgs)
    finally:
        sc.close()


def t_unseen(ctx):
    sc = Scene()
    d = tempfile.mkdtemp(prefix='marker_unseen_')
    out, oks = [], []
    try:
        new, rep = mk.camera_from_marker(sc.render(CAM0), CAM0, tempfile.mkdtemp())     # nothing registered
        oks.append(new is None and 'marker.json' in rep.get('reason', ''))
        out.append(f'no marker.json -> {rep.get("reason")!r}')
        registered(sc, d)
        for a in (22, -22):                                  # turned 22 deg, the board out of the picture
            R = cv2.Rodrigues(np.array([np.radians(a), 0, 0]))[0] @ CAM0.R
            away = CamModel(CAM0.K, CAM0.dist, R, -R @ CAM0.center, CAM0.size, {})
            uv = away.project(mk.board_to_robot(sc.truth, mk.BOARD_XY))
            if not ((uv > 0) & (uv < [W, H])).all(1).any():
                break
        cases = []
        sc.page_visible(False)
        cases.append(('page gone', sc.render(CAM0)))
        sc.page_visible(True)
        cases.append(('camera turned away', sc.render(away)))
        sc.light('off')
        cases.append(('lights off', sc.render(CAM0)))
        sc.light('normal')
        sc.put('sheet', np.r_[sc.ctr[:2], 0.002])
        cases.append(('page covered by a sheet', sc.render(CAM0)))
        sc.clear()
        for label, img in cases:
            new, rep = mk.camera_from_marker(img, CAM0, d)
            oks.append(new is None and bool(rep.get('reason')))
            out.append(f'{label} -> {"None" if new is None else "A CAMERA"}: {rep.get("reason")!r}')
        return all(oks), ' | '.join(out)
    finally:
        sc.close()


def t_paper(ctx):
    sc = Scene()
    out, oks = [], []
    try:
        refs = {}
        for kind in ('normal', 'bright', 'dim', 'warm', 'cool'):
            sc.light(kind)
            img = sc.render(CAM0)
            refs[kind] = r = mk.paper_reference(img, mk.detect(img))
            out.append(f'{kind}: white {r["white_bgr"]} black {r["black_bgr"]} clipped {r["white_clipped"]} '
                       f'({r["clipped_frac"]:.2f})')
        sc.light('normal')
        b = mk.board_to_robot(sc.truth, mk.BOARD_XY)
        sc.put('box', np.r_[b[0][:2] + [0.0, 0.02], 0.05])          # a box on the board's corner and its margin
        img = sc.render(CAM0)
        refs['covered'] = r = mk.paper_reference(img, mk.detect(img))
        sc.clear()
        out.append(f'a box over a corner: white {r["white_bgr"]} black {r["black_bgr"]}')
        # the reference from the camera model (marker.json) instead of a detection
        d = tempfile.mkdtemp(prefix='marker_paper_')
        registered(sc, d)
        r_cam = mk.paper_reference(sc.render(CAM0), CAM0, d)
        n, wb = refs['normal'], refs['warm']
        oks += [not n['white_clipped'] and n['contrast'] > 100, refs['bright']['white_clipped'],
                refs['dim']['contrast'] > 25 and not refs['dim']['white_clipped'],
                wb['white_bgr'][2] > 1.4 * wb['white_bgr'][0], refs['cool']['white_bgr'][0] > refs['cool']['white_bgr'][2],
                max(abs(a - c) for a, c in zip(refs['covered']['white_bgr'], n['white_bgr'])) < 8,
                max(abs(a - c) for a, c in zip(r_cam['white_bgr'], n['white_bgr'])) < 8]
        out.append(f'from the camera model: white {r_cam["white_bgr"]}')
        return all(oks), ' | '.join(out)
    finally:
        sc.close()


class FakeUVC:
    def __init__(self, exposure=4500, lo=1, hi=10000):
        self.v, self.lo, self.hi, self.sets = dict(ae_mode=8, exposure=exposure), lo, hi, []

    def info(self, name):
        return dict(now=self.v[name], min=self.lo, max=self.hi, step=1, default=150)

    def get(self, name):
        return self.v[name]

    def set(self, name, value):
        if name == 'exposure' and not self.lo <= value <= self.hi:
            raise OSError('LIBUSB_ERROR_PIPE')
        self.v[name] = int(value)
        self.sets.append((name, int(value)))


class FakeWebcam:
    """Frames of a fixed scene whose brightness follows the exposure: linear light times exposure, a webcam's gamma,
    clipped at 255; a new exposure shows two frames later; in auto mode it exposes as auto_e."""

    def __init__(self, img, uvc, e_ref=1000, auto_e=2500, lag=2, rng=None):
        self.lin = (img.astype(np.float32) / 255) ** 2.2
        self.uvc, self.e_ref, self.auto_e, self.lag = uvc, e_ref, auto_e, lag
        self.hist, self.rng = [], rng or np.random.default_rng(0)

    def read(self):
        self.hist.append(self.uvc.v['exposure'] if self.uvc.v['ae_mode'] == 1 else self.auto_e)
        e = self.hist[max(0, len(self.hist) - 1 - self.lag)]
        x = 255 * np.clip(self.lin * e / self.e_ref, 0, 1) ** (1 / 2.2)
        return webcam_like(x, self.rng)


def t_exposure(ctx):
    sc = Scene()
    try:
        base = sc.render(CAM0, raw=True)
    finally:
        sc.close()
    out, oks = [], []
    for e0 in (4500, 150, 20):
        u = FakeUVC(exposure=e0)
        r = mk.meter_exposure(FakeWebcam(base, u).read, u, say=lambda *a: None)
        oks.append(r['ok'] and u.v['ae_mode'] == 1 and len(r['steps']) <= 8)
        out.append(f'from {e0}: {"ok" if r["ok"] else "NOT ok"} exposure {r["exposure"]}, white {r.get("white")} in '
                   f'{len(r["steps"])} steps ({", ".join(str(s["exposure"]) + ("c" if s["clipped"] else "") for s in r["steps"])})')
    u = FakeUVC(exposure=150, lo=100, hi=120)                          # cannot reach: stops at the limit, says so
    r = mk.meter_exposure(FakeWebcam(base, u).read, u, say=lambda *a: None)
    oks.append(not r['ok'] and 'limit' in r.get('reason', ''))
    out.append(f'limited exposure range: {r.get("reason")!r}')
    return all(oks), ' | '.join(out)


def t_arm(ctx):
    sc = Scene()
    d = tempfile.mkdtemp(prefix='marker_arm_')
    kin = Kin()
    out, oks = [], []
    try:
        registered(sc, d)
        CAM0.save(os.path.join(d, 'camera.json'))
        cv2.imwrite(os.path.join(d, 'camera_ref.jpg'), sc.render(CAM0))
        rng = np.random.default_rng(17)
        # the camera moved: the arm at rest moves in the picture as the board says
        for k, (dist, turn) in enumerate((((0.02, 0.05), (2, 5)),) * 3 + (((0.002, 0.006), (0.3, 0.8)),) * 2):
            true = moved(CAM0, rng, dist, turn)
            img = sc.render(true)
            new, rep = mk.camera_from_marker(img, CAM0, d, still_px=0.0)
            a = mk.arm_agrees(CAM0, new, kin, OWNER_REST, img, cv2.imread(os.path.join(d, 'camera_ref.jpg')))
            oks.append(a['verdict'] == 'agrees')
            out.append(f'camera moved {rep["camera_moved_mm"]:.0f} mm/{rep["camera_turned_deg"]:.1f} deg: {a["verdict"]}, '
                       f'{a["why"]} (arm predicted {a["predicted_px"]} px, measured {a.get("measured_px")})')
        # the page moved, the camera did not
        for dxy, dyaw in (((0.015, -0.01), 4.0), ((-0.006, 0.004), 1.5)):
            sc.move_page(dxy, dyaw)
            img = sc.render(CAM0)
            new, rep = mk.camera_from_marker(img, CAM0, d)
            if new is None or new is CAM0:
                oks.append(False)
                out.append(f'page moved {dxy}, {dyaw} deg: camera_from_marker gave {rep}')
                continue
            a = mk.arm_agrees(CAM0, new, kin, OWNER_REST, img, cv2.imread(os.path.join(d, 'camera_ref.jpg')))
            oks.append(a['verdict'] == 'page_moved')
            out.append(f'page moved {1000 * np.hypot(*dxy):.0f} mm/{dyaw} deg (the board says the view moved '
                       f'{rep["view_shift_px"]:.0f} px): {a["verdict"]}, {a["why"]} (arm predicted {a["predicted_px"]} '
                       f'px, measured {a.get("measured_px")})')
        # camera_at_start, all together: a page moved -> the fallback; a camera moved -> camera.json follows
        called = []
        said = []
        got = mk.camera_at_start(CAM0, img, d, kin=kin, q0=OWNER_REST, log={},
                                 fallback=lambda: called.append(1) or CAM0, say=said.append)
        oks.append(got is CAM0 and called == [1])
        out.append(f'camera_at_start, page moved: fell back = {bool(called)} ({said[-1][:60]}...)')
        sc.move_page()
        true = moved(CAM0, rng)
        img = sc.render(true)
        log = {}
        got = mk.camera_at_start(CAM0, img, d, kin=kin, q0=OWNER_REST, log=log, fallback=lambda: None,
                                 say=said.append)
        saved = CamModel.load(os.path.join(d, 'camera.json'))
        e = ws_err_mm(true, saved)
        oks.append(got is not None and got is not CAM0 and np.median(e) < 2 and e.max() < 5)
        out.append(f'camera_at_start, camera moved: camera.json updated, workspace error median {np.median(e):.2f} mm, '
                   f'worst {e.max():.2f} mm')
        return all(oks), ' | '.join(out)
    finally:
        sc.close()


def t_real(ctx, newest=300):
    files = sorted(set(glob.glob(os.path.join(CALIB, '*.jpg')) + glob.glob(os.path.join(CALIB, '*.png')) +
                       glob.glob(os.path.join(CALIB, 'runs', '**', '*.jpg'), recursive=True) +
                       glob.glob(os.path.join(CALIB, 'runs', '**', '*.png'), recursive=True)),
                   key=os.path.getmtime, reverse=True)
    n_all, files = len(files), files[:newest]
    hits = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        det = mk.detect(img)
        if det['n'] >= mk.MIN_CORNERS:
            hits.append((f, det['n']))
    if not hits:
        return None, (f'none of the {len(files)} newest of the {n_all} real frames in home_calib/ and home_calib/runs/ '
                      f'shows the board: skipped')
    out = []
    for f, n in hits[:5]:
        img = cv2.imread(f)
        try:
            m, rep = mk.register(img, CAM0, d=None, save=False)
            out.append(f'{os.path.relpath(f, ROOT)}: {n} corners, square measured {m["square_mm"]:.2f} mm, fit '
                       f'{rep["reprojection_px"]:.2f} px')
        except RuntimeError as e:
            out.append(f'{os.path.relpath(f, ROOT)}: {n} corners, {e}')
    return True, ' | '.join(out)


TESTS = dict(page=t_page, register=t_register, moves=t_moves, scaled=t_scaled, light=t_light, occlusion=t_occlusion,
             unseen=t_unseen, paper=t_paper, exposure=t_exposure, arm=t_arm, real=t_real)


def main():
    names = sys.argv[1:] or list(TESTS)
    ctx, res = {}, []
    tmp = tempfile.TemporaryDirectory(prefix='test_marker_')           # every scratch file of the run goes here
    tempfile.tempdir = tmp.name
    for name in names:
        t0 = time.time()
        try:
            ok, msg = TESTS[name](ctx)
        except Exception:
            ok, msg = False, traceback.format_exc()
        tag = 'SKIP' if ok is None else 'PASS' if ok else 'FAIL'
        res.append(tag)
        print(f'{tag} {name:9s} ({time.time() - t0:5.1f} s) {msg}', flush=True)
    tempfile.tempdir = None
    tmp.cleanup()
    print(f'\nsummary: {res.count("PASS")} passed, {res.count("FAIL")} failed, {res.count("SKIP")} skipped '
          f'(of {len(res)})')
    return 1 if 'FAIL' in res else 0


if __name__ == '__main__':
    sys.exit(main())
