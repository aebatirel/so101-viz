"""The steps of the home kit as functions, shared by the step scripts (you at the keyboard) and by the simulated
test (a scripted person). `user` asks for hand actions and clicks; `say` prints."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .rig import DIRECTIONS, MOTORS, JointMap
from .vision import CamModel, Colour, ObjectSpec, detect


# ----------------------------------------------------------------------------------------------- step 1: joints
def measure_joint_map(arm, user, say=print):
    """Torque off; you hold the arm in the calibration pose, then move each joint a little in a stated direction.
    The reading in the calibration pose is each joint's zero, the direction of the change is its sign."""
    arm.torque(False)
    user.ask('calib_pose',
             "Hold the arm in LeRobot's calibration pose (the one from `lerobot-calibrate`): upper arm straight up,\n"
             "forearm pointing forward and level, gripper straight ahead and level with the moving jaw on top.\n"
             "Line it up by eye as well as you can; step 3 refines what matters.")
    obs0 = arm.read()
    zero = [obs0[f'{m}.pos'] for m in MOTORS]
    sign, deltas = [], []
    for j, m in enumerate(MOTORS):
        for attempt in range(3):
            before = arm.read()[f'{m}.pos']
            user.ask(f'move:{j}', f'Joint {j + 1} ({m}): {DIRECTIONS[m]}, by about 30-40 degrees. '
                                  f'Keep the other joints still.')
            delta = arm.read()[f'{m}.pos'] - before
            if abs(delta) >= 8:
                break
            say(f'  {m} changed by only {delta:.1f} deg; move it further, please')
        else:
            raise RuntimeError(f'{m} does not respond; check the cable and the LeRobot calibration')
        sign.append(float(np.sign(delta)))
        deltas.append(round(delta, 1))
    user.ask('grip_closed', 'Close the gripper fully by hand.')
    closed = arm.read()['gripper.pos']
    user.ask('grip_open', 'Open the gripper fully by hand.')
    opened = arm.read()['gripper.pos']
    if abs(opened - closed) < 20:
        raise RuntimeError(f'the gripper reading hardly changed ({closed:.0f} -> {opened:.0f})')
    jm = JointMap(sign=sign, zero_deg=[round(z, 2) for z in zero], grip_closed=round(closed, 1),
                  grip_open=round(opened, 1), notes=dict(moves_deg=deltas))
    say('  signs ' + ', '.join(f'{m} {"+" if s > 0 else "-"}' for m, s in zip(MOTORS, sign)))
    say('  zero  ' + ', '.join(f'{m} {z:.1f}' for m, z in zip(MOTORS, zero)))
    say(f'  gripper closed {closed:.0f}, open {opened:.0f}')
    return jm


# ------------------------------------------------------------------------------------- step 3: camera to robot
def collect_touches(arm, cam, user, jmap, n, say=print):
    """Torque off; you touch n markers on the table with the fixed jaw's tip; then the arm goes out of view and
    you click the markers in the same order. Returns the joint angles (model rad), the clicks and the image."""
    arm.torque(False)
    Q = []
    for k in range(n):
        user.ask(f'touch:{k}', f'Marker {k + 1}/{n}: rest the tip of the FIXED jaw (the finger that does not move) '
                               f'on the centre of marker {k + 1}, touching the table.')
        Q.append(jmap.to_q(arm.read()))
    user.ask('rest', 'Fold the arm back to its rest position, out of the camera view.')
    img = cam.read()
    uv = user.click(img, n, f'Click the centres of the {n} markers, in the same order (1 first).', key='stickers')
    return np.array(Q), np.asarray(uv, float), img


def refine_zeros(kin, jmap, Q, sigma_deg=3.0, joints=(1, 2, 3)):
    """The fingertip touched the table (z = 0) every time. Adjust the zeros of shoulder lift, elbow and wrist flex
    so that it does, within a prior of a few degrees. Returns the new map and a report."""
    tip_z = lambda d: np.array([kin.tip(q + np.bincount(joints, d, 6))[2] for q in Q])
    w = 0.002 / np.radians(sigma_deg)                    # sigma_deg of offset costs as much as 2 mm of height
    res = least_squares(lambda d: np.r_[tip_z(d), w * d], np.zeros(len(joints)))
    before, after = tip_z(np.zeros(len(joints))), tip_z(res.x)
    jm = JointMap(**{**jmap.__dict__, 'zero_deg': list(jmap.zero_deg), 'notes': dict(jmap.notes)})
    for j, dj in zip(joints, res.x):
        jm.zero_deg[j] = round(jm.zero_deg[j] - jm.sign[j] * np.degrees(dj), 2)
    jm.notes['refined_by_touches_deg'] = {MOTORS[j]: round(float(np.degrees(dj)), 2) for j, dj in zip(joints, res.x)}
    rep = dict(tip_height_before_mm=(before * 1000).round(1).tolist(), tip_height_after_mm=(after * 1000).round(1).tolist(),
               offsets_deg=jm.notes['refined_by_touches_deg'])
    return jm, rep


def _fit_camera(P, uv, size, lens):
    P = np.asarray(P, np.float64)
    uv = np.asarray(uv, np.float64)
    if lens is not None:
        K, dist = lens[0].copy(), np.ravel(lens[1]).copy()
        ok, rvec, tvec = cv2.solvePnP(P, uv, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        ok, rvec, tvec = cv2.solvePnP(P, uv, K, dist, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    else:
        # no lens calibration: estimate the focal length from the same points (one oblique view of a plane fixes it
        # when the principal point is taken at the image centre and the lens distortion is ignored)
        W, H = size
        K0 = np.array([[0.8 * W, 0, W / 2 - 0.5], [0, 0.8 * W, H / 2 - 0.5], [0, 0, 1]])
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
                 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        Pz = P.copy()
        Pz[:, 2] = 0.0                                      # the markers are on the table
        _, K, dist, rv, tv = cv2.calibrateCamera([Pz.astype(np.float32)], [uv.astype(np.float32)], (W, H), K0,
                                                 np.zeros(5), flags=flags)
        rvec, tvec = rv[0], tv[0]
        ok, rvec, tvec = cv2.solvePnP(P, uv, K, dist, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        dist = np.ravel(dist)
    return CamModel(K=K, dist=np.ravel(dist), R=cv2.Rodrigues(rvec)[0], t=np.ravel(tvec), size=tuple(size))


def camera_from_touches(P, uv, size, lens=None):
    """Camera pose (and focal length, without a lens calibration) from fingertip points and their pixels.
    The accuracy is measured by leaving each marker out in turn and predicting its table position."""
    n = len(P)
    if n < (4 if lens is not None else 6):
        raise ValueError(f'need at least {4 if lens is not None else 6} markers, got {n}')
    cam = _fit_camera(P, uv, size, lens)
    rep_px = np.linalg.norm(cam.project(P) - uv, axis=1)
    loo = []
    for i in range(n):
        keep = np.arange(n) != i
        c = _fit_camera(P[keep], uv[keep], size, lens)
        loo.append(np.linalg.norm(c.on_plane(uv[i:i + 1], P[i, 2])[0, :2] - P[i, :2]))
    loo = np.array(loo)
    cam.info = dict(markers=n, lens='calibrated' if lens is not None else 'estimated from the markers',
                    focal_px=round(float(cam.K[0, 0]), 1), reprojection_px_rms=round(float(np.sqrt((rep_px ** 2).mean())), 2),
                    leave_one_out_mm_median=round(float(np.median(loo)) * 1000, 1),
                    leave_one_out_mm_max=round(float(loo.max()) * 1000, 1),
                    camera_position_m=np.round(cam.center, 3).tolist())
    return cam


def _joint_fit(kin, Q, uv, size, lens, joints, sig_deg, sig_px, sig_z):
    """Camera pose (+ focal length without a lens file) and joint-zero corrections, fitted together.

    Residuals: each fingertip touch, through the camera, must land on its click (pixels); it must lie on the table
    (z = 0); and the zero corrections stay near step 1 (prior). The table alone cannot see the wrist's zero when the
    gripper points down (an error there moves the fingertip sideways, not down), but the camera can."""
    Q, uv = np.asarray(Q, float), np.asarray(uv, float)
    nj = len(joints)
    tips = lambda d: np.array([kin.tip(q + np.bincount(joints, d, 6)) for q in Q])
    sd = np.radians(sig_deg)
    d0 = least_squares(lambda d: np.r_[tips(d)[:, 2] / sig_z, d / sd], np.zeros(nj)).x
    cam0 = _fit_camera(tips(d0), uv, size, lens)
    x0 = np.r_[cv2.Rodrigues(cam0.R)[0].ravel(), cam0.t, d0]
    if lens is None:
        x0 = np.r_[x0, np.log(cam0.K[0, 0])]
    W, H = size

    def unpack(x):
        if lens is None:
            f = np.exp(x[6 + nj])
            K, dist = np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]]), np.zeros(5)
        else:
            K, dist = np.asarray(lens[0], float), np.ravel(lens[1]).astype(float)
        return x[:3], x[3:6], x[6:6 + nj], K, dist

    def res(x):
        rv, t, d, K, dist = unpack(x)
        P = tips(d)
        px = cv2.projectPoints(P, rv, t, K, dist)[0].reshape(-1, 2)
        return np.r_[((px - uv) / sig_px).ravel(), P[:, 2] / sig_z, d / sd]

    sol = least_squares(res, x0, x_scale='jac')
    rv, t, d, K, dist = unpack(sol.x)
    return CamModel(K=K, dist=dist, R=cv2.Rodrigues(rv)[0], t=np.asarray(t, float), size=tuple(size)), d, tips(d)


def calibrate_camera_and_zeros(kin, jmap, Q, uv, size, lens=None, joints=(1, 2, 3), sigma_deg=3.0, sigma_px=1.5,
                               sigma_z_mm=1.5):
    """Step 3 in one fit: the camera, and the zeros of shoulder lift, elbow and wrist flex. Returns the new joint
    map, the camera (with an accuracy report from leaving each marker out in turn) and a report."""
    Q, uv = np.asarray(Q, float), np.asarray(uv, float)
    n = len(Q)
    if n < (4 if lens is not None else 6):
        raise ValueError(f'need at least {4 if lens is not None else 6} markers, got {n}')
    args = (size, lens, joints, sigma_deg, sigma_px, sigma_z_mm / 1000)
    cam, d, P = _joint_fit(kin, Q, uv, *args)
    rep_px = np.linalg.norm(cam.project(P) - uv, axis=1)
    loo = []
    for i in range(n):
        keep = np.arange(n) != i
        c, di, _ = _joint_fit(kin, Q[keep], uv[keep], *args)
        Pi = kin.tip(Q[i] + np.bincount(joints, di, 6))
        loo.append(np.linalg.norm(c.on_plane(uv[i:i + 1], Pi[2])[0, :2] - Pi[:2]))
    loo = np.array(loo)
    jm = JointMap(**{**jmap.__dict__, 'zero_deg': list(jmap.zero_deg), 'notes': dict(jmap.notes)})
    for j, dj in zip(joints, d):
        jm.zero_deg[j] = round(jm.zero_deg[j] - jm.sign[j] * np.degrees(dj), 2)
    jm.notes['refined_by_touches_deg'] = {MOTORS[j]: round(float(np.degrees(dj)), 2) for j, dj in zip(joints, d)}
    before = np.array([kin.tip(q)[2] for q in Q])
    cam.info = dict(markers=n, lens='calibrated' if lens is not None else 'estimated from the markers',
                    focal_px=round(float(cam.K[0, 0]), 1),
                    reprojection_px_rms=round(float(np.sqrt((rep_px ** 2).mean())), 2),
                    leave_one_out_mm_median=round(float(np.median(loo)) * 1000, 1),
                    leave_one_out_mm_max=round(float(loo.max()) * 1000, 1),
                    camera_position_m=np.round(cam.center, 3).tolist(),
                    zero_changes_deg=jm.notes['refined_by_touches_deg'])
    rep = dict(tip_height_before_mm=(before * 1000).round(1).tolist(),
               tip_height_after_mm=(P[:, 2] * 1000).round(1).tolist(), offsets_deg=jm.notes['refined_by_touches_deg'])
    return jm, cam, rep


# --------------------------------------------------------------------------------------------- step 4: object
def teach_object(img, cam, user, shape, height, width=None, length=None, name='object'):
    uv = user.click(img, 1, 'Click on the middle of the object (on its colour).', key='object')[0]
    obj = ObjectSpec(shape=shape, height=height, width=width, length=length, colour=Colour.from_patch(img, uv), name=name)
    return obj, detect(img, cam, obj)
