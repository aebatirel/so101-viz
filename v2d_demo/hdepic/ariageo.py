"""Aria geometry for HD-EPIC clips: RGB fisheye (FisheyeRadTanThinPrism / Fisheye624) projection and unprojection,
SLAM world-from-device poses, MPS hand points, and the mp4 -> device-clock map.

Conventions
- Calibration is for the 2880x2880 sensor; the HD-EPIC mp4 is 1408x1408. Two candidate rescalings are kept
  (SCALES); which one fits is decided by measurement (epipolar residual on tracked static points), not assumed.
- Raw Aria RGB frames are stored rotated; HD-EPIC mp4 frames are upright. ROT says how to map an mp4 pixel to a
  raw-sensor pixel (also decided by measurement).
"""
import csv
import json

import numpy as np


def quat_to_R(qx, qy, qz, qw):
    q = np.array([qw, qx, qy, qz], float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Fisheye624:
    def __init__(self, params, scale=1.0, offset=0.0):
        p = np.asarray(params, float)
        self.f = p[0] * scale
        self.c = p[1:3] * scale - offset
        self.k = p[3:9]
        self.p = p[9:11]
        self.s = p[11:15]

    def distort(self, ab):
        """normalised pinhole coords (N,2) -> distorted normalised coords (N,2)."""
        r = np.linalg.norm(ab, axis=1)
        th = np.arctan(r)
        t2 = th * th
        rad = 1 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * (self.k[3] + t2 * (self.k[4] + t2 * self.k[5])))))
        divr = np.where(r < 1e-9, 1.0, th / np.maximum(r, 1e-12))
        xr = (rad * divr)[:, None] * ab
        r2 = (xr ** 2).sum(1)
        temp = 2 * (xr @ self.p)
        uv = xr + temp[:, None] * xr + r2[:, None] * self.p[None]
        r4 = r2 * r2
        uv[:, 0] += self.s[0] * r2 + self.s[1] * r4
        uv[:, 1] += self.s[2] * r2 + self.s[3] * r4
        return uv

    def project(self, P):
        """camera-frame points (N,3) -> raw-sensor pixels (N,2); NaN behind the camera."""
        P = np.atleast_2d(P)
        ab = P[:, :2] / P[:, 2:3]
        uv = self.f * self.distort(ab) + self.c
        uv[P[:, 2] <= 1e-6] = np.nan
        return uv

    def unproject(self, uv, iters=30):
        """raw-sensor pixels (N,2) -> unit rays (N,3) in the camera frame (Newton on the normalised coords)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        tgt = (uv - self.c) / self.f
        rd = np.linalg.norm(tgt, axis=1)
        th = rd.copy()                                   # equidistant start: theta ~ r_d
        ab = tgt * (np.tan(np.clip(th, 0, 1.5)) / np.maximum(rd, 1e-12))[:, None]
        eps = 1e-6
        for _ in range(iters):
            e = self.distort(ab) - tgt
            J = np.empty((len(ab), 2, 2))
            for j in range(2):
                d = np.zeros(2); d[j] = eps
                J[:, :, j] = (self.distort(ab + d) - self.distort(ab - d)) / (2 * eps)
            ab = ab - np.linalg.solve(J, e[..., None])[..., 0]
        v = np.c_[ab, np.ones(len(ab))]
        return v / np.linalg.norm(v, axis=1, keepdims=True)


# 1408 mode vs the 2880 calibration: (scale, offset) candidates
SCALES = {'half_crop16': (0.5, 16.0), 'ratio': (1408 / 2880, 0.0)}
W = 1408


def mp4_to_raw(uv, rot):
    """mp4 (upright) pixel -> raw sensor pixel. rot in {'cw','ccw','none'}: how the raw image was rotated to make
    the mp4 (np.rot90 k=-1 is 'cw')."""
    u, v = uv[:, 0], uv[:, 1]
    if rot == 'none':
        return uv.copy()
    if rot == 'cw':    # mp4 = rot90(raw, k=-1): mp4[v_m, u_m] = raw[W-1-u_m, v_m]  -> raw (u_r, v_r) = (v_m, W-1-u_m)
        return np.c_[v, W - 1 - u]
    if rot == 'ccw':   # mp4 = rot90(raw, k=1): mp4[v_m, u_m] = raw[u_m, W-1-v_m] -> raw (u_r, v_r) = (W-1-v_m, u_m)
        return np.c_[W - 1 - v, u]
    raise ValueError(rot)


def raw_to_mp4(uv, rot):
    u, v = uv[:, 0], uv[:, 1]
    if rot == 'none':
        return uv.copy()
    if rot == 'cw':
        return np.c_[W - 1 - v, u]
    if rot == 'ccw':
        return np.c_[v, W - 1 - u]
    raise ValueError(rot)


def T_from(tq):
    t, q = tq['Translation'], tq['UnitQuaternion']
    T = np.eye(4)
    T[:3, :3] = quat_to_R(q[1][0], q[1][1], q[1][2], q[0])
    T[:3, 3] = t
    return T


def load_rgb_calib(path, t_us=None):
    """(params, T_device_camera) of the RGB camera from online_calibration.jsonl lines (nearest to t_us)."""
    best = None
    for line in open(path):
        d = json.loads(line)
        if best is None or (t_us is not None and abs(d['tracking_timestamp_us'] - t_us) < abs(best['tracking_timestamp_us'] - t_us)):
            best = d
    c = [c for c in best['CameraCalibrations'] if c['Label'] == 'camera-rgb'][0]
    return c['Projection']['Params'], T_from(c['T_Device_Camera']), best['tracking_timestamp_us']


class Traj:
    def __init__(self, path):
        r = list(csv.DictReader(open(path)))
        self.t = np.array([int(x['tracking_timestamp_us']) for x in r], np.int64)
        self.p = np.array([[float(x['tx_world_device']), float(x['ty_world_device']), float(x['tz_world_device'])] for x in r])
        self.q = np.array([[float(x[k + '_world_device']) for k in ('qx', 'qy', 'qz', 'qw')] for x in r])
        self.g = np.array([float(r[0]['gravity_x_world']), float(r[0]['gravity_y_world']), float(r[0]['gravity_z_world'])])

    def T_world_device(self, t_us):
        i = int(np.clip(np.searchsorted(self.t, t_us), 1, len(self.t) - 1))
        i = i if abs(self.t[i] - t_us) < abs(self.t[i - 1] - t_us) else i - 1
        T = np.eye(4)
        T[:3, :3] = quat_to_R(*self.q[i])
        T[:3, 3] = self.p[i]
        return T, abs(int(self.t[i]) - int(t_us))


def load_time_map(path):
    r = list(csv.DictReader(open(path)))
    mp4 = np.array([float(x['mp4_time_ns']) for x in r])
    dev = np.array([float(x['vrs_device_time_ns']) for x in r])
    return mp4, dev


def load_hands(path):
    r = list(csv.DictReader(open(path)))
    t = np.array([int(x['tracking_timestamp_us']) for x in r], np.int64)
    out = {'t': t}
    for s in ('left', 'right'):
        out[s + '_conf'] = np.array([float(x[s + '_tracking_confidence']) for x in r])
        for part in ('wrist', 'palm'):
            out[f'{s}_{part}'] = np.array([[float(x[f't{a}_{s}_{part}_device']) for a in 'xyz'] for x in r])
    return out
