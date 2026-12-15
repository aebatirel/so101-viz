"""Lighting regression for the webcam finders: the real webcam frames where the objects' places are known, changed
the ways a webcam and a room change a picture, and the simulated rig's scenes rendered under other lights. Nothing
here opens the webcam or the arm.

    python -m home.test_lighting                 # everything (about 1-2 minutes)
    python -m home.test_lighting real            # the real frames only
    python -m home.test_lighting sim             # the simulated scenes only
    python -m home.test_lighting -k lid          # only the scenes or objects whose name holds 'lid'
    python -m home.test_lighting --table         # also a table: passes per object and change
    python -m home.test_lighting --fails-only    # print the FAIL lines only (and the summary)
    python -m home.test_lighting --save DIR      # overlays of the failures (and of each scene unchanged)
    python -m home.test_lighting --white         # also pass the white reference (white_bgr) where the scene has one

The real frames (home_calib, run folders), with the calibration of their day:
  - bowls (2026-12-08, automatic exposure, pink table, the green flower tray): a blue bowl on the table and in the
    tray, the orange bowl in the tray, the purple bowl on the table. The tray (find_target), the bowl (find_bowl, at
    the tray's floor when it stands in the tray, as auto.py looks) and the bowl colours not in the scene (they must
    not be found: other_bowls() would plan round them).
  - the plate (2026-12-12/13, dark red cloth, the pink plate, the white dish rack): find_plate as plate.py calls it
    (the rack's place and the arm left out), the rack's outline (rack_corners_xy, follow_rack's input) and its turn
    (fit_rack). Some frames on automatic exposure (washed-out plate), most fixed.
  - the pot and the lid (2026-12-13, black cloth, fixed exposure of home_calib/uvc.json): find_pot and find_lid as
    lid.py calls them (the arm at rest left out).
Where they are (REF): today's finders on the unchanged frames (2026-12-13, before the lighting work), checked by eye
on overlays. A result counts as found when its outline fit passes the program's own threshold (auto.MIN_FIT,
plate.MIN_FIT, lid.MIN_FIT_POT/LID; and visible >= the program's MIN_VISIBLE where it checks that); PASS when found
within TOL_MM of REF (the tray: its centroid within 10 mm and its area within 10 %; the rack's turn within 1 deg).

The changes (PERTURB), applied in linear light (the frame decoded with gamma 2.2, changed, encoded again, clipped
at 255 like a sensor): exposure/gain x0.5-1.8, gamma 0.7/1.4, white balance (per-channel gains +-25 %: warm, cool,
green, magenta), sensor noise, JPEG at quality 30, a mild blur, a vignette, an uneven light (a gradient across the
table), and mixes of these.

The simulated scenes (home/simrig.py, the owner's webcam pose): the lid scene of lid_sim.py (white lid, pale green
pot, dark table), the pour scene of pour_sim.py (yellow cup, red target) and the plate scene of plate_sim.py
(magenta plate, teal rack), rendered under the default lights, dimmer, brighter, warm, cool and from one low side.
Scored against the simulator's true places (TOL_SIM_MM).

Results (2026-12-13, 880 checks: 820 on the real frames, 60 simulated):
  - before (colours tested on the raw picture): 674 passed. tray 51/100, bowls 77/100 (orange 9/20), no false bowl
    189/200, plate 93/132, rack outline 74/120, rack turn 90/100, pot 40/52, lid 46/52, cup 4/12, target 10/12.
    Worst changes: cool and magenta white balance (18/41), evening (23/41).
  - after (lightnorm.py; finder.COLOURS for the normalised picture; find_bowl fits the outline to the 3 largest
    blobs): 861 passed. tray 93/100, bowls 96/100, no false bowl 200/200, plate 132/132, rack outline 112/120, rack
    turn 100/100, pot, lid, cup, target all. With --white (the paper's colour passed as white_bgr; bowl and simulated
    scenes): 450/460.
  - still failing: the orange bowl's tray when overexposed or recoloured gets its full outline round the bowl (the
    unchanged frame's, REF, is notched where the bowl stands: area +30-48 %); the orange bowl 6-10 mm off when the
    paper is clipped in one channel (exp1.4, bright_cool, daylight: the white balance cannot be measured); the
    purple bowl at gamma 0.7 (its inside no longer dark); the rack's outline in plate_1212 (the plate beside the
    rack joins it: plate.py could leave the found plate out, see rack_corners_xy's ignore) and at evening twice.
"""
import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore', category=RuntimeWarning)      # numpy's matmul warnings in rig.silhouette_px

CALIB = os.path.join(ROOT, 'home_calib')
TOL_MM = 5.0               # a found object this far from where it is on the unchanged frame: FAIL
TOL_TRAY_MM, TOL_TRAY_AREA = 10.0, 0.10
TOL_TURN_DEG = 1.0
TOL_SIM_MM = 6.0           # simulated scenes: from the true place (the fit's own bias included)


# ------------------------------------------------------------------------------------------------ the changes
def to_lin(img):
    return (img.astype(np.float32) / 255.0) ** 2.2


def to_u8(lin):
    return np.round(255.0 * np.clip(lin, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def _grid(shape):
    H, W = shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return (x - W / 2) / (W / 2), (y - H / 2) / (H / 2)


def apply(img, steps, seed=0):
    """img (BGR uint8) changed by steps [(kind, arg)], in order."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    for kind, a in steps:
        if kind == 'exposure':                     # gain on the light the sensor got, clipped at full scale
            out = to_u8(to_lin(out) * a)
        elif kind == 'wb':                         # per-channel gains (B, G, R) on the light
            out = to_u8(to_lin(out) * np.array(a, np.float32))
        elif kind == 'gamma':                      # the webcam's gamma setting: out = in ** a
            out = np.round(255.0 * (out.astype(np.float32) / 255.0) ** a).astype(np.uint8)
        elif kind == 'noise':                      # sensor noise, stronger in the dark (shot noise) plus a floor
            f = out.astype(np.float32)
            sd = a * (0.5 + 0.5 * np.sqrt(f / 255.0))
            out = np.clip(np.round(f + rng.normal(0, 1, f.shape).astype(np.float32) * sd), 0, 255).astype(np.uint8)
        elif kind == 'jpeg':
            out = cv2.imdecode(cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, int(a)])[1], cv2.IMREAD_COLOR)
        elif kind == 'blur':
            out = cv2.GaussianBlur(out, (0, 0), a)
        elif kind == 'vignette':                   # light falling off to (1 - a) at the corners
            x, y = _grid(out.shape)
            g = 1 - a * (x ** 2 + y ** 2) / 2
            out = to_u8(to_lin(out) * g[..., None])
        elif kind == 'gradient':                   # uneven light: a[0] at the top-left corner to a[1] at the
            x, y = _grid(out.shape)                # bottom-right one
            g = a[0] + (a[1] - a[0]) * (x + y + 2) / 4
            out = to_u8(to_lin(out) * g[..., None])
        else:
            raise ValueError(kind)
    return out


WARM, COOL = (0.75, 1.0, 1.25), (1.25, 1.0, 0.75)        # B, G, R gains
PERTURB = {
    'none': [],
    'exp0.5': [('exposure', 0.5)],
    'exp0.7': [('exposure', 0.7)],
    'exp1.4': [('exposure', 1.4)],
    'exp1.8': [('exposure', 1.8)],
    'gamma0.7': [('gamma', 0.7)],
    'gamma1.4': [('gamma', 1.4)],
    'warm': [('wb', WARM)],
    'cool': [('wb', COOL)],
    'green': [('wb', (0.85, 1.2, 0.85))],
    'magenta': [('wb', (1.15, 0.8, 1.15))],
    'noise': [('noise', 8.0)],
    'jpeg30': [('jpeg', 30)],
    'blur': [('blur', 1.5)],
    'vignette': [('vignette', 0.5)],
    'gradient': [('gradient', (0.55, 1.35))],
    'dim_warm': [('exposure', 0.6), ('wb', (0.8, 1.0, 1.2)), ('noise', 6.0), ('jpeg', 50)],
    'bright_cool': [('exposure', 1.5), ('wb', (1.2, 1.0, 0.8))],
    'evening': [('exposure', 0.55), ('wb', WARM), ('gradient', (0.7, 1.2)), ('vignette', 0.3), ('noise', 8.0),
                ('jpeg', 40)],
    'daylight': [('exposure', 1.3), ('wb', (1.2, 1.05, 0.8)), ('gradient', (1.2, 0.75)), ('gamma', 0.9)],
}


# ------------------------------------------------------------------------------------------------ results
@dataclass
class Check:
    scene: str
    obj: str
    change: str
    ok: bool
    found: bool
    err_mm: float = None
    note: str = ''
    tags: tuple = field(default_factory=tuple)

    def line(self):
        e = '' if self.err_mm is None else f'{self.err_mm:6.1f} mm'
        return (f'{"PASS" if self.ok else "FAIL"} {self.scene:22s} {self.obj:14s} {self.change:12s} '
                f'{"found" if self.found else "-----"} {e:9s} {self.note}')


def dist_mm(a, b):
    return float(np.hypot(*(np.asarray(a, float)[:2] - np.asarray(b, float)[:2]))) * 1000


def position_check(scene, obj, change, res, ref, min_fit, min_vis=None, tol=TOL_MM):
    if res is None:
        return Check(scene, obj, change, False, False, note='not found')
    fit = res.get('iou', 1.0)
    vis = res.get('visible', 1.0)
    found = fit >= min_fit and (min_vis is None or vis >= min_vis)
    err = dist_mm(res['center'], ref)
    note = f'fit {fit:.2f}' + ('' if min_vis is None else f' vis {vis:.2f}')
    if not found:
        note += ' (below the program\'s threshold)'
    return Check(scene, obj, change, found and err <= tol, found, err, note)


# ------------------------------------------------------------------------------------------------ real frames
# Today's finders on the unchanged frames (2026-12-13, before the lighting work), checked by eye on overlays.
REF = {     # bowl, plate, pot, lid, rack_outline: (x, y) m; tray: (x, y, area m2) of its outline; rack_turn: deg
    'bowl_blue_table': dict(bowl=(0.1738, -0.2472), tray=(0.2528, 0.0117, 0.07814)),
    'bowl_blue_table2': dict(bowl=(0.1596, -0.1945), tray=(0.2531, 0.0124, 0.07781)),
    'bowl_blue_tray': dict(bowl=(0.2309, 0.0056), tray=(0.2467, 0.0141, 0.08276)),
    'bowl_orange_tray': dict(bowl=(0.2225, -0.0755), tray=(0.2478, 0.0517, 0.0623)),
    'bowl_purple_table': dict(bowl=(0.1336, -0.2034), tray=(0.25, 0.0154, 0.07829)),
    'plate_ref': dict(plate=(0.2075, -0.2034), rack_outline=(0.3572, 0.0658), rack_turn=-0.1),
    'plate_auto_exp': dict(plate=(0.2308, -0.2353), rack_outline=(0.3341, 0.0498), rack_turn=-2.5),
    'plate_0039': dict(plate=(0.2076, -0.2038), rack_outline=(0.3578, 0.0669), rack_turn=0.05),
    'plate_0046': dict(plate=(0.2181, -0.2272), rack_outline=(0.3587, 0.0669), rack_turn=-0.05),
    'plate_0049': dict(plate=(0.2103, -0.2743), rack_outline=(0.3609, 0.0673), rack_turn=-0.05),
    'plate_1212': dict(plate=(0.1682, -0.1236), rack_outline=(0.3515, -0.0379), rack_turn=None),   # (that evening's
    'lid_ref': dict(pot=(0.2112, -0.0031), lid=(0.1852, -0.1394)),                                # camera is lost:
    'lid_run': dict(pot=(0.2112, -0.0031), lid=(0.1849, -0.1405)),                                 # the turn is not
}                                                                                                   # comparable)


def _load_json(name):
    return json.load(open(os.path.join(CALIB, name)))


class Real:
    """The real frames and what to look for in each: name -> (image path, camera path, kind, extra)."""
    BOWL_RUNS = (('bowl_blue_table', '20261208_213903', 'blue'), ('bowl_blue_table2', '20261208_230745', 'blue'),
                 ('bowl_blue_tray', '20261208_224421', 'blue'), ('bowl_orange_tray', '20261208_233458', 'orange'),
                 ('bowl_purple_table', '20261208_233617', 'purple'))
    PLATE_RUNS = (('plate_ref', None), ('plate_auto_exp', '20261213_001523_plate'),
                  ('plate_0039', '20261213_003942_plate'), ('plate_0046', '20261213_004659_plate'),
                  ('plate_0049', '20261213_004945_plate'), ('plate_1212', '20261212_224539_plate'))
    LID_RUNS = (('lid_ref', 'camera_ref.jpg'), ('lid_run', 'runs/20261213_014440_lid/frames/00000.jpg'))
    OBJECTS = dict(bowl=('tray', 'bowl_blue', 'bowl_orange', 'bowl_purple'), plate=('plate', 'rack_outline', 'rack_turn'),
                   lid=('pot', 'lid'))

    def __init__(self):
        from home.finder import BowlSpec, TargetSpec
        from home.lidplan import LidSpec, PotSpec
        from home.plateplan import PlateSpec, RackSpec
        from home.rig import Kin
        from home.vision import CamModel
        self.kin = Kin()
        self.q_rest = np.array(_load_json('rest_pose.json')['q'])
        self.bowls = {'blue': BowlSpec(**_load_json('bowl.json')),
                      'orange': BowlSpec(**_load_json('bowl_orange.json')),
                      'purple': BowlSpec(**_load_json('bowl_purple.json'))}
        self.tspec = TargetSpec(**_load_json('target.json'))
        self.ps, self.rs = PlateSpec(**_load_json('plate.json')), RackSpec(**_load_json('rack.json'))
        self.pot, self.lid = PotSpec(**_load_json('pot.json')), LidSpec(**_load_json('lid.json'))
        self.scenes = {}
        for name, run, colour in self.BOWL_RUNS:
            d = os.path.join(CALIB, 'runs', run)
            img = cv2.imread(os.path.join(d, 'frames', '00000.jpg'))
            self.scenes[name] = dict(kind='bowl', img=img, cam=CamModel.load(os.path.join(d, 'camera.json')),
                                     colour=colour, white_px=self._paper_px(img))
        from home.camtrack import follow
        ref = cv2.imread(os.path.join(CALIB, 'camera_ref_2026-12-12_redcloth.jpg'))
        cam0 = CamModel.load(os.path.join(CALIB, 'camera_2026-12-12_redcloth.json'))
        for name, run in self.PLATE_RUNS:
            img = ref if run is None else cv2.imread(os.path.join(CALIB, 'runs', run, 'frames', '00000.jpg'))
            try:
                cam, _ = follow(cam0, ref, img)            # as plate.py's camera check
            except RuntimeError:
                cam = cam0                                 # the camera of that evening is lost: close enough here
            self.scenes[name] = dict(kind='plate', img=img, cam=cam, arm=self.kin.silhouette_px(cam, self.q_rest,
                                                                                                img.shape))
        cam = CamModel.load(os.path.join(CALIB, 'camera.json'))
        for name, path in self.LID_RUNS:
            img = cv2.imread(os.path.join(CALIB, path))
            self.scenes[name] = dict(kind='lid', img=img, cam=cam,
                                     arm=self.kin.silhouette_px(cam, self.q_rest, img.shape, pad_px=6))

    @staticmethod
    def _paper_px(img):
        """The sheet of white paper at the left of the bowl frames (a white reference for --white): its light pixels
        in a box well inside it, above the tray."""
        m = np.zeros(img.shape[:2], np.uint8)
        m[100:170, 60:230] = 1
        return m

    def look(self, name, img, white=False):
        """Run the finders on img as the programs call them: {obj: result} plus 'cam'."""
        s = self.scenes[name]
        kw = {}
        if white and s.get('white_px') is not None:
            kw['white_bgr'] = np.median(img[s['white_px'] > 0].reshape(-1, 3), 0)
        if s['kind'] == 'bowl':
            return self._look_bowls(s, img, kw)
        if s['kind'] == 'plate':
            return self._look_plate(s, img, kw)
        return self._look_lid(s, img, kw)

    def _look_bowls(self, s, img, kw):
        from home.finder import find_bowl, find_target
        cam = s['cam']
        out = {}
        t = find_target(img, cam, self.tspec, **kw)
        out['tray'] = t
        hull = None if t is None else cv2.convexHull(np.asarray(t['poly'], np.float32).reshape(-1, 1, 2))
        for c, sp in self.bowls.items():
            b = find_bowl(img, cam, sp, z0=0.0, **kw)
            if b is not None and hull is not None and \
                    cv2.pointPolygonTest(hull, tuple(map(float, b['center'])), False) >= 0:
                b = find_bowl(img, cam, sp, z0=self.tspec.surface, **kw)
            out[f'bowl_{c}'] = b
        return out

    def _look_plate(self, s, img, kw):
        from home import lightnorm, plate as P
        cam, arm = s['cam'], s['arm']
        if 'white_bgr' in kw:            # plate.py's finders take no white_bgr: the reference is set for the picture
            lightnorm.set_reference(img, kw['white_bgr'])
        out = {'plate': P.find_plate(img, cam, self.ps, self.rs, ignore=arm)}
        rc = P.rack_corners_xy(img, cam, self.rs, ignore=arm)
        out['rack_outline'] = None if rc is None else dict(center=rc.mean(0), corners=rc)
        out['rack_turn'] = P.fit_rack(img, cam, self.rs, self.ps, ignore=arm)
        return out

    def _look_lid(self, s, img, kw):
        from home.lidsee import find_lid, find_pot
        cam, arm = s['cam'], s['arm']
        pf = find_pot(img, cam, self.pot, ignore=arm, **kw)
        lf = find_lid(img, cam, self.lid, pot_mask=None if pf is None else pf['mask'], ignore=arm, **kw)
        return {'pot': pf, 'lid': lf}

    def score(self, name, change, res):
        from home import auto, lid as L, plate as P
        s, ref = self.scenes[name], REF[name]
        out = []
        if s['kind'] == 'bowl':
            t = res['tray']
            if t is None:
                out.append(Check(name, 'tray', change, False, False, note='not found'))
            else:
                c = np.asarray(t['poly'], float).mean(0) if len(t['poly']) else np.zeros(2)
                M = cv2.moments(np.asarray(t['poly'], np.float32))
                c = np.array([M['m10'] / M['m00'], M['m01'] / M['m00']]) if M['m00'] else c
                err, da = dist_mm(c, ref['tray'][:2]), t['area_m2'] / ref['tray'][2] - 1
                out.append(Check(name, 'tray', change, err <= TOL_TRAY_MM and abs(da) <= TOL_TRAY_AREA, True, err,
                                 f'area {da:+.0%}'))
            for c in self.bowls:
                key = f'bowl_{c}'
                if c == s['colour']:
                    out.append(position_check(name, key, change, res[key], ref['bowl'], auto.MIN_FIT))
                else:                                      # not in the scene: must not be taken for a bowl
                    b = res[key]
                    seen = b is not None and b['iou'] >= auto.MIN_FIT
                    out.append(Check(name, key + '(none)', change, not seen, seen, None,
                                     '' if b is None else f'best patch fit {b["iou"]:.2f}'))
        elif s['kind'] == 'plate':
            out.append(position_check(name, 'plate', change, res['plate'], ref['plate'], P.MIN_FIT, P.MIN_VISIBLE))
            out.append(position_check(name, 'rack_outline', change, res['rack_outline'], ref['rack_outline'], 0.0))
            rf = res['rack_turn']
            if ref['rack_turn'] is None:
                pass
            elif rf is None:
                out.append(Check(name, 'rack_turn', change, False, False, note='rack not seen'))
            else:
                d = abs(rf['turn_deg'] - ref['rack_turn'])
                out.append(Check(name, 'rack_turn', change, d <= TOL_TURN_DEG, True, None,
                                 f'turn {rf["turn_deg"]:+.2f} deg (was {ref["rack_turn"]:+.2f}), fit {rf["iou"]:.2f}'))
        else:
            out.append(position_check(name, 'pot', change, res['pot'], ref['pot'], L.MIN_FIT_POT, L.MIN_VISIBLE))
            out.append(position_check(name, 'lid', change, res['lid'], ref['lid'], L.MIN_FIT_LID, L.MIN_VISIBLE))
        return out

    def draw(self, name, img, res):
        vis = img.copy()
        cam = self.scenes[name]['cam']
        for k, r in res.items():
            if r is None:
                continue
            col = (0, 255, 0) if 'tray' in k else (255, 200, 0) if 'bowl' in k or k == 'pot' else (0, 255, 255)
            if 'outline_px' in r:
                polys = r['outline_px'] if k in ('pot', 'lid') else [r['outline_px']]
                for p in polys:
                    cv2.polylines(vis, [np.round(np.asarray(p)).astype(np.int32)], True, col, 2)
            elif 'contour_px' in r:
                cv2.polylines(vis, [np.round(np.asarray(r['contour_px'])).astype(np.int32)], True, col, 2)
            elif 'corners' in r:
                P = cam.project(np.c_[r['corners'], np.full(4, self.rs.top)])
                cv2.polylines(vis, [np.round(P).astype(np.int32)], True, (255, 255, 0), 2)
        return vis


def make_refs():
    """Print REF from the finders as they are (run before changing them; check the overlays by eye)."""
    real = Real()
    out = {}
    for name, s in real.scenes.items():
        res = real.look(name, s['img'])
        if s['kind'] == 'bowl':
            t = res['tray']
            M = cv2.moments(np.asarray(t['poly'], np.float32))
            b = res[f'bowl_{s["colour"]}']
            out[name] = dict(bowl=tuple(np.round(b['center'], 4)),
                             tray=(round(M['m10'] / M['m00'], 4), round(M['m01'] / M['m00'], 4),
                                   round(t['area_m2'], 5)))
        elif s['kind'] == 'plate':
            out[name] = dict(plate=tuple(np.round(res['plate']['center'], 4)),
                             rack_outline=tuple(np.round(res['rack_outline']['center'], 4)),
                             rack_turn=res['rack_turn']['turn_deg'])
        else:
            out[name] = dict(pot=tuple(np.round(res['pot']['center'], 4)), lid=tuple(np.round(res['lid']['center'], 4)))
    print('REF = {')
    for k, v in out.items():
        print(f'    {k!r}: dict(' + ', '.join(f'{a}={tuple(float(x) for x in b) if isinstance(b, tuple) else b}'
                                          for a, b in v.items()) + '),')
    print('}')


# ------------------------------------------------------------------------------------------------ simulated scenes
SIM_LIGHTS = {
    'sim_default': dict(),
    'sim_dim': dict(gain=0.45),
    'sim_bright': dict(gain=1.7),
    'sim_warm': dict(colour=(1.15, 0.85, 0.55)),          # R, G, B of the lights
    'sim_cool': dict(colour=(0.65, 0.85, 1.2)),
    'sim_side': dict(side=True),
}
SIM_SEEDS = {'lid': (41000, 41001), 'pour': (31000, 31001), 'plate': (3000, 3001)}


class Sim:
    """The simulated scenes, each rendered once per light."""

    def __init__(self, kinds=('lid', 'pour', 'plate')):
        self.items = []
        for kind in kinds:
            for seed in SIM_SEEDS[kind]:
                self.items.append(self._build(kind, seed))

    def _build(self, kind, seed):
        from home.lid_sim import OWNER_CAM, OWNER_REST
        from home.simrig import SimRig
        from home.vision import CamModel
        if kind == 'lid':
            from home.lid_sim import lid_scene as scene, measured_specs
        elif kind == 'pour':
            from home.pour_sim import measured_specs, pour_scene as scene
        else:
            from home.plate_sim import measured_specs, rack_scene as scene
        rig = SimRig(seed, scene=scene, cam_pose=OWNER_CAM, rest=OWNER_REST)
        cam = CamModel(rig.Ktrue.copy(), np.zeros(5), rig.Rcv.copy(), rig.tcv.copy(), (rig.W, rig.H))
        rng = np.random.default_rng(seed)
        info = rig.scene_info
        if kind == 'lid':
            lid, pot = measured_specs(info['lid_truth'], rng)
            specs, truth = dict(lid=lid, pot=pot), dict(lid=info['lid_truth']['lid_xy'],
                                                        pot=info['lid_truth']['pot_xy'])
        elif kind == 'pour':
            s = info['pour_scene']
            cs, ts = measured_specs(s, rng)
            specs, truth = dict(cup=cs, target=ts), dict(cup=s.vessel_xy, target=s.target_xy)
        else:
            s = info['rack_scene']
            ps, rs = measured_specs(s, rng)[:2]
            specs, truth = dict(plate=ps, rack=rs), dict(plate=s.plate_xy)
        arm = rig.kin.silhouette_px(cam, rig.rest, (rig.H, rig.W), pad_px=6)
        base = dict(diffuse=rig.m.light_diffuse.copy(), ambient=rig.m.light_ambient.copy(),
                    specular=rig.m.light_specular.copy(), dir=rig.m.light_dir.copy(), active=rig.m.light_active.copy(),
                    head_d=rig.m.vis.headlight.diffuse.copy(), head_a=rig.m.vis.headlight.ambient.copy())
        white = rig.project_true(np.c_[rig.stickers, np.full(len(rig.stickers), 0.0002)])
        return dict(kind=kind, seed=seed, rig=rig, cam=cam, specs=specs, truth=truth, arm=arm, base=base,
                    white_uv=white)

    @staticmethod
    def render(it, light):
        rig, b = it['rig'], it['base']
        m = rig.m
        m.light_diffuse[:], m.light_ambient[:], m.light_specular[:] = b['diffuse'], b['ambient'], b['specular']
        m.light_dir[:], m.light_active[:] = b['dir'], b['active']
        m.vis.headlight.diffuse[:], m.vis.headlight.ambient[:] = b['head_d'], b['head_a']
        g = light.get('gain', 1.0) * np.asarray(light.get('colour', (1, 1, 1)), np.float32)
        m.light_diffuse[:] *= g
        m.light_ambient[:] *= g
        m.light_specular[:] *= g
        m.vis.headlight.diffuse[:] *= g
        m.vis.headlight.ambient[:] *= g
        if light.get('side'):                             # one low light from the robot's right, the rest off
            m.light_dir[0] = np.array([0.15, 0.9, -0.4]) / np.linalg.norm([0.15, 0.9, -0.4])
            m.light_diffuse[0] *= 1.3
            m.light_active[1:] = 0
            m.vis.headlight.diffuse[:] *= 0.3
        img = cv2.cvtColor(rig.render(), cv2.COLOR_RGB2BGR)
        return img

    def look(self, it, img, white=False):
        from home.finder import find_bowl
        cam, arm, sp = it['cam'], it['arm'], it['specs']
        kw = {}
        if white:
            uv = np.round(it['white_uv']).astype(int)
            ok = (uv[:, 0] >= 2) & (uv[:, 0] < img.shape[1] - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < img.shape[0] - 2)
            ok &= arm[np.clip(uv[:, 1], 0, img.shape[0] - 1), np.clip(uv[:, 0], 0, img.shape[1] - 1)] == 0
            if ok.any():
                kw['white_bgr'] = np.median(np.vstack([img[v - 1:v + 2, u - 1:u + 2].reshape(-1, 3)
                                                       for u, v in uv[ok]]), 0)
        if it['kind'] == 'lid':
            from home.lidsee import find_lid, find_pot
            pf = find_pot(img, cam, sp['pot'], ignore=arm, **kw)
            lf = find_lid(img, cam, sp['lid'], pot_mask=None if pf is None else pf['mask'], ignore=arm, **kw)
            return dict(pot=pf, lid=lf)
        if it['kind'] == 'pour':
            from home.pour import find_cups
            if kw:
                a = find_bowl(img, cam, sp['cup'].bowl(), z0=0.0, ignore=arm, **kw)
                b = find_bowl(img, cam, sp['target'].bowl(), z0=0.0, ignore=arm, **kw)
                return dict(cup=a, target=b)
            a, b = find_cups(img, cam, sp['cup'], sp['target'], ignore=arm)
            return dict(cup=a, target=b)
        from home import plate as P
        if 'white_bgr' in kw:            # plate.py's finders take no white_bgr: the reference is set for the picture
            from home import lightnorm
            lightnorm.set_reference(img, kw['white_bgr'])
        return dict(plate=P.find_plate(img, cam, sp['plate'], sp['rack'], ignore=arm))

    def score(self, it, change, res):
        from home import lid as L, plate as P, pour as PO
        name = f'sim_{it["kind"]}_{it["seed"]}'
        thr = dict(pot=(L.MIN_FIT_POT, L.MIN_VISIBLE), lid=(L.MIN_FIT_LID, L.MIN_VISIBLE),
                   cup=(PO.MIN_FIT, PO.MIN_VISIBLE), target=(PO.MIN_FIT, PO.MIN_VISIBLE),
                   plate=(P.MIN_FIT, P.MIN_VISIBLE))
        return [position_check(name, k, change, r, it['truth'][k], *thr[k], tol=TOL_SIM_MM) for k, r in res.items()]


# ------------------------------------------------------------------------------------------------ running
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', nargs='*', default=['real', 'sim'], help='real, sim (default both)')
    ap.add_argument('-k', default=None, help='only scenes or objects whose name holds this')
    ap.add_argument('--changes', default=None, help='comma-separated PERTURB names (default all)')
    ap.add_argument('--table', action='store_true', help='also a table of passes per object and change')
    ap.add_argument('--fails-only', action='store_true')
    ap.add_argument('--save', default=None, help='a folder for overlays of the failures')
    ap.add_argument('--white', action='store_true', help='also run with the white reference where there is one')
    ap.add_argument('--make-refs', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--json', default=None, help='write all checks to this JSON file')
    a = ap.parse_args(argv)
    if a.make_refs:
        return make_refs()
    t0 = time.time()
    changes = list(PERTURB) if a.changes is None else a.changes.split(',')
    checks = []
    if a.save:
        os.makedirs(a.save, exist_ok=True)

    def emit(cs, vis_fn=None):
        cs = [c for c in cs if a.k is None or a.k in c.scene or a.k in c.obj]
        for c in cs:
            if c.ok and a.fails_only:
                continue
            print(c.line(), flush=True)
        if a.save and vis_fn is not None and any(not c.ok for c in cs):
            cv2.imwrite(os.path.join(a.save, f'{cs[0].scene}__{cs[0].change}.jpg'), vis_fn())
        checks.extend(cs)

    modes = [False] + ([True] if a.white else [])
    if 'real' in a.what:
        real = Real()
        for name, s in real.scenes.items():
            if a.k and a.k not in name and not any(a.k in o for o in Real.OBJECTS[s['kind']]):
                continue
            for ch in changes:
                img = apply(s['img'], PERTURB[ch], seed=hash(name) % 1000)
                for w in modes:
                    if w and s.get('white_px') is None:
                        continue
                    res = real.look(name, img, white=w)
                    cs = real.score(name, ch + ('+W' if w else ''), res)
                    emit(cs, lambda: real.draw(name, img, res))
                if a.save and ch == 'none':
                    cv2.imwrite(os.path.join(a.save, f'{name}__none_overlay.jpg'), real.draw(name, img, res))
    if 'sim' in a.what:
        sim = Sim()
        for it in sim.items:
            name = f'sim_{it["kind"]}_{it["seed"]}'
            if a.k and a.k not in name:
                continue
            for light_name, light in SIM_LIGHTS.items():
                img = sim.render(it, light)
                for w in modes:
                    res = sim.look(it, img, white=w)
                    cs = sim.score(it, light_name + ('+W' if w else ''), res)
                    emit(cs, lambda: img)
            it['rig'].close()
    n = len(checks)
    npass = sum(c.ok for c in checks)
    print(f'\n{npass}/{n} passed ({time.time() - t0:.0f} s)')
    by_obj, by_ch = {}, {}
    for c in checks:
        o = c.obj.split('(')[0] if not c.obj.endswith('(none)') else 'no_false_bowl'
        o = 'bowl' if o.startswith('bowl_') else o
        by_obj.setdefault(o, []).append(c.ok)
        by_ch.setdefault(c.change, []).append(c.ok)
    print('by object: ' + ', '.join(f'{k} {sum(v)}/{len(v)}' for k, v in by_obj.items()))
    print('by change: ' + ', '.join(f'{k} {sum(v)}/{len(v)}' for k, v in by_ch.items()))
    if a.table:
        objs = list(by_obj)
        chs = list(by_ch)
        print('\n' + ' ' * 14 + ''.join(f'{o[:12]:>13s}' for o in objs))
        for ch in chs:
            row = []
            for o in objs:
                v = [c.ok for c in checks if c.change == ch and
                     (('no_false_bowl' if c.obj.endswith('(none)') else
                       'bowl' if c.obj.startswith('bowl_') else c.obj) == o)]
                row.append(f'{sum(v)}/{len(v)}' if v else '-')
            print(f'{ch:14s}' + ''.join(f'{r:>13s}' for r in row))
    if a.json:
        json.dump([c.__dict__ for c in checks], open(a.json, 'w'), indent=0, default=str)
    return 0 if npass == n else 1


if __name__ == '__main__':
    sys.exit(main())
