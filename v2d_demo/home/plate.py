"""Put a plate into a dish rack, standing up in a slot, the way the person in the V2D videos does it (episodes 27, 12
and 13; skill_rack.json): pick it up by the brim, stand it up while lifting, carry it over the rack, lower it into
the slot and let go. One command, the webcam and the arm, like auto.py for the bowl.

    python -m home.plate                          # dry run: look, plan, save home_calib/plate_preview.jpg; no motion
    python -m home.plate --slot-cm 27,5           # the slot to use: its middle, x,y in cm from the pan axis (saved)
    python -m home.plate --execute                # do it: asks to confirm, pauses above the slot (see below)
    python -m home.plate --execute --no-pause     # no pause above the slot
    python -m home.plate --rest --execute         # after a stop partway: back to rest, motors off

Set-up (README, "Plate into a dish rack"):
  - the rack's row of slots must point at the robot's base (the SO-101 has 5 joints: it can only stand a plate up
    facing its base), within about 5 degrees; use the farthest free slot, with the slots nearer the robot empty
  - or, for plates with a thin rim that a pinch from above squeezes out (rack.json "slots": "along", sideplan.py):
    the rack turned so its dividers point at the base. The gripper slides one jaw under the rim's sheet and pinches
    it, lifts the plate and stands it on edge pointing at the base (the wrist turned 90 deg), and lowers it into
    the gap along the dividers ("slot_az_deg": the gaps' direction, "left"/"right": the rack's sides from the gap)
  - plate.json: the plate's size (ruler); rack.json: where the slot is and how tall the rack is (written with
    defaults on the first run: edit them)
  - the plate flat on the table, well up, 15-25 cm from the base, not under the rack
  - home_calib/joint_map.json and camera.json from the kit's calibration (step 1 + 3, or calib_from_poses.py)

What it does:
  1. finds the plate by colour and fits the plate's outline to it; the rack, the plates standing in it (the same
     colour) and the arm are left out of the fit. Then turns rack.json about the pan axis to fit the rack's colour
     (up to 8 deg; the pan joint's zero is a few degrees off after calibration, the ruler is not)
  2. plans the whole move (plateplan.py) and checks it: reach, servo ranges, joint speeds, the hand and the plate
     clear of the table and of the rack; saves a preview picture
  3. with --execute: runs it at half speed. After closing on the brim it checks the jaw gap: on nothing, or on the
     edge only, it opens and backs off. It checks again once the plate is turned up. (Side pinch: the gripper is
     closed to 0 %, past where the jaws touch, and the reading says whether the rim's sheet is between them.)
  4. above the slot it stops and asks: Enter puts the plate in; or type a correction in mm, "along,across" (along
     the row away from the robot is +, across to the robot's left is +, e.g. 4,-2), and it moves there and asks
     again. Look from the side: the plate should hang over the middle of the gap between two dividers.
  5. lets go, backs out of the plate's well, comes back to rest and goes limp; looks again and reports whether the
     plate has left the table and whether something plate-coloured now stands in the slot
Every run is logged to home_calib/runs/<time>_plate.json. Ctrl-C stops the arm where it is.
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.executor import Abort  # noqa: E402
from home.kitrun import (HoldingExecutor, add_kit_args, after_stop, back_up, check, feel, missing_setup,  # noqa: E402
                         paper_white, parse_shift, shifted, start_camera)
from home.finder import colour_mask, find_bowl  # noqa: E402
from home.plateplan import (PlateSpec, RackSpec, load_skill, plan_plate, replan_descent,  # noqa: E402
                            spec_dict)
from home.sideplan import SEAT_LOW, plan_side, replan_side  # noqa: E402
from home.rig import Clock, JointMap, Kin  # noqa: E402
from home.vision import CamModel  # noqa: E402

MIN_FIT = 0.6            # outline match below which a coloured patch is not taken for the plate
MIN_VISIBLE = 0.5        # share of the plate's outline that must be outside the arm's silhouette
GAP_NOTHING = 0.004      # jaws closer than this: closed on nothing
GAP_BELOW, GAP_ABOVE = 0.010, 0.008     # jaw gap accepted around the brim's width (the encoder reads a few mm off)
MAX_SHIFT = 0.03         # a correction typed in at the pause, at most (more: measure the slot again)
TOUCH_HIGH = 0.008       # the jaw's tip touching this much higher than the table should be: not the table (the plate's
                         # rim, the plate found further in than it is): back off
GRIP_SQUEEZE = 0.008     # once the brim is found, the jaw is held this far inside the gap it closed to: a firm
                         # pinch without the full force, which in simulation pushed the brim slowly out of the jaws
                         # (seed 3002; 4 and 8 mm held still, 12 mm and fully closed let it creep 7 mm and drop).
                         # Dev seeds 3000-3019: 4 mm 16/20 (plates pushed round in the jaws by the insert), 6 mm
                         # 18/20, 8 mm 18/20 (3019 crept out after 21 s held, a soft-contact effect of the
                         # simulator). The firmer of the two is kept. On the real arm firm_grip also raises the
                         # gripper's torque cap and P gain while it holds
HOLD_SEGMENTS = ('turn_up', 'carry', 'hover', 'shift', 'insert')
RACK_TURN_MAX = np.radians(8)   # the rack seen by the camera may be this far round the pan axis from rack.json
RACK_MIN_FIT = 0.7       # outline match of the rack below which rack.json is used as measured
SIDE_NOTHING_PCT = 0.1   # side pinch: the gripper reading within this of its reading closed on nothing (joint_map's
                         # gripper_empty_pct, measured by home.grip_zero): closed on nothing. The plate's 2 mm rim,
                         # held at the jaw tips, read 2.07 % (run 20261213_001523, which this check wrongly let go of
                         # with a 0.6 margin over the calibration's guessed contact point, 1.67 %); empty measured
                         # 1.74 % (2026-12-13, no spread over 10 reads): 5 ticks apart. Kept low on purpose: a false
                         # "held" only lifts air (the check after the turn-up sees it), a false "nothing" drops the plate
SIDE_NOTHING_GUESS = 0.2  # ... the margin over that guessed contact point when grip_zero has not been run
SIDE_WIDE_PCT = 12.0     # ... stopped above this: on something much thicker than the rim's sheet
SIDE_GRIP_P = 32         # side pinch: the gripper's P gain while it squeezes (the servos' own; the bowl's wall grip
                         # held at this with load ~45 %); firm_grip raises only its protection and cap
SEAT_DEEP = 0.018        # side pinch: the plate landed with its lowest point (as planned) this far under the dividers'
                         # tops: in, let go there. Simulation (the owner's rack and plate): landings 18 mm or more in
                         # stood; 10-17 mm in (the dish's body on the next divider) fell over or stood high; on a
                         # divider's top ~0. Shallower: back up, come down half a slot's pitch to one side, then the
                         # other, and let go where it went deepest
SEAT_MIN = 0.006         # ... unless even that is less than this under the tops (on the dividers every time)
SEAT_TRIES = 3
SEAT_WATCH = 0.3         # ... feeling for the landing from this far into the insert (the descent under way)


# ------------------------------------------------------------------------------------------------ seeing
def rack_outline_px(cam, rs, margin=0.01, top=None):
    """The rack in the image: the convex hull of its footprint (grown by margin) from the table up to `top`."""
    az = rs.axis_az()
    u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
    F = rs.footprint()
    c = F.mean(0)
    F = F + np.sign((F - c) @ u)[:, None] * u * margin + np.sign((F - c) @ v)[:, None] * v * margin
    top = rs.top if top is None else top
    P = np.vstack([np.c_[F, np.zeros(4)], np.c_[F, np.full(4, top)]])
    return cv2.convexHull(cam.project(P).astype(np.float32)).reshape(-1, 2)


def rack_hide_px(cam, rs, shape, margin=0.01, lean=np.radians(20)):
    """Where the rack and the plates standing in it may show in the image (uint8 mask, 1 = there): the rack's box up
    to wall_top, and beyond the slot used, up to `top` (leaning away from the base up to `lean`). A plate lying on the
    table may be partly behind this; those pixels count for neither the blob nor the outline."""
    m = np.zeros(shape[:2], np.uint8)
    if rs.slots == 'along':                                    # no row of standing plates beyond: the box to the top
        cv2.fillConvexPoly(m, np.round(rack_outline_px(cam, rs, margin, rs.top)).astype(np.int32), 1)
        return m
    cv2.fillConvexPoly(m, np.round(rack_outline_px(cam, rs, margin, rs.wall_top)).astype(np.int32), 1)
    if rs.top > rs.wall_top:
        az = np.arctan2(rs.slot_y, rs.slot_x)
        u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
        r_slot = float(np.hypot(*rs.slot))
        far = (r_slot + 0.05 if rs.far is None else rs.far) + margin
        a0 = r_slot + rs.slot_gap / 2
        b = rs.width / 2 + margin
        P = [np.r_[u * a + v * bb, 0.0] for a in (a0, far) for bb in (-b, b)]
        P += [np.r_[u * (a + (rs.top - rs.floor) * np.tan(lean)) + v * bb, rs.top] for a in (a0, far) for bb in (-b, b)]
        hull = cv2.convexHull(cam.project(np.array(P)).astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return m


def find_plate(img, cam, ps, rs, ignore=None):
    """The plate lying on the table: the largest blob of its colour, with its outline fitted. Pixels where the rack
    and the plates standing in it may show (rack_hide_px), and those in `ignore` (where the arm covers the image),
    count for neither the blob nor the outline. Returns find_bowl's dict (with 'visible': the share of the fitted
    outline outside those pixels) or None."""
    hide = rack_hide_px(cam, rs, img.shape)
    if ignore is not None:
        hide |= (ignore > 0).astype(np.uint8)
    return find_bowl(img, cam, ps.bowl(), z0=0.0, ignore=hide)


def moved_rack(rs, turn, shift):
    """rack.json's rack turned by `turn` (rad) about the pan axis and moved `shift` (m) along its row, away from the
    base. A pan zero that is a few degrees off turns the arm's whole frame about the pan axis; the ruler's numbers
    are in the base's true frame, so the camera (calibrated in the arm's frame) is used to move them into it."""
    r = float(np.hypot(*rs.slot))
    az = float(np.arctan2(rs.slot_y, rs.slot_x)) + turn
    return dataclasses.replace(rs, slot_x=(r + shift) * np.cos(az), slot_y=(r + shift) * np.sin(az),
                               near=None if rs.near is None else rs.near + shift,
                               far=None if rs.far is None else rs.far + shift,
                               slot_az_deg=None if rs.slot_az_deg is None else rs.slot_az_deg + np.degrees(turn))


def fit_rack(img, cam, rs, ps, ignore=None):
    """How far the rack is turned about the pan axis in the arm's frame from where rack.json puts it: rack.json's
    outline (a box from the table to wall_top) is turned until it matches the rack's colour in the image best
    (overlap of the outline with the hull of the coloured pixels; pixels the arm covers and plate-coloured pixels
    count for neither). Only the turn: along the row the ruler is better (in simulation the camera's estimate along
    the row was off by up to 13 mm, the ruler's 2 mm; the turn fixed misses of up to 22 mm across the row).
    Returns dict(turn_deg, iou, ok, at_ruler_iou) or None when the rack's colour is not seen near rack.json's place."""
    H, W = img.shape[:2]
    pts = np.vstack([rack_outline_px(cam, moved_rack(rs, t, 0.0), 0.0, rs.wall_top)
                     for t in (-RACK_TURN_MAX - 0.03, 0.0, RACK_TURN_MAX + 0.03)])
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int) - 10, 0)
    x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 10, [W, H])
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    crop = img[y0:y1, x0:x1]
    teal = colour_mask(crop, rs_colour(rs)) > 0
    teal = cv2.morphologyEx(teal.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(teal)
    keep_lab = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 30]
    if not keep_lab or sum(stats[i, cv2.CC_STAT_AREA] for i in keep_lab) < 400:
        return None
    ys, xs = np.nonzero(np.isin(lab, keep_lab))
    blob = np.zeros(teal.shape, np.uint8)
    cv2.fillConvexPoly(blob, cv2.convexHull(np.c_[xs, ys].astype(np.int32)).reshape(-1, 2), 1)
    unknown = cv2.dilate((colour_mask(crop, ps.colour) > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    if ignore is not None:
        unknown |= ignore[y0:y1, x0:x1] > 0
    known = unknown == 0
    blob = (blob > 0) & known

    def iou(t):
        m = np.zeros(teal.shape, np.uint8)
        poly = rack_outline_px(cam, moved_rack(rs, t, 0.0), 0.0, rs.wall_top) - [x0, y0]
        cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 1)
        m = (m > 0) & known
        return (m & blob).sum() / max((m | blob).sum(), 1)
    ts = np.radians(np.arange(-10, 10.01, 0.5))
    f = np.array([iou(t) for t in ts])
    k = int(np.argmax(f))
    t = ts[k]
    for step in np.radians([0.25, 0.1, 0.05]):                  # refine around the best
        t = max((t - step, t, t + step), key=iou)
    fit = iou(t)
    ok = fit >= RACK_MIN_FIT and abs(t) <= RACK_TURN_MAX
    return dict(turn_deg=round(float(np.degrees(t)), 2), iou=round(float(fit), 3), ok=bool(ok),
                at_ruler_iou=round(float(iou(0.0)), 3))


def slot_region_px(cam, rs, ps):
    """Where a plate standing in the slot shows in the image (a band over the slot, up to most of its height)."""
    az = rs.axis_az() if rs.slots == 'along' else np.arctan2(rs.slot_y, rs.slot_x)
    v = np.array([np.cos(az), np.sin(az)]) if rs.slots == 'along' else np.array([-np.sin(az), np.cos(az)])
    s = rs.slot
    P = np.array([np.r_[s + v * b * ps.R * 0.7, rs.floor + z] for b in (-1, 1)
                  for z in (0.3 * ps.diameter, 0.8 * ps.diameter)])
    return cv2.convexHull(cam.project(P).astype(np.float32)).reshape(-1, 2)


RACK_OUTLINE = 'rack_outline.json'   # the rack's outline on the table when rack.json was last right (side pinch)


def rack_corners_xy(img, cam, rs, ignore=None, res=0.002):
    """The rack's outline at the height of its rim (rs.top), from above: the 4 corners (m, robot frame) of the
    smallest rectangle round the biggest patch of the rack's colour in a top-down view of the table around rack.json's
    place (pixels in `ignore`, the arm, left out). None when no rack-sized patch is there."""
    F = rs.footprint()
    lo, hi = F.min(0) - 0.10, F.max(0) + 0.10
    xs, ys = np.arange(lo[0], hi[0], res), np.arange(hi[1], lo[1], -res)
    gx, gy = np.meshgrid(xs, ys)
    uv = cam.project(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, rs.top)], 1)).reshape(gx.shape + (2,))
    uv = uv.astype(np.float32)
    td = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
    m = (colour_mask(td, rs_colour(rs)) > 0).astype(np.uint8)
    if ignore is not None:
        m[cv2.remap(ignore.astype(np.uint8), uv[..., 0], uv[..., 1], cv2.INTER_NEAREST) > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    a_rack = abs(float(np.cross(F[1] - F[0], F[3] - F[0])))
    if st[k, cv2.CC_STAT_AREA] * res * res < 0.3 * a_rack:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(np.argwhere(lab == k)[:, ::-1].astype(np.float32)))
    return np.c_[xs[0] + box[:, 0] * res, ys[0] - box[:, 1] * res].astype(float)


def save_rack_outline(img, cam, rs, d, ignore=None):
    """Remember where the rack's outline is while rack.json is right (with the rack.json it belongs to)."""
    C = rack_corners_xy(img, cam, rs, ignore)
    if C is None:
        raise SystemExit(f'no {rs_colour(rs)} rack-sized patch seen near where rack.json puts the rack')
    json.dump(dict(corners=C.tolist(), rack=spec_dict(rs), t=time.strftime('%Y-%m-%d %H:%M:%S')),
              open(os.path.join(d, RACK_OUTLINE), 'w'), indent=1)
    return C


def rigid_moved_rack(rs, R, t):
    """rack.json's rack ('along') after a turn R (2x2) and a shift t (m) on the table."""
    F = rs.footprint() @ R.T + t
    slot = R @ rs.slot + t
    az = rs.axis_az() + float(np.arctan2(R[1, 0], R[0, 0]))
    u, v = np.array([np.cos(az), np.sin(az)]), np.array([-np.sin(az), np.cos(az)])
    b = float(slot @ v)
    return dataclasses.replace(rs, slot_x=float(slot[0]), slot_y=float(slot[1]), slot_az_deg=float(np.degrees(az)),
                               near=float((F @ u).min()), far=float((F @ u).max()),
                               right=float(b - (F @ v).min()), left=float((F @ v).max() - b))


def _same_spec(a, b):
    return a.keys() == b.keys() and all(
        abs(float(a[k]) - float(b[k])) < 1e-4 if isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))
        else a[k] == b[k] for k in a)


def follow_rack(img, cam, rs, d, ignore=None, max_resid=0.006, max_size=0.015):
    """The rack where it is now: rack.json's rack moved as the rack's outline has moved on the table since
    rack_outline.json was saved (a turn and a shift fitted to its 4 corners). Returns (rs, report); rs as given
    when there is no outline file, rack.json changed since it was saved, or the outline now is not found or not the
    same size."""
    path = os.path.join(d, RACK_OUTLINE)
    if not os.path.exists(path):
        return rs, dict(used=False, why='no rack_outline.json')
    ref = json.load(open(path))
    if not _same_spec(ref['rack'], json.loads(json.dumps(spec_dict(rs)))):
        return rs, dict(used=False, why='rack.json changed since rack_outline.json was saved (./plate '
                                        '--save-rack-outline once it is right)')
    A = np.array(ref['corners'], float)
    B = rack_corners_xy(img, cam, rs, ignore)
    if B is None:
        return rs, dict(used=False, why='rack outline not seen')
    B = B[[int(np.argmin(np.linalg.norm(B - (a + B.mean(0) - A.mean(0)), axis=1))) for a in A]]
    if len({tuple(np.round(b, 6)) for b in B}) < 4:
        return rs, dict(used=False, why='corners did not pair up')
    side = lambda C: np.sort(np.linalg.norm(C - np.roll(C, 1, 0), axis=1))
    if np.abs(side(A) - side(B)).max() > max_size:
        return rs, dict(used=False, why=f'outline not the same size (sides {np.round(side(B) * 100, 1).tolist()} cm, '
                                        f'were {np.round(side(A) * 100, 1).tolist()})')
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        return rs, dict(used=False, why='outline fit flipped')
    t = cb - R @ ca
    resid = float(np.linalg.norm(A @ R.T + t - B, axis=1).max())
    rep = dict(used=resid <= max_resid, turn_deg=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 2),
               shift_mm=np.round((cb - ca) * 1000, 1).tolist(), resid_mm=round(resid * 1000, 1))
    if resid > max_resid:
        return rs, {**rep, 'why': 'outline fit too loose'}
    return rigid_moved_rack(rs, R, t), rep


def colour_fraction(img, poly, colour):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 1)
    c = colour_mask(img, colour) > 0
    return float((c & (m > 0)).sum() / max(m.sum(), 1))


def preview(img, cam, plate, ps, rs, plan):
    vis = img.copy()
    cv2.polylines(vis, [np.round(rack_outline_px(cam, rs, 0.0, rs.wall_top)).astype(np.int32)], True,
                  (255, 255, 0), 2, cv2.LINE_AA)
    cv2.polylines(vis, [np.round(slot_region_px(cam, rs, ps)).astype(np.int32)], True, (0, 255, 255), 2,
                  cv2.LINE_AA)
    if plate is not None:
        cv2.polylines(vis, [np.round(np.asarray(plate['outline_px'])).astype(np.int32)], True, (0, 255, 0), 2,
                      cv2.LINE_AA)
    if plan is not None and 'segments' in plan:
        try:
            from home.preview import Ghost
            segs = dict(plan['segments'])
            g = Ghost(cam)
            vis = g.overlay(vis, [segs['grasp'][-1], segs['turn_up'][-1], segs['insert'][-1]],
                            [(60, 200, 60), (200, 200, 200), (255, 120, 60)])
            g.r.close()
        except Exception as e:                                  # no OpenGL: the path alone still helps
            cv2.putText(vis, f'(no ghost: {type(e).__name__})', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        uv = cam.project(np.array(plan['tcp_path'])).astype(np.int32)
        cv2.polylines(vis, [uv], False, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, 'green: plate found; cyan: rack (as in rack.json); yellow: the slot; magenta: hand path',
                (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


# ------------------------------------------------------------------------------------------------ the grip
def grip_state(arm, jm, kin, ps):
    """Did the jaws close on the brim? Not on nothing, not stopped wide on the rim's edge alone, not slid off it
    (gap well under the brim's width); with the raw backend also a load on the gripper."""
    q = jm.to_q(arm.read())
    gap = float(kin.gap(q[5]))
    g = dict(gap_mm=round(gap * 1000, 1), brim_mm=round(ps.brim * 1000, 1))
    if hasattr(arm, 'gripper'):
        g.update(arm.gripper())
    if gap < max(GAP_NOTHING, float(kin.rb.jaw_gap[0]) + 0.001):    # the model's jaw reads >= 5.9 mm shut
        return False, {**g, 'why': 'closed on nothing'}
    if gap > ps.brim + GAP_ABOVE:
        return False, {**g, 'why': 'stopped wide: caught the edge of the rim only'}
    if gap < ps.brim - GAP_BELOW:
        return False, {**g, 'why': 'closed further than the brim is wide: slipped off it'}
    if 'load' in g and g['load'] <= 8:
        return False, {**g, 'why': 'no squeeze on the gripper'}
    return True, g


def grip_state_side(arm, jm):
    """Side pinch: did the jaws close on the rim's sheet? Told by the gripper's reading (%): the plan closes it
    to 0 %, past where the jaws touch (joint_map's gripper_contact_pct), so empty jaws stop at contact and press
    each other (a load, but no gap), a 2 mm sheet ~1.3 % further open."""
    obs = arm.read()
    pct = float(obs['gripper.pos'])
    if jm.grip_open < jm.grip_closed:                  # a gripper that reads the other way round (some simulated
        pct = 100.0 - pct                               # arms): its reading mirrored, so that low is closed
    notes = jm.notes if isinstance(jm.notes, dict) else {}
    contact = float(notes.get('gripper_contact_pct', 1.67))
    empty = notes.get('gripper_empty_pct')
    floor = float(empty) + SIDE_NOTHING_PCT if empty is not None else contact + SIDE_NOTHING_GUESS
    g = dict(pct=round(pct, 2), contact_pct=contact, empty_pct=empty, nothing_below_pct=round(floor, 2),
             gap_mm=round(float(np.interp(pct, [contact, 100.0], [0.0, 145.0])), 1))
    if hasattr(arm, 'gripper'):
        g.update({k: v for k, v in arm.gripper().items() if k != 'pct'})
    if pct < floor:
        return False, {**g, 'why': 'closed on nothing'}
    if pct > SIDE_WIDE_PCT:
        return False, {**g, 'why': 'stopped wide: on something thicker than the rim'}
    if 'load' in g and g['load'] <= 8:
        return False, {**g, 'why': 'no squeeze on the gripper'}
    return True, g


def ease_grip(segs, q_hold):
    """The jaw's target in the segments that carry the plate set to q_hold (the release only opens from there)."""
    out = []
    for name, Q in segs:
        Q = np.array(Q, float)
        if name in HOLD_SEGMENTS:
            Q[:, 5] = q_hold
        elif name == 'release':
            Q[:, 5] = np.maximum(Q[:, 5], q_hold)
        out.append((name, Q))
    return out


def seat_side(ex, arm, kin, jm, plan, ps, rs, tail, q_hold, du, dv, sk, limits, say, res):
    """Side pinch: down into the slot (tail[0], the insert), feeling for where the plate lands: it stops where the
    dish's body meets the next divider's top, or on a divider's top (the rack or the plate in the hand a few mm off,
    or the plate swung in the pinch), or at the end of the insert. Landed deep enough (SEAT_DEEP): it lets go from
    there (tail[1:], raised to where it stopped). Otherwise it backs up and comes down again half a slot's pitch to
    one side, first towards the dish's body (a plate swung in the pinch has its lowest point off the other way), then
    to the other, and lets go where it went deepest. Returns the rest of the tail to run, or None (on the dividers
    every time: holding the plate above the slot)."""
    rim = float((plan.get('rim_across_mm') or {}).get('from_mid') or 0.0)
    body = -np.sign(rim) if rim else 1.0                     # across (the slot's n) towards the dish's body
    half = rs.slot_gap / 2 + 0.001
    res['seat'] = tries = []

    def go(extra, tail):
        """Over the slot moved extra across (from the hover where tail's insert starts): (tail, ok)."""
        rp = replan_side(kin, tail[0][1][0], ps, plan, rs, du, dv + extra, sk, limits, jm=jm)
        if not rp['ok']:
            say(f'cannot come down {extra * 1000:+.0f} mm across ({rp["why"]})')
            return tail, False
        rsegs = dict(ease_grip(rp['segments'], q_hold))
        ex.run(rsegs['shift'], 'shift')
        return [('insert', rsegs['insert']), ('release', rsegs['release']), ('return', rsegs['return'])], True

    def down(tail, extra):
        Q = tail[0][1]
        info = {}
        dz, touched = feel(ex, kin, [('insert', Q, int(SEAT_WATCH * len(Q)))], float(kin.tcp(Q[-1])[0][2]),
                           info=info)
        deep = rs.fin_top - (rs.floor + SEAT_LOW + dz)        # the plate's lowest point under the dividers' tops
        tries.append(dict(across_mm=round((dv + extra) * 1000, 1), touched=touched, stop_mm=round(dz * 1000, 1),
                          under_tops_mm=round(deep * 1000, 1)))
        return Q, info, dz, touched, deep

    def let_go(tail, dz, touched, deep):
        if touched:
            say(f'in: the plate stopped {deep * 1000:.0f} mm under the dividers\' tops; letting go there')
            return shifted(kin, tail[1:], dz)
        return tail[1:]

    def up(Q, info):
        Qb = back_up(kin, Q, info.get('i', len(Q) - 1), ex.read_q())
        Qb[:, 5] = q_hold
        ex.run(Qb, 'back_up')

    offsets = (0.0, body * half, -body * half)[:SEAT_TRIES]
    best = None
    for k, extra in enumerate(offsets):
        tail_k, ok = go(extra, tail) if k else (tail, True)
        if not ok:
            continue
        Q, info, dz, touched, deep = down(tail_k, extra)
        if not touched or deep >= SEAT_DEEP:
            return let_go(tail_k, dz, touched, deep)
        say(f'the plate stopped {deep * 1000:.0f} mm under the dividers\' tops{" (on one)" if deep < SEAT_MIN else ""}:'
            f' backing up')
        up(Q, info)
        tail = [('insert', Q)] + list(tail_k[1:])
        if best is None or deep > best[1]:
            best = (extra, deep)
    if best is None or best[1] < SEAT_MIN:
        say('it landed on the dividers every time: holding the plate above the slot (take it from the gripper, or '
            'run again after checking rack.json\'s slot)')
        return None
    say(f'going back to where it went deepest ({best[0] * 1000:+.0f} mm across)')
    tail_b, ok = go(best[0], tail)
    if not ok:
        return None
    Q, info, dz, touched, deep = down(tail_b, best[0])
    tail = tail_b
    return let_go(tail, dz, touched, deep)


# ------------------------------------------------------------------------------------------------ the run
def run(arm, camera, clock, cam, jm, kin, ps, rs, q0, opts, say=print, ask=None, log=None):
    """Look, plan and (opts['execute']) do it. opts: speed, execute, yes, pause, robot_id, limits, preview (a path),
    executor (an Executor to use instead of a new one). Returns the log dict; log['result'] is one of no_plate,
    no_plan, dry_run, cancelled, grasp_miss, dropped, stopped, done."""
    log = {} if log is None else log
    ask = ask or (lambda prompt: input(prompt))           # looked up when asked (a test may stand in for input)
    sk = load_skill()
    img = camera.read()
    paper_white(img, cam, opts.get('calib_dir'), log)
    t0 = time.time()
    arm_px = kin.silhouette_px(cam, q0, img.shape)          # the arm may hide part of the plate
    plate = find_plate(img, cam, ps, rs, ignore=arm_px)
    rack_ign = arm_px
    if plate is not None:
        log['plate_fit'] = dict(iou=round(plate['iou'], 3), visible=round(plate['visible'], 3))
        if plate.get('outline_px') is not None:             # the plate's edge is no part of the rack's outline
            pm = np.zeros(img.shape[:2], np.uint8)
            P = plate['outline_px']
            for q in (P if len(P) and np.ndim(P[0]) == 2 else [P]):
                cv2.fillPoly(pm, [np.round(np.asarray(q)).astype(np.int32)], 1)
            pm = cv2.dilate(pm, np.ones((31, 31), np.uint8))
            rack_ign = ((np.asarray(arm_px) > 0) | (pm > 0)).astype(np.uint8)
    if rs.slots == 'along' and opts.get('calib_dir'):     # the rack slid or turned since it was measured?
        rs, rep = follow_rack(img, cam, rs, opts['calib_dir'], ignore=rack_ign)
        log['rack_follow'] = rep
        if rep.get('used') and (abs(rep['turn_deg']) > 0.3 or np.hypot(*rep['shift_mm']) > 3):
            say(f'the rack moved {np.hypot(*rep["shift_mm"]):.0f} mm and turned {rep["turn_deg"]:+.1f} deg since it '
                f'was measured (outline fit {rep["resid_mm"]:.0f} mm): following it')
        elif not rep.get('used') and rep.get('why') != 'no rack_outline.json':
            say(f'note: not following the rack\'s outline ({rep["why"]}): rack.json as it is')
    if opts.get('rack_fit', True):
        rf = log['rack_fit'] = fit_rack(img, cam, rs, ps, ignore=rack_ign)
        if rf is None:
            say(f'warning: no {rs_colour(rs)} seen near where rack.json puts the rack: using rack.json as measured')
        elif not rf['ok']:
            say(f'warning: the rack in the image does not match rack.json (best {rf["iou"]:.0%}, '
                f'{rf["turn_deg"]:+.1f} deg round the base): using rack.json as measured; check it and the preview')
        else:
            rs = moved_rack(rs, np.radians(rf['turn_deg']), 0.0)
            say(f'rack seen {rf["turn_deg"]:+.1f} deg round the base from where rack.json puts it (outline fit '
                f'{rf["iou"]:.0%}); using that')
        log['rack_used'] = spec_dict(rs)
    rack_seen = colour_fraction(img, rack_outline_px(cam, rs, 0.0, rs.wall_top), rs_colour(rs))
    log['rack_colour_seen'] = round(rack_seen, 2)
    if rack_seen < 0.3:
        say(f'warning: only {rack_seen:.0%} of where rack.json puts the rack looks {rs_colour(rs)} in the image: '
            f'check the slot position (--slot-cm) and the preview')
    if plate is None or plate['iou'] < MIN_FIT or plate['visible'] < MIN_VISIBLE:
        if opts.get('preview'):
            cv2.imwrite(opts['preview'], preview(img, cam, plate, ps, rs, None))
        log['result'] = 'no_plate'
        say(f'no {ps.colour} plate found on the table' + ('' if plate is None else
                                                         f' (the best patch matches its outline {plate["iou"]:.0%}, '
                                                         f'{plate["visible"]:.0%} of it not behind the arm)'))
        return log
    c = plate['center']
    log['plate'] = {k: v for k, v in plate.items() if k != 'outline_px'}
    say(f'plate at x {c[0] * 100:.1f}, y {c[1] * 100:.1f} cm (outline fit {plate["iou"]:.2f})')
    side = rs.slots == 'along'                              # dividers pointing at the base: the side pinch
    planner = plan_side if side else plan_plate
    plan = planner(kin, jm, q0, ps, c, rs, sk, robot_id=opts.get('robot_id'), limits=opts.get('limits'),
                   flow=opts.get('flow', True), pause=opts.get('pause', True))
    log['plan_s'] = round(time.time() - t0, 1)
    log['plan'] = {k: plan.get(k) for k in ('ok', 'reason', 'checks', 'grasp', 'carry_clearance_mm', 'turn_up_out_mm',
                                            'expected_gap_mm', 'ik_err_mm', 'loc', 'R_insert', 'insert_tilt_deg', 'tilts_tried',
                                            'grip', 'phi_grasp_deg', 'phi_carry_deg', 'roll_deg', 'skew_deg',
                                            'jaw_margins_mm', 'q_pinch')}
    if opts.get('preview'):
        cv2.imwrite(opts['preview'], preview(img, cam, plate, ps, rs, plan if plan['ok'] else None))
    if not plan['ok']:
        log['result'] = 'no_plan'
        say(f'no plan: {plan["reason"]}')
        return log
    ck = plan['checks']
    say(f'plan ({log["plan_s"]} s): {ck["duration_s"]:.0f} s at full speed; the plate carried '
        f'{ck["plate_over_rack_top_mm"]:.0f} mm over the rack\'s top; joints at most '
        f'{max(ck["max_joint_speed_deg_s"]):.0f} deg/s')
    if not opts.get('execute'):
        log['result'] = 'dry_run'
        return log
    speed = opts.get('speed', 0.5)
    try:
        go = opts.get('yes') or ask(f'\nRun it at {speed:.0%} speed? The arm will move. [type yes] ').strip() == 'yes'
    except (KeyboardInterrupt, EOFError):
        go = False
    if not go:
        say('cancelled: nothing moved')
        log['result'] = 'cancelled'
        return log
    ex = opts.get('executor') or HoldingExecutor(arm, jm, clock, kin, speed=speed)
    limits = opts.get('limits')
    if limits is None and opts.get('robot_id'):              # the same joint ranges the plan was checked against
        from home.rimgrasp import real_limits
        limits = real_limits(jm, opts['robot_id'])
    segs = dict(plan['segments'])
    res = log.setdefault('execution', {})
    firm = hasattr(arm, 'firm_grip')
    abort = plan['abort']
    try:
        tc = plan.get('touch')
        if tc is None:
            say('approach')
            ex.run(segs['approach'], 'approach')
        else:                                               # the side pinch: feel for the table first
            say('approach, then feel for the table in front of the plate')
            dz, touched = feel(ex, kin, [('approach', segs['approach'], tc['watch_from']), ('probe', plan['probe'], 0)],
                               tc['z'])
            res['touch_mm'], res['touched'] = round(dz * 1000, 1), touched
            if touched and dz > TOUCH_HIGH:
                say(f'the jaw touched something {dz * 1000:.0f} mm higher than the table should be (the plate?): '
                    f'backing off')
                ex.run(shifted(kin, plan['back_off'], dz)[0][1], 'back_off')
                log['result'] = 'landed_high'
                return log
            say(f'{"touched the table" if touched else "felt no table down to"} {dz * 1000:+.0f} mm from where '
                f'planned: sliding in at that height')
            rest = [(n, Q) for n, Q in plan['segments'] if n != 'approach']
            segs = dict(shifted(kin, rest, dz))
            abort = shifted(kin, plan['abort'], dz)
        if side and firm:                                   # protection up before the squeeze (P unchanged)
            res['firm_grip'] = arm.firm_grip(True, p_gain=SIDE_GRIP_P)
        say('slide under the rim and pinch it' if side else 'grasp the brim')
        ex.run(segs['grasp'], 'grasp')
        ok, g = grip_state_side(arm, jm) if side else grip_state(arm, jm, kin, ps)
        res['grip_after_close'] = g
        if not ok:
            say(f'the jaws stopped at a {g["gap_mm"]:.0f} mm gap ({g["why"]}): letting go and backing off')
            ex.run(abort[0][1], 'abort')
            if side and firm:
                arm.firm_grip(False)
            log['result'] = 'grasp_miss'
            return log
        if side:
            q_hold = plan['q_pinch']                        # keep squeezing the sheet
            res['hold_gripper_pct'] = 0.0
            say(f'holding the rim (gripper at {g["pct"]:.1f} %); lifting it and standing it on edge')
        else:
            if firm:
                res['firm_grip'] = arm.firm_grip(True)
            q_hold = kin.q_for_gap(max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - GRIP_SQUEEZE))
            res['hold_gap_mm'] = round(max(float(kin.rb.jaw_gap[0]), g['gap_mm'] / 1000 - GRIP_SQUEEZE) * 1000, 1)
            say(f'holding the brim (gap {g["gap_mm"]:.0f} mm); standing it up')
        segs = dict(ease_grip(list(segs.items()), q_hold))
        ex.run(segs['turn_up'], 'turn_up')
        ok, g = grip_state_side(arm, jm) if side else grip_state(arm, jm, kin, ps)
        res['grip_after_turn'] = g
        if not ok:
            say(f'lost the plate while turning it up ({g["why"]}); stopping here (the arm holds where it is)')
            log['result'] = 'dropped'
            return log
        say('carry over the rack')
        ex.run(segs['carry'], 'carry')
        ex.run(segs['hover'], 'hover')
        tail = [('insert', segs['insert']), ('release', segs['release']), ('return', segs['return'])]
        du = dv = 0.0
        if opts.get('pause', True):
            q_now = plan['q_hover']
            while True:
                if opts.get('preview'):                     # what the webcam sees now, for whoever answers
                    try:
                        cv2.imwrite(os.path.join(os.path.dirname(opts['preview']), 'plate_pause.jpg'), camera.read())
                    except Exception:
                        pass
                ans = ask('\nThe plate is above the slot. Enter: put it in. Or a correction in mm, "along,across" '
                          f'(along the {"slot" if side else "row"} away from the robot +, across to the robot\'s '
                          'left +), e.g. 4,-2: ').strip()
                if not ans:
                    break
                sh = parse_shift(ans)
                if sh is None:
                    say('type two numbers in mm, like -5,0 (or just Enter)')
                    continue
                a_, b_ = sh
                if max(abs(du + a_), abs(dv + b_)) > MAX_SHIFT:
                    say(f'that is more than {MAX_SHIFT * 1000:.0f} mm from the planned slot: measure the slot again '
                        f'(--slot-cm) and start over')
                    continue
                rp = (replan_side(kin, q_now, ps, plan, rs, du + a_, dv + b_, sk, limits, jm=jm) if side else
                      replan_descent(kin, q_now, ps, plan, rs, du + a_, dv + b_, sk, limits))
                if not rp['ok']:
                    say(f'cannot go there ({rp.get("why", "")}); try a smaller correction')
                    continue
                du, dv = du + a_, dv + b_
                rsegs = dict(ease_grip(rp['segments'], q_hold))
                ex.run(rsegs['shift'], 'shift')
                q_now = rsegs['shift'][-1]
                tail = [('insert', rsegs['insert']), ('release', rsegs['release']), ('return', rsegs['return'])]
                res['shift_mm'] = [round(du * 1000, 1), round(dv * 1000, 1)]
                say(f'moved: now {du * 1000:+.0f} mm along, {dv * 1000:+.0f} mm across')
        if side:
            say('into the slot')
            tail = seat_side(ex, arm, kin, jm, plan, ps, rs, tail, q_hold, du, dv, sk, limits, say, res)
            if tail is None:
                log['result'] = 'not_seated'
                return log
        for name, Q in tail:
            if name == 'release' and firm:
                arm.firm_grip(False)
            say({'insert': 'into the slot', 'release': 'let go', 'return': 'back to rest'}[name])
            ex.run(Q, name)
        log['result'] = 'done'
    except Abort as e:
        say(f'\nSTOPPED: {e}')
        log['result'] = 'stopped'
        res['reason'] = str(e)
        return log
    except (KeyboardInterrupt, EOFError):
        ex.stop_here()
        say('\nSTOPPED: stopped by you (Ctrl-C); the arm holds its position')
        log['result'] = 'stopped'
        res['reason'] = 'Ctrl-C'
        return log
    finally:
        log['executor'] = ex.log[::5]
    # look again: is the plate off the table, and does something plate-coloured stand in the slot?
    clock.sleep_until(clock.now() + 0.5)
    img2 = camera.read()
    paper_white(img2, cam, opts.get('calib_dir'))
    p2 = find_plate(img2, cam, ps, rs, ignore=kin.silhouette_px(cam, jm.to_q(arm.read()), img2.shape))
    on_table = p2 is not None and p2['iou'] >= MIN_FIT and np.hypot(*(p2['center'] - c)) < ps.R
    in_slot = colour_fraction(img2, slot_region_px(cam, rs, ps), ps.colour)
    log['after'] = dict(still_on_table=bool(on_table), slot_plate_colour=round(in_slot, 2))
    if opts.get('preview'):
        cv2.imwrite(opts['preview'].replace('.jpg', '_after.jpg'), preview(img2, cam, p2, ps, rs, None))
    say('the plate is still on the table!' if on_table else 'the plate has left the table; '
        + (f'the slot shows plate colour ({in_slot:.0%})' if in_slot > 0.25 else
           f'but the slot shows little plate colour ({in_slot:.0%}): look at the rack'))
    return log


def rs_colour(rs):
    return getattr(rs, 'colour', None) or 'teal'


# ------------------------------------------------------------------------------------------------ command line
def load_or_default(path, cls, **over):
    if os.path.exists(path):
        obj = cls(**json.load(open(path)))
    else:
        obj = cls(**over)
        json.dump(spec_dict(obj), open(path, 'w'), indent=1)
        print(f'wrote default {path}: measure your {"plate" if cls is PlateSpec else "rack"} and edit it')
    return obj


AFTER_STOP = after_stop('the plate', './plate', 'home.plate')


def main():
    try:
        return _main()
    except KeyboardInterrupt:                               # outside the run (opening the arm or the webcam, looking)
        print('\nstopped by you (Ctrl-C) before the arm moved')
        return 1
    except Abort as e:                                      # --rest stopped on the way (Ctrl-C, a stall)
        print(f'\nSTOPPED: {e}\n{AFTER_STOP}')
        return 1


def _main():
    from home.auto import at_rest_pose, go_rest, lock_arm, open_arm, open_camera
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap)
    ap.add_argument('--slot-cm', default=None, help='x,y of the slot\'s middle in cm from the pan axis (saved)')
    ap.add_argument('--no-pause', dest='pause', action='store_false', help='do not stop above the slot')
    ap.add_argument('--no-flow', dest='flow', action='store_false',
                    help='stop between the moves, as until 2026-12-13 (default: they blend into one another)')
    ap.add_argument('--save-rack-outline', action='store_true',
                    help='rack.json is right as it stands: remember the rack\'s outline in the picture, so that later '
                         'runs follow the rack when it slides or turns (dividers pointing at the base); nothing moves')
    ap.add_argument('--record', action='store_true', help='film the run with the webcam, captioned with the stages: '
                                                         'home_calib/runs/<time>_plate/webcam.mp4')
    a = ap.parse_args()
    d = a.calib_dir
    if a.check:
        ps_ = os.path.join(d, 'plate.json')
        colour = json.load(open(ps_)).get('colour', 'magenta') if os.path.exists(ps_) else PlateSpec().colour
        return check(a, files=('plate.json', 'rack.json'), in_view=[('the plate', colour)], cmd='./plate')
    miss = missing_setup(a)
    if miss:
        raise SystemExit('not ready:\n' + '\n'.join(f'  - missing {w}: {h}' for w, h in miss))
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    kin = Kin()
    ps = load_or_default(os.path.join(d, 'plate.json'), PlateSpec)
    rack_path = os.path.join(d, 'rack.json')
    rs = load_or_default(rack_path, RackSpec, slot_x=0.27, slot_y=0.0)
    if a.slot_cm:
        try:
            rs.slot_x, rs.slot_y = (float(v) / 100 for v in a.slot_cm.replace(' ', '').split(','))
        except ValueError:
            raise SystemExit(f'--slot-cm takes x,y in cm, like 27,5 (got {a.slot_cm!r})')
        if not (0.10 < rs.slot_x < 0.45 and abs(rs.slot_y) < 0.35):
            raise SystemExit(f'--slot-cm {a.slot_cm}: x is forward from the pan axis and y to the robot\'s left, in '
                             f'cm; that slot is out of the arm\'s reach')
        json.dump(spec_dict(rs), open(rack_path, 'w'), indent=1)
        print(f'slot at x {rs.slot_x * 100:.1f}, y {rs.slot_y * 100:.1f} cm (saved in {rack_path})')
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'), plate_spec=spec_dict(ps), rack_spec=spec_dict(rs))
    arm = camera = film = None
    say = print
    try:
        arm = open_arm(a)
        q0 = jm.to_q(arm.read())
        if not at_rest_pose(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): ./plate --rest '
                             '(python -m home.plate --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        img = camera.read()
        cam = start_camera(cam, img, d, kin, q0, log)
        if a.save_rack_outline:                         # rack.json is right now: remember the rack's outline
            C = save_rack_outline(img, cam, rs, d, ignore=kin.silhouette_px(cam, q0, img.shape))
            side = np.linalg.norm(C - np.roll(C, 1, 0), axis=1)
            print(f'rack outline saved ({side.max() * 100:.1f} x {side.min() * 100:.1f} cm) in '
                  f'{os.path.join(d, RACK_OUTLINE)}: later runs follow the rack if it slides or turns')
            return 0
        opts = dict(speed=a.speed, execute=a.execute, yes=a.yes, pause=a.pause, flow=a.flow, robot_id=a.robot_id,
                    calib_dir=d,
                    preview=os.path.join(d, 'plate_preview.jpg'))
        if a.record:
            from home.filmrun import Film
            film = Film(camera)
            film.start()
            say = film.say(print)
        run(arm, camera, Clock(), cam, jm, kin, ps, rs, q0, opts, say=say, log=log)
        print(f'preview: {opts["preview"]}')
        if log.get('result') in ('done', 'grasp_miss', 'cancelled', 'no_plan', 'no_plate') and a.execute \
                and a.backend == 'raw':                 # back at rest, or never left it
            arm.release()
            print('at rest: motors off')
        elif log.get('result') in ('stopped', 'dropped'):
            print(AFTER_STOP)
    finally:
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        p = os.path.join(d, 'runs', f'{stamp}_plate.json')
        json.dump(log, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
        if film is not None:                                # whatever happened, keep the film
            try:
                v = film.save(os.path.join(d, 'runs', f'{stamp}_plate'))
                print(f'video: {v}' if v else 'no webcam frames recorded')
            except Exception as e:
                print(f'could not save the video: {e}')
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    sys.exit(main())
