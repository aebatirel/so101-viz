"""Take the lid off a pot, set it down beside the pot and put it back on, the way the person in the V2D video does it
(episode 2, Pot_with_lid; skill_lid.json): by the knob, along the video's paths, the lid set aside at the video's
distance, a hover above the pot and a slow last descent. One command, the webcam and the arm, like plate.py.

    python -m home.lid                        # dry run: look, plan, save home_calib/lid_preview.jpg; nothing moves
    python -m home.lid --execute              # do it: off, aside, back on (asks to confirm; pauses above the pot)
    python -m home.lid --execute --off        # only take it off and set it aside (remembered in lid_state.json)
    python -m home.lid --execute --on         # only put it back on (from where --off left it, or wherever it lies)
    python -m home.lid --colour red           # the lid's and the pot's colour (a finder.COLOURS preset; "red,blue"
                                              # for lid and pot), saved in lid.json and pot.json; then a dry run
    python -m home.lid --execute --no-pause   # no pause above the pot
    python -m home.lid --rest --execute       # after a stop partway: back to rest, motors off

Set-up (README, "Lid off and on"):
  - the pot with its lid on, 15-20 cm from the base, in front of it or a little to the right, with free table
    beside it (about one pot diameter, on its left or right seen from the robot) for the lid; nothing tall nearby
  - lid.json and pot.json: their size (ruler) and colour (written with defaults on the first run: edit them)
  - home_calib/joint_map.json and camera.json from the kit's calibration (step 1 + 3, or calib_from_poses.py)

What it does:
  1. finds the pot with its lid by colour and fits their outline (the arm is left out of the fit); the knob is the
     lid's centre
  2. picks the spot beside the pot (the video's distance, 1.31 pot diameters, to the robot's left or right of the
     pot, on free table in view), plans the whole task (lidplan.py) and checks it: reach, servo ranges, joint speeds,
     the hand clear of the table, the pot and the lid, the lid clear of the pot's rim; saves a preview picture
  3. with --execute: runs it at half speed. It grasps the knob across, checks the jaw gap (on nothing: it opens and
     backs off), lifts 1.5 cm and checks again, then lifts the lid off along the video's path and sets it down
     beside the pot, lets go and goes back to rest
  4. looks again: the pot should be open and the lid beside it, where it was put. The lid then goes back where the
     arm took it from, picked up where the arm set it down (in the arm's own angles: the camera's and the
     calibration's errors are the same both ways and cancel). If the camera sees that the lid or the pot has moved,
     it uses where it sees them instead
  5. picks the lid up again, carries it along the video's path to just above the pot and stops there and asks:
     Enter lowers it; or type a correction in mm, "along,across" (along the line from the robot through the pot,
     away from the robot +; across, to the robot's left +; e.g. 3,-2), and it moves there and asks again. Look from
     the side: the lid's flange should be right over the pot's opening
  6. lowers it at the video's speed, lets go, comes back to rest and goes limp; looks again and reports whether the
     lid is on the pot
Every run is logged to home_calib/runs/<time>_lid.json. Ctrl-C stops the arm where it is (the jaws keep their grip).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.executor import Abort  # noqa: E402
from home.finder import COLOURS, colour_mask  # noqa: E402
from home.kitrun import (HoldingExecutor, add_kit_args, after_stop, check, missing_setup,  # noqa: E402
                         parse_shift)
from home.lidplan import (LidSpec, PotSpec, lid_on_pot_rings, lid_on_table_rings, load_skill,  # noqa: E402
                          open_pot_rings, plan_lid, plan_on, replan_descent, ring_points, spec_dict)
from home.rig import Clock, JointMap, Kin  # noqa: E402
from home.vision import CamModel  # noqa: E402

MIN_FIT = 0.6            # outline match below which a coloured patch is not taken for the pot or the lid
MIN_VISIBLE = 0.5        # share of the outline that must be outside the arm's silhouette
MIN_ON = 0.3             # share of the band above the pot's rim (what the lid adds to the open pot's outline) that is
                         # lid-coloured, above which the lid is taken to be on the pot. A weak sign (home sim dev
                         # 9000-9019: lid on 0.29-0.95 at the first look, 0.09-0.92 at the last, the arm's shadow
                         # darkening it; lid off 0-0.21): it only words the messages, it stops nothing
SPOT_EMPTY = 0.3         # the lid's outline at the spot less covered than this: the lid is no longer there
GAP_NOTHING = 0.004      # jaws closer than this: closed on nothing
GAP_BELOW, GAP_ABOVE = 0.008, 0.008   # jaw gap accepted around the knob's diameter (the encoder reads a few mm off)
GRIP_SQUEEZE = 0.006     # once the knob is found, the jaw is held this far inside the gap it closed to (sim/lid.py
                         # squeezed 4 mm; the plate holds 8); on the real arm firm_grip also raises the gripper's torque
                         # cap and P gain while it holds
SLIP = 0.6               # after the lift: the jaw closed this share of GRIP_SQUEEZE further than at the grasp: let go
REPLAY_TOL = 0.010       # the camera sees the pot within this of where it was: the lid goes back where the arm took
                         # it from, by the arm's own angles; further: it has been moved, go by the camera
LID_ALONG = (-0.005, 0.018)   # the lid seen this far from where the arm left it along the jaws' closing axis (+: towards
                         # the moving jaw) is picked up where the arm let go all the same: the centring close pushes it
                         # back onto the fixed pad (opening the jaw drags it ~6 mm that way: home sim seed 9000).
LID_ACROSS = 0.006       # ... and this far across that axis (the pads' half width is 8 mm)
MAX_SHIFT = 0.02         # a correction typed in at the pause, at most (more: something is wrong; start over)
SPOT_BUSY = 0.05         # share of the lid's spot that may show something else (another colour, white) in the image
HOLD_SEGMENTS = ('lift', 'remove', 'carry', 'shift', 'descend')
STATE = 'lid_state.json'


# ------------------------------------------------------------------------------------------------ seeing
def colour_px(img, colours):
    """Pixels of any of the colours (uint8, 1 = coloured), with the holes inside each patch filled (an open pot's
    shaded inside, a dark knob)."""
    m = np.zeros(img.shape[:2], np.uint8)
    for c in set(colours):
        m |= (colour_mask(img, c) > 0).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, [c for c in cnt if cv2.contourArea(c) >= 30], -1, 1, -1)
    return out


def outline_px(cam, c, rings):
    return cv2.convexHull(cam.project(ring_points(c, rings)).astype(np.float32)).reshape(-1, 2)


def fill(shape, polys, off=(0, 0), aa=False):
    img = np.zeros(shape, np.float32)
    for p in polys:
        q = np.asarray(p, float) - off
        if aa:
            cv2.fillConvexPoly(img, np.round(q * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
        else:
            cv2.fillConvexPoly(img, np.round(q).astype(np.int32), 1.0)
    return np.minimum(img, 1.0)


def fit_outlines(mask, keep, cam, models, guesses, step=0.008):
    """Fit the centres of several objects together: the union of their outlines (models: one ring list each, see
    lidplan) against the coloured pixels (mask), where keep is 1 (the arm's pixels count for neither). Returns
    (centres, iou of the union, per object: share of its outline (where kept) that is coloured)."""
    H, W = mask.shape
    pts = np.vstack([outline_px(cam, g, m) for g, m in zip(guesses, models)])
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int) - 60, 0)
    x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 60, [W, H])
    if x1 - x0 < 10 or y1 - y0 < 10:
        return [np.asarray(g, float) for g in guesses], 0.0, [0.0] * len(models)
    blob = mask[y0:y1, x0:x1].astype(np.float32)
    kp = keep[y0:y1, x0:x1].astype(np.float32)
    blob *= kp
    n = len(models)

    def render(x):
        return fill(blob.shape, [outline_px(cam, x[2 * i:2 * i + 2], models[i]) for i in range(n)], (x0, y0), True)

    def cost(x):
        r = render(x) * kp
        return 1.0 - np.minimum(r, blob).sum() / max(np.maximum(r, blob).sum(), 1e-6)
    from scipy.optimize import minimize
    x0_ = np.concatenate([np.asarray(g, float)[:2] for g in guesses])
    sim = np.vstack([x0_] + [x0_ + np.eye(len(x0_))[k] * step for k in range(len(x0_))])
    res = minimize(cost, x0_, method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=2e-4, fatol=1e-4,
                                                                 maxiter=400 * len(x0_)))
    cs = [res.x[2 * i:2 * i + 2].copy() for i in range(n)]
    cover = []
    for i in range(n):
        r = fill(blob.shape, [outline_px(cam, cs[i], models[i])], (x0, y0)) * kp
        cover.append(float((r * blob).sum() / max(r.sum(), 1e-6)))
    return cs, float(1 - res.fun), cover


def visible_share(cam, c, rings, keep):
    r = fill(keep.shape, [outline_px(cam, c, rings)])
    return float((r * keep).sum() / max(r.sum(), 1e-6))


def blob_guesses(mask, cam, z, reach=0.45, min_area=400, n=1):
    """Centres (on the plane at height z) of the n largest coloured patches within reach; with one patch for two
    objects, its two halves (k-means on its pixels)."""
    k, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    big = []
    for i in range(1, k):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        p = cam.on_plane(cent[i][None], z)[0]
        if np.hypot(p[0], p[1]) <= reach and p[0] >= -0.05:
            big.append((stats[i, cv2.CC_STAT_AREA], i))
    big.sort(reverse=True)
    if not big:
        return []
    if n == 1 or len(big) >= n:
        return [(cam.on_plane(cent[i][None], z)[0][:2], i) for _, i in big[:n]]
    ys, xs = np.nonzero(lab == big[0][1])
    P = np.c_[xs, ys].astype(np.float32)
    _, _, ctr = cv2.kmeans(P, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                           cv2.KMEANS_PP_CENTERS)
    return [(cam.on_plane(c[None], z)[0][:2], big[0][1]) for c in ctr]


def find_lid_on_pot(img, cam, lid, pot, ignore=None, guess=None):
    """The pot with its lid on: the largest patch of the lid's colour (and the pot's, if the same) with their outline
    fitted. Returns None or dict(center, iou, visible, on, outline_px): on is the share of the band between the
    pot's rim and the lid's top that is lid-coloured (the lid is on when it is high)."""
    keep = np.ones(img.shape[:2], np.uint8) if ignore is None else (ignore == 0).astype(np.uint8)
    mask = colour_px(img, [lid.colour]) & keep
    rings = lid_on_pot_rings(lid, pot)
    if guess is None:
        g = blob_guesses(mask, cam, lid.top(pot.height))
        if not g:
            return None
        guess = g[0][0]
    (c,), iou, (cover,) = fit_outlines(mask, keep, cam, [rings], [guess])
    return dict(center=c, iou=iou, cover=cover, visible=visible_share(cam, c, rings, keep),
                on=lid_band(img, cam, lid, pot, c, keep), on_raw=lid_band(img, cam, lid, pot, c, keep, True),
                outline_px=outline_px(cam, c, rings).tolist())


def lid_band(img, cam, lid, pot, c, keep, raw=False):
    """Share of what the lid adds to the open pot's outline (the band from the rim up to the lid's top and the knob)
    that is inside the lid colour's patches (holes filled: the arm's shadow darkens a lid's top; raw: the plain
    colour mask)."""
    full = fill(img.shape[:2], [outline_px(cam, c, lid_on_pot_rings(lid, pot))])
    opn = fill(img.shape[:2], [outline_px(cam, c, open_pot_rings(pot))])
    band = (full > 0) & (opn == 0) & (keep > 0)
    m = (colour_mask(img, lid.colour) > 0) if raw else colour_px(img, [lid.colour]) > 0
    return float((band & m).sum() / max(band.sum(), 1))


def lid_at(img, cam, lid, c, keep):
    """Share of the outline of a lid lying on the table at c that is lid-coloured (where kept)."""
    r = fill(img.shape[:2], [outline_px(cam, c, lid_on_table_rings(lid))]) * keep
    return float((r * colour_px(img, [lid.colour])).sum() / max(r.sum(), 1e-6))


def find_open_pot_and_lid(img, cam, lid, pot, ignore=None, guess_pot=None, guess_lid=None):
    """The open pot and the lid lying on the table, fitted together (one colour: their outlines may touch in the
    picture) or each on its own colour. Without guesses: the two largest patches (or the two halves of one).
    Returns None or dict(pot, lid (centres), iou, cover_pot, cover_lid, visible_pot, visible_lid)."""
    keep = np.ones(img.shape[:2], np.uint8) if ignore is None else (ignore == 0).astype(np.uint8)
    models = [open_pot_rings(pot), lid_on_table_rings(lid)]
    if lid.colour == pot.colour:
        mask = colour_px(img, [lid.colour]) & keep
        if guess_pot is not None and guess_lid is not None:
            tries = [(guess_pot, guess_lid)]
        else:
            g = blob_guesses(mask, cam, pot.height / 2, n=2)
            if len(g) < 2:
                return None
            tries = [(g[0][0], g[1][0]), (g[1][0], g[0][0])]
        best = None
        for gp, gl in tries:
            cs, iou, cover = fit_outlines(mask, keep, cam, models, [gp, gl])
            if best is None or iou > best[1]:
                best = (cs, iou, cover)
        (cp, cl), iou, (fp, fl) = best
    else:
        res = []
        for colour, model, z, guess in ((pot.colour, models[0], pot.height, guess_pot),
                                        (lid.colour, models[1], lid.rest_height, guess_lid)):
            mask = colour_px(img, [colour]) & keep
            if guess is None:
                g = blob_guesses(mask, cam, z)
                if not g:
                    return None
                guess = g[0][0]
            (c,), iou, (cover,) = fit_outlines(mask, keep, cam, [model], [guess])
            res.append((c, iou, cover))
        (cp, i1, fp), (cl, i2, fl) = res
        iou = min(i1, i2)
    return dict(pot=cp, lid=cl, iou=iou, cover_pot=fp, cover_lid=fl, visible_pot=visible_share(cam, cp, models[0], keep),
                visible_lid=visible_share(cam, cl, models[1], keep),
                apart=bool(np.hypot(*(np.asarray(cp) - cl)) > pot.R + lid.R - 0.01))   # side by side, not one on the other


def spot_free(img, cam, lid, pot, c0, xy, ignore=None):
    """Can the lid go down at xy? None, or why not: out of the webcam's view, or something there (any known colour,
    or white) on more than SPOT_BUSY of the space it will take (the pot and its lid, and the arm, left out)."""
    H, W = img.shape[:2]
    rings = [(lid.R + 0.01, 0.0), (lid.R + 0.01, lid.rest_height + 0.01)]
    uv = cam.project(ring_points(xy, rings))
    if not ((uv[:, 0] > 10).all() and (uv[:, 0] < W - 10).all() and (uv[:, 1] > 10).all() and (uv[:, 1] < H - 10).all()):
        return 'out of the webcam\'s view'
    m = fill((H, W), [outline_px(cam, xy, rings)]) > 0
    own = fill((H, W), [outline_px(cam, c0, lid_on_pot_rings(lid, pot) + [(pot.R, 0.0)])])
    own = cv2.dilate(own.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m &= ~own
    if ignore is not None:
        m &= ignore == 0
    if m.sum() < 50:
        return 'hidden from the webcam'
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    busy = (hsv[..., 1] < 45) & (hsv[..., 2] > 185)
    for c in COLOURS:
        busy |= colour_mask(img, c) > 0
    frac = float((busy & m).sum() / m.sum())
    return None if frac <= SPOT_BUSY else f'something is there ({frac:.0%} of it is not bare table)'


def preview(img, cam, lid, pot, c0=None, plan=None, seen=None, texts=()):
    vis = img.copy()
    if c0 is not None:
        cv2.polylines(vis, [np.round(outline_px(cam, c0, lid_on_pot_rings(lid, pot))).astype(np.int32)], True,
                      (0, 255, 0), 2, cv2.LINE_AA)
    if seen is not None:
        cv2.polylines(vis, [np.round(outline_px(cam, seen['pot'], open_pot_rings(pot))).astype(np.int32)], True,
                      (0, 255, 0), 2, cv2.LINE_AA)
        cv2.polylines(vis, [np.round(outline_px(cam, seen['lid'], lid_on_table_rings(lid))).astype(np.int32)], True,
                      (255, 80, 0), 2, cv2.LINE_AA)
    parts = [] if plan is None else [p for p in (plan.get('off'), plan.get('on')) if p]
    if plan is not None and plan.get('spot') is not None:
        cv2.polylines(vis, [np.round(outline_px(cam, plan['spot'], lid_on_table_rings(lid))).astype(np.int32)], True,
                      (255, 255, 0), 2, cv2.LINE_AA)
    if parts:
        try:
            from home.preview import Ghost
            g = Ghost(cam)
            poses = [dict(p['segments'])['grasp'][-1] for p in parts] + [parts[-1]['q_release_at']]
            vis = g.overlay(vis, poses, [(60, 200, 60), (255, 120, 60), (200, 200, 200)][:len(poses)])
            g.r.close()
        except Exception as e:                                  # no OpenGL: the path alone still helps
            cv2.putText(vis, f'(no ghost: {type(e).__name__})', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        for p in parts:
            uv = cam.project(np.array(p['tcp_path'])).astype(np.int32)
            cv2.polylines(vis, [uv], False, (255, 0, 255), 2, cv2.LINE_AA)
    for i, t in enumerate(texts):
        cv2.putText(vis, t, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, 'green: pot (and lid) found; blue: the lid; cyan: where the lid goes down; magenta: hand path',
                (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


# ------------------------------------------------------------------------------------------------ the grip
def grip_state(arm, jm, kin, lid, closed_gap=None):
    """Did the jaws close on the knob? Not on nothing, not stopped wide (on the lid's edge, the pot), not past the
    knob's width; with closed_gap (the gap at the grasp): not closed further since (the lid slipped out). With the
    raw backend also a load on the gripper."""
    q = jm.to_q(arm.read())
    gap = float(kin.gap(q[5]))
    g = dict(gap_mm=round(gap * 1000, 1), knob_mm=round(lid.knob_diameter * 1000, 1))
    if hasattr(arm, 'gripper'):
        g.update(arm.gripper())
    if gap < max(GAP_NOTHING, float(kin.rb.jaw_gap[0]) + 0.001):    # the model's jaw reads >= 5.9 mm shut
        return False, {**g, 'why': 'closed on nothing'}
    if closed_gap is not None and gap < closed_gap - SLIP * GRIP_SQUEEZE:
        return False, {**g, 'why': 'the jaws closed further: the knob slipped out'}
    if gap > lid.knob_diameter + GAP_ABOVE:
        return False, {**g, 'why': 'stopped wide: caught something wider than the knob'}
    if gap < lid.knob_diameter - GAP_BELOW:
        return False, {**g, 'why': 'closed further than the knob is wide: slipped off it'}
    if 'load' in g and g['load'] <= 8:
        return False, {**g, 'why': 'no squeeze on the gripper'}
    return True, g


def ease_grip(segs, q_hold):
    """The jaw's target in the segments that carry the lid set to q_hold (the release only opens from there)."""
    out = []
    for name, Q in segs:
        Q = np.array(Q, float)
        if name in HOLD_SEGMENTS:
            Q[:, 5] = q_hold
        elif name == 'release':
            Q[:, 5] = np.maximum(Q[:, 5], q_hold)
        out.append((name, Q))
    return out


# ------------------------------------------------------------------------------------------------ the run
def look(camera, clock, cam, kin, q, wait=0.5):
    clock.sleep_until(clock.now() + wait)
    img = camera.read()
    return img, kin.silhouette_px(cam, q, img.shape)


def do_part(part, plan, ex, arm, jm, kin, lid, pot, opts, say, ask, res, sk, limits):
    """Run one part (plan['kind'] 'off' or 'on') with its grip checks (and, for 'on', the pause above the pot).
    Returns None when it ran through (back at rest), or the result word for a failure (res['at_rest'] says whether
    the arm went back to rest)."""
    segs = dict(plan['segments'])
    firm = hasattr(arm, 'firm_grip')
    tag = part
    res['at_rest'] = False
    say(f'{tag}: approach the knob')
    ex.run(segs['approach'], 'approach')
    say(f'{tag}: grasp the knob')
    ex.run(segs['grasp'], 'grasp')
    ok, g = grip_state(arm, jm, kin, lid)
    res[f'{tag}_grip_after_close'] = g
    if not ok:
        say(f'the jaws stopped at a {g["gap_mm"]:.0f} mm gap ({g["why"]}): letting go and backing off')
        ex.run(plan['abort'][0][1], 'abort')
        res['at_rest'] = True
        return 'grasp_miss'
    closed = g['gap_mm'] / 1000
    if firm:
        res[f'{tag}_firm_grip'] = arm.firm_grip(True)
    hold_gap = max(float(kin.rb.jaw_gap[0]), closed - GRIP_SQUEEZE)
    q_hold = kin.q_for_gap(hold_gap)
    segs = dict(ease_grip(list(segs.items()), q_hold))
    res[f'{tag}_hold_gap_mm'] = round(hold_gap * 1000, 1)
    say(f'{tag}: holding the knob (gap {g["gap_mm"]:.0f} mm); lifting a little')
    ex.run(segs['lift'], 'lift')
    ok, g = grip_state(arm, jm, kin, lid, closed)
    res[f'{tag}_grip_after_lift'] = g
    if not ok:
        if firm:
            arm.firm_grip(False)
        if 'nothing' in g['why'] or 'slipped out' in g['why']:
            say(f'lost the lid in the lift ({g["why"]}): opening and going back to rest')
            ex.run(plan['abort_lift'][0][1], 'abort_lift')
            res['at_rest'] = True
        else:
            ex.stop_here()
            say(f'the grip looks wrong after the lift ({g["why"]}); stopping here (the arm holds where it is)')
        return 'dropped'
    if part == 'off':
        say('off: lifting it off and setting it down beside the pot')
        ex.run(segs['remove'], 'remove')
        tail = [('release', segs['release']), ('return', segs['return'])]
    else:
        say('on: carrying it over the pot')
        ex.run(segs['carry'], 'carry')
        tail = [('descend', segs['descend']), ('release', segs['release']), ('return', segs['return'])]
        if opts.get('pause', True):
            du = dv = 0.0
            q_now = plan['q_hover']
            while True:
                ans = ask('\nThe lid is just above the pot. Enter: put it on. Or a correction in mm, "along,across" '
                          '(along the line from the robot through the pot, away +; across, to the robot\'s left +), '
                          'e.g. 3,-2: ').strip()
                if not ans:
                    break
                sh = parse_shift(ans)
                if sh is None:
                    say('type two numbers in mm, like 3,-2 (or just Enter)')
                    continue
                a_, b_ = sh
                if max(abs(du + a_), abs(dv + b_)) > MAX_SHIFT:
                    say(f'that is more than {MAX_SHIFT * 1000:.0f} mm from where the lid came off: something has '
                        f'moved. Ctrl-C, take the lid out of the jaws and start over')
                    continue
                rp = replan_descent(kin, q_now, lid, pot, plan, du + a_, dv + b_, sk, limits)
                if not rp['ok']:
                    say(f'cannot go there ({rp.get("why", "")}); try a smaller correction')
                    continue
                du, dv = du + a_, dv + b_
                rsegs = dict(ease_grip(rp['segments'], q_hold))
                ex.run(rsegs['shift'], 'shift')
                q_now = rsegs['shift'][-1]
                tail = [('descend', rsegs['descend']), ('release', rsegs['release']), ('return', rsegs['return'])]
                res['shift_mm'] = [round(du * 1000, 1), round(dv * 1000, 1)]
                say(f'moved: now {du * 1000:+.0f} mm along, {dv * 1000:+.0f} mm across')
    for name, Q in tail:
        if name == 'release' and firm:
            arm.firm_grip(False)
        say({'descend': 'on: lowering it onto the pot', 'release': f'{tag}: let go',
             'return': f'{tag}: back to rest'}[name])
        ex.run(Q, name)
    res['at_rest'] = True
    return None


def check_aside(img, ign, cam, lid, pot, c0_cam, exp_lid, log):
    """After the lid was set aside: is the pot open, and is the lid where it was put? Returns (seen or None, failure
    word or None)."""
    seen = find_open_pot_and_lid(img, cam, lid, pot, ign, guess_pot=c0_cam, guess_lid=exp_lid)
    keep = np.ones(img.shape[:2], np.uint8) if ign is None else (ign == 0).astype(np.uint8)
    band = lid_band(img, cam, lid, pot, seen['pot'] if seen else c0_cam, keep)
    band_raw = lid_band(img, cam, lid, pot, seen['pot'] if seen else c0_cam, keep, True)
    log['look_aside'] = None if seen is None else dict(
        pot=np.round(seen['pot'], 4).tolist(), lid=np.round(seen['lid'], 4).tolist(), iou=round(seen['iou'], 3),
        cover_pot=round(seen['cover_pot'], 2), cover_lid=round(seen['cover_lid'], 2), lid_band_on_pot=round(band, 2),
        lid_band_raw=round(band_raw, 2),
        lid_from_expected_mm=round(float(np.hypot(*(seen['lid'] - exp_lid))) * 1000, 1),
        pot_from_first_look_mm=round(float(np.hypot(*(seen['pot'] - c0_cam))) * 1000, 1))
    if seen is None or seen['cover_lid'] < MIN_FIT or seen['visible_lid'] < MIN_VISIBLE or not seen['apart']:
        return seen, 'not_removed' if band >= MIN_ON else 'lost_lid'
    if seen['cover_pot'] < MIN_FIT:
        return seen, 'lost_pot'
    return seen, None


def where_to_put_back(seen, state):
    """From what the camera sees now and what the arm did (state: seat and lid in the arm's terms, the camera's view
    of the pot and the lid then): where to pick the lid up (lid_xy) and where it goes (seat_xy), the closing azimuth
    (None: any) and how they were decided."""
    if state is None:
        return dict(lid_xy=np.asarray(seen['lid'], float), seat_xy=np.asarray(seen['pot'], float), az=None,
                    how='camera only (no record of where the lid came off)')
    shift = np.asarray(state['seat'], float) - np.asarray(state['cam_pot'], float)   # arm minus camera, at the pot
    d_pot = float(np.hypot(*(np.asarray(seen['pot']) - state['cam_pot'])))
    d = np.asarray(seen['lid'], float) - state['cam_lid']
    az = np.radians(state['az_deg'])
    along, across = float(d @ [np.cos(az), np.sin(az)]), float(d @ [-np.sin(az), np.cos(az)])
    lid_ok = LID_ALONG[0] < along < LID_ALONG[1] and abs(across) < LID_ACROSS
    out = dict(az=az, pot_moved_mm=round(d_pot * 1000, 1), lid_moved_mm=[round(along * 1000, 1), round(across * 1000, 1)])
    out['seat_xy'] = np.asarray(state['seat'], float) if d_pot < REPLAY_TOL else np.asarray(seen['pot']) + shift
    out['lid_xy'] = np.asarray(state['lid'], float) if lid_ok else np.asarray(seen['lid']) + shift
    out['how'] = ('the pot ' + ('as the arm left it' if d_pot < REPLAY_TOL else f'moved {d_pot * 1000:.0f} mm: as seen')
                  + ', the lid ' + ('as the arm left it' if lid_ok else
                                    f'moved {along * 1000:.0f} mm along the jaws, {across * 1000:.0f} across: as seen'))
    if d_pot >= REPLAY_TOL or not lid_ok:
        out['az'] = None
    return out


def run(arm, camera, clock, cam, jm, kin, lid, pot, q0, opts, say=print, ask=None, log=None):
    """Look, plan and (opts['execute']) do it. opts: mode ('both', 'off', 'on'), speed, execute, yes, pause, robot_id,
    limits, preview (a path), executor (an Executor to use instead of a new one), state (the lid_state record for
    'on'), save_state (a function taking the new record). Returns the log dict; log['result'] is one of no_lid,
    not_found, no_plan, dry_run, cancelled, grasp_miss, dropped, not_removed, lost_lid, lost_pot, no_plan_on, stopped,
    off_done, done."""
    log = {} if log is None else log
    ask = ask or (lambda prompt: input(prompt))           # looked up when asked (a test may stand in for input)
    sk = load_skill()
    mode = opts.get('mode', 'both')
    limits = opts.get('limits')
    if limits is None and opts.get('robot_id'):              # the joint ranges of the servo calibration
        from home.rimgrasp import real_limits
        limits = real_limits(jm, opts['robot_id'])
    save_state = opts.get('save_state') or (lambda rec: None)
    t0 = time.time()
    img = camera.read()
    arm_px = kin.silhouette_px(cam, q0, img.shape)          # the arm may hide part of the pot
    prev = opts.get('preview')
    c0_cam = seen = None
    if mode in ('both', 'off'):
        found = find_lid_on_pot(img, cam, lid, pot, ignore=arm_px)
        if found is not None:
            log['found'] = {k: (np.round(v, 4).tolist() if k == 'center' else round(v, 3))
                            for k, v in found.items() if k != 'outline_px'}
        if found is None or found['iou'] < MIN_FIT or found['visible'] < MIN_VISIBLE:
            if prev:
                cv2.imwrite(prev, preview(img, cam, lid, pot, None if found is None else found['center']))
            log['result'] = 'no_lid'
            say(f'no {pot.colour} pot with its {lid.colour} lid on found' + ('' if found is None else
                f' (the best patch matches their outline {found["iou"]:.0%}, {found["visible"]:.0%} of it not behind '
                f'the arm)'))
            return log
        if found['on'] < MIN_ON:
            say(f'warning: only {found["on"]:.0%} of the band just above the pot\'s rim looks {lid.colour}: if the lid '
                f'is already off, stop here and use --on (with the lid on, the arm\'s shadow can do this too)')
        c0_cam = found['center']
        say(f'pot with its lid at x {c0_cam[0] * 100:.1f}, y {c0_cam[1] * 100:.1f} cm (outline fit {found["iou"]:.2f})')
        plan = plan_lid(kin, q0, lid, pot, c0_cam, sk, limits,
                        spot_ok=lambda xy: spot_free(img, cam, lid, pot, c0_cam, xy, arm_px))
        log['plan'] = summary(plan)
    else:
        state = opts.get('state')
        g_pot = None if state is None else np.asarray(state['cam_pot'], float)
        g_lid = None if state is None else np.asarray(state['cam_lid'], float)
        seen = find_open_pot_and_lid(img, cam, lid, pot, arm_px, g_pot, g_lid)
        if seen is not None:
            log['found'] = dict(pot=np.round(seen['pot'], 4).tolist(), lid=np.round(seen['lid'], 4).tolist(),
                                iou=round(seen['iou'], 3), cover_pot=round(seen['cover_pot'], 2),
                                cover_lid=round(seen['cover_lid'], 2))
        if seen is None or min(seen['cover_pot'], seen['cover_lid']) < MIN_FIT \
                or min(seen['visible_pot'], seen['visible_lid']) < MIN_VISIBLE or not seen['apart']:
            if prev:
                cv2.imwrite(prev, preview(img, cam, lid, pot, seen=seen))
            log['result'] = 'not_found'
            say(f'no open {pot.colour} pot with its {lid.colour} lid lying beside it found' + ('' if seen is None else
                f' (pot {seen["cover_pot"]:.0%}, lid {seen["cover_lid"]:.0%} of their outlines matched'
                + ('' if seen['apart'] else '; they overlap: is the lid still on the pot?') + ')'))
            return log
        wb = where_to_put_back(seen, state)
        log['put_back'] = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in wb.items()}
        say(f'open pot at x {seen["pot"][0] * 100:.1f}, y {seen["pot"][1] * 100:.1f} cm, the lid at x '
            f'{seen["lid"][0] * 100:.1f}, y {seen["lid"][1] * 100:.1f} cm ({wb["how"]})')
        on = plan_on(kin, q0, lid, pot, wb['lid_xy'], wb['seat_xy'], sk, limits, az=wb['az'])
        plan = dict(ok=on['ok'], reason=None if on['ok'] else f'on: {on["reason"]}', on=on, spot=None)
        log['plan'] = summary(plan)
    log['plan_s'] = round(time.time() - t0, 1)
    if prev:
        cv2.imwrite(prev, preview(img, cam, lid, pot, c0_cam, plan if plan['ok'] else None, seen))
    if not plan['ok']:
        log['result'] = 'no_plan'
        say(f'no plan: {plan["reason"]}')
        return log
    parts = [p for p in (plan.get('off'), plan.get('on')) if p]
    dur = sum(p['checks']['duration_s'] for p in parts)
    vmax = max(max(p['checks']['max_joint_speed_deg_s']) for p in parts)
    say(f'plan ({log["plan_s"]} s): {dur:.0f} s at full speed' + (f'; the lid goes down {plan["side"].replace("_", " ")}'
                                                                  f' of the pot' if plan.get('side') else '')
        + f'; joints at most {vmax:.0f} deg/s')
    if not opts.get('execute'):
        log['result'] = 'dry_run'
        return log
    speed = opts.get('speed', 0.5)
    what = {'both': 'take the lid off and put it back', 'off': 'take the lid off', 'on': 'put the lid on'}[mode]
    try:
        go = opts.get('yes') or ask(f'\nRun it ({what}) at {speed:.0%} speed? The arm will move. [type yes] '
                                    ).strip() == 'yes'
    except (KeyboardInterrupt, EOFError):
        go = False
    if not go:
        say('cancelled: nothing moved')
        log['result'] = 'cancelled'
        return log
    ex = opts.get('executor') or HoldingExecutor(arm, jm, clock, kin, speed=speed)
    res = log.setdefault('execution', {})
    try:
        if mode in ('both', 'off'):
            off = plan['off']
            why = do_part('off', off, ex, arm, jm, kin, lid, pot, opts, say, ask, res, sk, limits)
            if why:
                log['result'] = why
                return log
            exp_lid = c0_cam + np.asarray(off['lid_set']) - np.asarray(off['lid_held'])
            q_now = jm.to_q(arm.read())
            img2, ign2 = look(camera, clock, cam, kin, q_now)
            seen, why = check_aside(img2, ign2, cam, lid, pot, c0_cam, exp_lid, log)
            if prev:
                cv2.imwrite(prev.replace('.jpg', '_aside.jpg'), preview(img2, cam, lid, pot, seen=seen))
            if why:
                log['result'] = why
                say({'not_removed': 'the lid still looks to be on the pot: stopping (at rest)',
                     'lost_lid': 'the lid is not where it was put down: stopping (at rest)',
                     'lost_pot': 'the open pot is not where it was: stopping (at rest)'}[why])
                return log
            rec = dict(state='off', seat=off['lid_held'], lid=off['lid_set'], az_deg=off['az_deg'],
                       cam_pot=np.round(c0_cam, 5).tolist(), cam_lid=np.round(exp_lid, 5).tolist(),
                       zero_deg=list(jm.zero_deg), t=time.strftime('%Y-%m-%d %H:%M:%S'))
            save_state(rec)
            say(f'the lid is off, beside the pot ({log["look_aside"]["lid_from_expected_mm"]:.0f} mm from where it '
                f'was meant to go, as seen)')
            if mode == 'off':
                log['result'] = 'off_done'
                return log
            wb = where_to_put_back(seen, rec)
            log['put_back'] = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in wb.items()}
            if wb['az'] is not None and np.abs(q_now - q0)[:5].max() < np.radians(2):
                on = plan['on']                                     # as planned: nothing moved, the arm at rest
            else:
                say(f'planning the way back ({wb["how"]})')
                on = plan_on(kin, q_now, lid, pot, wb['lid_xy'], wb['seat_xy'], sk, limits, az=wb['az'])
                log['plan_on_again'] = summary(dict(ok=on['ok'], reason=on['reason'], on=on))
                if not on['ok']:
                    log['result'] = 'no_plan_on'
                    say(f'cannot plan putting the lid back: {on["reason"]} (the lid is off; ./lid --on later)')
                    return log
        else:
            on = plan['on']
        why = do_part('on', on, ex, arm, jm, kin, lid, pot, opts, say, ask, res, sk, limits)
        if why:
            log['result'] = why
            return log
        log['result'] = 'done'
        save_state(dict(state='on', seat=on['place'], t=time.strftime('%Y-%m-%d %H:%M:%S')))
    except Abort as e:
        say(f'\nSTOPPED: {e}')
        log['result'] = 'stopped'
        res['reason'] = str(e)
        res['at_rest'] = False
        return log
    except (KeyboardInterrupt, EOFError):
        ex.stop_here()
        say('\nSTOPPED: stopped by you (Ctrl-C); the arm holds its position')
        log['result'] = 'stopped'
        res['reason'] = 'Ctrl-C'
        res['at_rest'] = False
        return log
    finally:
        log['executor'] = ex.log[::5]
    # look again: is the lid on the pot, and is nothing left beside it?
    img3, ign3 = look(camera, clock, cam, kin, jm.to_q(arm.read()))
    seat_cam = c0_cam if c0_cam is not None else np.asarray(seen['pot'], float)     # where the camera saw the pot
    back = find_lid_on_pot(img3, cam, lid, pot, ign3, guess=seat_cam)
    keep3 = (ign3 == 0).astype(np.uint8)
    spot = plan.get('spot') if plan.get('spot') is not None else (None if seen is None else seen['lid'])
    at_spot = None if spot is None else lid_at(img3, cam, lid, np.asarray(spot, float), keep3)
    on_pot = back is not None and back['iou'] >= MIN_FIT and (at_spot is None or at_spot < SPOT_EMPTY)
    log['after'] = dict(lid_on_pot=bool(on_pot), band=None if back is None else round(back['on'], 2),
                        band_raw=None if back is None else round(back['on_raw'], 2),
                        iou=None if back is None else round(back['iou'], 3),
                        lid_colour_at_spot=None if at_spot is None else round(at_spot, 2))
    if prev:
        cv2.imwrite(prev.replace('.jpg', '_after.jpg'), preview(img3, cam, lid, pot, None if back is None
                                                                else back['center']))
    say('the lid is back on the pot' if on_pot else
        'the lid still seems to be beside the pot: look at it' if at_spot is not None and at_spot >= SPOT_EMPTY else
        'the pot with its lid on is not where it was: look at it')
    return log


def summary(plan):
    """What the log keeps of a plan (no joint arrays)."""
    keep = ('ok', 'reason', 'kind', 'az_deg', 'pick', 'place', 'checks', 'gap_open_mm', 'expected_gap_mm', 'ik_err_mm',
            'above_knob_mm', 'rise_scale', 'lid_held', 'lid_set', 'hover_mm', 'grasp_tcp', 'end_tcp', 'size_ratio')
    out = {k: plan.get(k) for k in ('ok', 'reason', 'side', 'spot', 'tried')}
    for part in ('off', 'on'):
        if plan.get(part):
            out[part] = {k: plan[part].get(k) for k in keep}
    return out


# ------------------------------------------------------------------------------------------------ command line
def load_or_default(path, cls):
    if os.path.exists(path):
        obj = cls(**json.load(open(path)))
    else:
        obj = cls()
        json.dump(spec_dict(obj), open(path, 'w'), indent=1)
        print(f'wrote default {path}: measure your {"lid" if cls is LidSpec else "pot"} and edit it')
    if obj.colour not in COLOURS:
        raise SystemExit(f'{path}: colour {obj.colour!r} is not one of the presets ({", ".join(COLOURS)})')
    return obj


def load_state(d, jm):
    """The record of where the lid was set aside (lid_state.json), if it is for the lid being off and the same
    calibration; else None."""
    p = os.path.join(d, STATE)
    if not os.path.exists(p):
        return None
    try:
        rec = json.load(open(p))
    except (ValueError, OSError):
        return None
    if rec.get('state') != 'off' or np.abs(np.subtract(rec.get('zero_deg', [99] * 5), jm.zero_deg)).max() > 0.01:
        return None
    return rec


AFTER_STOP = after_stop('the lid', './lid', 'home.lid')
FOLDED_LIFT = np.radians(-70)   # at rest the upper arm leans back on its stop (owner's arm -96 deg; sim -100 deg)


def folded(kin, q):
    """At rest: folded on its stops. home.auto.at_rest_pose only asks that the arm's lowest point be near the table,
    which a hand held just above the pot also is (the lid's pause: 5-6 cm); here the upper arm must also lean back."""
    return kin.cloud_world(q)[:, 2].min() < 0.06 and q[1] < FOLDED_LIFT


def go_rest(a, jm, kin, d):
    """home.auto.go_rest with folded() as its test for "already at rest": with auto's own test it would switch the
    motors off at once with the hand held low over the pot."""
    from home import auto
    weak = auto.at_rest_pose
    auto.at_rest_pose = folded
    try:
        return auto.go_rest(a, jm, kin, d)
    finally:
        auto.at_rest_pose = weak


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
    from home.auto import lock_arm, open_arm, open_camera
    from home.camtrack import follow
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_kit_args(ap)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--off', action='store_true', help='only take the lid off and set it beside the pot')
    g.add_argument('--on', action='store_true', help='only put the lid (lying beside the pot) back on')
    ap.add_argument('--colour', default=None, help='the lid\'s and the pot\'s colour preset ("red", or "red,blue" for '
                                                   'lid and pot), saved in lid.json and pot.json')
    ap.add_argument('--no-pause', dest='pause', action='store_false', help='do not stop above the pot')
    a = ap.parse_args()
    d = a.calib_dir
    mode = 'off' if a.off else 'on' if a.on else 'both'
    if a.check:
        cols = []
        for f, cls in (('lid.json', LidSpec), ('pot.json', PotSpec)):
            p = os.path.join(d, f)
            c = json.load(open(p)).get('colour', cls().colour) if os.path.exists(p) else cls().colour
            if c in COLOURS and c not in [x for _, x in cols]:
                cols.append((f'the {f[:-5]}', c))
        return check(a, files=('lid.json', 'pot.json'), in_view=cols, cmd='./lid')
    miss = missing_setup(a)
    if miss:
        raise SystemExit('not ready:\n' + '\n'.join(f'  - missing {w}: {h}' for w, h in miss))
    jm = JointMap.load(os.path.join(d, 'joint_map.json'))
    cam = CamModel.load(os.path.join(d, 'camera.json'))
    kin = Kin()
    lid_path, pot_path = os.path.join(d, 'lid.json'), os.path.join(d, 'pot.json')
    if a.colour:
        names = [c.strip().lower() for c in a.colour.split(',')]
        if len(names) not in (1, 2) or any(c not in COLOURS for c in names):
            raise SystemExit(f'--colour takes a preset name, or two ("lid,pot"): {", ".join(COLOURS)} '
                             f'(got {a.colour!r})')
        for p, cls, c in ((lid_path, LidSpec, names[0]), (pot_path, PotSpec, names[-1])):
            spec = cls(**json.load(open(p))) if os.path.exists(p) else cls()
            spec.colour = c
            json.dump(spec_dict(spec), open(p, 'w'), indent=1)
        print(f'lid {names[0]}, pot {names[-1]} (saved in {lid_path} and {pot_path})')
    lid = load_or_default(lid_path, LidSpec)
    pot = load_or_default(pot_path, PotSpec)
    _lock = lock_arm(d)                                  # noqa: F841 (held until the program ends)
    if a.rest:
        return go_rest(a, jm, kin, d)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = dict(args=vars(a), t=time.strftime('%Y-%m-%d %H:%M:%S'), lid_spec=spec_dict(lid), pot_spec=spec_dict(pot))
    arm = camera = None
    try:
        arm = open_arm(a)
        q0 = jm.to_q(arm.read())
        if not folded(kin, q0):
            raise SystemExit('the arm is not at rest (a run stopped it partway?): ./lid --rest '
                             '(python -m home.lid --rest --execute)')
        json.dump(dict(q=q0.tolist(), t=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(d, 'rest_pose.json'), 'w'))
        camera = open_camera(a)
        img = camera.read()
        ref_path = os.path.join(d, 'camera_ref.jpg')
        if os.path.exists(ref_path):
            cam2, rep = follow(cam, cv2.imread(ref_path), img)
            log['camera_check'] = rep
            if cam2 is not cam:
                print(f'the webcam view moved {rep["view_shift_px"]:.0f} px since calibration: followed it')
                cam = cam2
                cam.save(os.path.join(d, 'camera.json'))
                cv2.imwrite(ref_path, img)
        state = load_state(d, jm)
        if state is not None and mode != 'on':
            print(f'note: {STATE} says the lid was set down beside the pot ({state["t"]}); if it is still off, stop '
                  f'and use --on')
        state = state if mode == 'on' else None
        log['state_used'] = state

        def save_state(rec):
            json.dump(rec, open(os.path.join(d, STATE), 'w'), indent=1)
        opts = dict(mode=mode, speed=a.speed, execute=a.execute, yes=a.yes, pause=a.pause, robot_id=a.robot_id,
                    preview=os.path.join(d, 'lid_preview.jpg'), state=state, save_state=save_state)
        run(arm, camera, Clock(), cam, jm, kin, lid, pot, q0, opts, log=log)
        print(f'preview: {opts["preview"]}')
        moved = 'execution' in log                       # nothing moved: the arm is as it was, at rest
        at_rest = (log['execution'].get('at_rest') if moved else True) and folded(kin, jm.to_q(arm.read()))
        if a.execute and at_rest and a.backend == 'raw':
            arm.release()
            print('at rest: motors off')
        elif log.get('result') in ('stopped', 'dropped'):
            print(AFTER_STOP)
    finally:
        os.makedirs(os.path.join(d, 'runs'), exist_ok=True)
        p = os.path.join(d, 'runs', f'{stamp}_lid.json')
        json.dump(log, open(p, 'w'), indent=1, default=lambda o: np.asarray(o).tolist())
        if arm is not None:
            arm.disconnect()
        if camera is not None:
            camera.close()


if __name__ == '__main__':
    sys.exit(main())
