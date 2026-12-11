#!/usr/bin/env python3
"""Video -> dish-into-rack skill, from V2D Challenge Track 3 public episodes (December 2026 request: "a video of
someone putting a plate on the dish rack ... create a policy in the simulation ... I will run my SO-101 with that").

The challenge has no plate episode. The nearest ones put a dish into the same plastic dish rack:

  ep27  Pan_In_Dishrack    white pot: lifted from beside the rack, turned upside down in the air, lowered into it
  ep12  Cup_In_Dish_Rack   blue cup:  lifted from beside the rack, turned over in the air, lowered into it
  ep13  Cup_In_Dish_Rack   blue cup:  same task; used only if its track passes the sanity checks below
  ep26  Pan_In_Dishrack    white pot: taken OUT of the rack (the reverse motion); reported, not used

What carries over to a plate: how high above the rack the dish travels, when during the carry it is turned, where it
is when it arrives above its spot, how fast the last descent is, and how long the hand waits before letting go.

Input: per-object pose tracks and 3-D hand joints our challenge pipeline produced from the episode's head-camera videos
only (data/ep*_object_tracks.npz, data/ep*_hands.npz; see data/rack_provenance.json) and our reconstructed meshes for
the object sizes. No motion-capture data is read here.

Output: skill_rack.json: robot-independent numbers, each with the frame numbers it came from.

Usage: python3 extract_rack.py --meshes <v2d-track3>/meshes/library_v2
"""
import argparse
import json
import os

import numpy as np

from extract_skills import FPS, ang, first, load_mesh, smooth, world

HERE = os.path.dirname(os.path.abspath(__file__))
DISH = {27: ('white_pot', 0), 26: ('white_pot', 0), 12: ('blue_cup', 2), 13: ('blue_cup', 2)}   # name, axis column
INTO = (27, 12, 13)


def rack_up(meshes):
    """The rack's up direction in its mesh frame: the normal of its base (the bottom facets of its convex hull).
    Mesh x is close to up but not exactly (about 5 deg off); our table-plane fits agree with the base normal to 2-3 deg."""
    import trimesh
    h = trimesh.load(os.path.join(meshes, 'plastic_dish_rack.glb'), force='mesh').convex_hull
    N, A = h.face_normals, h.area_faces
    n0 = N[np.argmax(A * (N[:, 0] < -0.95))]
    sel = N @ n0 > np.cos(np.radians(5))
    u = -(N[sel] * A[sel, None]).sum(0)
    return u / np.linalg.norm(u)


def rack_frame(T, u_mesh):
    """Rack frame from its (static) pose: origin at the mesh origin, z up, x along the long side (mesh z), y across."""
    up = T[:3, :3] @ u_mesh
    lng = T[:3, 2] - (T[:3, 2] @ up) * up
    lng /= np.linalg.norm(lng)
    return T[:3, 3], np.stack([lng, np.cross(up, lng), up])


def episode(z, h, meshes, ep):
    name, ax = DISH[ep]
    O, R = z[name], z['plastic_dish_rack']
    n = len(O)
    T = R[:15].mean(0)
    o, F = rack_frame(T, rack_up(meshes))
    up = F[2]
    Vd, Vr = load_mesh(meshes, name), load_mesh(meshes, 'plastic_dish_rack')
    wr = (world(T, Vr) - o) @ F.T                         # rack vertices in the rack frame
    top, bottom = float(wr[:, 2].max()), float(wr[:, 2].min())
    lo_xy, hi_xy = wr[:, :2].min(0), wr[:, :2].max(0)
    # dish centre in the rack frame, and the height of its lowest point
    p = smooth((O[:, :3, 3] - o) @ F.T)
    low = smooth(np.array([((world(O[i], Vd) - o) @ up).min() for i in range(n)]))
    tilt = smooth(ang(O[:, :3, ax], up[None]))            # dish axis vs up: near 0 or 180 at rest
    rack_drift = float(np.linalg.norm(R[:, :3, 3] - R[:15, :3, 3].mean(0), axis=1).max())
    rest = np.median(p[-15:], 0)
    moved = np.linalg.norm(p - p[:15].mean(0), axis=1)
    lift = first(moved > 0.02)
    still = np.linalg.norm(p - rest, axis=1) < 0.005
    settle = next(i for i in range(n) if still[i:].all())  # from here on the dish stays within 5 mm of its rest
    inside = np.all((p[:, :2] > lo_xy) & (p[:, :2] < hi_xy), axis=1)
    hor_to_rest = np.linalg.norm(p[:, :2] - rest[:2], axis=1)
    rise = p[:, 2] - rest[2]                              # dish centre height above its rest position
    clear = low - top                                     # dish bottom above the rack top
    enter = first(inside, lift)                           # dish centre comes over the rack
    far = np.nonzero(hor_to_rest[:settle] >= 0.03)[0]
    over = int(far[-1] + 1)                               # from here on the dish stays within 3 cm (horizontally)
                                                          # of its rest spot: the final descent
    t0, t1 = tilt[:15].mean(), tilt[-15:].mean()
    frac = (tilt - t0) / (t1 - t0)
    turn_a, turn_b = first(frac > 0.1, lift), first(frac > 0.9, lift)
    carry = settle - lift
    v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] * FPS
    seg = np.arange(lift, settle)
    in5 = first(rise < 0.05, over)
    # release: the hand that carried (nearest palm during the carry) moves 3 cm further from the dish than at rest
    best = None
    for side in ('right', 'left'):
        P, ok_ = h['palm_' + side], h['valid_' + side]
        d = np.linalg.norm(P - O[:, :3, 3], axis=1)
        d[~ok_] = np.nan
        dm = np.nanmedian(d[seg]) if np.isfinite(d[seg]).any() else np.inf
        if best is None or dm < best[1]:
            best = (side, dm, d)
    side, _, d = best
    d_rest = np.nanmedian(d[settle:settle + 6])
    release = first(np.nan_to_num(d, nan=0) > d_rest + 0.03, settle)
    s = np.linspace(0, 1, 21)
    at = lambda x: np.interp(lift + s * carry, np.arange(n), x)
    r3 = lambda x: round(float(x), 3)
    return dict(
        episode=ep, dish=name, frames=n, fps=FPS, direction='into the rack' if ep in INTO else 'out of the rack',
        rack=dict(height_m=r3(top - bottom), top_m=r3(top), length_m=r3(hi_xy[0] - lo_xy[0]),
                  width_m=r3(hi_xy[1] - lo_xy[1])),
        sanity=dict(dish_start_above_rack_bottom_cm=round(100 * float(np.median(low[:15]) - bottom), 1),
                    dish_end_above_rack_bottom_cm=round(100 * float(np.median(low[-15:]) - bottom), 1),
                    rack_drift_cm=round(100 * rack_drift, 1),
                    end_inside_rack_footprint=bool(inside[-15:].all())),
        frames_events=dict(lift=lift, turn_start=turn_a, turn_end=turn_b, enter_rack=enter, over_spot=over,
                           last_5cm=in5, set_down=settle, release=release),
        dish_height_m=r3(np.ptp(Vd[:, ax])),
        turn_deg=round(float(abs(t1 - t0)), 1),
        turn_window_over_carry=[round((turn_a - lift) / carry, 2), round((turn_b - lift) / carry, 2)],
        turn_done_at_over_spot=round(float(np.clip(frac[over], 0, 1)), 2),
        clearance_at_enter_m=r3(clear[enter]),
        peak_clearance_m=r3(clear[seg].max()),
        peak_above_rest_m=r3(rise[seg].max()),
        hover_above_rest_m=r3(rise[over]), hover_clearance_m=r3(clear[over]),
        final_descent_s=round((settle - over) / FPS, 2),
        final_descent_speed_mps=r3(rise[over] / max((settle - over) / FPS, 1e-3)),
        last_5cm_s=round((settle - in5) / FPS, 2) if in5 is not None else None,
        carry_s=round(carry / FPS, 2), peak_speed_mps=r3(v[seg].max()),
        rest_in_rack_frame_m=rest.round(3).tolist(),
        release_hand=side, release_wait_s=round((release - settle) / FPS, 2) if release is not None else None,
        path=dict(note='s uniform in time from lift to set-down; rise = dish centre height above its rest (m); '
                       'progress = fraction of the horizontal way to the rest spot; turn = fraction of the turn done',
                  s=s.round(2).tolist(), rise=at(rise).round(3).tolist(),
                  progress=np.clip(1 - at(hor_to_rest) / max(hor_to_rest[lift], 1e-6), 0, 1).round(3).tolist(),
                  turn=np.clip(at(frac), 0, 1).round(3).tolist()))


def ok(e):
    """A track is used only if it is physically plausible (no ground truth involved)."""
    s = e['sanity']
    return (abs(s['dish_start_above_rack_bottom_cm']) < 2 and s['dish_end_above_rack_bottom_cm'] > -1
            and s['rack_drift_cm'] < 2 and s['end_inside_rack_footprint'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--meshes', required=True, help='aebatirel/v2d-track3 meshes/library_v2')
    ap.add_argument('--data', default=os.path.join(HERE, 'data'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    eps = {}
    for ep in (27, 12, 13, 26):
        z = np.load(os.path.join(a.data, f'ep{ep}_object_tracks.npz'))
        h = np.load(os.path.join(a.data, f'ep{ep}_hands.npz'))
        eps[ep] = episode(z, h, a.meshes, ep)
    used = [ep for ep in INTO if ok(eps[ep])]
    carry_keys = ['turn_window_over_carry', 'turn_done_at_over_spot', 'clearance_at_enter_m', 'peak_clearance_m',
                  'release_wait_s', 'carry_s', 'peak_speed_mps']
    # the final descent is measured only where it is separable: the dish arrives above its spot before it is low
    # (in ep13 the cup was lowered 3 cm beside its final spot, then shifted and re-seated)
    desc = [ep for ep in used if eps[ep]['hover_above_rest_m'] > 0.03]
    desc_keys = ['hover_above_rest_m', 'hover_clearance_m', 'final_descent_s', 'final_descent_speed_mps', 'last_5cm_s']
    summary = {k: [eps[ep][k] for ep in used] for k in carry_keys}
    summary.update({k: [eps[ep][k] for ep in desc] for k in desc_keys})
    summary['episodes_for_carry_numbers'] = used
    summary['episodes_for_descent_numbers'] = desc
    # the numbers a robot program uses: medians over the episodes, heights relative to the dish's height
    med = lambda k, eps_: float(np.median([eps[e][k] for e in eps_]))
    rel = lambda k, eps_: float(np.median([eps[e][k] / eps[e]['dish_height_m'] for e in eps_]))
    main = dict(
        note=('medians over episodes_for_carry_numbers / episodes_for_descent_numbers; *_over_dish_height = metres '
              'divided by the dish height (pot 13.1 cm, cup 16.7 cm; for a plate standing on its edge: its diameter)'),
        clearance_at_enter_over_dish_height=round(rel('clearance_at_enter_m', used), 2),
        peak_clearance_over_dish_height=round(rel('peak_clearance_m', used), 2),
        turn_start_over_carry=round(float(np.median([eps[e]['turn_window_over_carry'][0] for e in used])), 2),
        turn_end_over_carry=round(float(np.median([eps[e]['turn_window_over_carry'][1] for e in used])), 2),
        turn_done_before_final_descent_min=round(min(eps[e]['turn_done_at_over_spot'] for e in used), 2),
        hover_clearance_over_dish_height=round(rel('hover_clearance_m', desc), 3),
        final_descent_speed_mps=round(med('final_descent_speed_mps', desc), 3),
        last_5cm_s=round(med('last_5cm_s', desc), 2),
        release_wait_s=round(med('release_wait_s', used), 2),
        peak_speed_mps=round(med('peak_speed_mps', used), 3),
        episodes_for_carry_numbers=used, episodes_for_descent_numbers=desc)
    out = dict(main=main, used=used, not_used={ep: ('reverse motion (out of the rack)' if ep not in INTO else
                                         'failed the sanity checks: ' + json.dumps(eps[ep]['sanity']))
                                    for ep in eps if ep not in used},
               summary=dict(note='one value per episode, in the order given by episodes_for_*', **summary),
               episodes={str(k): v for k, v in eps.items()}, source='data/rack_provenance.json')
    json.dump(out, open(os.path.join(a.out, 'skill_rack.json'), 'w'), indent=1)
    for ep, e in eps.items():
        show = {k: v for k, v in e.items() if k not in ('path',)}
        print(json.dumps(show))
    print('used', used, json.dumps(out['not_used']))
    print(json.dumps(summary, indent=1))
    print('main', json.dumps(main, indent=1))


if __name__ == '__main__':
    main()
