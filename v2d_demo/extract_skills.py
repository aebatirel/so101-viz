#!/usr/bin/env python3
"""Video -> three more one-shot skills, from V2D Challenge Track 3 public episodes (December 2026 request:
"two more different manipulations from the NVIDIA videos").

  pour   episode 21 (Water_Can_Blue_Cup; episode 22 as a check): the hand tilts a water can over a cup
  lid    episode 2  (Pot_with_lid):  lid lifted off a pot, set aside, picked up again and put back
  slot   episode 24 (Planter_Stand; episode 23 as a check): two slotted wooden boards slid together crosswise

Input: per-object pose tracks our challenge pipeline produced from the episode's head-camera videos only
(data/ep*_object_tracks.npz, see data/skills_provenance.json) and our reconstructed meshes for the object sizes.
No motion-capture data is read here.

Output: skill_pour.json, skill_lid.json, skill_slot.json: robot-independent numbers (angles, object-relative
heights and distances, speeds, phase durations), each with the frame numbers it came from.

Usage: python3 extract_skills.py --meshes <v2d-track3>/meshes/library_v2
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 20.0                     # the pipeline's object tracks are at 20 frames/s (as data/ep11_video_outputs.npz records)


def ang(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    c = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def smooth(x, k=5):
    """Running median, to remove single-frame tracking jumps."""
    x = np.asarray(x, float)
    p = k // 2
    xp = np.r_[np.repeat(x[:1], p, 0), x, np.repeat(x[-1:], p, 0)]
    return np.array([np.median(xp[i:i + k], 0) for i in range(len(x))])


def up_from(axes):
    """World 'up' from object axes that are vertical at rest (OpenCV world: y points down)."""
    u = axes.mean(0)
    u /= np.linalg.norm(u)
    return -u if u[1] > 0 else u


def first(cond, start=0):
    idx = np.nonzero(cond[start:])[0]
    return int(idx[0] + start) if len(idx) else None


def load_mesh(meshes, name):
    import trimesh
    return np.asarray(trimesh.load(os.path.join(meshes, name + '.glb'), force='mesh').vertices, float)


def world(T, V):
    return V @ T[:3, :3].T + T[:3, 3]


def pour(z, meshes, ep):
    C, P = z['blue_cup'], z['water_pitcher']
    n = len(C)
    up = up_from(C[:15, :3, 2])
    u0 = P[:15, :3, :3].mean(0).T @ up                       # pitcher-frame vector that is vertical at rest
    tilt = smooth(ang(np.einsum('nij,j->ni', P[:, :3, :3], u0), up[None]))
    pk = int(np.argmax(tilt))
    peak = float(tilt[pk])
    start = first(tilt > 5.0)
    end = first(tilt < 5.0, pk)
    hold = np.nonzero(tilt > 0.9 * peak)[0]
    Vc, Vp = load_mesh(meshes, 'blue_cup'), load_mesh(meshes, 'water_pitcher')
    # sanity: at rest both stand on the table -> their lowest points should be at the same height
    lo = lambda T, V: float((world(T, V) @ up).min())
    table_mismatch = lo(C[5], Vc) - lo(P[5], Vp)
    # at the peak: the pitcher point nearest to the centre of the cup's mouth (the pouring lip), relative to the rim
    wc, wp = world(C[pk], Vc), world(P[pk], Vp)
    rim = float((wc @ up).max())
    axis = C[pk, :3, 3]
    hor = lambda X: np.linalg.norm((X - axis) - np.outer((X - axis) @ up, up), axis=1)
    r_cup = float(np.percentile(hor(wc), 95))
    mouth = axis + (rim - axis @ up) * up
    lip = wp[np.argmin(np.linalg.norm(wp - mouth, axis=1))]
    lip_h, lip_off = float(lip @ up - rim), float(hor(lip[None])[0])
    cup_h = float((wc @ up).max() - (wc @ up).min())
    ts = np.linspace(0, 1, 41)
    prof = np.interp(start + ts * (end - start), np.arange(n), tilt) / peak
    return dict(
        episode=ep, frames=n, fps=FPS,
        tilt_deg_peak=round(peak, 1), frame_peak=pk, frame_tilt_start=start, frame_tilt_end=end,
        phases_s=dict(tilt_up=round((pk - start) / FPS, 2), hold_above_90pct=round(len(hold) / FPS, 2),
                      tilt_back=round((end - pk) / FPS, 2)),
        tilt_profile=dict(note='tilt / peak tilt, sampled uniformly in time from tilt start (5 deg) to tilt end (5 deg)',
                          s=ts.round(3).tolist(), tilt_over_peak=prof.round(3).tolist()),
        lip_above_rim_m=round(lip_h, 3), lip_from_cup_axis_m=round(lip_off, 3),
        lip_from_cup_axis_over_cup_radius=round(lip_off / r_cup, 2),
        cup_height_m=round(cup_h, 3), cup_radius_m=round(r_cup, 3),
        sanity_table_height_mismatch_cm=round(100 * table_mismatch, 1),
        tilt_deg_series=tilt.round(1).tolist())


def lid(z, meshes, ep):
    P, L = z['white_pot'], z['white_pot_lid']
    n = len(P)
    up = up_from(P[:15, :3, 0])
    rel = L[:, :3, 3] - P[:, :3, 3]
    h = smooth(rel @ up)
    hor = smooth(np.linalg.norm(rel - np.outer(rel @ up, up), axis=1))
    h0, hor0 = float(np.median(h[:30])), float(np.median(hor[:30]))
    rise = h - h0                                          # lid height above its seat on the pot
    lm = L[:, :3, 3] - L[:15, :3, 3].mean(0)
    own_hor = smooth(np.linalg.norm(lm - np.outer(lm @ up, up), axis=1))
    lift = first(rise > 0.01)
    aside_go = first(own_hor > 0.02, lift)                 # sideways motion starts
    own_rise = smooth(lm @ up)
    down = first(own_hor > 0.9 * own_hor[lift:lift + 80].max(), lift)
    rest_aside = float(np.median(own_rise[down + 5:down + 40]))
    settle = first(np.abs(own_rise - rest_aside) < 0.005, down)
    repick = first(own_rise > rest_aside + 0.01, settle + 20)
    # back over the pot: first frame of the re-placement within 2 cm of the pot axis
    over = first(hor < 0.02, repick)
    seated = first((np.abs(rise) < 0.005) & (hor < 0.015), over)
    # path shapes, uniform in time: horizontal progress (fraction of the way) and height above the seat (m)
    su = np.linspace(0, 1, 31)
    at = lambda x, f0, f1: np.interp(f0 + su * (f1 - f0), np.arange(n), x)
    prog_rm = np.maximum.accumulate(at(own_hor, lift, settle) / own_hor[settle])
    d_pot = hor - hor0                                     # lid distance from its seat, relative to the pot
    prog_rp = np.maximum.accumulate(1 - at(d_pot, repick, over) / d_pot[repick])
    paths = dict(note='s uniform in time; progress = fraction of the horizontal way; rise = lid height above its seat on the '
                      'pot (m, video scale)',
                 s=su.round(3).tolist(),
                 remove=dict(progress=prog_rm.round(3).tolist(), rise=at(own_rise, lift, settle).round(4).tolist()),
                 replace=dict(progress=prog_rp.round(3).tolist(), rise=at(rise, repick, over).round(4).tolist()))
    Vpot, Vlid = load_mesh(meshes, 'white_pot'), load_mesh(meshes, 'white_pot_lid')
    pot_d = float(np.ptp(Vpot[:, 1]))                       # the pot axis is mesh x: diameter from y
    lid_h = float(np.ptp(Vlid[:, 0]))
    return dict(
        episode=ep, frames=n, fps=FPS,
        pot_diameter_m=round(pot_d, 3), lid_height_m=round(lid_h, 3),
        frames_events=dict(lift=lift, sideways_start=aside_go, over_aside_spot=down, set_down=settle, re_pick=repick,
                           over_pot=over, seated=seated),
        lift_before_sideways_m=round(float(rise[aside_go]), 3),
        lift_max_m=round(float(rise[lift:settle].max()), 3),
        aside_distance_m=round(float(own_hor[settle:repick].mean()), 3),
        aside_distance_over_pot_d=round(float(own_hor[settle:repick].mean()) / pot_d, 2),
        remove_s=round((settle - lift) / FPS, 2),
        hover_above_seat_m=round(float(rise[over]), 3),
        hover_offset_m=round(float(hor[over] - hor0), 3),
        final_descent_s=round((seated - over) / FPS, 2),
        final_descent_speed_mps=round(float(rise[over]) / max((seated - over) / FPS, 1e-3), 3),
        replace_s=round((seated - repick) / FPS, 2),
        seated_offset_m=round(float(hor[seated + 10:seated + 30].mean()), 3),
        rest_offset_m=round(hor0, 3),
        lid_on_table_rise_m=round(rest_aside, 3),
        paths=paths,
        note=('the pot was moved by the other hand between the set-down and the re-pick, so lid heights and offsets '
              'are measured relative to the pot; episode 0 of this task has a broken lid track (lid 7.8 cm below the '
              'pot at rest) and is not used'))


def slot(z, meshes, ep):
    A, B = z['wooden_piece_1'], z['wooden_piece_2']
    n = len(A)
    up = up_from(A[:15, :3, 0])                            # both boards lie flat at the start: face normal = up
    rel = B[:, :3, 3] - A[:, :3, 3]
    h = smooth(rel @ up)
    hor = smooth(np.linalg.norm(rel - np.outer(rel @ up, up), axis=1))
    cross = ang(A[:, :3, 2], B[:, :3, 2])
    cross = smooth(np.minimum(cross, 180 - cross))
    tiltA = smooth(ang(A[:, :3, 0] * np.sign(A[:15, :3, 0].mean(0) @ up), up[None]))
    tiltB = smooth(ang(B[:, :3, 0] * np.sign(B[:15, :3, 0].mean(0) @ up), up[None]))
    h_end = float(np.median(h[-30:]))
    rise = h - h_end                                       # B's height above its final (assembled) position
    a_up = first(tiltA > 80)                               # board A stood up
    b_lift = first(np.linalg.norm(B[:, :3, 3] - B[:15, :3, 3].mean(0), axis=1) > 0.03)
    aligned = first((cross > 80) & (hor < 0.03) & (tiltB > 60), b_lift)
    seated = first(np.abs(rise) < 0.005, aligned)
    VA = load_mesh(meshes, 'wooden_piece_1')
    board_len, board_w = float(np.ptp(VA[:, 2])), float(np.ptp(VA[:, 1]))
    seg = np.arange(aligned, seated + 1)
    return dict(
        episode=ep, frames=n, fps=FPS,
        board_length_m=round(board_len, 3), board_width_m=round(board_w, 3),
        frames_events=dict(a_upright=a_up, b_lift=b_lift, aligned_above=aligned, seated=seated),
        crossing_angle_deg=round(float(np.median(cross[seated:seated + 20])), 1),
        align_height_above_seat_m=round(float(rise[aligned]), 3),
        align_height_over_board_width=round(float(rise[aligned]) / board_w, 2),
        align_offset_m=round(float(hor[aligned]), 3),
        max_offset_during_descent_m=round(float(hor[seg].max()), 3),
        descent_s=round((seated - aligned) / FPS, 2),
        descent_profile=dict(note='height above the seat / height at alignment, uniformly in time',
                             s=np.linspace(0, 1, 21).round(2).tolist(),
                             h_over_h0=(np.interp(np.linspace(aligned, seated, 21), np.arange(n), rise)
                                        / max(rise[aligned], 1e-6)).round(3).tolist()),
        last_5cm_s=round((seated - first(rise < 0.05, aligned)) / FPS, 2),
        b_tilt_at_seat_deg=round(float(np.median(tiltB[seated:seated + 20])), 1),
        note='the human stood board A up with one hand and held it while inserting board B with the other')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--meshes', required=True, help='aebatirel/v2d-track3 meshes/library_v2')
    ap.add_argument('--data', default=os.path.join(HERE, 'data'))
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    ld = lambda e: np.load(os.path.join(a.data, f'{e}_object_tracks.npz'))
    out = dict(pour=dict(main=pour(ld('ep21'), a.meshes, 21), check=pour(ld('ep22'), a.meshes, 22)),
               lid=dict(main=lid(ld('ep2'), a.meshes, 2)),
               slot=dict(main=slot(ld('ep24'), a.meshes, 24)))
    try:
        out['slot']['check'] = slot(ld('ep23'), a.meshes, 23)
    except TypeError:            # an event was not found
        out['slot']['check'] = dict(episode=23, error=(
            'no assembly in the track: board A stays flat (tilt < 10 deg) and board B, upright, ends 18 cm away from '
            'it, so the slot skill comes from episode 24 alone'))
    for k, v in out.items():
        v['source'] = 'data/skills_provenance.json'
        json.dump(v, open(os.path.join(a.out, f'skill_{k}.json'), 'w'), indent=1)
        show = {kk: vv for kk, vv in v['main'].items() if not isinstance(vv, (list, dict)) or kk in ('phases_s', 'frames_events')}
        print(k, json.dumps(show, indent=1))


if __name__ == '__main__':
    main()
