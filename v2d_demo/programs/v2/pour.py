"""Pour, on library v2 (actions2): pick up the cup of beads, pour them into the other cup, put the empty cup back.
The same task decisions as programs/pour.py (v1); the grasp planning, retries, in-hand position, the put-back and
the release are library skills now. What stays here is what makes the task: which cup pours, where the lip is held,
how far to tilt, and the tilt plan (the lip pivots about one point above the target while the cup tilts; the
library's tilt_pose keeps the 5-axis arm's wrist in the vertical plane through the base).

From the video (skill_pour.json): the tilt profile (shape and timing), the peak tilt (peak='video'), the lip height
above the target's rim in cup radii (lip_clear=None).
"""
import numpy as np

from actions2 import *

FLOW_START = np.radians(40)        # below this tilt nothing pours
LIFT = 0.025                       # cup bottom this far above the table while carried
WALL_SLOPE = np.radians(10)        # peak='geometry': tilt to 90 deg + this


def cup_points(tcp, R, lip_local, Hv, n=16, m=6):
    """World points on the held cup's outside, for a gripper pose."""
    Rv = abs(lip_local[1])
    a = np.repeat(np.linspace(0, 2 * np.pi, n, endpoint=False), m)
    z = np.tile(np.linspace(lip_local[2] - Hv, lip_local[2], m), n)
    loc = np.c_[lip_local[0] + Rv * np.cos(a), Rv * np.sin(a), z]
    return tcp + loc @ R.T


def plan_pour(r, q0, sc, lip_local, L0, L1, theta_fn, s_grid, Ht, Hv, ct, Rt):
    """For each phase s: tilt theta(s); the lip moves L0 -> L1 while the tilt rises to FLOW_START, stays at L1 while
    the cup can pour, and goes back as it comes upright. Wherever the cup or the hand passes over the target, the
    lip is raised to keep them 8 mm above its rim. Returns [(s, tcp, psi, theta, q)] and the worst IK errors."""
    th = np.array([theta_fn(u) for u in s_grid])
    pour = th >= FLOW_START
    s_in = max(s_grid[np.argmax(pour)], 1e-3) if pour.any() else 0.5
    s_out = s_grid[len(pour) - 1 - np.argmax(pour[::-1])] if pour.any() else 0.5
    psi = np.arctan2(L0[1], L0[0])
    q = q0.copy()
    out, worst_p, worst_r = [], 0.0, 0.0
    for u, t in zip(s_grid, th):
        w = (min_jerk(u / s_in) if u <= s_in else 1.0 if u <= s_out else
             1.0 - min_jerk((u - s_out) / max(1.0 - s_out, 1e-3)))
        lip = L0 + w * (L1 - L0)
        for _ in range(4):
            tcp, R, psi = tilt_pose(lip, t, lip_local, sc, psi)
            q, ep, er = r.ik(tcp, R, q, iters=120)
            B = np.vstack([cup_points(tcp, R, lip_local, Hv), r.hand_points(q)])
            over = np.linalg.norm(B[:, :2] - ct, axis=1) < Rt + 0.015
            deficit = (Ht + 0.008 - B[over, 2]).max() if over.any() else 0.0
            if deficit <= 1e-4:
                break
            lip = lip + [0, 0, deficit + 0.001]
        worst_p, worst_r = max(worst_p, ep), max(worst_r, er)
        out.append((u, tcp, psi, t, q.copy()))
    return out, worst_p, worst_r


def run(r, sk, peak='geometry', max_retries=2, lip_out=0.6, lip_clear=0.025):
    theta_pk = np.radians(sk['tilt_deg_peak']) if peak == 'video' else np.pi / 2 + WALL_SLOPE
    r.report(peak_tilt_deg=round(float(np.degrees(theta_pk)), 1))
    prof = sk['tilt_profile']
    tilt = curve(prof['s'], prof['tilt_over_peak'], lo=prof['tilt_over_peak'][0])   # 0 at the ends, 1 at the peak
    T_prof = video_seconds(sk, sk['frame_tilt_start'], sk['frame_tilt_end'])
    s_grid = np.linspace(0, 1, 121)
    cups = {}

    def find(attempt):
        # see both cups: the taller one holds the beads
        rgb, P = r.look()
        found = find_open_containers(P, r.rng)
        if len(found) < 2:
            r.show(rgb, texts=['two cups not found'])
            return 'perception'
        src, dst = sorted(found, key=lambda c: c['height'], reverse=True)[:2]
        cups.update(src=src, dst=dst)
        r.log('detect', attempt=attempt, src=src['center'], src_r=src['outer'], src_h=src['height'],
              dst=dst['center'], dst_r=dst['outer'], dst_h=dst['height'])
        r.show(rgb, polys=[(circle_pts(src['center'], src['outer'], src['height']), (0, 255, 0), True),
                           (circle_pts(dst['center'], dst['outer'], dst['height']), (255, 200, 0), True)],
               texts=[f"cup with beads d={200 * src['outer']:.1f} cm", f"target d={200 * dst['outer']:.1f} cm"])
        c, Rv, Hv = src['center'], src['outer'], src['height']
        ct, Rt, Ht = dst['center'], dst['outer'], dst['height']
        L1 = np.r_[ct + lip_out * Rt * radial(ct),
                   Ht + (sk['lip_above_rim_m'] / sk['cup_radius_m'] * Rt if lip_clear is None else lip_clear)]
        L0 = np.r_[c - Rv * radial(c), Hv + LIFT]
        # the grasp side (jaws closing tangentially) and the peak tilt: the first the arm can pour with
        best = None
        for sc in ((1, -1) if attempt % 2 == 0 else (-1, 1)):
            for pk in ([theta_pk] if peak == 'video' else [theta_pk - np.radians(k) for k in range(0, 9, 2)]):
                theta_fn = lambda u, pk=pk: pk * tilt(u)

                def check(plan, sc=sc, theta_fn=theta_fn):
                    lip_local = plan.ref_local + [0, sc * Rv, Hv]
                    qh = plan.q_at.copy()
                    qh[5] = r.jaw(2 * Rv)
                    _, wp, wr = plan_pour(r, qh, sc, lip_local, L0, L1, theta_fn, s_grid, Ht, Hv, ct, Rt)
                    return wp < 0.004 and wr < 0.06, wp * 100 + wr, dict(wp=wp, wr=wr)

                plan = plan_grasp(r, c, 2 * Rv, Hv, az=np.arctan2(c[1], c[0]) + sc * np.pi / 2, check=check,
                                  roll_weight=0.0)
                plan.info.update(sc=sc, pk=pk, theta_fn=theta_fn, L1=L1)
                if best is None or plan.cost < best.cost:
                    best = plan
                if plan.ok:
                    break
            if best.ok:
                break
        i = best.info
        r.report(peak_tilt_deg=round(float(np.degrees(i['pk'])), 1))
        r.log('plan', ok=best.ok, side=i['sc'], peak_deg=round(float(np.degrees(i['pk'])), 1),
              worst_ik_mm=round(i.get('wp', 1) * 1000, 1), worst_ik_deg=round(float(np.degrees(i.get('wr', 1))), 1),
              lip=L1)
        return best

    held, why = pick(r, find, retries=max_retries, tag='grasp', set_down=0.002, back_up=0.04)
    if held is None:
        return why
    sc, theta_fn, L1 = held.plan.info['sc'], held.plan.info['theta_fn'], held.plan.info['L1']
    src, dst = cups['src'], cups['dst']
    Rv, Hv, ct, Rt, Ht = src['outer'], src['height'], dst['center'], dst['outer'], dst['height']
    home_xy = held.where(r)[:2]                                    # where the cup stood, as held

    # lift to the carry height; the lip, from the TCP in the gripper frame, from the cup's measured place in the hand
    lip_local = held.ref_local + [0, sc * Rv, Hv]
    move_object(r, held, np.r_[home_xy, LIFT], T=max(0.8, LIFT / 0.08))
    Rg = held.R()
    L0 = r.tcp() + Rg @ lip_local

    # pour: the video's tilt profile, lip pivoting about the point above the target; the carry parts of the path
    # (tilt below FLOW_START) go no faster than V_CARRY on average
    plan, wp, wr = plan_pour(r, r.q, sc, lip_local, L0, L1, theta_fn, s_grid, Ht, Hv, ct, Rt)
    S = np.array([u for u, *_ in plan])
    TCP = np.array([p for _, p, *_ in plan])
    PSI = np.array([ps for _, _, ps, _, _ in plan])
    TH = np.array([t for *_, t, _ in plan])
    step = np.r_[0.0, np.linalg.norm(np.diff(TCP, axis=0), axis=1)]
    dt_vid = np.r_[0.0, np.diff(S)] * T_prof
    dt = np.where(TH < FLOW_START, np.maximum(dt_vid, step / V_CARRY), dt_vid)
    tau = np.cumsum(dt) / dt.sum()
    T_pour = float(dt.sum())
    warp = lambda u: np.interp(u, tau, S)
    _, worst = r.follow(lambda u: np.array([np.interp(warp(u), S, TCP[:, k]) for k in range(3)]),
                        lambda u: tilt_R(np.interp(warp(u), S, PSI), np.interp(warp(u), S, TH), sc), T_pour, w_rot=0.5)
    r.log('poured', worst_ik_mm=round(worst * 1000, 1), T=round(T_pour, 2), T_video_scaled=round(T_prof, 2))

    # put the cup back where it was, release, go home
    move_object(r, held, np.r_[home_xy, LIFT], T=1.5)
    lower(r, held, np.r_[home_xy, 0.002], T=max(0.8, LIFT / 0.05), settle=0.0)
    r.hold(0.3)
    let_go(r, held, to=np.r_[r.tcp()[:2], Hv + PAD_HALF_H + 0.02], home_s=1.6, settle=0.8)
    return None
