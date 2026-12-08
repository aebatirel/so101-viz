"""Pour (task program on the action library): pick up the cup of beads, pour them into the other cup, put the empty
cup back. Same behaviour as sim/pour.py, whose docstring explains the choices.

From the video (skill_pour.json): the tilt profile (shape and timing), the peak tilt (peak='video'), the lip height
above the target's rim in cup radii (lip_clear=None). Task decisions here: which cup pours (the taller one), where
the lip is held (above the far half of the target), how far to tilt (until the wall slopes 10 deg down to the lip),
and that the lip pivots about one point above the target while the cup tilts.
"""
import numpy as np

from actions import (PAD_HALF_H, TCP_LOCAL, TIME_SCALE, circle_pts, find_open_containers, min_jerk, rot,
                     topdown_R)

CLEAR = 0.006                      # fixed pad this far outside the detected cup before the centring close
FLOW_START = np.radians(40)        # below this tilt nothing pours
V_CARRY = 0.08                     # m/s, average, while carrying
LIFT = 0.025                       # cup bottom this far above the table while carried
WALL_SLOPE = np.radians(10)        # peak='geometry': tilt to 90 deg + this


def grip_R(psi, theta, sc):
    """Jaws closing along sc * (tangent of the arm plane at azimuth psi), cup tilted by theta about that axis with
    its mouth towards the base (a pure wrist pitch)."""
    t = np.array([-np.sin(psi), np.cos(psi), 0.0])
    return rot(t, -theta) @ topdown_R(np.arctan2(sc * t[1], sc * t[0]))


def solve_psi(lip, theta, lip_local, sc, psi0):
    """Arm-plane azimuth such that, with the lip at `lip`, the wrist-roll axis lies in the vertical plane through
    the base axis (a 5-axis arm). Returns psi and the TCP position."""
    def f(psi):
        R = grip_R(psi, theta, sc)
        tcp = lip - R @ lip_local
        o = tcp - R @ TCP_LOCAL
        return o @ np.array([-np.sin(psi), np.cos(psi), 0.0]), tcp
    a, b = psi0 - 0.05, psi0 + 0.05
    fa, fb = f(a)[0], f(b)[0]
    for _ in range(30):
        if abs(fb - fa) < 1e-12:
            break
        c = b - fb * (b - a) / (fb - fa)
        a, fa = b, fb
        b, fb = c, f(c)[0]
        if abs(fb) < 1e-6:
            break
    return b, f(b)[1]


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
        if u <= s_in:
            w = min_jerk(u / s_in)
        elif u <= s_out:
            w = 1.0
        else:
            w = 1.0 - min_jerk((u - s_out) / max(1.0 - s_out, 1e-3))
        lip = L0 + w * (L1 - L0)
        for _ in range(4):
            psi, tcp = solve_psi(lip, t, lip_local, sc, psi)
            R = grip_R(psi, t, sc)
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
    prof_s, prof = np.array(sk['tilt_profile']['s']), np.array(sk['tilt_profile']['tilt_over_peak'])
    prof = np.clip((prof - prof[0]) / (prof.max() - prof[0]), 0, 1)           # 0 at the ends, 1 at the peak
    T_prof = (sk['frame_tilt_end'] - sk['frame_tilt_start']) / sk['fps'] * TIME_SCALE
    clear_over_r = np.mean([sk['lip_above_rim_m'] / sk['cup_radius_m']])

    for attempt in range(max_retries + 1):
        # 1. see both cups: the taller one holds the beads
        rgb, P = r.look()
        cups = find_open_containers(P, r.rng)
        if len(cups) < 2:
            r.show(rgb, texts=['two cups not found'])
            return 'perception'
        src, dst = sorted(cups, key=lambda c: c['height'], reverse=True)[:2]
        r.log('detect', attempt=attempt, src=src['center'], src_r=src['outer'], src_h=src['height'],
              dst=dst['center'], dst_r=dst['outer'], dst_h=dst['height'])
        r.show(rgb, polys=[(circle_pts(src['center'], src['outer'], src['height']), (0, 255, 0), True),
                           (circle_pts(dst['center'], dst['outer'], dst['height']), (255, 200, 0), True)],
               texts=[f"cup with beads d={200 * src['outer']:.1f} cm", f"target d={200 * dst['outer']:.1f} cm"])
        c, Rv, Hv = src['center'], src['outer'], src['height']
        ct, Rt, Ht = dst['center'], dst['outer'], dst['height']

        # 2. plan: lip above the target's far half; grasp side and peak tilt the arm can reach
        rt_hat = ct / np.linalg.norm(ct)
        L1 = np.r_[ct + lip_out * Rt * rt_hat, Ht + (clear_over_r * Rt if lip_clear is None else lip_clear)]
        z_g = max(0.5 * Hv, PAD_HALF_H + 0.006)                     # grasp at mid height
        s_grid = np.linspace(0, 1, 121)
        peaks = [theta_pk] if peak == 'video' else [theta_pk - np.radians(k) for k in range(0, 9, 2)]
        best = None
        for sc, pk in [(sc_, pk_) for sc_ in ((1, -1) if attempt % 2 == 0 else (-1, 1)) for pk_ in peaks]:
            theta_fn = lambda u, pk=pk: pk * np.interp(u, prof_s, prof)
            az = np.arctan2(c[1], c[0]) + sc * np.pi / 2               # closing axis tangential
            cv = np.array([np.cos(az), np.sin(az)])
            g = np.r_[c - cv * (Rv + CLEAR), z_g]
            lip_local = np.array([Rv, sc * Rv, Hv - z_g])            # lip, from the TCP, in the gripper frame
            L0 = np.r_[c + Rv * (-c / np.linalg.norm(c)), Hv + LIFT]
            ok_g, qg = r.reach(g, topdown_R(az), r.seed(g))
            ok_p, qpre = r.reach(g + [0, 0, Hv - z_g + PAD_HALF_H + 0.008], topdown_R(az), qg)
            qh = qg.copy()
            qh[5] = r.jaw(2 * Rv)
            plan, wp, wr = plan_pour(r, qh, sc, lip_local, L0, L1, theta_fn, s_grid, Ht, Hv, ct, Rt)
            ok = ok_g and ok_p and wp < 0.004 and wr < 0.06
            cost = (0 if ok else 10) + wp * 100 + wr
            if best is None or cost < best[0]:
                best = (cost, ok, sc, az, g, qpre, wp, wr, pk, theta_fn)
            if ok:
                break
        _, ok, sc, az, g, qpre, wp, wr, pk, theta_fn = best
        r.report(peak_tilt_deg=round(float(np.degrees(pk)), 1))
        r.log('plan', ok=ok, side=sc, peak_deg=round(float(np.degrees(pk)), 1), worst_ik_mm=round(wp * 1000, 1),
              worst_ik_deg=round(float(np.degrees(wr)), 1), lip=L1)
        if not ok:
            return 'unreachable'

        # 3. grasp (centring close), lift 1.5 cm, check
        Rg = topdown_R(az)
        gap_open = 2 * Rv + CLEAR + 0.02
        cv = np.array([np.cos(az), np.sin(az)])
        gr = r.grasp(qpre, g, g + np.r_[cv * CLEAR, 0], Rg, 2 * Rv, gap_open, close_s=0.5, lift_s=0.5)
        r.log('grasp', attempt=attempt, gap=gr.gap, expected=2 * Rv, track_err_mm=round(gr.track * 1000, 1))
        if gr.held:
            break
        r.back_off(gr, up=0.04, settle=0.4, set_down=0.002)
        if attempt == max_retries:
            return 'grasp_miss'
    r.report(attempts=attempt + 1)
    g = gr.closed_at

    # in the hand: the cup touches the fixed pad, its axis one (detected) radius from it (not half the jaw gap)
    lip_local = np.array([Rv, sc * Rv, Hv - z_g])
    p_now = r.tcp()
    L0 = p_now + Rg @ lip_local + [0, 0, LIFT - 0.015]
    r.move_line(p_now + [0, 0, LIFT - 0.015], Rg, max(0.8, LIFT / 0.08), w_rot=0.25)

    # 4. pour: the video's tilt profile, lip pivoting about the point above the target; the carry parts of the path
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
    p_fn = lambda u: np.array([np.interp(warp(u), S, TCP[:, k]) for k in range(3)])
    R_fn = lambda u: grip_R(np.interp(warp(u), S, PSI), np.interp(warp(u), S, TH), sc)
    _, worst = r.follow(p_fn, R_fn, T_pour, w_rot=0.5)
    r.log('poured', worst_ik_mm=round(worst * 1000, 1), T=round(T_pour, 2), T_video_scaled=round(T_prof, 2))

    # 5. put the cup back where it was, release, go home
    back = np.r_[c + (g[:2] - c), g[2] + LIFT]
    r.move_line(back, Rg, 1.5, w_rot=0.25)
    r.move_line(np.r_[back[:2], g[2] + 0.002], Rg, max(0.8, LIFT / 0.05))
    r.hold(0.3)
    r.release(Rg, gap_open, to=np.r_[back[:2], Hv + PAD_HALF_H + 0.02])
    r.home(1.6, settle=0.8)
    return None
