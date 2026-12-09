"""Plan picking up a bowl by its rim and putting it down somewhere else (too wide for the jaws to go around it).

The grasp, as found on the real arm: the gripper points straight down at the rim nearest the robot, with the jaws
closing along the line from the robot to the bowl's centre. The fixed jaw goes down just outside the wall, the open
moving jaw inside it; closing pinches the wall. The bowl then hangs from that point while the arm lifts it, swings
it about the base to the target and lowers it.

  approach  rise out of the rest pose, to above the rim, straight down with the jaws open
  grasp     close (the executor checks that the jaws stopped on the wall, then tightens the grip)
  carry     lift straight up, swing to above the target keeping the bowl on the far side of the hand, lower
  release   open, lift the fingers clear
  return    back to where the arm started

Positions in metres, robot frame (x forward from the pan axis, y left, z up from the table). Nothing here moves
hardware; the plan is checked (IK accuracy, the real servo ranges, table clearance, the fingers clear of the wall
on the way in, joint speeds) before it is returned.
"""
import json
import os

import numpy as np

from sim.control import min_jerk, topdown_R

from .planner import KinRobot, line, track
from .rig import JAW_RANGE, MOTORS, N_ARM

RIM_CLEAR = 0.007          # fixed jaw's face this far outside the rim
TCP_BELOW_RIM = 0.008      # pad centre (the TCP) this far below the rim top
ABOVE_RIM = 0.035          # TCP this far above the grasp before the final straight descent
SIDE_ENTRY = (0.0, 0.015, 0.025, 0.035)  # ... or this far short of the rim (far bowls), then slide out
BACK_OFF = 0.012           # after letting go, move this far off the wall before rising
OBST_CLEAR = 0.020         # carried bowl's bottom this far above another bowl it passes over
CARRY_CLEAR = 0.030        # bowl's bottom this far above the higher of the two surfaces while carrying
PLACE_ABOVE = 0.004        # let go with the bowl's bottom this far above the target surface
OPEN_PCT, CLOSE_PCT, RELEASE_PCT = 70.0, 0.0, 60.0
LIMIT_MARGIN_DEG = 3.5
V_LINE = 0.03              # m/s for the straight moves near the bowl (full speed; the executor scales it)
V_CARRY = 0.06             # m/s along the carry
W_JOINT = 0.8              # rad/s for joint moves
VERT = 0.25                # IK orientation weight: gripper vertical
SOFT = 0.02                # while carrying, a little lean is allowed (keeps the wrist off its stop)
MAX_LEAN = np.radians(12)  # ... at most this much
LEROBOT_CAL = os.path.expanduser('~/.cache/huggingface/lerobot/calibration/robots/so_follower/{}.json')


def pct_to_q(jm, pct):
    """Model jaw angle for a gripper reading in % (not clipped: 0 % is past the jaws touching)."""
    return JAW_RANGE[0] + (pct - jm.grip_closed) / (jm.grip_open - jm.grip_closed) * (JAW_RANGE[1] - JAW_RANGE[0])


def real_limits(jm, robot_id):
    """The arm joints' ranges from the LeRobot calibration, in model radians (min, max per joint)."""
    cal = json.load(open(LEROBOT_CAL.format(robot_id)))
    lo, hi = np.zeros(N_ARM), np.zeros(N_ARM)
    for j, m in enumerate(MOTORS):
        half = (cal[m]['range_max'] - cal[m]['range_min']) * 360 / 4095 / 2
        a = np.radians(jm.sign[j] * (np.array([-half, half]) - jm.zero_deg[j]))
        lo[j], hi[j] = a.min(), a.max()
    return lo, hi


def _robot(kin, q0, limits):
    rb = KinRobot(kin.m, q0)
    if limits is not None:
        m = np.radians(LIMIT_MARGIN_DEG)
        lo, hi = limits
        rb.lo[:N_ARM] = np.maximum(rb.lo[:N_ARM], np.minimum(lo + m, q0[:N_ARM]))
        rb.hi[:N_ARM] = np.minimum(rb.hi[:N_ARM], np.maximum(hi - m, q0[:N_ARM]))
    return rb


def _ik(rb, p, R, seed, w=VERT, iters=300):
    best = None
    for s in seed if isinstance(seed, list) else [seed]:
        q, ep, er = rb.ik(p, R, s, w_rot=w, iters=iters)
        if best is None or ep + 0.02 * er < best[1] + 0.02 * best[2]:
            best = (q, ep, er)
    return best


def _seeds(az, jaw, q_hint=None):
    out = [np.r_[-az, a, b, c, 0.0, jaw] for a, b, c in ((-0.3, 0.6, 1.2), (0.0, 0.3, 1.4), (-0.6, 1.0, 1.0),
                                                         (0.2, -0.1, 1.6))]
    return ([q_hint] if q_hint is not None else []) + out


def grasp_geometry(spec, c, z0, clear=RIM_CLEAR):
    """TCP at the grasp for a bowl at c on a surface at z0, and the closing azimuth. Once squeezed, the wall sits
    against the fixed jaw: for the set-down use clear=0 (the bowl's centre is then R from the TCP)."""
    az = np.arctan2(c[1], c[0])
    u = np.array([np.cos(az), np.sin(az)])
    tcp = np.r_[c - u * (spec.R + clear), z0 + spec.height - TCP_BELOW_RIM]
    return tcp, az, u


MAX_CARRY_OVER = 0.03       # the tallest thing (top above the table) the arm can carry a bowl over, gripper down


def carried_over(spec, pick, z0, place, z1, obstacles):
    """The obstacles (centre xy, R, top z, name) that the carried bowl passes over on its swing about the base."""
    g, _, _ = grasp_geometry(spec, np.asarray(pick, float), z0)
    gp, _, _ = grasp_geometry(spec, np.asarray(place, float), z1, clear=0.0)
    ra0, rb0 = np.hypot(*g[:2]), np.hypot(*gp[:2])
    ta0 = np.arctan2(g[1], g[0])
    tb0 = ta0 + (np.arctan2(gp[1], gp[0]) - ta0 + np.pi) % (2 * np.pi) - np.pi
    s_ = np.linspace(0, 1, 60)
    rr, tt = ra0 + s_ * (rb0 - ra0) + spec.R, ta0 + s_ * (tb0 - ta0)          # the carried bowl's centre
    sweep = np.c_[rr * np.cos(tt), rr * np.sin(tt)]
    out = []
    for o in obstacles:
        dist = np.hypot(*(sweep - np.asarray(o[0])).T)
        i = int(np.argmin(dist))
        # nearest somewhere along the way (a neighbour of where it is lifted or set down, which the swing leaves or
        # comes to sideways, is not passed over), or touching at an end
        if (0 < i < len(dist) - 1 and dist[i] < spec.R + o[1] + OBST_CLEAR) or min(dist[0], dist[-1]) < spec.R + o[1]:
            out.append(o)
    return out


def plan_bowl(kin, jm, q0, spec, pick, z0, place, z1, robot_id='my_follower', obstacles=()):
    """pick, place: bowl centres (x, y); z0, z1: the surfaces it stands on there. Returns a dict with ok, reason,
    segments (name, 100 Hz joint array) and checks."""
    q0 = np.asarray(q0, float)
    limits = real_limits(jm, robot_id) if robot_id else None
    rb = _robot(kin, q0, limits)
    out = dict(ok=False, reason=None, pick=np.asarray(pick).tolist(), place=np.asarray(place).tolist(), z0=z0, z1=z1)
    q_open, q_close, q_release = (pct_to_q(jm, p) for p in (OPEN_PCT, CLOSE_PCT, RELEASE_PCT))

    g, az, u = grasp_geometry(spec, np.asarray(pick, float), z0)
    gp, azp, up = grasp_geometry(spec, np.asarray(place, float), z1, clear=0.0)
    gp[2] = z1 + PLACE_ABOVE + (g[2] - z0)                     # the bowl hangs where it was gripped
    hang = g[2] - z0                                           # TCP height above the bowl's bottom
    Rg, Rp = topdown_R(az), topdown_R(azp)

    # ---------- the key poses ----------
    qg, eg, rg = _ik(rb, g, Rg, _seeds(az, q_open))
    # way in: straight down onto the rim when the gripper can point down above it; further from the base it
    # can't (the wrist reaches its stop), so it goes down short of the rim, outside the wall, and slides out to it
    for inset in SIDE_ENTRY:
        a_low = g - np.r_[u * inset, 0.0]
        a_high = a_low + [0, 0, ABOVE_RIM if inset == 0 else 0.02]
        q_pre, epre, rpre = _ik(rb, a_high, Rg, [qg] + _seeds(az, q_open))
        if epre <= 0.002 and rpre <= np.radians(3):
            break
    qp, ep, rp = _ik(rb, gp, Rp, _seeds(azp, q_close))
    # other bowls under the way the carried bowl swings: carry it over them (its bottom OBST_CLEAR above their tops)
    under = carried_over(spec, pick, z0, place, z1, obstacles)
    floor = max([o[2] for o in under], default=0.0)
    # carry as high as planned if the arm can (far from the base it can't lift as high): down to 2 cm of clearance
    for clear in (CARRY_CLEAR, 0.025, 0.02):
        carry_z = max(max(z0, z1) + clear, floor + OBST_CLEAR) + hang
        q_lift, el, rl = _ik(rb, np.r_[g[:2], carry_z], Rg, [qg] + _seeds(az, q_close), w=SOFT)
        q_up, eu, ru = _ik(rb, np.r_[gp[:2], carry_z], Rp, [qp] + _seeds(azp, q_close), w=SOFT)
        if max(el, eu) <= 0.004 and max(rl, ru) <= MAX_LEAN:
            break
    errs = dict(grasp=eg, above=epre, lift=el, place=ep, above_place=eu)
    if max(eg, ep) > 0.003 or max(rg, rp) > 0.06:
        bad = 'the rim of the bowl' if eg > 0.003 or rg > 0.06 else 'the target point'
        out['reason'] = (f'unreachable: the gripper cannot point straight down at {bad} '
                         f'(misses by {max(eg, ep) * 1000:.0f} mm); move it closer to the robot')
        out['ik_err_mm'] = {k: round(v * 1000, 1) for k, v in errs.items()}
        return out
    if epre > 0.002 or rpre > np.radians(3) or max(el, eu) > 0.004 or max(rl, ru) > MAX_LEAN:
        out['reason'] = ('unreachable: the arm cannot lift the bowl high enough there'
                         + (f' to carry it over the {under[0][3]} bowl' if under else ''))
        out['ik_err_mm'] = {k: round(v * 1000, 1) for k, v in errs.items()}
        return out

    # ---------- approach ----------
    low_start = kin.cloud_world(q0)[:, 2].min() < 0.06
    if low_start:                                              # out of a folded rest: rise in front first
        r = 0.13
        p_ready = np.r_[r * np.cos(az), r * np.sin(az), 0.13]
        q_ready, er, _ = _ik(rb, p_ready, Rg, _seeds(az, q_open), w=SOFT)
        if er < 0.01:
            rb.move_joints(q_ready, max(1.5, float(np.abs(q_ready[:N_ARM] - q0[:N_ARM]).max()) / W_JOINT), jaw=q_open)
    rb.move_joints(q_pre, max(1.2, float(np.abs(q_pre[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q_open)
    i_desc = len(rb.traj) - 1                                  # above the bowl, about to go down: a last look here
    w_desc = line(rb, a_low, Rg, max(1.0, (a_high[2] - a_low[2]) / V_LINE), VERT)
    if inset > 0:                                              # slide out to the wall, the fixed jaw first
        w_desc = max(w_desc, line(rb, g, Rg, max(1.0, inset / V_LINE), VERT))
    rb.cut('approach')

    # ---------- grasp ----------
    j0 = rb.q_des[5]
    track(rb, lambda s: g, lambda s: Rg, 1.5, VERT, jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.3)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- carry: lift, swing about the base, lower ----------
    w_lift = line(rb, np.r_[g[:2], carry_z], Rg, max(1.0, (carry_z - g[2]) / V_LINE), VERT, SOFT, span=(0.0, 0.25))
    ra, rb_ = np.hypot(*g[:2]), np.hypot(*gp[:2])
    ta = np.arctan2(g[1], g[0])
    tb = ta + (np.arctan2(gp[1], gp[0]) - ta + np.pi) % (2 * np.pi) - np.pi
    arc = abs(tb - ta) * (ra + rb_) / 2 + abs(rb_ - ra)

    def p_swing(s):
        k = min_jerk(s)
        r, t = ra + k * (rb_ - ra), ta + k * (tb - ta)
        return np.r_[r * np.cos(t), r * np.sin(t), carry_z]
    w_swing = track(rb, p_swing, lambda s: topdown_R(ta + min_jerk(s) * (tb - ta)), max(2.0, arc / V_CARRY), SOFT)
    w_lower = line(rb, gp, Rp, max(1.0, (carry_z - gp[2]) / V_LINE), SOFT, VERT)
    rb.hold(0.3)
    rb.cut('carry')

    # ---------- release ----------
    rb.move_joints(rb.q_des, 1.0, jaw=q_release)
    rb.hold(0.3)
    back = gp - np.r_[up * BACK_OFF, 0.0]
    w_ret = line(rb, back, Rp, max(1.0, BACK_OFF / V_LINE), VERT)
    w_ret = max(w_ret, line(rb, back + [0, 0, ABOVE_RIM], Rp, max(1.0, ABOVE_RIM / V_LINE), VERT, SOFT))
    rb.cut('release')

    # ---------- return ----------
    if low_start:
        r = 0.13
        q_r2, er2, _ = _ik(rb, np.r_[r * np.cos(azp), r * np.sin(azp), 0.13], Rp, [rb.q_des.copy()], w=SOFT)
        if er2 < 0.01:
            rb.move_joints(q_r2, max(1.5, float(np.abs(q_r2[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))
    rb.move_joints(q0, max(2.0, float(np.abs(q0[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
    rb.cut('return')
    segs = rb.segments()

    # ---------- if the jaws miss the wall: open, back up, go home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, g - np.r_[u * max(inset, BACK_OFF), 0.0], Rg, 1.0, VERT)
    line(ab, a_high - np.r_[u * max(0.0, BACK_OFF - inset), 0.0], Rg, max(1.0, ABOVE_RIM / V_LINE), VERT, SOFT)
    ab.move_joints(q0, max(2.0, float(np.abs(q0[:N_ARM] - ab.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
    ab.cut('abort')

    # ---------- checks ----------
    Q = np.vstack([s[1] for s in segs])
    low = np.array([kin.cloud_world(q)[:, 2].min() for q in Q[::3]])
    near_rest = np.abs(Q[::3, :N_ARM] - q0[:N_ARM]).max(1) < np.radians(10)
    low_away = float(low[~near_rest].min()) if (~near_rest).any() else float(low.min())
    vel = np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max(0) / 0.01)
    # fingers on the way in must stay out of the wall: outside the outer surface or inside the inner one
    hits = 0
    c = np.asarray(pick, float)
    for q in segs[0][1][::3]:
        X = kin.cloud_world(q)
        zr = X[:, 2] - z0
        inb = (zr > 0) & (zr < spec.height)
        r = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1])
        ro = np.array([spec.radius_at(z) for z in zr])
        hits += int((inb & (r < ro + 0.001) & (r > ro - spec.wall - 0.001)).sum())
    # nothing of the arm (all segments) and nothing of the carried bowl (carry) inside another bowl's space
    near_obst = []
    for k, o in enumerate(obstacles):
        cxy, R_o, ztop = np.asarray(o[0], float), o[1], o[2]
        for name, Qs in segs:
            for q in Qs[::3]:
                X = kin.cloud_world(q)
                if ((np.hypot(X[:, 0] - cxy[0], X[:, 1] - cxy[1]) < R_o + 0.008) & (X[:, 2] < ztop + 0.008)).any():
                    near_obst.append((k, name))
                    break
        for q in dict(segs)['carry'][::3]:
            tcp = rb.fk(q)[0]
            if tcp[2] - hang > ztop + 0.005:
                continue
            cb = tcp[:2] + spec.R * tcp[:2] / max(np.hypot(*tcp[:2]), 1e-6)        # carried bowl's centre
            if np.hypot(*(cb - cxy)) < spec.R + R_o + 0.005:
                near_obst.append((k, 'carry (the bowl)'))
                break
    pieces = dict(descent=w_desc, lift_path=w_lift, swing=w_swing, lower=w_lower, retreat=w_ret)
    out['checks'] = dict(ik_err_mm={k: round(v * 1000, 1) for k, v in {**errs, **pieces}.items()},
                         min_gripper_height_mm=round(low_away * 1000, 1),
                         fingers_in_wall=hits,
                         max_joint_speed_deg_s=vel.round(0).tolist(),
                         carry_height_mm=round(carry_z * 1000, 1),
                         carried_over_other_bowls=len(under),
                         touches_other_bowls=near_obst,
                         duration_s=round(len(Q) * 0.01, 1))
    out['grasp'] = dict(tcp=g.tolist(), closing_az_deg=round(float(np.degrees(az)), 1), open_pct=OPEN_PCT,
                        side_entry_mm=round(inset * 1000))
    out['place_tcp'] = gp.tolist()
    out['descent_start'] = i_desc
    out['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    out['segments'] = segs
    out['abort'] = ab.segments()
    worst = max(w_desc, w_lower)
    if vel.max() > 120:
        out['reason'] = f'a joint would move at {vel.max():.0f} deg/s (an IK jump)'
    elif hits:
        out['reason'] = f'a finger would hit the bowl\'s wall on the way in ({hits} points)'
    elif near_obst:
        k, name = near_obst[0]
        out['reason'] = f'it would touch the {obstacles[k][3]} bowl during {name}'
    elif worst > 0.004 or max(w_lift, w_swing, w_ret) > 0.015:
        out['reason'] = f'the arm cannot follow the path closely (IK error {max(worst, w_lift, w_swing) * 1000:.1f} mm)'
    elif low_away < 0.004:
        out['reason'] = f'part of the gripper would come within {low_away * 1000:.1f} mm of the table'
    else:
        out['ok'] = True
    return out
