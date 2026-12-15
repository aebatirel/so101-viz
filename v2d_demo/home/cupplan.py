"""Pick a cup up and put it down somewhere else on the table: the pour's grasp (pourplan.py: from above, the jaws
closing on the wall at mid height, the fixed jaw sliding in onto it), carried upright, set down at the destination,
let go, back to rest. One blended motion that stops only where the arm must be still: the end of the centring push,
closing on the cup (and the grip check), setting it down, letting go.

  approach  out of the rest pose, over the cup, straight down beside it, the jaws open
  centre    (center=True, the default) first the cup is pushed straight out from the base, slowly, at its foot, by
            the fixed jaw's pad, rising a little along the wall (the hand leant so the pad's lower edge leads; pushed
            higher, a cup tips before it slides), to PUSH_END beyond where it was seen: where it stands along that
            line is then known to a mm or two (the pads are 16 mm wide: a cup seen more than ~8 mm off along it would
            be held on a pad's edge and slip out of the jaws). A cup seen right is only nudged (PUSH_END); one further
            out than seen is not touched (the grasp's margin covers it). The pad backs off, the hand rises over the
            cup, a quarter turn, straight down beside it again. Out of reach (a cup near the base): the plain grasp
            ('grasp_kind' says which ran)
  grasp     close while the fixed jaw slides in onto the wall; a tapered cup (the owner's: light, held by the pads' top
            edges): the moving jaw waits NEAR_GAP outside it until the fixed one is on the wall, then closes to
            SQUEEZE_IN inside it, not shut (as the pour's grasp)
  lift      straight up LIFT
  carry     over to above the destination in an arch (the cup's bottom CARRY_UP over the table at its top; higher, and
            flat-topped, where something on the table is under the path), upright, the hand turning with the azimuth;
            then straight down
  put_down  set down (SET_DOWN over the table: it drops the rest when let go)
  release   open, the fixed jaw off the wall, straight up
  return    back to rest

The joint moves out of and back into the folded rest pose keep the hand over whatever stands on the table (the cup,
the cup just put down, anything listed to avoid): where the direct move would sweep the hand through it, they pass
through a pose with the hand raised over the rest pose (_route), and the rest pose is unfolded only as far as it stays
clear. Positions in metres, robot frame (x forward from the pan axis, y left, z up from the table). Nothing here moves
hardware.
"""
import numpy as np

from sim.control import min_jerk, rot_err, topdown_R
from sim.scene import PAD_HALF_H

from .planner import (FLOW, FLOW_CORNER, SELF_CLEAR, _clear_of, _path_clear, _self_pairs, line, self_clearance, track,
                      unfold)
from .pourplan import (ABOVE, BACK_LIFT, CLEAR, HIGH, LEAN_W, LIFT, MAX_JAW, OPEN_EXTRA, SET_DOWN, UNFOLD_W, V_LINE,
                       VERT, W_JOINT, _ik, _robot, _seeds, cup_points, gap_for_edge, line_turn, tilt_pose)
from .rig import N_ARM
from .rimgrasp import real_limits

CARRY_UP = 0.045         # the cup's bottom this far over the table at the top of the carry's arch (at least)
V_CARRY = 0.08           # m/s on average along the carry's arch
MIN_MOVE = 0.03          # a destination closer than this to where the cup stands: nothing to do
MIN_GAP = 0.015          # the cup at the destination at least this far (wall to wall) from anything listed to avoid
NEAR = 0.005             # the checks: the hand or the carried cup is "over" something within its radius + this
OVER_OTHERS = 0.008      # ... and must stay this far over its top
OVER_CUP = 0.004         # ... the hand (not holding it) this far over the cup's top, within its radius + 3 mm
PLAN_OVER = 0.014        # the carry is planned this far over anything under its path (OVER_OTHERS + 6 mm for the IK's
                         # error and the lift blending into the carry)
KEEP_EXTRA = 0.004       # the joint moves to and from rest: this much more over things listed to avoid than the check
RELEASE_EXTRA = 0.008    # letting go: the moving jaw this far off the wall once the fixed one is CLEAR off it (the cup
                         # stands where it was put: OPEN_EXTRA's room for the webcam's error is not needed, and a jaw
                         # opened that wide can reach over the pot beside the destination)
REST_GAP = 0.006         # the cup at the destination at least this far (wall) from the folded arm's hand
NEAR_GAP = 0.004         # a tapered cup: the moving pad's top edge waits this far outside it while the fixed jaw slides
                         # in onto it
T_SQUEEZE = 0.8          # ... then closes in this long (s) to SQUEEZE_IN inside it, not shut (a light thin cup: gently)
SQUEEZE_IN = 0.008
PUSH_START = 0.015       # centring first (plan_place(center=True)): the fixed jaw comes down this far outside the
                         # cup's rim (room for the webcam's error that way), on the base's side, the jaws wide open (the
                         # moving one well beyond the cup) ...
PUSH_LEANS = np.radians([12, 10, 8, 4])  # ... the hand leant (as far as it reaches) so the pad's lower edge leads,
PUSH_Z = 0.010           # this far over the table: the cup is pushed near its foot (higher, it tips before it slides)
PUSH_RISE = 0.008        # and the pad rises this much on its way: it slides up the wall, so its friction eases the cup
                         # off the table instead of pressing it down (pushed level, a cup with a grippy foot holds, the
                         # wrist gives, and then the cup is flicked on; more rise rocks it: 5-7 deg at 10 mm) ...
PUSH_END = 0.006         # ... straight out along the radial line, slowly (PUSH_T s, eased), to this far beyond where
PUSH_T = 2.5             # the wall was seen: wherever the cup stood (from PUSH_START nearer to PUSH_END further than
                         # seen), it now stands PUSH_END further out than seen, to a mm or two; a cup up to ~8 mm
                         # further out still (the grasp's margin that way) is not touched
PUSH_BLEND = 0.3         # how much the push and the descent before it overlap (FLOW: a corner, not a stop)
BACK_OFF = 0.006         # then the pad backs off this far (more on a cup wider at the top) and the hand rises at
V_RISE = 0.05            # this speed (m/s, full speed) straight up until it is over the cup
W_TURN = np.radians(80)  # rad/s at most: the hand's quarter turn over the cup, from the centring to the grasp
VIAS = ((0.10, 0.08), (0.08, 0.08), (0.10, 0.10), (0.08, 0.10), (0.10, 0.12), (0.08, 0.12), (0.12, 0.10),
        (0.12, 0.12), (0.06, 0.10))   # (m from the base, m over the table): where the hand may pass over the rest pose
BLENDS = (FLOW, 0.25)    # the blend at that pass-over pose and where the upper arm, tilted back over the cup, starts
                         # the fold back to rest: the smaller one if the larger cuts the corner too low over something
WHERE = ('the cup and the destination 13-21 cm from the robot\'s base (the pan axis), up to 90 deg to either side of '
         'straight ahead, and the destination not where the folded arm rests (14 cm or more straight in front of the '
         'base)')
# The reach (the owner's joint ranges, pourplan._robot): the gripper straight down beside the cup at its mid height and
# above its top reaches 11.5-22 cm from the base for a 6.5 cm tall cup (12-21 cm at 7 cm, 11.5-22.5 cm at 6 cm),
# the same at every azimuth to +-90 deg; further out the pose above the cup's top is out of reach first.


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _poses(rb, at, sc, cup, z_g, axis_x, q_open):
    """The grasp (or set-down) poses for the cup's centre at `at` (x, y), the fixed jaw on side sc: g0 (jaws open,
    the fixed jaw CLEAR off the wall), g1 (closed on it), pre (above it), hi (HIGH over pre, leaning if it must), the
    joints there and q_back (q_hi with the upper arm tilted back BACK_LIFT); err, rerr: the worst IK errors."""
    g1, Rg, _ = tilt_pose(np.r_[at, z_g], 0.0, [axis_x, 0, 0], sc)
    g0 = g1 - Rg[:, 0] * CLEAR
    pre = g0 + [0, 0, cup.height - z_g + PAD_HALF_H + ABOVE]
    az = float(np.arctan2(Rg[1, 0], Rg[0, 0]))
    q_g0, e0, r0 = _ik(rb, g0, Rg, _seeds(az, q_open))
    q_g1, e1, r1 = _ik(rb, g1, Rg, [q_g0] + _seeds(az, q_open))
    q_pre, e2, r2 = _ik(rb, pre, Rg, [q_g0] + _seeds(az, q_open))
    q_hi, e3, _ = _ik(rb, pre + [0, 0, HIGH], Rg, [q_pre] + _seeds(az, q_open), w=LEAN_W)
    q_back = q_hi.copy()
    q_back[1] = max(q_back[1] - BACK_LIFT, rb.lo[1])
    return dict(g0=g0, g1=g1, pre=pre, hi=pre + [0, 0, HIGH], R_hi=rb.fk(q_hi)[1], Rg=Rg, az=az, q_g0=q_g0,
                q_g1=q_g1, q_pre=q_pre, q_hi=q_hi, q_back=q_back, err=max(e0, e1, e2, e3), rerr=max(r0, r1, r2))


def _rot(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _centre_poses(rb, c, cup, q_open, q_seed):
    """The centring push for the cup seen at c (x, y): outwards along the radial line, the fixed jaw on the base's
    side, its pad's lower edge leading (the first of PUSH_LEANS the arm reaches), PUSH_Z over the table. g0: where the
    pad comes down, PUSH_START outside the rim; g1: where the push ends, PUSH_END beyond it; c1: where the cup's
    centre then is; pre, hi, q_back, err, rerr as _poses (hi: straight down, within 10 mm); None if out of reach."""
    u = np.asarray(c, float) / np.linalg.norm(c)
    x1 = np.r_[u, 0.0]
    az = float(np.arctan2(x1[1], x1[0]))
    R0 = topdown_R(az)
    r_b = float(cup.radius_at(PUSH_Z + PUSH_RISE))           # the wall where the push ends (tapered: narrower)
    c1 = np.asarray(c, float) + u * PUSH_END
    seeds = [q_seed] + _seeds(az, q_open)
    for lean in PUSH_LEANS[PUSH_LEANS >= cup.taper + np.radians(2.5)]:   # leant less than the wall, the pad's
        Rg = _rot(R0[:, 1], lean) @ R0                                    # upper edge would push the cup high
        if Rg[:, 2] @ x1 > 0:                                  # the wrist behind, the lower edge ahead
            Rg = _rot(R0[:, 1], -lean) @ R0
        g1 = np.r_[c1, PUSH_Z + PUSH_RISE] - x1 * r_b + PAD_HALF_H * Rg[:, 2]   # the lower edge on the wall at c1
        g0 = g1 - x1 * (PUSH_START + PUSH_END + cup.R - r_b) - [0, 0, PUSH_RISE]   # PUSH_START off the rim's line
        pre = g0 + [0, 0, cup.height - PUSH_Z + ABOVE]
        q_g0, e0, r0 = _ik(rb, g0, Rg, seeds)
        q_g1, e1, r1 = _ik(rb, g1, Rg, [q_g0] + seeds)
        q_pre, e2, r2 = _ik(rb, pre, Rg, [q_g0] + seeds)
        q_hi, e3, _ = _ik(rb, pre + [0, 0, HIGH], R0, [q_pre] + seeds, w=LEAN_W)
        if max(e0, e1, e2) <= 0.003 and e3 <= 0.010 and max(r0, r1, r2) <= np.radians(4):   # hi: a way point
            q_back = q_hi.copy()
            q_back[1] = max(q_back[1] - BACK_LIFT, rb.lo[1])
            return dict(g0=g0, g1=g1, pre=pre, hi=pre + [0, 0, HIGH], R_hi=rb.fk(q_hi)[1], Rg=Rg, c1=c1, u=u,
                        lean_deg=round(float(np.degrees(lean))), q_g0=q_g0, q_g1=q_g1, q_pre=q_pre, q_hi=q_hi,
                        q_back=q_back, err=max(e0, e1, e2), rerr=max(r0, r1, r2),
                        back=max(BACK_OFF, float(cup.R - r_b) + 0.004))
    return None


def _keep(cups, others, extra=KEEP_EXTRA):
    """Keep-outs for planner._clear_of (within R + 3 mm, 6 mm over the top) that are as strict as the checks below:
    cups [(centre, CupSpec)] (OVER_CUP), others [(centre, radius, height)] (NEAR, OVER_OTHERS, + extra)."""
    out = [(np.asarray(xy, float), cs.R, cs.height) for xy, cs in cups]
    return out + [(np.asarray(xy, float), r + NEAR - 0.003, h + OVER_OTHERS + extra - 0.006) for xy, r, h in others]


def _route(kin, rb, q0, q_far, keep, n=24):
    """How to get from the rest pose q0 to q_far (a pose high over the table) and back with the hand clear of keep
    [(c, R, top)] (planner._clear_of all along each joint move). Returns (q_fold, vias): q_fold, the rest pose
    unfolded (planner.unfold: the hand off the arm's shoulder) as far as that stays clear, None if not at all; vias,
    the poses passed through between it and q_far (from q_fold's end). None if there is no such way.

    A direct joint move first, as the pour does. Where it would sweep the hand through something standing in front
    of the folded arm (the cup just put down 13-15 cm straight ahead, the pot beside the rest pose), or could not
    unfold at all on the way (a joint move that pushes the hand along the shoulder sticks: the simulation, a cup 15 cm
    out at 13 deg), the hand goes through a pose raised over the rest pose (VIAS: the first that clears)."""
    q0, q_far = np.asarray(q0, float), np.asarray(q_far, float)
    clear = lambda qa, qb: _path_clear(kin, np.asarray(qa, float), qb, keep, n)
    folded = unfold(rb, q0) is not None                    # the hand lies on the shoulder: a move must unfold first
    q_fold = unfold(rb, q0, ok=lambda q: clear(q, q_far))
    if (q_fold is not None or not folded) and clear(q0 if q_fold is None else q_fold, q_far):
        return q_fold, []
    q_fold = _unfold_around(kin, rb, q0, keep)
    if folded and q_fold is None:
        return None
    q_t = q0 if q_fold is None else q_fold
    if not all(_clear_of(kin, q_t, *k) for k in keep):
        return None
    p_t, R_t = rb.fk(q_t)
    a = float(np.arctan2(p_t[1], p_t[0]))
    for r, z in VIAS:
        q_v, _, _ = _ik(rb, np.array([r * np.cos(a), r * np.sin(a), z]), R_t, [q_t, q_far], w=LEAN_W)
        q_v[N_ARM:] = q_t[N_ARM:]
        if clear(q_t, q_v) and clear(q_v, q_far):
            return q_fold, [q_v]
    return None


def _unfold_around(kin, rb, q0, keep, step_deg=0.5, max_deg=40.0):
    """planner.unfold where its way (the hand forward) leads towards something standing in front of the folded arm
    (keep, as _route): the lift, elbow and wrist flex move the way that takes the hand off the shoulder fastest among
    those that do not bring it nearer to a keep-out it is within 1 cm of (the pot 7 cm from the folded hand: the lift
    up, the wrist down), while each pose stays clear. Returns the last clear pose, None if that is less than
    a degree from q0."""
    pairs, J, h = _self_pairs(rb.m), (1, 2, 3), np.radians(0.5)

    def gaps(q):          # per keep-out: how far (m) the hand's points too low over it are outside its radius
        X = kin.cloud_world(q)
        out = []
        for c, R, top in keep:
            low = X[X[:, 2] < top + 0.006]
            out.append(float(np.linalg.norm(low[:, :2] - c, axis=1).min()) - R - 0.003 if len(low) else 1.0)
        return np.array(out)

    def grad(f, q):
        G = []
        for j in J:
            dq = np.zeros(len(q))
            dq[j] = h
            qp, qm = np.clip(q + dq, rb.lo, rb.hi), np.clip(q - dq, rb.lo, rb.hi)
            G.append((f(qp) - f(qm)) / max(qp[j] - qm[j], 1e-9))
        return np.array(G).T

    k_ = np.arange(400) + 0.5                                   # directions to choose from (joint space, J)
    z_ = 1 - 2 * k_ / 400
    D = np.c_[np.sqrt(1 - z_ ** 2) * np.cos(np.pi * (1 + 5 ** 0.5) * k_),
              np.sqrt(1 - z_ ** 2) * np.sin(np.pi * (1 + 5 ** 0.5) * k_), z_]
    q, moved = np.array(q0, float), 0.0
    c_self = self_clearance(rb, q, pairs)
    while c_self < SELF_CLEAR and moved < np.radians(max_deg):
        ok = np.ones(len(D), bool)
        for i, j in enumerate(J):
            ok &= ~((q[j] <= rb.lo[j] + 1e-6) & (D[:, i] < 0)) & ~((q[j] >= rb.hi[j] - 1e-6) & (D[:, i] > 0))
        gk, G = gaps(q), grad(gaps, q).reshape(len(keep), len(J))
        for k in np.flatnonzero(gk < 0.01):
            ok &= D @ G[k] >= 0.1 * np.linalg.norm(G[k])              # no nearer: a little away from it
        gain = D @ grad(lambda x: self_clearance(rb, x, pairs), q)
        if not ok.any() or gain[ok].max() <= 0:
            break
        d = D[np.flatnonzero(ok)[np.argmax(gain[ok])]]
        q_next = q.copy()
        q_next[list(J)] = np.clip(q[list(J)] + d * np.radians(step_deg), rb.lo[list(J)], rb.hi[list(J)])
        c_next = self_clearance(rb, q_next, pairs)
        if c_next <= c_self or not all(_clear_of(kin, q_next, *k) for k in keep):
            break
        q, c_self = q_next, c_next
        moved += np.radians(step_deg)
    return q if moved >= np.radians(1.0) else None


def _joint_T(qa, qb, w, t_min):
    return max(t_min, float(np.abs(np.asarray(qb)[:N_ARM] - np.asarray(qa)[:N_ARM]).max()) / w)


def _out_of_rest(rb, q0, route, q_far, jaw, flow, via_flow):
    """From rest to q_far along route (_route): unfold, through the vias, to q_far."""
    q_fold, vias = route
    if q_fold is not None:
        rb.move_joints(q_fold, _joint_T(q0, q_fold, UNFOLD_W, 0.8))
        rb.flow(0.3 if flow else 0.0)
    for v in vias:
        rb.move_joints(v, _joint_T(rb.q_des, v, W_JOINT, 1.5))
        rb.flow(via_flow if flow else 0.0)
    rb.move_joints(q_far, _joint_T(rb.q_des, q_far, W_JOINT, 1.5), jaw=jaw)


def _back_to_rest(rb, q0, hi, R_hi, q_back, route, flow, via_flow):
    """pourplan._home along route: from the pre-grasp pose straight up to hi (leaning), the upper arm back, through
    the vias (reversed), to the unfolded rest pose, the last few degrees into the fold slowly; via_flow: the blend
    from the upper arm's tilt on (flow 0: none anywhere). Returns the line's IK error."""
    q_fold, vias = route
    w = line_turn(rb, hi, R_hi, max(1.2, HIGH / V_LINE))
    q_b = rb.q_des.copy()
    q_b[1] = q_back[1]
    rb.flow(flow)
    rb.move_joints(q_b, max(1.0, float(BACK_LIFT) / W_JOINT), jaw=q0[5])
    nxt = via_flow if flow else 0.0
    for v in reversed(vias):
        rb.flow(nxt)
        rb.move_joints(v, _joint_T(rb.q_des, v, W_JOINT, 1.5), jaw=q0[5])
    rb.flow(nxt)
    q_t = q0 if q_fold is None else q_fold
    rb.move_joints(q_t, _joint_T(rb.q_des, q_t, W_JOINT, 2.0), jaw=q0[5])
    if q_fold is not None:
        rb.flow(0.3 if flow else 0.0)
        rb.move_joints(q0, _joint_T(q_fold, q0, UNFOLD_W, 0.8), jaw=q0[5])
    return w


def _smooth_step(t):
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def carry_path(c, dest, tcp_a, da):
    """The TCP at the lift's height along the carry, u = 0..1: the cup's centre from c to dest round the base
    (radius and azimuth each changing evenly: a straight line between two cups on either side of the base would pass
    too close to it to reach), the hand turning by u * da about the vertical."""
    c, dest, tcp_a = (np.asarray(x, float) for x in (c, dest, tcp_a))
    ra, rb_, fa = np.hypot(*c), np.hypot(*dest), np.arctan2(c[1], c[0])
    df = (np.arctan2(dest[1], dest[0]) - fa + np.pi) % (2 * np.pi) - np.pi
    off = tcp_a - np.r_[c, tcp_a[2]]

    def tcp(u):
        r, f = ra + u * (rb_ - ra), fa + u * df
        return np.array([r * np.cos(f), r * np.sin(f), tcp_a[2]]) + _rz(u * da) @ off
    return tcp


def carry_arch(D, tcp_of, da, others, h0=CARRY_UP - LIFT):
    """The carry's arch over the path tcp_of(u) (carry_path: the TCP at the lift's height, u = 0..1): h0
    sin^2(pi u); where something else on the table is under the path (others [(centre, radius, height)]), a
    flat-topped arch that keeps every point D (the hand's and the cup's, from the TCP, world axes, at u = 0; they turn
    by u * da about the vertical) PLAN_OVER over it, rising and falling as gently as that allows. Returns (arch(u),
    top height, the lowest clearance planned) or None if the rise would have to start before the path does."""
    U = np.linspace(0, 1, 201)
    D = np.asarray(D, float)
    req = np.full(len(U), -np.inf)
    for i, u in enumerate(U):
        P = tcp_of(u) + D @ _rz(u * da).T
        for xy, r, h in others:
            near = np.linalg.norm(P[:, :2] - np.asarray(xy, float), axis=1) < r + NEAR
            if near.any():
                req[i] = max(req[i], h + PLAN_OVER - float(P[near, 2].min()))
    base = lambda u: h0 * np.sin(np.pi * np.asarray(u)) ** 2
    if (req <= base(U)).all():
        return base, h0, None
    H = max(h0, float(req.max()) + 0.001)
    u1 = next((a for a in np.arange(0.5, 0.019, -0.02) if (H * _smooth_step(U / a) >= req)[U < a].all()), None)
    u2 = next((b for b in np.arange(0.5, 0.981, 0.02) if (H * _smooth_step((1 - U) / (1 - b)) >= req)[U > b].all()),
              None)
    if u1 is None or u2 is None:
        return None

    def arch(u):
        u = np.asarray(u, float)
        return H * np.where(u < u1, _smooth_step(u / u1), np.where(u > u2, _smooth_step((1 - u) / (1 - u2)), 1.0))
    return arch, H, float((arch(U) - req)[np.isfinite(req)].min())


def plan_place(kin, jm, q0, cup, c, dest, robot_id='my_follower', limits=None, flow=True, avoid=(), center=True):
    """cup: a pourplan.CupSpec; c: its centre (x, y) on the table, as seen; dest: where its centre is to go. avoid:
    [(centre (x, y), radius, height)] of other things on the table the hand and the cup must pass over (one that
    stands so close to the folded arm that its hand is already within the radius: no nearer than that). Returns a
    dict with ok, reason, segments (name, 100 Hz joint array), abort (segments for a missed grasp), checks, the
    expected jaw gap. Each side the fixed jaw can take is tried (both ends in reach), and on the ways out of and back
    to rest a smaller blend (BLENDS) if the larger one cuts a corner too low; the first plan that passes the checks is
    returned, else the first one tried. center: centre the cup first (the 'centre' segment; either way round along
    the radial line), the plain grasp only if no centring plan passes; 'grasp_kind' says which ('centred', 'plain')."""
    q0 = np.asarray(q0, float)
    c, dest = np.asarray(c, float)[:2], np.asarray(dest, float)[:2]
    others = [(np.asarray(xy, float)[:2], float(r), float(h)) for xy, r, h in avoid]
    if limits is None and robot_id:
        limits = real_limits(jm, robot_id)
    out = dict(ok=False, reason=None, cup=c.tolist(), dest=dest.tolist(),
               cup_from_base_cm=round(float(np.hypot(*c)) * 100, 1),
               dest_from_base_cm=round(float(np.hypot(*dest)) * 100, 1),
               move_cm=round(float(np.hypot(*(dest - c))) * 100, 1))
    gap_open = cup.diameter + CLEAR + OPEN_EXTRA
    if gap_open > MAX_JAW:
        out['reason'] = (f'the {cup.name} is too wide for the jaws ({cup.diameter * 100:.1f} cm; at most '
                         f'{(MAX_JAW - CLEAR - OPEN_EXTRA) * 100:.1f} cm)')
        return out
    if np.hypot(*(dest - c)) < MIN_MOVE:
        out['reason'] = f'the {cup.name} already stands there ({np.hypot(*(dest - c)) * 1000:.0f} mm from it)'
        return out
    for xy, r, h in others:
        if np.hypot(*(dest - xy)) < cup.R + r + MIN_GAP:
            out['reason'] = (f'the destination is {np.hypot(*(dest - xy)) * 100:.1f} cm from something on '
                             f'the table (centre to centre): too close')
            return out
    X_rest = kin.cloud_world(q0)
    for i, (xy, r, h) in enumerate(others):                    # something standing right in front of the folded arm
        low = X_rest[X_rest[:, 2] < h + OVER_OTHERS + KEEP_EXTRA]   # (the pot): the hand gets no nearer to it than
        d = float(np.linalg.norm(low[:, :2] - xy, axis=1).min()) if len(low) else 1.0   # it already is at rest
        if d < r + NEAR:
            others[i] = (xy, d - NEAR - 0.001, h)
            out.setdefault('near_rest_mm', []).append(round((d - r) * 1000, 1))
    X0 = X_rest[X_rest[:, 2] < cup.height + 0.01]
    rest_gap = float(np.linalg.norm(X0[:, :2] - dest, axis=1).min()) - cup.R if len(X0) else 1.0
    if rest_gap < REST_GAP:
        out['reason'] = (f'the destination is where the folded arm rests (the cup there would be '
                         f'{max(rest_gap, 0) * 1000:.0f} mm from its hand, which lies up to '
                         f'{X0[:, 0].max() * 100:.0f} cm in front of the base): put it further out; ' + WHERE)
        return out
    q_open, q_close = kin.q_for_gap(gap_open), kin.q_for_gap(0.0)
    q_rel = kin.q_for_gap(cup.diameter + CLEAR + RELEASE_EXTRA)
    z_g = cup.grip_z                                               # grasp at mid height (as the pour)
    axis_x = cup.grip_diameter / 2                                 # the cup's half width where the pads' upper edges
    out['expected_gap_mm'] = round(2 * axis_x * 1000, 1)           # hold it (as cup.py's grip check takes it)

    rb0 = _robot(kin, q0, limits)
    tried, sides = [], []
    for sc in (1, -1):                                         # which side the fixed jaw takes: both ends must reach
        A, B = (_poses(rb0, at, sc, cup, z_g, axis_x, q_open) for at in (c, dest))
        err = max(A['err'], B['err'])
        tried.append(dict(side=sc, pick_mm=round(A['err'] * 1000, 1), place_mm=round(B['err'] * 1000, 1)))
        sides.append((err, sc, A, B))
    out['tried'] = tried
    ok_sides = [s for s in sides if s[0] <= 0.003 and max(s[2]['rerr'], s[3]['rerr']) <= np.radians(4)]
    if not ok_sides:
        err, sc, A, B = min(sides, key=lambda s: s[0])
        which = 'the cup' if A['err'] >= B['err'] else 'the destination'
        out['reason'] = f'unreachable: the gripper cannot reach down to {which} ({err * 1000:.0f} mm off); ' + WHERE
        return out
    ctx = dict(kin=kin, q0=q0, cup=cup, c=c, dest=dest, others=others, limits=limits, flow=flow, z_g=z_g,
               axis_x=axis_x, q_open=q_open, q_close=q_close, q_rel=q_rel,
               q_wide=kin.q_for_gap(MAX_JAW))
    cands = []
    if center:                                                 # centring first: either way round, then the grasp
        for _, sc, A, B in ok_sides:
            Cp = _centre_poses(rb0, c, cup, q_open, A['q_g0'])
            A1 = None if Cp is None else _poses(rb0, Cp['c1'], sc, cup, z_g, axis_x, q_open)
            if A1 is not None and A1['err'] <= 0.003 and A1['rerr'] <= np.radians(4):
                cands.append((sc, A1, B, Cp))
    cands += [(sc, A, B, None) for _, sc, A, B in ok_sides]
    first, plans = None, []
    for sc, A, B, Cp in cands:
        for blend in BLENDS:
            res = _plan_side(ctx, sc, A, B, blend, Cp)
            plans.append(dict(side=sc, centre=None if Cp is None else Cp['lean_deg'], blend=blend, vias=res['vias'],
                              reason=res['reason']))
            if res['ok']:
                out.update(res, tried_plans=plans, grasp_kind='plain' if Cp is None else 'centred')
                if Cp is None and center:
                    out['centre_reason'] = next((p['reason'] for p in plans if p['centre'] is not None),
                                                'out of reach')
                return out
            first = first or res
            ck = res.get('checks') or {}
            where = ck.get('over_cup_in') if 'over the top' in (res['reason'] or '') else ck.get('over_others_in')
            if where not in ('approach', 'return', 'abort'):
                break                                           # not where the blend could help: the other side
    out.update(first, tried_plans=plans)
    return out


def _plan_side(ctx, sc, A, B, via_flow, Cp=None):
    """One plan: the fixed jaw on side sc, A and B the grasp and set-down poses (_poses), via_flow the blend at the
    poses passed over the rest pose; Cp: the centring poses (_centre_poses: A is then at the centred cup), or None."""
    kin, q0, cup, c, dest, others = (ctx[k] for k in ('kin', 'q0', 'cup', 'c', 'dest', 'others'))
    flow, z_g, axis_x, q_open, q_close = (ctx[k] for k in ('flow', 'z_g', 'axis_x', 'q_open', 'q_close'))
    fl = FLOW if flow else 0.0
    res = dict(ok=False, reason=None, side=sc, vias=0, centre_lean_deg=None if Cp is None else Cp['lean_deg'])
    rb = _robot(kin, q0, ctx['limits'])
    F = A if Cp is None else Cp                                # the poses the hand first comes down at
    c_g = A['g1'][:2] + A['Rg'][:2, 0] * axis_x                # where the cup stands when it is grasped

    # ---------- the ways out of and back into the rest pose ----------
    keep_a = _keep([(c, cup)], others)
    route_a = _route(kin, rb, q0, F['q_back'], keep_a)
    route_ab = route_a if Cp is None else _route(kin, rb, q0, A['q_back'], _keep([(c_g, cup)], others))
    keep_r = _keep([(dest, cup)], others)
    q_b = B['q_hi'].copy()
    q_b[1] = B['q_back'][1]
    route_r = _route(kin, rb, q0, q_b, keep_r)
    if route_a is None or route_r is None or route_ab is None:
        where = 'the destination' if route_r is None else 'the cup'
        res['reason'] = (f'no way between the rest pose and {where} keeps the hand over what stands on the table '
                         f'(in front of the folded arm): move it further out')
        return res
    res['vias'] = len(route_a[1]) + len(route_r[1])
    res['route'] = dict(out_vias=len(route_a[1]), back_vias=len(route_r[1]),
                        unfold_out=route_a[0] is not None, unfold_back=route_r[0] is not None)

    # ---------- approach (as the pour: unfold, over the cup from behind, straight down) ----------
    _out_of_rest(rb, q0, route_a, F['q_back'], None, flow, via_flow)
    rb.flow(fl)
    rb.move_joints(F['q_hi'], max(1.0, float(BACK_LIFT) / W_JOINT), jaw=q_open if Cp is None else ctx['q_wide'])
    rb.flow(fl)
    w_ready = line_turn(rb, F['pre'], F['Rg'], max(1.2, HIGH / V_LINE))
    rb.flow(fl)
    i_desc = len(rb.traj) - 1
    w_desc = line(rb, F['g0'], F['Rg'], max(1.0, (F['pre'][2] - F['g0'][2]) / V_LINE), VERT)
    rb.flow((FLOW_CORNER if Cp is None else PUSH_BLEND) if flow else 0.0)
    rb.cut('approach')

    # ---------- centre: push the cup out at its foot, back off, up over it, a quarter turn, down beside it ----------
    i_turn = i_desc2 = None
    w_push = 0.0
    if Cp is not None:
        p1, Rc = Cp['g1'], Cp['Rg']
        w_push = line(rb, p1, Rc, PUSH_T, VERT)
        rb.flow(FLOW_CORNER if flow else 0.0)
        p2 = p1 - np.r_[Cp['u'], 0.0] * Cp['back'] + [0, 0, 0.002]
        w_push = max(w_push, line(rb, p2, Rc, 0.6, VERT))
        rb.flow(0.5 if flow else 0.0)                          # off the wall and up in one
        p3 = p2 + [0, 0, Cp['pre'][2] + 0.010 - p2[2]]
        w_push = max(w_push, track(rb, lambda s: p2 + min_jerk(s) * (p3 - p2), lambda s: Rc,
                                   max(1.0, (p3[2] - p2[2]) / V_RISE), VERT,
                                   jaw_fn=lambda s: ctx['q_wide'] + min_jerk(s) * (q_open - ctx['q_wide'])))
        rb.flow(PUSH_BLEND if flow else 0.0)
        i_turn = len(rb.traj) - 1
        ang = float(np.linalg.norm(rot_err(A['Rg'], Rc)))
        w_ready = max(w_ready, line_turn(rb, A['pre'], A['Rg'], max(1.2, 1.875 * ang / W_TURN)))   # min-jerk peak
        rb.flow(fl)
        i_desc2 = len(rb.traj) - 1
        w_desc = max(w_desc, line(rb, A['g0'], A['Rg'], max(1.0, (A['pre'][2] - A['g0'][2]) / V_RISE), VERT))
        rb.flow(FLOW_CORNER if flow else 0.0)
        rb.cut('centre')
        res['centre_ik_mm'] = round(w_push * 1000, 1)

    # ---------- grasp ----------
    j0 = rb.q_des[5]
    g0, g1, Rg = A['g0'], A['g1'], A['Rg']
    if cup.tapered:      # a tapered cup (light): the moving pad's top edge (9 mm ahead of its middle) stops NEAR_GAP
        # outside the wall while the fixed jaw slides in onto it, then closes to SQUEEZE_IN inside it: a jaw that
        # reaches it first pushes it across the table and tips it, and a squeeze to shut pops it up and out (the owner's
        # 10 g cups in sim). As the pour's grasp (pourplan, the same constants)
        j1 = kin.q_for_gap(gap_for_edge(kin, 2 * axis_x + NEAR_GAP))
        w_close = track(rb, lambda s: g0 + min_jerk(s) * (g1 - g0), lambda s: Rg, 1.2, VERT,
                        jaw_fn=lambda s: j0 + min_jerk(s) * (j1 - j0))
        j2 = kin.q_for_gap(gap_for_edge(kin, 2 * axis_x - SQUEEZE_IN))
        w_close = max(w_close, track(rb, lambda s: g1, lambda s: Rg, T_SQUEEZE, VERT,
                                     jaw_fn=lambda s: j1 + min_jerk(s) * (j2 - j1)))
    else:
        w_close = track(rb, lambda s: g0 + min_jerk(s) * (g1 - g0), lambda s: Rg, 1.2, VERT,
                        jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- lift, carry (an arch over whatever is under the path, the hand turning with the azimuth), down ------
    w_lift = line(rb, g1 + [0, 0, LIFT], Rg, max(1.0, LIFT / V_LINE), VERT)
    rb.flow(fl)
    rb.cut('lift')
    p_a = g1 + [0, 0, LIFT]
    da = float((B['az'] - A['az'] + np.pi) % (2 * np.pi) - np.pi)
    tcp0, R0 = rb.fk(q_grasped)
    D = np.vstack([kin.cloud_world(q_grasped), cup_points(tcp0, R0, axis_x, cup, -z_g)]) - tcp0
    tcp_of = carry_path(c_g, dest, p_a, da)
    arc = carry_arch(D, tcp_of, da, others)
    if arc is None:
        res['reason'] = ('the cup would have to rise over something on the table before it is lifted clear of the '
                         'table: move it further from the cup')
        return res
    arch, H, _ = arc
    res['carry_top_mm'] = round((p_a[2] - z_g + H) * 1000, 1)         # the cup's bottom over the table at the top
    Ug = np.linspace(0, 1, 2001)
    Pg = np.array([tcp_of(u) for u in Ug]) + np.outer(arch(Ug), [0, 0, 1])
    Lc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Pg, axis=0), axis=1))]
    u_of = lambda s: float(np.interp(min_jerk(s) * Lc[-1], Lc, Ug))  # min-jerk along the arch's length: no speed dips
    T = max(1.5, float(Lc[-1]) / V_CARRY)
    w_carry = track(rb, lambda s: tcp_of(u_of(s)) + [0, 0, float(arch(u_of(s)))],
                    lambda s: _rz(u_of(s) * da) @ Rg, T, VERT)
    rb.flow(FLOW_CORNER if flow else 0.0)
    w_down = line(rb, B['g1'] + [0, 0, SET_DOWN], B['Rg'], max(1.0, LIFT / 0.05), VERT)
    rb.cut('carry')
    rb.hold(0.3)
    rb.cut('put_down')
    q_set = rb.q_des.copy()

    # ---------- release, return ----------
    rb.move_joints(rb.q_des, 0.6, jaw=ctx['q_rel'])
    rb.hold(0.2)
    w_off = line(rb, B['g0'] + [0, 0, SET_DOWN], B['Rg'], 0.6, VERT)
    rb.flow(FLOW_CORNER if flow else 0.0)
    w_up = max(w_off, line(rb, B['pre'], B['Rg'], max(1.0, (B['pre'][2] - B['g0'][2]) / V_LINE), VERT))
    rb.flow(fl)
    rb.cut('release')
    w_home = _back_to_rest(rb, q0, B['hi'], B['R_hi'], B['q_back'], route_r, fl, via_flow)
    rb.cut('return')
    segs = rb.segments()

    # ---------- if the jaws miss the cup: open, back up, go home (the cup still where it was) ----------
    ab = _robot(kin, q_grasped, ctx['limits'])
    track(ab, lambda s: g1 + min_jerk(s) * (g0 - g1), lambda s: Rg, 0.8, VERT,      # open while the fixed jaw backs
          jaw_fn=lambda s: q_close + min_jerk(s) * (q_open - q_close))         # off: the moving one no further out
    ab.flow(FLOW_CORNER if flow else 0.0)                                      # than on the way down
    line(ab, A['pre'], Rg, max(1.0, (A['pre'][2] - g0[2]) / V_LINE), VERT)
    ab.flow(fl)
    i_ab = len(ab.traj) - 1
    w_home_ab = _back_to_rest(ab, q0, A['hi'], A['R_hi'], A['q_back'], route_ab, fl, via_flow)
    ab.cut('abort')
    ab_segs = ab.segments()

    # ---------- checks ----------
    Q = np.vstack([s[1] for s in segs])
    vel = np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max(0) / 0.01)
    vel_ab = np.degrees(np.abs(np.diff(ab_segs[0][1][:, :N_ARM], axis=0)).max(0) / 0.01)
    low_hand, cup_low, over = [], [], []
    sd = dict(segs)
    for name, Qs in segs + ab_segs:
        for q in Qs[::3]:
            X = kin.cloud_world(q)
            if np.abs(q[:N_ARM] - q0[:N_ARM]).max() > np.radians(10):
                low_hand.append(float(X[:, 2].min()))
            pts = [X]
            if name in ('lift', 'carry'):
                tcp, R = rb.fk(q)
                C = cup_points(tcp, R, axis_x, cup, -z_g)
                pts.append(C)
                if name == 'carry':
                    far = np.hypot(*(tcp[:2] - B['g1'][:2])) > 0.03
                    if far:
                        cup_low.append(float(C[:, 2].min()))
            P = np.vstack(pts)
            for xy, r, h in others:
                near = np.linalg.norm(P[:, :2] - xy, axis=1) < r + NEAR
                if near.any():
                    over.append((name, float(P[near, 2].min() - h)))
    free = [('approach', sd['approach'][:rb.new_index(i_desc) + 1], c), ('return', sd['return'], dest),
            ('abort', ab_segs[0][1][ab.new_index(i_ab):], c_g)]
    if Cp is not None:                                         # the quarter turn over the centred cup
        Qb = rb.blended()
        free.append(('centre', Qb[rb.new_index(i_turn):rb.new_index(i_desc2) + 1], c_g))
    over_cup = []
    for name, Qs, at in free:
        for q in Qs[::2]:
            X = kin.cloud_world(q)
            near = np.linalg.norm(X[:, :2] - at, axis=1) < cup.R + 0.003
            if near.any():
                over_cup.append((name, float(X[near, 2].min() - cup.height)))
    worst = lambda L: min(L, key=lambda x: x[1]) if L else None
    wo, wc = worst(over), worst(over_cup)
    checks = dict(max_joint_speed_deg_s=np.maximum(vel, vel_ab).round(0).tolist(),
                  min_hand_height_mm=round(min(low_hand) * 1000, 1) if low_hand else None,
                  cup_lowest_mm=round(min(cup_low) * 1000, 1) if cup_low else None,
                  over_others_mm=None if wo is None else round(wo[1] * 1000, 1), over_others_in=wo and wo[0],
                  over_cup_mm=None if wc is None else round(wc[1] * 1000, 1), over_cup_in=wc and wc[0],
                  duration_s=round(len(Q) * 0.01, 1), segments=[n for n, _ in segs])
    pieces = dict(ready=w_ready, descent=w_desc, centre=w_push, close=w_close, lift=w_lift, carry=w_carry,
                  down=w_down, release=w_up, home=w_home, abort_home=w_home_ab)
    checks['ik_err_mm'] = {k: round(v * 1000, 1) for k, v in pieces.items()}
    res['checks'] = checks
    res['grasp'] = dict(open_at=g0.tolist(), closed_at=g1.tolist(), height_mm=round(z_g * 1000, 1))
    res['place'] = dict(closed_at=B['g1'].tolist(), azimuth_deg=round(np.degrees(B['az']), 1))
    res['q_set'] = q_set.tolist()
    res['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    res['segments'] = segs
    res['abort'] = ab_segs
    res['reason'] = _verdict(checks, pieces, cup)
    res['ok'] = res['reason'] is None
    return res


def _verdict(checks, pieces, cup):
    vel = max(checks['max_joint_speed_deg_s'])
    if vel > 120:
        return f'a joint would move at {vel:.0f} deg/s (an IK jump)'
    near = max(pieces['descent'], pieces['centre'], pieces['close'], pieces['lift'], pieces['down'], pieces['release'])
    if near > 0.003 or pieces['carry'] > 0.006 or max(pieces['ready'], pieces['home'], pieces['abort_home']) > 0.01:
        return (f'the arm cannot follow the path closely (IK error {max(pieces.values()) * 1000:.1f} mm); ' + WHERE)
    if checks['min_hand_height_mm'] is not None and checks['min_hand_height_mm'] < 3:
        return f'part of the gripper would come within {checks["min_hand_height_mm"]:.1f} mm of the table'
    if checks['cup_lowest_mm'] is not None and checks['cup_lowest_mm'] < 5:
        return f'the carried cup would come within {checks["cup_lowest_mm"]:.0f} mm of the table'
    if checks['over_cup_mm'] is not None and checks['over_cup_mm'] < OVER_CUP * 1000:
        return (f'the hand would come {checks["over_cup_mm"]:.0f} mm over the top of the {cup.name} '
                f'({checks["over_cup_in"]})')
    if checks['over_others_mm'] is not None and checks['over_others_mm'] < OVER_OTHERS * 1000:
        return (f'the hand or the cup would pass {checks["over_others_mm"]:.0f} mm over something on the table '
                f'({checks["over_others_in"]}): choose another destination or move it')
    return None
