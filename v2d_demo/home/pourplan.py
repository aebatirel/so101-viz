"""Plan pouring with the real arm (webcam home kit): pick up the cup with the beads, pour them into the target cup,
put the empty cup back. The same task decisions as the simulation program (sim/pour.py, programs/v2/pour.py), with
the tilt profile from the V2D video (skill_pour.json), planned ahead as joint paths for the kit's executor, like
plateplan.py does for the plate.

  approach   rise out of the rest pose, to above the cup, straight down with the jaws open, the jaws on the cup's
             left and right sides (closing across the line from the robot to the cup)
  grasp      close while the fixed jaw slides in onto the wall (the moving jaw pushes the cup onto it)
  lift       straight up, the cup's bottom LIFT above the table
  carry      over to the target cup while the cup starts to tilt (up to FLOW_START, where nothing pours yet); the
             lip ends above the target (the program can stop here and ask, see pour.py)
  pour       the video's tilt profile up to the peak and back down to FLOW_START, the lip held still above the
             target ("pivot about the lip")
  tilt_back  upright again while it goes back above where it stood
  put_back   down onto the table where it stood
  release    open, rise clear of the cup
  return     back to where the arm started

Why it is done this way (sim/pour.py has the measurements): the SO-101 has 5 joints, so the gripper's closing axis
lies across the vertical plane through the base. The cup is held from above with the jaws on its sides and poured
by pitching the wrist: it turns about the jaws' closing axis and its mouth tips towards the robot. So the target cup
must be between the robot and the pour pose. For each tilt angle the arm's plane is solved so that the wrist's roll
axis passes through the base axis. The lip is held 2.5 cm above the target's rim, over its far half (0.6 of its
radius out from its centre, away from the robot): the beads leave the lip towards the robot and cross the target.
The peak tilt is set by the cup's shape: until its wall slopes 10 deg down towards the lip (100 deg for a straight
cup). The arm reaches that only with the lip about 20-23 cm from the base; the plan says where to put the cups if not.

Positions in metres, robot frame (x forward from the pan axis, y left, z up from the table). Nothing here moves
hardware; the plan is checked (IK accuracy, the real servo ranges, joint speeds, the hand and the cup clear of the
table and of the target cup) before it is returned.
"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from sim.control import min_jerk, rot_err, topdown_R
from sim.scene import FIXED_FACE_X, PAD_HALF_H, PAD_Z

from .planner import KinRobot, line, track
from .rig import N_ARM
from .rimgrasp import LIMIT_MARGIN_DEG, real_limits

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.join(os.path.dirname(HERE), 'skill_pour.json')
CLEAR = 0.006            # fixed jaw this far outside the cup's wall before closing (sim/pour.py: calibration error)
OPEN_EXTRA = 0.020       # jaws open this much wider than the cup + CLEAR
ABOVE = 0.008            # jaws' lower ends this far above the cup's top before the straight descent
LIFT = 0.025             # cup's bottom this far above the table while carried
SET_DOWN = 0.002         # put back with the bottom this far above the table (it drops the rest when let go)
FLOW_START = np.radians(40)    # below this tilt nothing pours
WALL_SLOPE = np.radians(10)    # tilt until the wall slopes this much down towards the lip
PEAK_STEPS = np.radians([0, 2, 4, 6, 8])    # if the arm cannot reach the full peak there, a little less
TIME_SCALE = 2.0         # the video's timing, slowed for the small arm (as in sim/pour.py)
V_CARRY = 0.08           # m/s on average while the cup is carried (tilt below FLOW_START)
LIP_OUT = 0.6            # lip over the target this far out from its centre (away from the robot), in its radii
LIP_CLEAR = 0.025        # lip this far above the target's rim
OVER_TARGET = 0.010      # the cup and the hand this far above the target's rim wherever they pass over it (planned
                         # on a grid of N_S steps; the check after the plan needs 5 mm on the 100 Hz path)
NEAR_TARGET = 0.015      # ... "over it": within its radius + this
MIN_CUP_GAP = 0.02       # the two cups at least this far apart (rim to rim) on the table
MAX_JAW = 0.09           # widest usable jaw opening
V_LINE = 0.03            # m/s, straight moves near the cup (full speed; the executor scales it)
W_JOINT = 0.8            # rad/s, joint moves
VERT = 0.25              # IK orientation weights
SOFT = 0.1
LEAN_W = 0.005           # ... where the gripper may lean (high above the cup, close to the base, the wrist cannot
                         # point it straight down)
HIGH = 0.03              # the joint moves out of and back to rest end this far above the pre-grasp pose, the gripper
                         # leaning if it must; straight lines from there (a joint move to the pre-grasp pose itself
                         # swung the jaws 2-15 mm down through the cup's top: home sim dev seeds 11005, 11007, 11013-18)
BACK_LIFT = np.radians(20)  # ... and through the same pose with the upper arm tilted back this much: the hand comes
                         # down onto it from above (a joint move from a folded rest straight to it still crossed the
                         # cup's top in dev seeds 11014, 11016, 11017)
POUR_W = 0.5             # during the pour (as sim/pour.py)
N_S = 161                # steps of the pour plan
W_POUR_MAX = np.radians(100)   # rad/s at full speed: the video's timing is slowed where a joint would go faster (the
                         # lip held still while the cup turns needs the elbow and wrist to counter-turn fast)
EASE_S = 0.6             # s: the pour comes to rest smoothly at the pause above the target and starts again from it
TCP_LOCAL = np.array([FIXED_FACE_X, 0.0, PAD_Z])        # the TCP in the gripper body frame
WHERE = ('put the target cup 19-22 cm from the robot\'s base (the pan axis), and the cup with the beads 14-18 cm '
         'from the base, 35-45 deg round to either side of the target, 9 cm or more from it (centre to centre)')


@dataclass
class CupSpec:
    """A cup, measured with a ruler (metres). diameter: outside, at the rim; height: the rim's top above the table;
    foot_diameter: outside, at the bottom (null: straight-sided, the same as the rim). colour: a home.finder.COLOURS
    preset; the two cups must differ, and nothing else of that colour should be in view."""
    colour: str = 'yellow'
    diameter: float = 0.046
    height: float = 0.065
    foot_diameter: float = None
    wall: float = 0.0025
    name: str = 'cup with the beads'

    @property
    def R(self):
        return self.diameter / 2

    @property
    def R_foot(self):
        return self.R if self.foot_diameter is None else self.foot_diameter / 2

    def radius_at(self, z):
        """Outer radius at height z above its bottom."""
        f = np.clip(np.asarray(z, float) / self.height, 0, 1)
        return self.R_foot + f * (self.R - self.R_foot)

    @property
    def taper(self):
        """How far the wall leans out from vertical (rad): a wider top empties at a smaller tilt."""
        return float(np.arctan2(self.R - self.R_foot, self.height))

    def bowl(self):
        """As a bowl, for home.finder.find_bowl (the outline of a round thing, wider at the top)."""
        from .finder import BowlSpec
        return BowlSpec(colour=self.colour, rim_diameter=self.diameter, height=self.height,
                        foot_diameter=2 * self.R_foot, wall=self.wall, name=self.name)


def default_cup():
    return CupSpec()


def default_target():
    return CupSpec(colour='red', diameter=0.072, height=0.047, name='target cup')


def spec_dict(o):
    return asdict(o)


def load_skill(path=SKILL):
    return json.load(open(path))['main']


# ------------------------------------------------------------------------------------------------ the pour geometry
def rot(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def tilt_R(psi, theta, sc):
    """Gripper orientation: jaws closing along sc * (the horizontal direction square to the arm's plane at azimuth
    psi), the cup tilted by theta about that axis with its mouth towards the base (a pure wrist pitch)."""
    t = np.array([-np.sin(psi), np.cos(psi), 0.0])
    return rot(t, -theta) @ topdown_R(np.arctan2(sc * t[1], sc * t[0]))


def tilt_pose(at, theta, local, sc, psi0=None):
    """(TCP, R, psi) that put the held point `local` (gripper frame, from the TCP) at the world point `at`, tilted by
    theta, with the arm's plane at the azimuth psi where the wrist's roll axis passes through the base axis (the
    SO-101's roll axis passes within 0.2 mm of it): the only poses a 5-joint arm can take exactly."""
    at, local = np.asarray(at, float), np.asarray(local, float)

    def f(psi):
        R = tilt_R(psi, theta, sc)
        tcp = at - R @ local
        return (tcp - R @ TCP_LOCAL) @ np.array([-np.sin(psi), np.cos(psi), 0.0]), tcp
    a = float(np.arctan2(at[1], at[0])) if psi0 is None else float(psi0)
    a, b = a - 0.05, a + 0.05
    fa, fb = f(a)[0], f(b)[0]
    for _ in range(30):
        if abs(fb - fa) < 1e-12:
            break
        c = b - fb * (b - a) / (fb - fa)
        a, fa = b, fb
        b, fb = c, f(c)[0]
        if abs(fb) < 1e-7:
            break
    return f(b)[1], tilt_R(b, theta, sc), b


def cup_points(tcp, R, axis_x, cup, z_bottom, n=16, m=6):
    """World points on the held cup's outside: its axis at x = axis_x in the gripper frame, its bottom at z =
    z_bottom (both from the TCP)."""
    a = np.repeat(np.linspace(0, 2 * np.pi, n, endpoint=False), m)
    h = np.tile(np.linspace(0, cup.height, m), n)
    r = cup.radius_at(h)
    loc = np.c_[axis_x + r * np.cos(a), r * np.sin(a), z_bottom + h]
    return np.asarray(tcp) + loc @ R.T


WRIST_FLEX = 3


def _robot(kin, q0, limits):
    """The planning robot: each arm joint within its range less LIMIT_MARGIN_DEG (the model's range, and the real
    one from the servo calibration when known), as plateplan.py; except the wrist flex, whose limit sets the peak tilt:
    with the real range known, it may go to that less the margin, up to the model's own limit (the owner's arm:
    +-94 deg instead of +-91.5; each degree is a degree more tilt)."""
    rb = KinRobot(kin.m, q0)
    if limits is not None:
        m = np.radians(LIMIT_MARGIN_DEG)
        lo, hi = limits
        rb.lo[:N_ARM] = np.maximum(rb.lo[:N_ARM], np.minimum(lo + m, q0[:N_ARM]))
        rb.hi[:N_ARM] = np.minimum(rb.hi[:N_ARM], np.maximum(hi - m, q0[:N_ARM]))
        j = WRIST_FLEX
        rb.lo[j] = max(kin.lo[j], min(lo[j] + m, q0[j]))
        rb.hi[j] = min(kin.hi[j], max(hi[j] - m, q0[j]))
    return rb


def _seeds(az, jaw, extra=()):
    base = [np.r_[-az, a, b, c, 0.0, jaw] for a, b, c in ((-0.3, 0.6, 1.2), (0.0, 0.3, 1.4), (-0.6, 1.0, 1.0),
                                                         (0.2, -0.1, 1.6), (-0.3, 0.6, 0.0), (0.0, 0.3, -0.3))]
    return list(extra) + base


def _ik(rb, p, R, seeds, w=VERT, iters=300):
    best = None
    for s in seeds:
        q, ep, er = rb.ik(np.asarray(p, float), R, np.asarray(s, float), w_rot=w, iters=iters)
        if best is None or ep + 0.02 * er < best[1] + 0.02 * best[2]:
            best = (q, ep, er)
    return best


def line_turn(rb, p1, R1, T, w=VERT):
    """A straight line from where the hand is to p1 while the gripper turns evenly from its present orientation to
    R1 (both ends reachable: the path in between nearly so). Returns the worst IK position error."""
    p0, R0 = rb.fk(rb.q_des)
    v = rot_err(np.asarray(R1, float), R0)
    a = float(np.linalg.norm(v))
    R_fn = (lambda u: R0) if a < 1e-9 else (lambda u: rot(v / a, a * min_jerk(u)) @ R0)
    return track(rb, lambda u: p0 + min_jerk(u) * (np.asarray(p1, float) - p0), R_fn, T, w)


class PourPath:
    """The pour as a function of the phase s (0..1): the tilt theta(s) from the video's profile; the lip moves from
    L0 (above where the cup stood) to L1 (above the target) while the tilt rises to FLOW_START, stays at L1 while
    the cup can pour, and goes back to L0 while it comes upright. Wherever the cup or the hand (wrist, gripper, jaw)
    passes over the target cup, the lip is raised so that they stay OVER_TARGET above its rim. For each s the arm's
    plane is solved, then the IK. Then timed: the video's profile, except that the parts where the cup is carried
    (tilt below FLOW_START) go no faster than V_CARRY on average."""

    def __init__(self, kin, rb, q0, ctx, L1, theta_fn, s_grid=None):
        s_grid = np.linspace(0, 1, N_S) if s_grid is None else s_grid
        self.sc = sc = ctx['sc']
        lip_local, L0 = np.asarray(ctx['lip_local']), np.asarray(ctx['L0'])
        L1 = np.asarray(L1, float)
        ct, Rt, Ht = np.asarray(ctx['ct']), ctx['Rt'], ctx['Ht']
        cup = ctx['cup']
        th = np.array([theta_fn(u) for u in s_grid])
        pour = th >= FLOW_START
        self.s_in = max(s_grid[np.argmax(pour)], 1e-3) if pour.any() else 0.5
        self.s_out = s_grid[len(pour) - 1 - np.argmax(pour[::-1])] if pour.any() else 0.5
        psi = float(np.arctan2(L0[1], L0[0]))
        q = np.asarray(q0, float).copy()
        TCP, PSI, Q = [], [], []
        self.worst_p = self.worst_r = 0.0
        self.raised = 0.0
        for u, t in zip(s_grid, th):
            if u <= self.s_in:
                w = min_jerk(u / self.s_in)
            elif u <= self.s_out:
                w = 1.0
            else:
                w = 1.0 - min_jerk((u - self.s_out) / max(1.0 - self.s_out, 1e-3))
            lip = L0 + w * (L1 - L0)
            raised = 0.0
            for _ in range(4):
                tcp, R, psi = tilt_pose(lip, t, lip_local, sc, psi)
                q, ep, er = rb.ik(tcp, R, q, iters=120)
                B = np.vstack([cup_points(tcp, R, ctx['axis_x'], cup, ctx['z_bottom']), kin.cloud_world(q)])
                over = np.linalg.norm(B[:, :2] - ct, axis=1) < Rt + NEAR_TARGET
                deficit = (Ht + OVER_TARGET - B[over, 2]).max() if over.any() else 0.0
                if deficit <= 1e-4:
                    break
                lip = lip + [0, 0, deficit + 0.001]
                raised += deficit + 0.001
            self.raised = max(self.raised, raised)
            self.worst_p, self.worst_r = max(self.worst_p, ep), max(self.worst_r, er)
            TCP.append(tcp)
            PSI.append(psi)
            Q.append(q.copy())
        self.S, self.TH = np.asarray(s_grid), th
        self.TCP, self.PSI, self.Q = np.array(TCP), np.array(PSI), np.array(Q)
        sk = ctx['sk']
        T_prof = (sk['frame_tilt_end'] - sk['frame_tilt_start']) / sk['fps'] * TIME_SCALE
        step = np.r_[0.0, np.linalg.norm(np.diff(self.TCP, axis=0), axis=1)]
        dt_vid = np.r_[0.0, np.diff(self.S)] * T_prof
        dt = np.where(th < FLOW_START, np.maximum(dt_vid, step / V_CARRY), dt_vid)
        dq = np.r_[0.0, np.abs(np.diff(self.Q[:, :N_ARM], axis=0)).max(1)]
        self.slowed_s = float((np.maximum(dt, dq / W_POUR_MAX) - dt).sum())
        dt = np.maximum(dt, dq / W_POUR_MAX)
        self.cum = np.cumsum(dt)
        self.T_prof = T_prof

    @property
    def ok(self):
        return self.worst_p < 0.004 and self.worst_r < 0.06

    def follow(self, rb, s0, s1, w=POUR_W, ease=(False, False)):
        """Track the path from phase s0 to s1 on rb, timed as planned; ease=(in, out): start from rest / come to
        rest smoothly (the speed ramps up or down over EASE_S, which adds EASE_S / 2). Returns the worst IK position
        error."""
        t0, t1 = np.interp(s0, self.S, self.cum), np.interp(s1, self.S, self.cum)
        T = max(t1 - t0, 0.05)
        r_in, r_out = (min(EASE_S, T / 2) if e else 0.0 for e in ease)
        T_new = T + (r_in + r_out) / 2
        tt = np.linspace(0, T_new, max(2, int(round(T_new / 0.002))))
        rate = np.ones_like(tt)
        if r_in:
            rate = np.minimum(rate, min_jerk(tt / r_in))
        if r_out:
            rate = np.minimum(rate, min_jerk((T_new - tt) / r_out))
        prog = np.r_[0.0, np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(tt))]
        prog *= T / prog[-1]
        s_at = lambda v: float(np.interp(t0 + np.interp(v * T_new, tt, prog), self.cum, self.S))
        p_fn = lambda v: np.array([np.interp(s_at(v), self.S, self.TCP[:, k]) for k in range(3)])
        R_fn = lambda v: tilt_R(np.interp(s_at(v), self.S, self.PSI), np.interp(s_at(v), self.S, self.TH), self.sc)
        return track(rb, p_fn, R_fn, T_new, w)

    def pose_at(self, s):
        return (np.array([np.interp(s, self.S, self.TCP[:, k]) for k in range(3)]),
                tilt_R(np.interp(s, self.S, self.PSI), np.interp(s, self.S, self.TH), self.sc))


def theta_profile(sk, peak):
    """theta(s): the video's tilt profile, 0 at the ends and `peak` (rad) at its top."""
    prof_s, prof = np.array(sk['tilt_profile']['s']), np.array(sk['tilt_profile']['tilt_over_peak'])
    prof = np.clip((prof - prof[0]) / (prof.max() - prof[0]), 0, 1)
    return lambda u: peak * float(np.interp(u, prof_s, prof))


def lip_target(ct, tgt, du=0.0, dv=0.0, lip_out=LIP_OUT, lip_clear=LIP_CLEAR):
    """Where the lip is held: above the target, lip_out of its radius out from its centre (away from the base),
    lip_clear above its rim; plus a correction du along (away from the robot +), dv across (robot's left +)."""
    ct = np.asarray(ct, float)
    u = ct / np.linalg.norm(ct)
    v = np.array([-u[1], u[0]])
    return np.r_[ct + lip_out * tgt.R * u + du * u + dv * v, tgt.height + lip_clear]


# ------------------------------------------------------------------------------------------------ the plan
def plan_pour(kin, jm, q0, cup, c, tgt, ct, sk=None, robot_id='my_follower', limits=None, lip_out=LIP_OUT,
              lip_clear=LIP_CLEAR):
    """cup, tgt: the two CupSpecs; c, ct: their centres (x, y) on the table, as seen. Returns a dict with ok, reason,
    segments (name, 100 Hz joint array), abort (segments for a missed grasp), checks, and what pour.py needs (the
    expected jaw gap, the pause pose, the context for replan_tail). limits: (lo, hi) joint ranges in model radians;
    default: from the LeRobot calibration of robot_id (None: the model's ranges)."""
    sk = load_skill() if sk is None else sk
    q0 = np.asarray(q0, float)
    c, ct = np.asarray(c, float)[:2], np.asarray(ct, float)[:2]
    if limits is None and robot_id:
        limits = real_limits(jm, robot_id)
    out = dict(ok=False, reason=None, cup=c.tolist(), target=ct.tolist(),
               cup_from_base_cm=round(float(np.hypot(*c)) * 100, 1),
               target_from_base_cm=round(float(np.hypot(*ct)) * 100, 1))
    gap_open = cup.diameter + CLEAR + OPEN_EXTRA
    if gap_open > MAX_JAW:
        out['reason'] = (f'the {cup.name} is too wide for the jaws ({cup.diameter * 100:.1f} cm; at most '
                         f'{(MAX_JAW - CLEAR - OPEN_EXTRA) * 100:.1f} cm)')
        return out
    d_cups = float(np.hypot(*(c - ct)))
    if d_cups < cup.R + tgt.R + MIN_CUP_GAP:
        out['reason'] = (f'the cups are {d_cups * 100:.1f} cm apart (centre to centre): too close for the jaws; '
                         + WHERE)
        return out
    if np.hypot(*ct) < 0.12:
        out['reason'] = f'the target cup is only {np.hypot(*ct) * 100:.0f} cm from the base; ' + WHERE
        return out
    out['expected_gap_mm'] = round(cup.diameter * 1000, 1)
    out['gap_open_mm'] = round(gap_open * 1000, 1)
    q_open, q_close = kin.q_for_gap(gap_open), kin.q_for_gap(0.0)
    z_g = max(0.5 * cup.height, PAD_HALF_H + 0.006)              # grasp at mid height (near the centre of mass)
    r_g = float(cup.radius_at(min(z_g + PAD_HALF_H, cup.height)))  # the pads touch the wall at their top
    axis_x = r_g                                                  # once held: the wall against the fixed jaw
    lip_local = lambda sc: np.array([axis_x, sc * cup.R, cup.height - z_g])
    L1 = lip_target(ct, tgt, lip_out=lip_out, lip_clear=lip_clear)
    pk0 = np.pi / 2 + WALL_SLOPE - cup.taper
    out['lip'] = L1.tolist()
    out['lip_from_base_cm'] = round(float(np.hypot(*L1[:2])) * 100, 1)

    az_c = float(np.arctan2(c[1], c[0]))

    def grasp_poses(sc, rb):
        g1, Rg, psi_g = tilt_pose(np.r_[c, z_g], 0.0, [axis_x, 0, 0], sc)
        g0 = g1 - Rg[:, 0] * CLEAR
        pre = g0 + [0, 0, cup.height - z_g + PAD_HALF_H + ABOVE]
        az = float(np.arctan2(Rg[1, 0], Rg[0, 0]))
        q_g0, e0, r0 = _ik(rb, g0, Rg, _seeds(az, q_open))
        q_g1, e1, r1 = _ik(rb, g1, Rg, [q_g0] + _seeds(az, q_open))
        q_pre, e2, r2 = _ik(rb, pre, Rg, [q_g0] + _seeds(az, q_open))
        q_hi, e3, _ = _ik(rb, pre + [0, 0, HIGH], Rg, [q_pre] + _seeds(az, q_open), w=LEAN_W)
        q_back = q_hi.copy()
        q_back[1] = max(q_back[1] - BACK_LIFT, rb.lo[1])
        return dict(g0=g0, g1=g1, pre=pre, hi=pre + [0, 0, HIGH], R_hi=rb.fk(q_hi)[1], Rg=Rg, psi=psi_g, az=az,
                    q_g0=q_g0, q_g1=q_g1, q_pre=q_pre, q_hi=q_hi, q_back=q_back, err=max(e0, e1, e2, e3),
                    rerr=max(r0, r1, r2))

    # ---------- the grasp side and the peak tilt: the first the arm can pour with ----------
    rb0 = _robot(kin, q0, limits)
    best, tried = None, []
    for sc in (1, -1):
        G = grasp_poses(sc, rb0)
        if G['err'] > 0.003 or G['rerr'] > np.radians(4):
            tried.append(dict(side=sc, grasp_err_mm=round(G['err'] * 1000, 1)))
            continue
        ctx = dict(sc=sc, lip_local=lip_local(sc).tolist(), L0=(G['g1'] + G['Rg'] @ lip_local(sc) + [0, 0, LIFT]).tolist(),
                   ct=ct.tolist(), Rt=tgt.R, Ht=tgt.height, cup=cup, axis_x=axis_x, z_bottom=-z_g, sk=sk)
        q_h = G['q_g1'].copy()
        q_h[5] = q_close
        for dk in PEAK_STEPS:
            pk = pk0 - dk
            P = PourPath(kin, rb0, q_h, ctx, L1, theta_profile(sk, pk))
            tried.append(dict(side=sc, peak_deg=round(float(np.degrees(pk)), 1), ik_mm=round(P.worst_p * 1000, 1),
                              ik_deg=round(float(np.degrees(P.worst_r)), 1)))
            cost = (0 if P.ok else 10) + P.worst_p * 100 + P.worst_r
            if best is None or cost < best[0]:
                best = (cost, sc, pk, G, ctx, P)
            if P.ok:
                break
        if best is not None and best[5].ok:
            break
    out['tried'] = tried
    if best is None:
        out['reason'] = (f'unreachable: the gripper cannot reach down to the {cup.name} '
                         f'({np.hypot(*c) * 100:.0f} cm from the base); ' + WHERE)
        return out
    _, sc, pk, G, ctx, P0 = best
    out.update(side=sc, peak_deg=round(float(np.degrees(pk)), 1))
    if not P0.ok:
        out['reason'] = (f'unreachable: the arm cannot tilt the cup to {np.degrees(pk0 - PEAK_STEPS[-1]):.0f} deg with '
                         f'its lip over the target cup (the lip would be {np.hypot(*L1[:2]) * 100:.0f} cm from the base, '
                         f'the target {np.hypot(*ct) * 100:.0f} cm; the arm pours from about 20-23 cm); ' + WHERE)
        out['ik_err_mm'] = round(P0.worst_p * 1000, 1)
        return out
    theta_fn = theta_profile(sk, pk)
    rb = _robot(kin, q0, limits)
    Rg, az = G['Rg'], G['az']

    # ---------- approach: a joint move to above the cup (HIGH over the pre-grasp pose), then straight down ----------
    # the jaws open only once the hand is up: opened low in front of the base, the moving jaw swings out over a cup
    # standing near the rest pose (dev seed 11016)
    rb.move_joints(G['q_back'], max(1.5, float(np.abs(G['q_back'][:N_ARM] - q0[:N_ARM]).max()) / W_JOINT))
    rb.move_joints(G['q_hi'], max(1.0, float(BACK_LIFT) / W_JOINT), jaw=q_open)
    w_ready = line_turn(rb, G['pre'], Rg, max(1.2, HIGH / V_LINE))
    i_desc = len(rb.traj) - 1                                  # above the cup, about to go down
    h_desc = G['pre'][2] - G['g0'][2]
    w_desc = line(rb, G['g0'], Rg, max(1.0, h_desc / V_LINE), VERT)
    rb.cut('approach')

    # ---------- grasp: close while the fixed jaw slides in onto the wall ----------
    j0 = rb.q_des[5]
    g0, g1 = G['g0'], G['g1']
    w_close = track(rb, lambda s: g0 + min_jerk(s) * (g1 - g0), lambda s: Rg, 1.2, VERT,
                    jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- lift ----------
    w_lift = line(rb, g1 + [0, 0, LIFT], Rg, max(1.0, LIFT / V_LINE), VERT)
    rb.cut('lift')

    # ---------- carry, pour, tilt back (the pour path planned from the lifted pose) ----------
    q_lift = rb.q_des.copy()
    P = PourPath(kin, rb, q_lift, ctx, L1, theta_fn)
    w_carry = P.follow(rb, 0.0, P.s_in, ease=(True, True))
    rb.hold(0.3)
    rb.cut('carry')
    q_pause = rb.q_des.copy()
    ctx_out = {k: v for k, v in ctx.items() if k not in ('cup', 'sk')}
    ctx_out.update(peak=float(pk), g0=g0.tolist(), g1=g1.tolist(), pre=G['pre'].tolist(), hi=G['hi'].tolist(),
                   R_hi=G['R_hi'].tolist(), q_back=G['q_back'].tolist(),
                   Rg=Rg.tolist(), az=az, az_c=az_c, c=c.tolist(), q_open=float(q_open), gap_open=gap_open,
                   lip_out=lip_out, lip_clear=lip_clear, q_lift=q_lift.tolist())
    w_tail = _tail(kin, rb, q0, P, ctx_out)
    segs = rb.segments()

    # ---------- if the jaws miss the cup: open, back up, go home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, G['g0'], Rg, 0.6, VERT)
    line(ab, G['pre'], Rg, max(1.0, h_desc / V_LINE), VERT)
    i_abort_up = len(ab.traj) - 1
    w_home_ab = _home(ab, q0, G['hi'], G['R_hi'], G['q_back'])
    ab.cut('abort')

    # ---------- checks ----------
    names = [n for n, _ in segs]
    Q = np.vstack([s[1] for s in segs])
    abort_Q = ab.segments()[0][1]
    free = [('approach', dict(segs)['approach'][:i_desc + 1]), ('return', dict(segs)['return']),
            ('abort', abort_Q[i_abort_up:])]
    checks = check_segments(kin, rb, segs, ctx_out, cup, tgt, ct, q0, free=free, c=c)
    pieces = dict(ready=w_ready, descent=w_desc, close=w_close, lift=w_lift, carry=w_carry, **w_tail,
                  abort_home=w_home_ab)
    checks.update(ik_err_mm={k: round(v * 1000, 1) for k, v in pieces.items()},
                  grasp_ik_mm=round(G['err'] * 1000, 1), plan_ik_mm=round(P.worst_p * 1000, 1),
                  lip_raised_mm=round(P.raised * 1000, 1), duration_s=round(len(Q) * 0.01, 1), segments=names,
                  pour_s=round(float(P.cum[-1]), 1))
    out['checks'] = checks
    out['grasp'] = dict(open_at=g0.tolist(), closed_at=g1.tolist(), azimuth_deg=round(np.degrees(az), 1),
                        height_mm=round(z_g * 1000, 1))
    out['q_pause'] = q_pause.tolist()
    out['ctx'] = ctx_out
    out['tcp_path'] = np.array([rb.fk(q)[0] for q in Q[::5]]).tolist()
    out['segments'] = segs
    out['abort'] = ab.segments()
    out['reason'] = verdict(checks, pieces)
    out['ok'] = out['reason'] is None
    return out


def _home(rb, q0, hi, R_hi, q_back):
    """From the pre-grasp pose above the cup: straight up to `hi`, the gripper turning to R_hi (leaning: straight
    down is out of reach there), the upper arm back (to q_back), then a joint move to the start pose. Returns the IK
    error of the line."""
    w = line_turn(rb, hi, R_hi, max(1.2, HIGH / V_LINE))
    q_b = rb.q_des.copy()
    q_b[1] = q_back[1]
    rb.move_joints(q_b, max(1.0, float(BACK_LIFT) / W_JOINT), jaw=q0[5])
    rb.move_joints(q0, max(2.0, float(np.abs(q0[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
    return w


def _tail(kin, rb, q0, P, ctx):
    """From the pause pose (the end of the carry, P at s_in): pour, tilt back, put back, release, return. Returns the
    worst IK errors per piece."""
    w_pour = P.follow(rb, P.s_in, P.s_out, ease=(True, False))
    rb.cut('pour')
    w_back = P.follow(rb, P.s_out, 1.0, ease=(False, True))
    rb.cut('tilt_back')
    g0, g1, pre, Rg = (np.asarray(ctx[k]) for k in ('g0', 'g1', 'pre', 'Rg'))
    w_down = line(rb, g1 + [0, 0, SET_DOWN], Rg, max(1.0, LIFT / 0.05), VERT)
    rb.hold(0.3)
    rb.cut('put_back')
    # open, the fixed jaw off the wall, then up to where the approach came down from (known to be in reach: further
    # up, close to the base, the wrist cannot point the gripper straight down)
    rb.move_joints(rb.q_des, 0.6, jaw=ctx['q_open'])
    rb.hold(0.2)
    w_off = line(rb, g0 + [0, 0, SET_DOWN], Rg, 0.6, VERT)
    w_up = max(w_off, line(rb, pre, Rg, max(1.0, (pre[2] - g0[2]) / V_LINE), VERT))
    rb.cut('release')
    w_home = _home(rb, np.asarray(q0, float), ctx['hi'], ctx['R_hi'], ctx['q_back'])
    rb.cut('return')
    return dict(pour=w_pour, tilt_back=w_back, put_back=w_down, release=w_up, home=w_home)


HOLDING = ('lift', 'carry', 'shift', 'pour', 'tilt_back', 'put_back')


def check_segments(kin, rb, segs, ctx, cup, tgt, ct, q0, free=(), c=None):
    """Joint speeds; the hand above the table; the held cup above the table; the hand and the held cup above the
    target cup's rim wherever they pass over it; in the parts `free` [(name, joints)], where the hand does not hold
    the cup, the hand above the cup's top wherever it passes over it (centre c)."""
    Q = np.vstack([s[1] for s in segs])
    vel = np.degrees(np.abs(np.diff(Q[:, :N_ARM], axis=0)).max(0) / 0.01)
    low_hand, cup_low, over_target = [], [], []
    for name, Qs in segs:
        for q in Qs[::3]:
            X = kin.cloud_world(q)
            if np.abs(q[:N_ARM] - q0[:N_ARM]).max() > np.radians(10):
                low_hand.append(float(X[:, 2].min()))
            pts = [X]
            if name in HOLDING:
                tcp, R = rb.fk(q)
                C = cup_points(tcp, R, ctx['axis_x'], cup, ctx['z_bottom'])
                if name in ('carry', 'shift', 'pour', 'tilt_back'):
                    cup_low.append(float(C[:, 2].min()))
                pts.append(C)
            B = np.vstack(pts)
            near = np.linalg.norm(B[:, :2] - ct, axis=1) < tgt.R + 0.005
            if near.any():
                over_target.append((name, float(B[near, 2].min() - tgt.height)))
    worst_over = min(over_target, key=lambda x: x[1]) if over_target else None
    over_cup = []
    for name, Qs in free:
        for q in Qs[::2]:
            X = kin.cloud_world(q)
            near = np.linalg.norm(X[:, :2] - np.asarray(c), axis=1) < cup.R + 0.003
            if near.any():
                over_cup.append((name, float(X[near, 2].min() - cup.height)))
    worst_cup = min(over_cup, key=lambda x: x[1]) if over_cup else None
    return dict(over_cup_mm=None if worst_cup is None else round(worst_cup[1] * 1000, 1),
                over_cup_in=None if worst_cup is None else worst_cup[0],max_joint_speed_deg_s=vel.round(0).tolist(),
                min_hand_height_mm=round(min(low_hand) * 1000, 1) if low_hand else None,
                cup_lowest_mm=round(min(cup_low) * 1000, 1) if cup_low else None,
                over_target_mm=None if worst_over is None else round(worst_over[1] * 1000, 1),
                over_target_in=None if worst_over is None else worst_over[0])


def verdict(checks, pieces):
    vel = max(checks['max_joint_speed_deg_s'])
    near = max(pieces['descent'], pieces['close'], pieces['lift'], pieces['put_back'])
    far = max(pieces.get('carry', 0), pieces.get('shift', 0), pieces['pour'], pieces['tilt_back'])
    if vel > 120:
        return f'a joint would move at {vel:.0f} deg/s (an IK jump)'
    soft = max(pieces.get('ready', 0), pieces.get('home', 0), pieces.get('abort_home', 0))
    if near > 0.003 or far > 0.006 or pieces['release'] > 0.004 or soft > 0.01:
        return (f'the arm cannot follow the path closely (IK error '
                f'{max(near, far, pieces["release"], soft) * 1000:.1f} mm); ' + WHERE)
    if checks['min_hand_height_mm'] is not None and checks['min_hand_height_mm'] < 3:
        return f'part of the gripper would come within {checks["min_hand_height_mm"]:.1f} mm of the table'
    if checks['cup_lowest_mm'] is not None and checks['cup_lowest_mm'] < 5:
        return f'the carried cup would come within {checks["cup_lowest_mm"]:.0f} mm of the table'
    if checks.get('over_cup_mm') is not None and checks['over_cup_mm'] < 4:
        return (f'the hand would come {checks["over_cup_mm"]:.0f} mm over the top of the {checks.get("cup_name", "cup")} '
                f'({checks["over_cup_in"]})')
    if checks['over_target_mm'] is not None and checks['over_target_mm'] < 5:
        return (f'the hand or the cup would pass {checks["over_target_mm"]:.0f} mm over the target cup\'s rim '
                f'({checks["over_target_in"]}); move the cups further apart')
    return None


def replan_tail(kin, q_now, plan, cup, tgt, du=0.0, dv=0.0, sk=None, limits=None):
    """From the pause pose: the lip moved du along (away from the robot +) and dv across (robot's left +) from where it
    was planned, then the pour, tilt back, put back, release and return again. For a correction typed in at the
    pause above the target cup."""
    sk = load_skill() if sk is None else sk
    ctx = dict(plan['ctx'])
    ct = np.asarray(ctx['ct'])
    L1 = lip_target(ct, tgt, du, dv, ctx['lip_out'], ctx['lip_clear'])
    q0 = plan['segments'][0][1][0]
    pctx = dict(ctx, cup=cup, sk=sk)
    rb = _robot(kin, np.asarray(q_now, float), limits)
    P = PourPath(kin, rb, np.asarray(ctx['q_lift'], float), pctx, L1, theta_profile(sk, ctx['peak']))
    if not P.ok:
        return dict(ok=False, why=f'the arm cannot pour from there (IK error {P.worst_p * 1000:.0f} mm)')
    p_in, R_in = P.pose_at(P.s_in)
    w_shift = track(rb, (lambda p0: lambda u: p0 + min_jerk(u) * (p_in - p0))(rb.fk(rb.q_des)[0]),
                    lambda u: R_in, 1.0, POUR_W)
    rb.hold(0.3)
    rb.cut('shift')
    w_tail = _tail(kin, rb, q0, P, ctx)
    segs = rb.segments()
    checks = check_segments(kin, rb, segs, ctx, cup, tgt, ct, np.asarray(q0, float),
                            free=[('return', dict(segs)['return'])], c=ctx['c'])
    pieces = dict(descent=0.0, close=0.0, lift=0.0, shift=w_shift, **w_tail)
    why = verdict(checks, pieces)
    return dict(ok=why is None, why=why, worst_mm=round(max(pieces.values()) * 1000, 1), checks=checks,
                lip=L1.tolist(), segments=segs)
