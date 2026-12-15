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
from sim.scene import FIXED_FACE_X, FIXED_PAD, PAD_HALF_H, PAD_Z

from .planner import FLOW, FLOW_CORNER, KinRobot, _path_clear, line, track, unfold
from .rig import N_ARM
from .rimgrasp import LIMIT_MARGIN_DEG, real_limits

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.join(os.path.dirname(HERE), 'skill_pour.json')
CLEAR = 0.010            # fixed jaw this far outside the cup's wall before closing; it slides in as the jaws close.
                         # Was 6 mm (sim/pour.py: calibration error); the cup as the webcam finds it is 1-10 mm off
                         # (home sim, owner's webcam, 2026-12-13), and at 6.7 mm off the fixed jaw came down on the rim
                         # and knocked the cup over (cup_sim seed 14002)
OPEN_EXTRA = 0.020       # jaws open this much wider than the cup + CLEAR
ABOVE = 0.008            # jaws' lower ends this far above the cup's top before the straight descent
LIFT = 0.025             # cup's bottom this far above the table while carried
SET_DOWN = 0.002         # put back with the bottom this far above the table (it drops the rest when let go)
FLOW_START = np.radians(40)    # below this tilt nothing pours
WALL_SLOPE = np.radians(10)    # tilt until the wall slopes this much down towards the lip
PEAK_STEPS = np.radians([0, 2, 4, 6, 8])    # if the arm cannot reach the full peak there, a little less
# rice (plan_pour(rice=True), pour.py --rice): a heap of grains stays in the cup until its wall slopes down towards
# the lip by about the angle of repose (real rice 30-35 deg), so 120-125 deg for a straight cup; the wrist alone stops
# at 94-100 (the wrist flex at its -94 deg stop). So the cup is taken with the gripper leaning back by LEAN_RICE (the
# fingertips towards the base, the wrist flex towards its other stop): the cup sits tilted by that much in the jaws,
# and the same wrist pitch tilts it that much further. Then the peak is held for HOLD_RICE (grains come out as a slug,
# then trickle).
LEAN_RICE = np.radians(15)     # the closed grasp leans up to ~20 deg (wrist flex +88-91 of its +94 stop), open or
                               # lifted less
LEAN_STEPS = np.radians([0, 5, 10, 15])   # ... less where the grasp cannot lean that far
LEAN_ERR = 0.0015         # ... or where the grasp poses (open, closed, lifted) are reached only this far off
PEAK_GOOD_RICE = np.radians(104)   # ... or where the peak stays below this with it (the best kept)
WALL_SLOPE_RICE = np.radians(32)
PEAK_STEPS_RICE = np.radians(np.arange(0, 31, 3))   # tried every other one, then one finer step up
HOLD_RICE = 2.0                # s (at full speed) at the peak
PAD_HALF_W = FIXED_PAD['size'][1]   # the fixed pad's half width (across the gripper, in its plane)
TIME_SCALE = 2.0         # the video's timing, slowed for the small arm (as in sim/pour.py)
V_CARRY = 0.08           # m/s on average while the cup is carried (tilt below FLOW_START)
LIP_OUT = 0.6            # lip over the target this far out from its centre (away from the robot), in its radii,
LIP_OUT_MIN = 0.020      # and at least this far: the beads land ~15-20 mm nearer the base than the lip (home sim: a
                         # 46 mm target cup was missed with the lip 3-7 mm past its centre, hit at 15-22 mm)
LIP_CLEAR = 0.025        # lip this far above the target's rim
OVER_TARGET = 0.010      # the cup and the hand this far above the target's rim wherever they pass over it (planned
                         # on a grid of N_S steps; the check after the plan needs 5 mm on the 100 Hz path)
NEAR_TARGET = 0.015      # ... "over it": within its radius + this
MIN_CUP_GAP = 0.02       # the two cups at least this far apart (rim to rim) on the table
NEAR_GAP = 0.004         # a tapered cup: the moving jaw stops this far outside it until the fixed jaw is on its wall
T_SQUEEZE = 0.8          # ... then closes on it in this long (s), to SQUEEZE_IN inside it (not shut: a gentler squeeze)
SQUEEZE_IN = 0.008       # (closed further, the pads' top edges squeezed it up and out sideways: home sim)
MAX_JAW = 0.09           # widest usable jaw opening
V_LINE = 0.03            # m/s, straight moves near the cup (full speed; the executor scales it)
W_JOINT = 0.8            # rad/s, joint moves
UNFOLD_W = 0.3          # rad/s: the joints on average while unfolding from rest or folding into it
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

    @property
    def grip_z(self):
        """The TCP's height above the cup's bottom where the jaws take it: mid height, the pads clear of the table."""
        return max(0.5 * self.height, PAD_HALF_H + 0.006)

    @property
    def tapered(self):
        return self.R - self.R_foot > 0.001

    @property
    def grip_diameter(self):
        """Its outside width where the pads touch it: at their top edge (a tapered cup is widest there)."""
        return 2 * float(self.radius_at(min(self.grip_z + PAD_HALF_H, self.height)))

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


def gap_for_edge(kin, e):
    """The jaw gap (kin.gap's measure: between the pads' middles) at which the moving pad's nearest edge is e (m) from
    the fixed pad's face: that pad is not parallel to the fixed one, its top edge 3-13 mm further in (more when wide
    open); a tapered cup is touched there first."""
    tab = getattr(kin, '_edge_tab', None)
    if tab is None:
        import mujoco
        d = mujoco.MjData(kin.m)
        gid, sid = kin.m.geom('pad_moving').id, kin.m.site('tcp').id
        C = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * kin.m.geom_size[gid]
        G = np.linspace(0.02, 0.09, 29)
        E = []
        for g in G:
            d.qpos[5] = kin.q_for_gap(g)
            mujoco.mj_kinematics(kin.m, d)
            R, ps = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
            E.append(float((((d.geom_xpos[gid] + C @ d.geom_xmat[gid].reshape(3, 3).T) - ps) @ R)[:, 0].min()))
        tab = kin._edge_tab = (np.array(E), G)
    return float(np.interp(e, *tab))


def lean_M(lean, sc):
    """The held cup's frame in the gripper's when it was taken with the gripper leaning back by `lean` (a turn about
    the jaws' closing axis): gripper-frame coordinates without the lean -> with it."""
    return tilt_R(0.0, -lean, sc).T @ tilt_R(0.0, 0.0, sc)


def lean_off(lean, sc):
    """Where the cup's upright axis crosses the TCP's level (gripper frame, past axis_x) when it is taken leaning: the
    moving jaw's pad is not parallel to the fixed one and meets the cup first with its top edge (PAD_HALF_H above the
    TCP), so the cup ends up with its axis through that edge's middle, ~PAD_HALF_H*tan(lean) off the TCP's. The grasp
    aims it there, which keeps the +-PAD_HALF_W either side of it for the camera's error (taken upright: none)."""
    if not lean:
        return np.zeros(3)
    u = lean_M(lean, sc) @ [0.0, 0.0, 1.0]                        # the cup's axis, a turn about x: u[0] == 0
    return np.array([0.0, -PAD_HALF_H * u[1] / u[2], 0.0])


def cup_points(tcp, R, axis_x, cup, z_bottom, n=16, m=6, lean=0.0, sc=1):
    """World points on the held cup's outside: its axis at x = axis_x in the gripper frame, its bottom at z =
    z_bottom (both from the TCP); lean: taken with the gripper leaning (plan_pour(rice=True)), sc its grasp side."""
    a = np.repeat(np.linspace(0, 2 * np.pi, n, endpoint=False), m)
    h = np.tile(np.linspace(0, cup.height, m), n)
    r = cup.radius_at(h)
    loc = np.c_[axis_x + r * np.cos(a), r * np.sin(a), z_bottom + h]
    if lean:
        loc = loc @ lean_M(lean, sc).T + lean_off(lean, sc)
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
    (tilt below FLOW_START) go no faster than V_CARRY on average. theta is the cup's tilt; with ctx['lean'] (the cup
    taken with the gripper leaning back) the gripper's own tilt is theta - lean."""

    def __init__(self, kin, rb, q0, ctx, L1, theta_fn, s_grid=None):
        if s_grid is None:
            s_grid = np.linspace(0, 1, N_S)
            pl = getattr(theta_fn, 'plateau', None)
            if pl is not None:                                  # a hold at the peak: its two ends only
                a, f = pl
                s_grid = np.where(s_grid <= a / (1 - f), s_grid * (1 - f), s_grid * (1 - f) + f)
                s_grid = np.unique(np.r_[s_grid, a, a + f])
        self.sc = sc = ctx['sc']
        self.lean = lean = float(ctx.get('lean', 0.0))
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
                tcp, R, psi = tilt_pose(lip, t - lean, lip_local, sc, psi)
                q, ep, er = rb.ik(tcp, R, q, iters=120)
                B = np.vstack([cup_points(tcp, R, ctx['axis_x'], cup, ctx['z_bottom'], lean=lean, sc=sc),
                               kin.cloud_world(q)])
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
        self.TG = th - lean                                     # the gripper's tilt
        T_prof = profile_s(ctx['sk']) + getattr(theta_fn, 'hold_s', 0.0)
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
        R_fn = lambda v: tilt_R(np.interp(s_at(v), self.S, self.PSI), np.interp(s_at(v), self.S, self.TG), self.sc)
        return track(rb, p_fn, R_fn, T_new, w)

    def pose_at(self, s):
        return (np.array([np.interp(s, self.S, self.TCP[:, k]) for k in range(3)]),
                tilt_R(np.interp(s, self.S, self.PSI), np.interp(s, self.S, self.TG), self.sc))


def profile_s(sk):
    """How long the video's tilt profile takes here (s, at full speed)."""
    return (sk['frame_tilt_end'] - sk['frame_tilt_start']) / sk['fps'] * TIME_SCALE


def theta_profile(sk, peak, hold_s=0.0):
    """theta(s): the video's tilt profile, 0 at the ends and `peak` (rad) at its top; hold_s: held at the peak this
    much longer (s, at full speed; PourPath adds it to the profile's time)."""
    prof_s, prof = np.array(sk['tilt_profile']['s']), np.array(sk['tilt_profile']['tilt_over_peak'])
    prof = np.clip((prof - prof[0]) / (prof.max() - prof[0]), 0, 1)
    if hold_s <= 0:
        return lambda u: peak * float(np.interp(u, prof_s, prof))
    f = hold_s / (profile_s(sk) + hold_s)                     # the share of the phase spent holding
    a = float(prof_s[int(np.argmax(prof))]) * (1 - f)

    def theta(u):
        v = u / (1 - f) if u <= a else (a / (1 - f) if u <= a + f else (u - f) / (1 - f))
        return peak * float(np.interp(v, prof_s, prof))
    theta.hold_s, theta.plateau = hold_s, (a, f)
    return theta


def lip_target(ct, tgt, du=0.0, dv=0.0, lip_out=LIP_OUT, lip_clear=LIP_CLEAR):
    """Where the lip is held: above the target, lip_out of its radius out from its centre (away from the base; at
    least LIP_OUT_MIN), lip_clear above its rim; plus a correction du along (away from the robot +), dv across (robot's
    left +)."""
    ct = np.asarray(ct, float)
    u = ct / np.linalg.norm(ct)
    v = np.array([-u[1], u[0]])
    return np.r_[ct + max(lip_out * tgt.R, LIP_OUT_MIN) * u + du * u + dv * v, tgt.height + lip_clear]


# ------------------------------------------------------------------------------------------------ the plan
def plan_pour(kin, jm, q0, cup, c, tgt, ct, sk=None, robot_id='my_follower', limits=None, lip_out=LIP_OUT,
              lip_clear=LIP_CLEAR, flow=True, pause=True, rice=False, centre=None):
    """cup, tgt: the two CupSpecs; c, ct: their centres (x, y) on the table, as seen. Returns a dict with ok, reason,
    segments (name, 100 Hz joint array), abort (segments for a missed grasp), checks, and what pour.py needs (the
    expected jaw gap, the pause pose, the context for replan_tail). limits: (lo, hi) joint ranges in model radians;
    default: from the LeRobot calibration of robot_id (None: the model's ranges). flow: the moves run into one
    another except where the arm must be still (closing on the cup and the grip check, the cup set down, letting go);
    False: each from rest to rest, as until 2026-12-13. pause: stop above the target before pouring (pour.py asks
    there); without it the carry runs straight on into the pour. tgt may be the pot (lidplan.PotSpec). rice: the
    steeper pour for grains (LEAN_RICE, WALL_SLOPE_RICE, HOLD_RICE). centre: push the cup out along the radial line
    first (cupplan's centring: where it stands across the jaws is then known to a mm or two, not to the webcam's
    5-10 mm); None: for a tapered cup (the pads hold one only along their top edges: 6 mm off their middle, it slid
    out), not for a straight one (as validated before)."""
    sk = load_skill() if sk is None else sk
    q0 = np.asarray(q0, float)
    c, ct = np.asarray(c, float)[:2], np.asarray(ct, float)[:2]
    fl = FLOW if flow else 0.0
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
    if d_cups < cup.R + getattr(tgt, 'R_out', tgt.R) + MIN_CUP_GAP:          # the pot: to its handles' tips
        out['reason'] = (f'the cups are {d_cups * 100:.1f} cm apart (centre to centre): too close for the jaws; '
                         + WHERE)
        return out
    if np.hypot(*ct) < 0.12:
        out['reason'] = f'the target cup is only {np.hypot(*ct) * 100:.0f} cm from the base; ' + WHERE
        return out
    out['expected_gap_mm'] = round(cup.grip_diameter * 1000, 1)
    out['gap_open_mm'] = round(gap_open * 1000, 1)
    q_open, q_close = kin.q_for_gap(gap_open), kin.q_for_gap(0.0)
    Cp = None
    if cup.tapered if centre is None else centre:
        from .cupplan import _centre_poses                      # (cupplan imports this module)
        az_c0 = float(np.arctan2(c[1], c[0]))
        Cp = _centre_poses(_robot(kin, q0, limits), c, cup, q_open, _seeds(az_c0, q_open)[0])
        if Cp is None:
            out['reason'] = (f'unreachable: the hand cannot push the {cup.name} straight out to centre it '
                             f'({np.hypot(*c) * 100:.0f} cm from the base); ' + WHERE)
            return out
        out['centred_to'] = Cp['c1'].tolist()
        c = np.asarray(Cp['c1'], float)                         # where it stands once pushed: the grasp, put back
    z_g = cup.grip_z                                              # grasp at mid height (near the centre of mass)
    r_g = cup.grip_diameter / 2                                   # the pads touch the wall at their top
    axis_x = r_g                                                  # once held: the wall against the fixed jaw
    lip_local = lambda sc, ln: lean_M(ln, sc) @ np.array([axis_x, sc * cup.R, cup.height - z_g]) + lean_off(ln, sc)
    L1 = lip_target(ct, tgt, lip_out=lip_out, lip_clear=lip_clear)
    wall_slope, peak_steps, hold_s = ((WALL_SLOPE_RICE, PEAK_STEPS_RICE, HOLD_RICE) if rice else
                                      (WALL_SLOPE, PEAK_STEPS, 0.0))
    leans = sorted({max(LEAN_RICE - d, 0.0) for d in LEAN_STEPS} | {0.0}, reverse=True) if rice else [0.0]
    pk0 = np.pi / 2 + wall_slope - cup.taper
    out['lip'] = L1.tolist()
    out['lip_from_base_cm'] = round(float(np.hypot(*L1[:2])) * 100, 1)

    az_c = float(np.arctan2(c[1], c[0]))

    def grasp_poses(sc, rb, lean=0.0):
        # lean: the gripper leans back (fingertips towards the base) about the jaws' closing axis, which stays
        # horizontal: the jaws still close across the arm's plane, the pads tilted in their own plane. Above the cup
        # the wrist cannot lean as far (its flex at the +94 deg stop): the pre-grasp pose leans as far as it can and
        # the hand turns on into the full lean while it goes down. The fingers only swing in their own planes, which
        # are outside the cup's outline (CLEAR and OPEN_EXTRA beyond its wall), so the turn cannot catch its rim.
        g1, Rg, psi_g = tilt_pose(np.r_[c, z_g], -lean, np.r_[axis_x, 0, 0] + lean_off(lean, sc), sc)
        g0 = g1 - Rg[:, 0] * CLEAR
        pre = g0 + [0, 0, cup.height - z_g + PAD_HALF_H * np.cos(lean) + PAD_HALF_W * np.sin(lean) + ABOVE]
        az = float(np.arctan2(Rg[1, 0], Rg[0, 0]))
        q_g0, e0, r0 = _ik(rb, g0, Rg, _seeds(az, q_open))
        q_g1, e1, r1 = _ik(rb, g1, Rg, [q_g0] + _seeds(az, q_open))
        for f in ((1.0, 0.67, 0.33, 0.0) if lean else (1.0,)):
            R_pre = tilt_pose(np.r_[c, z_g], -lean * f, [axis_x, 0, 0], sc)[1]
            q_pre, e2, r2 = _ik(rb, pre, R_pre, [q_g0] + _seeds(az, q_open))
            if e2 < 0.001:
                break
        q_hi, e3, _ = _ik(rb, pre + [0, 0, HIGH], R_pre, [q_pre] + _seeds(az, q_open), w=LEAN_W)
        q_back = q_hi.copy()
        q_back[1] = max(q_back[1] - BACK_LIFT, rb.lo[1])
        e4 = _ik(rb, g1 + [0, 0, LIFT], Rg, [q_g1] + _seeds(az, q_open))[1] if lean else 0.0   # lifted, still leaning
        return dict(g0=g0, g1=g1, pre=pre, hi=pre + [0, 0, HIGH], R_hi=rb.fk(q_hi)[1], Rg=Rg, R_pre=R_pre, psi=psi_g,
                    az=az, q_g0=q_g0, q_g1=q_g1, q_pre=q_pre, q_hi=q_hi, q_back=q_back, err=max(e0, e1, e2, e3),
                    err_low=max(e0, e1, e4), rerr=max(r0, r1, r2))

    # ---------- the grasp side and the peak tilt: the first the arm can pour with ----------
    # (rice: the most lean the grasp and the lift can take, then the highest peak with it; less lean if the peak
    # stays below PEAK_GOOD_RICE with it, keeping the best)
    rb0 = _robot(kin, q0, limits)
    best, tried = None, []
    good = lambda: best is not None and best[5].ok and (not rice or best[2] >= PEAK_GOOD_RICE)
    for sc in (1, -1):
        for ln in leans:
            G = grasp_poses(sc, rb0, ln)
            if not (G['err'] <= 0.003 and G['rerr'] <= np.radians(4) and (ln == 0 or G['err_low'] < LEAN_ERR)):
                tried.append(dict(side=sc, lean_deg=round(float(np.degrees(ln)), 1),
                                  grasp_err_mm=round(max(G['err'], G['err_low'] if ln else 0.0) * 1000, 1)))
                continue
            ll = lip_local(sc, ln)
            ctx = dict(sc=sc, lip_local=ll.tolist(), L0=(G['g1'] + G['Rg'] @ ll + [0, 0, LIFT]).tolist(),
                       ct=ct.tolist(), Rt=tgt.R, Ht=tgt.height, cup=cup, axis_x=axis_x, z_bottom=-z_g, sk=sk,
                       lean=float(ln), hold_s=hold_s)
            q_h = G['q_g1'].copy()
            q_h[5] = q_close

            def try_peak(k):
                nonlocal best
                pk = pk0 - peak_steps[k]
                P = PourPath(kin, rb0, q_h, ctx, L1, theta_profile(sk, pk, hold_s))
                tried.append(dict(side=sc, lean_deg=round(float(np.degrees(ln)), 1),
                                  peak_deg=round(float(np.degrees(pk)), 1), ik_mm=round(P.worst_p * 1000, 1),
                                  ik_deg=round(float(np.degrees(P.worst_r)), 1)))
                cost = (0 if P.ok else 10) + P.worst_p * 100 + P.worst_r - (pk if P.ok else 0)
                if best is None or cost < best[0]:
                    best = (cost, sc, pk, G, ctx, P)
                return P.ok
            if not rice:                                          # the first step down that works
                for k in range(len(peak_steps)):
                    if try_peak(k):
                        break
            else:                                                 # every other step first, then one finer step up
                k_ok = next((k for k in range(0, len(peak_steps), 2) if try_peak(k)), None)
                if k_ok:
                    try_peak(k_ok - 1)
            if good():
                break
        if good() or (best is not None and best[5].ok):
            break
    out['tried'] = tried
    if best is None:
        out['reason'] = (f'unreachable: the gripper cannot reach down to the {cup.name} '
                         f'({np.hypot(*c) * 100:.0f} cm from the base); ' + WHERE)
        return out
    _, sc, pk, G, ctx, P0 = best
    out.update(side=sc, peak_deg=round(float(np.degrees(pk)), 1),
               lean_deg=round(float(np.degrees(ctx['lean'])), 1))
    if not P0.ok:
        out['reason'] = (f'unreachable: the arm cannot tilt the cup to {np.degrees(pk0 - peak_steps[-1]):.0f} deg with '
                         f'its lip over the target cup (the lip would be {np.hypot(*L1[:2]) * 100:.0f} cm from the base, '
                         f'the target {np.hypot(*ct) * 100:.0f} cm; the arm pours from about 20-23 cm); ' + WHERE)
        out['ik_err_mm'] = round(P0.worst_p * 1000, 1)
        return out
    theta_fn = theta_profile(sk, pk, hold_s)
    rb = _robot(kin, q0, limits)
    Rg, az = G['Rg'], G['az']

    # ---------- approach: a joint move to above the cup (HIGH over the pre-grasp pose), then straight down ----------
    # the jaws open only once the hand is up: opened low in front of the base, the moving jaw swings out over a cup
    # standing near the rest pose (dev seed 11016)
    # (first off the arm's own shoulder, if the rest is folded onto it, only as far as the joint move from there
    # keeps clear of the two cups)
    F = G if Cp is None else Cp                                # where the hand first comes down
    keep_out = [(c, cup.R, cup.height), (ct, getattr(tgt, 'R_out', tgt.R), tgt.height)]
    q_free = unfold(rb, q0, ok=lambda q: _path_clear(kin, q, F['q_back'], keep_out))
    if q_free is not None:
        rb.move_joints(q_free, max(0.8, float(np.abs(q_free[:N_ARM] - q0[:N_ARM]).max()) / UNFOLD_W))
        rb.flow(0.3 if flow else 0.0)
    rb.move_joints(F['q_back'], max(1.5, float(np.abs(F['q_back'][:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT))
    rb.flow(fl)
    q_wide = kin.q_for_gap(MAX_JAW)
    rb.move_joints(F['q_hi'], max(1.0, float(BACK_LIFT) / W_JOINT), jaw=q_open if Cp is None else q_wide)
    rb.flow(fl)
    h_desc = G['pre'][2] - G['g0'][2]
    if Cp is None:
        w_ready = line_turn(rb, G['pre'], G['R_pre'], max(1.2, HIGH / V_LINE))
        rb.flow(fl)
        i_desc = len(rb.traj) - 1                              # above the cup, about to go down
        w_desc = _line(rb, G['g0'], Rg, max(1.0, h_desc / V_LINE), ctx['lean'])   # (turning into the lean, if any)
        rb.flow(FLOW_CORNER if flow else 0.0)
        rb.cut('approach')
    else:                # centre (as cupplan.plan_place): down outside the cup on the base's side, the jaws wide open,
        # push it out at its foot, back off, up over it, a quarter turn, down beside it
        from .cupplan import PUSH_BLEND, PUSH_T, V_RISE, W_TURN
        w_ready = line_turn(rb, Cp['pre'], Cp['Rg'], max(1.2, HIGH / V_LINE))
        rb.flow(fl)
        i_desc = len(rb.traj) - 1
        w_desc = line(rb, Cp['g0'], Cp['Rg'], max(1.0, (Cp['pre'][2] - Cp['g0'][2]) / V_LINE), VERT)
        rb.flow(PUSH_BLEND if flow else 0.0)
        rb.cut('approach')
        p1, Rc = Cp['g1'], Cp['Rg']
        w_push = line(rb, p1, Rc, PUSH_T, VERT)
        rb.flow(FLOW_CORNER if flow else 0.0)
        p2 = p1 - np.r_[Cp['u'], 0.0] * Cp['back'] + [0, 0, 0.002]
        w_push = max(w_push, line(rb, p2, Rc, 0.6, VERT))
        rb.flow(0.5 if flow else 0.0)                          # off the wall and up in one
        p3 = p2 + [0, 0, Cp['pre'][2] + 0.010 - p2[2]]
        w_push = max(w_push, track(rb, lambda s: p2 + min_jerk(s) * (p3 - p2), lambda s: Rc,
                                   max(1.0, (p3[2] - p2[2]) / V_RISE), VERT,
                                   jaw_fn=lambda s: q_wide + min_jerk(s) * (q_open - q_wide)))
        rb.flow(PUSH_BLEND if flow else 0.0)
        ang = float(np.linalg.norm(rot_err(G['R_pre'], Rc)))
        w_ready = max(w_ready, line_turn(rb, G['pre'], G['R_pre'], max(1.2, 1.875 * ang / W_TURN)))
        rb.flow(fl)
        w_desc = max(w_desc, _line(rb, G['g0'], Rg, max(1.0, h_desc / V_LINE), ctx['lean']))
        rb.flow(FLOW_CORNER if flow else 0.0)
        rb.cut('centre')
        out['centre'] = dict(lean_deg=Cp['lean_deg'], push_ik_mm=round(w_push * 1000, 1))

    # ---------- grasp: close while the fixed jaw slides in onto the wall ----------
    j0 = rb.q_des[5]
    g0, g1 = G['g0'], G['g1']
    if cup.tapered:      # a tapered cup (light): touched only by the pads' top edges, a moving jaw that reaches it
        # before the fixed one is on its wall pushes it across the table, tips it and squeezes it out sideways
        # (home sim, the owner's cups): the fixed jaw slides in first, then the moving one closes
        j1 = kin.q_for_gap(gap_for_edge(kin, cup.grip_diameter + NEAR_GAP))
        w_close = track(rb, lambda s: g0 + min_jerk(s) * (g1 - g0), lambda s: Rg, 1.2, VERT,
                        jaw_fn=lambda s: j0 + min_jerk(s) * (j1 - j0))
        j2 = kin.q_for_gap(gap_for_edge(kin, cup.grip_diameter - SQUEEZE_IN))
        w_close = max(w_close, track(rb, lambda s: g1, lambda s: Rg, T_SQUEEZE, VERT,
                                     jaw_fn=lambda s: j1 + min_jerk(s) * (j2 - j1)))
    else:
        w_close = track(rb, lambda s: g0 + min_jerk(s) * (g1 - g0), lambda s: Rg, 1.2, VERT,
                        jaw_fn=lambda s: j0 + min_jerk(s) * (q_close - j0))
    rb.hold(0.4)
    rb.cut('grasp')
    q_grasped = rb.q_des.copy()

    # ---------- lift ----------
    w_lift = line(rb, g1 + [0, 0, LIFT], Rg, max(1.0, LIFT / V_LINE), VERT)
    q_lift = rb.q_des.copy()
    rb.flow(fl)
    rb.cut('lift')

    # ---------- carry, pour, tilt back (the pour path planned from the lifted pose) ----------
    P = PourPath(kin, rb, q_lift, ctx, L1, theta_fn)
    stop = pause or not flow
    w_carry = P.follow(rb, 0.0, P.s_in, ease=(True, stop))  # without a stop: on into the pour at the planned speed
    if stop:
        rb.hold(0.3)
    rb.cut('carry')
    q_pause = rb.q_des.copy()
    ctx_out = {k: v for k, v in ctx.items() if k not in ('cup', 'sk')}
    ctx_out.update(peak=float(pk), g0=g0.tolist(), g1=g1.tolist(), pre=G['pre'].tolist(), hi=G['hi'].tolist(),
                   R_hi=G['R_hi'].tolist(), R_pre=G['R_pre'].tolist(), q_back=G['q_back'].tolist(),
                   Rg=Rg.tolist(), az=az, az_c=az_c, c=c.tolist(), q_open=float(q_open), gap_open=gap_open,
                   lip_out=lip_out, lip_clear=lip_clear, q_lift=q_lift.tolist(), flow=bool(flow),
                   q_free=None if q_free is None else q_free.tolist())
    w_tail = _tail(kin, rb, q0, P, ctx_out, from_rest=stop)
    segs = rb.segments()

    # ---------- if the jaws miss the cup: open, back up, go home ----------
    ab = _robot(kin, q_grasped, limits)
    ab.move_joints(q_grasped, 0.6, jaw=q_open)
    line(ab, G['g0'], Rg, 0.6, VERT)
    ab.flow(FLOW_CORNER if flow else 0.0)
    _line(ab, G['pre'], G['R_pre'], max(1.0, h_desc / V_LINE), ctx['lean'])
    i_abort_up = len(ab.traj) - 1
    ab.flow(fl)
    w_home_ab = _home(ab, q0, G['hi'], G['R_hi'], G['q_back'], flow=fl, q_free=q_free)
    ab.cut('abort')

    # ---------- checks ----------
    names = [n for n, _ in segs]
    Q = np.vstack([s[1] for s in segs])
    abort_Q = ab.segments()[0][1]
    free = [('approach', dict(segs)['approach'][:rb.new_index(i_desc) + 1]), ('return', dict(segs)['return']),
            ('abort', abort_Q[ab.new_index(i_abort_up, 'end'):])]
    checks = check_segments(kin, rb, segs, ctx_out, cup, tgt, ct, q0, free=free, c=c)
    pieces = dict(ready=w_ready, descent=w_desc, close=w_close, lift=w_lift, carry=w_carry, **w_tail,
                  abort_home=w_home_ab, **({} if Cp is None else dict(centre=w_push)))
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


def _line(rb, p1, R1, T, lean):
    """The straight move down onto the cup or up from it: the gripper turning on the way where the cup is taken
    leaning (the pre-grasp pose leans less), else as before (planner.line, the orientation held)."""
    return line_turn(rb, p1, R1, T) if lean else line(rb, p1, R1, T, VERT)


def _home(rb, q0, hi, R_hi, q_back, flow=0.0, q_free=None):
    """From the pre-grasp pose above the cup: straight up to `hi`, the gripper turning to R_hi (leaning: straight
    down is out of reach there), the upper arm back (to q_back), then a joint move to the start pose. Returns the IK
    error of the line. flow: these moves run into one another (planner.KinRobot.flow). q_free: the start pose
    unfolded (planner.unfold): the joint move goes there, and the last few degrees into the fold slowly."""
    w = line_turn(rb, hi, R_hi, max(1.2, HIGH / V_LINE))
    q_b = rb.q_des.copy()
    q_b[1] = q_back[1]
    if flow:
        rb.flow(flow)
    rb.move_joints(q_b, max(1.0, float(BACK_LIFT) / W_JOINT), jaw=q0[5])
    if flow:
        rb.flow(flow)
    if q_free is None:
        rb.move_joints(q0, max(2.0, float(np.abs(q0[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
        return w
    q_free = np.asarray(q_free, float)
    rb.move_joints(q_free, max(2.0, float(np.abs(q_free[:N_ARM] - rb.q_des[:N_ARM]).max()) / W_JOINT), jaw=q0[5])
    if flow:
        rb.flow(0.3)
    rb.move_joints(q0, max(0.8, float(np.abs(q0[:N_ARM] - q_free[:N_ARM]).max()) / UNFOLD_W), jaw=q0[5])
    return w


def _tail(kin, rb, q0, P, ctx, from_rest=True):
    """From the pause pose (the end of the carry, P at s_in; from_rest False: the carry still moving there, at the
    planned speed): pour, tilt back, put back, release, return. With ctx['flow'] the moves run into one another
    except where the cup is set down and let go. Returns the worst IK errors per piece."""
    fl = FLOW if ctx.get('flow') else 0.0
    q_free = None if ctx.get('q_free') is None else np.asarray(ctx['q_free'], float)
    w_pour = P.follow(rb, P.s_in, P.s_out, ease=(from_rest, False))
    rb.cut('pour')
    w_back = P.follow(rb, P.s_out, 1.0, ease=(False, True))
    rb.flow(fl)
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
    rb.flow(FLOW_CORNER if fl else 0.0)
    w_up = max(w_off, _line(rb, pre, np.asarray(ctx.get('R_pre', Rg)), max(1.0, (pre[2] - g0[2]) / V_LINE),
                            ctx.get('lean', 0.0)))
    rb.flow(fl)
    rb.cut('release')
    w_home = _home(rb, np.asarray(q0, float), ctx['hi'], ctx['R_hi'], ctx['q_back'], flow=fl, q_free=q_free)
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
                C = cup_points(tcp, R, ctx['axis_x'], cup, ctx['z_bottom'], lean=ctx.get('lean', 0.0), sc=ctx['sc'])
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
    near = max(pieces['descent'], pieces['close'], pieces['lift'], pieces['put_back'], pieces.get('centre', 0))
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
    P = PourPath(kin, rb, np.asarray(ctx['q_lift'], float), pctx, L1,
                 theta_profile(sk, ctx['peak'], ctx.get('hold_s', 0.0)))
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
