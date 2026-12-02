"""Slot assembly, learned from V2D episode 24 (Planter_Stand): two flat boards with half-height slots slide into
each other crosswise, the way a flat-pack plant stand goes together.

Set-up: board A stands upright in a fixture (in the video the human's other hand held it), with its slot open at
the top. Board B stands upright in a holder, its slot open at the bottom. The robot picks B by its top edge, turns
it across A, lines B's slot up above A's slot and lowers it until both slots are fully engaged.

What comes from the video (skill_slot.json): the crossing angle (88.3 deg measured; the stand's geometry makes it
90 deg), how high above its seat B is lined up before it goes down (1.24 board heights), the descent's shape
(height over time) and duration. Lengths are scaled by the board size (the robot's boards are about a third of
the human's); durations are slowed by TIME_SCALE for the small arm.

What the robot measures with the fixed depth camera: each board's top edge (a thin straight line of points), its
direction, centre and height; the slotted board is the one whose top edge has a gap, and the gap's middle is the
slot. Board B's slot is at its centre (the part's design). Only scoring reads the simulator's object state.

Design choices (labelled): 7 mm boards, slot clearance 1 mm per side and a 3 mm 45-degree lead-in at both slot
mouths, as on machined or laser-cut flat-pack parts; B is gripped 2.4 cm off its centre so the fingers stay clear of
A. (With 5 mm boards and 1.5 mm clearance the joint let B twist ~25 deg once released.)

Robot-side steps not in the video: a second look once B hangs above A (B's top edge against A's slot in the same
image, so most of the camera's calibration error cancels); horizontal admittance from the joint encoders while B
goes down; if B is held up on A, back up and search sideways along A.
"""
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .control import min_jerk, topdown_R
from .pick_place import CAM_NOMINAL, HOME, SQUEEZE
from .scene import PAD_HALF_H, add_cameras, base_spec
from .tasks_common import clusters, draw_inset, load_skill, look, principal_axis, start_sim, true_camera

FAILURES = ('perception', 'unreachable', 'grasp_miss', 'dropped', 'jammed', 'twisted', 'not_seated')
METRICS = ('seat_height_mm', 'cross_err_deg', 'b_tilt_deg', 'slot_err_mm')
ROI = (0.04, 0.40, -0.30, 0.22)
CLEAR = 0.001                      # slot width = board thickness + 2 x CLEAR
CHAMFER = 0.003                    # 45-degree lead-in at the slot mouths
GRIP_OFF = 0.024                   # B is gripped this far from its centre (pads and fingers clear of A)
GRIP_BELOW_TOP = 0.008             # TCP this far below B's top edge
PAD_CLEAR = 0.009                  # fixed pad this far from the detected board face before the centring close
BOARD_ZMAX = 0.075                 # boards are at most 4.5 cm tall; depth points above this are not boards
SLOT_MIN_GAP = 0.006               # a gap in a top edge wider than this is a slot (seen: slot 10-13 mm, false 4 mm)
HOLDER_PLAY, HOLDER_H = 0.0015, 0.008
TIME_SCALE = 2.0
V_CARRY = 0.08
TRACK_MAX = 0.006
ADMIT_GAIN, ADMIT_DEADBAND, ADMIT_MAX = 0.1, 0.0005, 0.004     # per control tick, m, m
JAM_Z, JAM_T = 0.005, 0.25         # B held up: gripper this far above its command for this long
RESET_I = True
FAR_PCT = 96                       # B's far end in the second look; only the far half is seen, so its 96th
                                   # percentile matches the 98th of the whole edge used for B's length in the first look
RELEASE_OPEN = 0.010                # open the jaw to B thickness + this before backing off
WOOD = (0.78, 0.6, 0.38, 1)


@dataclass
class SlotScene:
    H: float = 0.042               # board height (upright)
    L: float = 0.072               # board length
    T: float = 0.007               # thickness
    a_xy: tuple = (0.18, -0.06)
    a_yaw: float = 0.3
    b_xy: tuple = (0.15, 0.08)
    b_yaw: float = 1.2
    b_mass: float = 0.012
    friction: float = 0.7
    a_rgba: tuple = WOOD
    b_rgba: tuple = (0.7, 0.52, 0.32, 1)
    cam_pos: tuple = (0.20, -0.30, 0.52)
    cam_target: tuple = (0.19, -0.03, 0.0)


def sample_scene(rng, cal_err=None):
    cp, ct = true_camera(rng, cal_err)
    H = rng.uniform(0.038, 0.045)
    L = H * rng.uniform(1.6, 1.8)                    # the video's boards: 0.229 x 0.133 m (1.72)
    for _ in range(200):
        ra, aa = rng.uniform(0.15, 0.19), np.radians(rng.uniform(-30, 5))
        axy = ra * np.array([np.cos(aa), np.sin(aa)])
        rb_, ab = rng.uniform(0.14, 0.18), aa + rng.choice([-1, 1]) * rng.uniform(0.55, 0.8)
        bxy = rb_ * np.array([np.cos(ab), np.sin(ab)])
        if ROI[0] + 0.05 < bxy[0] < ROI[1] - 0.05 and ROI[2] + 0.05 < bxy[1] < ROI[3] - 0.05 and \
                np.linalg.norm(axy - bxy) > L + 0.015:
            break
    return SlotScene(H=H, L=L, T=0.007, a_xy=tuple(axy), a_yaw=float(rng.uniform(0, np.pi)), b_xy=tuple(bxy),
                     b_yaw=float(rng.uniform(0, np.pi)), b_mass=rng.uniform(0.008, 0.02), friction=rng.uniform(0.5, 0.9),
                     cam_pos=cp, cam_target=ct)


# ---------------------------------------------------------------- the parts
def qy(b):
    return [np.cos(b / 2), 0, np.sin(b / 2), 0]


def qz(b):
    return [np.cos(b / 2), 0, 0, np.sin(b / 2)]


def add_slotted_board(body, name, s, slot_at_top, rgba, contact=True):
    """Board in its own frame: x along the length, y across the thickness, z up from the bottom edge. A slot of
    width T + 2 CLEAR and depth H/2 at the centre, open at the top (board A) or at the bottom (board B), with 45 deg
    lead-ins at its mouth."""
    H, L, T = s.H, s.L, s.T
    W, ch = T + 2 * CLEAR, CHAMFER
    kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=list(rgba), group=1, condim=4,
              friction=[s.friction, 0.005, 0.0001],
              solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])     # stiff: 5 mm boards must not interpenetrate
    if not contact:
        kw.update(contype=0, conaffinity=0)
    z_solid = (H / 2, H) if not slot_at_top else (0.0, H / 2)        # the uncut half
    z_cut = (0.0, H / 2) if not slot_at_top else (H / 2, H)          # the half with the slot
    z_mouth = 0.0 if not slot_at_top else H
    body.add_geom(name=f'{name}_solid', size=[L / 2, T / 2, (z_solid[1] - z_solid[0]) / 2],
                  pos=[0, 0, sum(z_solid) / 2], **kw)
    sgn_z = 1 if slot_at_top else -1                                  # the mouth is at the top (+) or bottom (-)
    for side in (-1, 1):
        x0, x1 = W / 2, L / 2                                          # this side's cut half, |x| range
        # the part away from the mouth band, full width up to the slot edge
        za, zb = (z_cut[0], z_cut[1] - ch) if slot_at_top else (z_cut[0] + ch, z_cut[1])
        body.add_geom(name=f'{name}_cut{side}a', size=[(x1 - x0) / 2, T / 2, (zb - za) / 2],
                      pos=[side * (x0 + x1) / 2, 0, (za + zb) / 2], **kw)
        # the mouth band, set back by the chamfer
        za, zb = (z_cut[1] - ch, z_cut[1]) if slot_at_top else (z_cut[0], z_cut[0] + ch)
        body.add_geom(name=f'{name}_cut{side}b', size=[(x1 - x0 - ch) / 2, T / 2, (zb - za) / 2],
                      pos=[side * (x0 + ch + x1) / 2, 0, (za + zb) / 2], **kw)
        # the 45-degree lead-in: a thin box whose outer face runs from the slot edge to the set-back corner
        p1 = np.array([side * x0, z_mouth - sgn_z * ch])
        p2 = np.array([side * (x0 + ch), z_mouth])
        dvec = (p2 - p1) / np.linalg.norm(p2 - p1)
        nvec = np.array([dvec[1], -dvec[0]]) * side * sgn_z           # into the material
        tb = 0.0015
        c = (p1 + p2) / 2 + nvec * tb / 2
        beta = -np.arctan2(dvec[1], dvec[0])                           # rotation about y taking x to dvec (in xz)
        body.add_geom(name=f'{name}_lead{side}', size=[np.linalg.norm(p2 - p1) / 2, T / 2, tb / 2],
                      pos=[c[0], 0, c[1]], quat=qy(beta), **kw)


def build(s: SlotScene):
    spec = base_spec(center=(0.17, 0.0, 0.04))
    wb = spec.worldbody
    a = wb.add_body(name='board_a', pos=[s.a_xy[0], s.a_xy[1], 0], quat=qz(s.a_yaw))
    add_slotted_board(a, 'a', s, slot_at_top=True, rgba=s.a_rgba)
    for side in (-1, 1):                                               # the fixture: blocks at A's ends, both faces
        for face in (-1, 1):
            a.add_geom(name=f'a_fix{side}{face}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.003, 0.0075],
                       pos=[side * (s.L / 2 - 0.008), face * (s.T / 2 + 0.003), 0.0075], rgba=[0.3, 0.3, 0.32, 1],
                       group=1)
    b = wb.add_body(name='board_b', pos=[s.b_xy[0], s.b_xy[1], 0.0002], quat=qz(s.b_yaw))
    b.add_freejoint(name='board_b')
    b.explicitinertial = True
    b.ipos = [0, 0, s.H * 0.55]
    b.mass = s.b_mass
    b.inertia = [s.b_mass * (s.T ** 2 + s.H ** 2) / 12, s.b_mass * (s.L ** 2 + s.H ** 2) / 12,
                 s.b_mass * (s.L ** 2 + s.T ** 2) / 12]
    add_slotted_board(b, 'b', s, slot_at_top=False, rgba=s.b_rgba)
    h = wb.add_body(name='holder', pos=[s.b_xy[0], s.b_xy[1], 0], quat=qz(s.b_yaw))
    for face in (-1, 1):                                               # two rails along B's faces
        h.add_geom(name=f'holder{face}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[s.L / 2 + 0.004, 0.002, HOLDER_H / 2],
                   pos=[0, face * (s.T / 2 + HOLDER_PLAY + 0.002), HOLDER_H / 2], rgba=[0.3, 0.3, 0.32, 1], group=1)
    add_cameras(spec, s.cam_pos, s.cam_target, 55.0, view_pos=(0.46, -0.46, 0.30), view_target=(0.16, 0.0, 0.03))
    return spec.compile()


# ---------------------------------------------------------------- perception (depth only)
def detect_boards(P):
    """Boards seen from the camera: a thin straight top edge. Returns [dict(axis, normal, center, top, length,
    slot)], slot = the middle of a gap in the top edge (None if there is none)."""
    out = []
    P = P[P[:, 2] < BOARD_ZMAX]                  # drop the arm above the boards so a board next to it stays apart
    for cl in clusters(P, cell=0.003, min_pts=60):
        top = float(np.percentile(cl[:, 2], 98))
        if not 0.025 < top < 0.07:
            continue
        band = cl[cl[:, 2] > top - 0.0025]
        if len(band) < 30:
            continue
        a, c, (u0, u1), (v0, v1) = principal_axis(band[:, :2])
        if not 0.04 < u1 - u0 < 0.12 or v1 - v0 > 0.012:
            continue
        n = np.array([-a[1], a[0]])
        v = (band[:, :2] - c) @ n
        c = c + n * (np.percentile(v, 5) + np.percentile(v, 95)) / 2     # the edge's mid-line (not the seen face)
        u = np.sort((band[:, :2] - c) @ a)
        mid = (u0 + u1) / 2
        gaps = np.diff(u)
        k = int(np.argmax(gaps))
        slot = None
        if gaps[k] > 0.004 and abs((u[k] + u[k + 1]) / 2 - mid) < 0.015:
            slot = c + a * (u[k] + u[k + 1]) / 2
        out.append(dict(axis=a, normal=n, center=c + a * mid, top=top, length=float(u1 - u0), slot=slot,
                        gap=float(gaps[k]), n=len(cl)))
    return out


# ---------------------------------------------------------------- motion helpers
def seed_for(p):
    q = HOME.copy()
    q[:4] = [-np.arctan2(p[1], p[0]), -0.3, 0.6, 1.2]
    return q


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def visible_fraction(rb, dvis, q, pts):
    """Fraction of the points the fixed camera would see past the robot's own body at joint vector q (rays against
    the arm's visual meshes only, geom group 2: the robot's model, no object state)."""
    dvis.qpos[:6] = q
    mujoco.mj_kinematics(rb.m, dvis)
    cam = np.asarray(CAM_NOMINAL['pos'], float)
    gid = np.array([-1], dtype=np.int32)
    seen = 0
    for p in pts:
        v = p - cam
        dist = np.linalg.norm(v)
        hit = mujoco.mj_ray(rb.m, dvis, cam, v / dist, np.array([0, 0, 1, 0, 0, 0], np.uint8), 0, -1, gid)
        seen += not (0 <= hit < dist - 0.002)
    return seen / len(pts)


def plan_options(rb, A, B, H, T, h_al, L):
    """Grasp options (grip side along B, closing direction) x insertion options (B's axis = +-A's normal). For each,
    the key TCP poses; returns them reachable first, then preferring a clear view of B's free half at the second
    look, a small wrist-roll change and a small roll at the grasp."""
    opts = []
    dvis = mujoco.MjData(rb.m)
    zg = B['top'] - GRIP_BELOW_TOP                                  # TCP height at the grasp
    zb = zg - (B['top'] - H)                                        # TCP height above B's bottom edge
    for sg in (1, -1):
        for sc in (1, -1):
            cv = sc * B['normal']
            az = np.arctan2(cv[1], cv[0])
            grip_pt = B['center'] + sg * GRIP_OFF * B['axis']
            g = np.r_[grip_pt - cv * (T / 2 + PAD_CLEAR), zg]
            g_c = np.r_[grip_pt - cv * T / 2, zg]                    # after the centring close
            # B's centre relative to the TCP (xy), in the gripper's own frame (x = closing axis, y = z cross x)
            R0 = topdown_R(az)
            rel = R0[:2, :2].T @ (B['center'] - g_c[:2])
            for si in (1, -1):
                ax_new = si * A['normal']                           # B's length axis once inserted
                dpsi = wrap(np.arctan2(ax_new[1], ax_new[0]) - np.arctan2(B['axis'][1], B['axis'][0]))
                az2 = az + dpsi
                R2 = topdown_R(az2)
                tcp_xy = A['slot'] - R2[:2, :2] @ rel
                seat = np.r_[tcp_xy, zb - 0.001]
                align = np.r_[tcp_xy, zb + h_al]
                lift = g_c + [0, 0, h_al + 0.004]
                pre = g + [0, 0, GRIP_BELOW_TOP + PAD_HALF_H + 0.008]   # pads 8 mm above B's top edge
                pts = [(g, R0), (pre, R0), (lift, R0), (align, R2), (seat, R2),
                       (seat + [0, 0, 0.03], R2)]
                q, ok, qs = seed_for(g), True, []
                for p, R in pts:
                    q, ep, er = rb.ik(p, R, q)
                    ok &= ep < 0.003 and er < 0.05
                    qs.append(q.copy())
                # the half of B away from the hand, at the second look (top edge)
                grip_al = tcp_xy + R2[:2, 0] * T / 2
                side = -np.sign((grip_al - A['slot']) @ ax_new)
                vis_pts = [np.r_[A['slot'] + ax_new * side * w, align[2] + GRIP_BELOW_TOP]
                           for w in np.linspace(0.006, L / 2 - 0.004, 6)]
                vis = visible_fraction(rb, dvis, qs[3], vis_pts)
                cost = (0 if ok else 10) + 3 * (1 - vis) + abs(dpsi) + 0.3 * abs(qs[0][4])
                opts.append(dict(ok=ok, cost=cost, vis=vis, sg=sg, sc=sc, si=si, az=az, az2=az2, g=g, g_c=g_c, rel=rel,
                                 seat=seat, align=align, lift=lift, qs=qs, zb=zb, dpsi=dpsi))
    return sorted(opts, key=lambda o: o['cost'])


def descend(rb, xy, z_from, z_to, T, R, h_fn, admittance):
    """Lower the TCP from z_from to z_to over T s (height = z_to + (z_from - z_to) h_fn(u)), with horizontal
    admittance. Returns (seated, last commanded position, admittance offset, worst tracking error)."""
    worst, off, held_up = 0.0, np.zeros(2), 0
    n = max(1, int(round(T / rb.ctrl_dt)))
    q = rb.q_des.copy()
    p = np.r_[xy, z_from]
    for i in range(1, n + 1):
        p = np.r_[xy + off, z_to + (z_from - z_to) * h_fn(i / n)]
        q, ep, er = rb.ik(p, R, q)
        rb.tick(q[:5].copy(), rb.q_des[5])
        e = rb.fk(rb.d.qpos[:6].copy())[0] - rb.fk(rb.q_des)[0]
        worst = max(worst, float(np.linalg.norm(e)))
        e_xy = e[:2]
        if admittance and np.linalg.norm(e_xy) > ADMIT_DEADBAND:
            off = off + ADMIT_GAIN * e_xy * (1 - ADMIT_DEADBAND / np.linalg.norm(e_xy))
            if np.linalg.norm(off) > ADMIT_MAX:
                off = off * ADMIT_MAX / np.linalg.norm(off)
        held_up = held_up + 1 if e[2] > JAM_Z else 0
        if held_up * rb.ctrl_dt > JAM_T and p[2] > z_to + 0.003:
            return False, p + np.r_[0, 0, e[2]], off, worst                 # resting on A at the measured height
    return True, p, off, worst


# ---------------------------------------------------------------- the trial
def run_slot_trial(seed, recorder=None, s=None, cal_err=None, skill=None, max_retries=2, admittance=True,
                   second_look=True, soft_release=True):
    rng = np.random.default_rng(seed)
    sk = (skill or load_skill('slot'))['main']
    s = s or sample_scene(rng, cal_err)
    m = build(s)
    d, rb, cam = start_sim(m, recorder)
    bid, aid = m.body('board_b').id, m.body('board_a').id
    truth = lambda b: (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy())       # scoring only
    log = dict(seed=seed, scene=asdict(s), events=[])
    result = dict(success=False, failure=None)
    rb.hold(0.3, jaw=HOME[5])

    def done(failure):
        result['failure'] = failure
        return finish(rb, d, truth, aid, bid, s, log, result, recorder)

    for attempt in range(max_retries + 1):
        # 1. see both boards: A has the slot in its top edge
        rgb, P = look(cam, d, rng, ROI)
        boards = detect_boards(P)
        # A: the board with the widest gap in its top edge (B's plain edge can show a small false gap where few
        # depth points fall on it); B: the largest of the other boards
        As = sorted([b for b in boards if b['slot'] is not None and b['gap'] > SLOT_MIN_GAP], key=lambda b: -b['gap'])
        Bs = [b for b in boards if not As or b is not As[0]]
        if not As or not Bs:
            draw_inset(recorder, cam, rgb, texts=['boards not found'])
            return done('perception')
        A = As[0]
        B = max(Bs, key=lambda b: b['n'])
        H = 0.5 * (A['top'] + B['top'])                              # board height (both stand on the table)
        k = H / sk['board_width_m']                                   # robot / video size ratio
        h_al = sk['align_height_over_board_width'] * H               # B's bottom this far above its seat
        pa, Ra = truth(aid)
        pb, Rb = truth(bid)
        log['events'].append(dict(
            t=rb.t, ev='detect', attempt=attempt, a_slot=np.round(A['slot'], 4).tolist(), b_center=np.round(B['center'], 4).tolist(),
            H=round(H, 4), size_ratio=round(k, 3), slot_gap_mm=round(A['gap'] * 1000, 1),
            err_slot_mm=round(float(np.linalg.norm(A['slot'] - pa[:2]) * 1000), 1),
            err_b_mm=round(float(np.linalg.norm(B['center'] - pb[:2]) * 1000), 1),
            err_a_angle_deg=round(float(np.degrees(np.arccos(min(1, abs(A['axis'] @ Ra[:2, 0]))))), 1)))
        draw_inset(recorder, cam, rgb,
                   polys=[(np.c_[np.vstack([A['center'] - A['axis'] * A['length'] / 2, A['center'] + A['axis'] * A['length'] / 2]),
                                 [A['top']] * 2], (255, 200, 0), False),
                          (np.c_[np.vstack([B['center'] - B['axis'] * B['length'] / 2, B['center'] + B['axis'] * B['length'] / 2]),
                                 [B['top']] * 2], (0, 255, 0), False),
                          (np.c_[np.vstack([A['slot'] - A['normal'] * 0.012, A['slot'] + A['normal'] * 0.012]), [A['top']] * 2],
                           (0, 0, 255), False)],
                   texts=['board A: slot found in its top edge', 'board B: to be inserted'])

        # 2. plan: grasp side, closing direction, insertion direction
        opts = plan_options(rb, A, B, H, s.T, h_al, B['length'])
        o = opts[0]
        log['events'].append(dict(t=rb.t, ev='plan', ok=o['ok'], n_ok=sum(x['ok'] for x in opts), view=round(o['vis'], 2),
                                  dpsi_deg=round(float(np.degrees(o['dpsi'])), 1), h_align=round(h_al, 4)))
        if not o['ok']:
            return done('unreachable')

        # 3. grasp B by its top edge (centring close), lift 1.5 cm, check jaw and encoders
        R0 = topdown_R(o['az'])
        gap_open = s.T + PAD_CLEAR + 0.008
        rb.move_joints(o['qs'][1], 1.6, jaw=rb.q_for_gap(gap_open))
        rb.move_line(o['g'], R0, 1.0)
        jc = rb.q_for_gap(s.T - SQUEEZE)
        j0 = rb.q_des[5]
        g0, g1 = o['g'], o['g_c']
        rb.follow(lambda u: g0 + min_jerk(u) * (g1 - g0), lambda u: R0, 0.5, jaw_fn=lambda u: j0 + min_jerk(u) * (jc - j0))
        rb.hold(0.3)
        rb.move_line(g1 + [0, 0, 0.015], R0, 0.6)
        rb.hold(0.2)
        gap = rb.gap_now()
        track = float(np.linalg.norm(rb.fk(rb.d.qpos[:6].copy())[0] - rb.fk(rb.q_des)[0]))
        log['events'].append(dict(t=rb.t, ev='grasp', attempt=attempt, gap=round(gap, 4),
                                  track_err_mm=round(track * 1000, 1)))
        if gap > s.T - SQUEEZE + 0.0015 and track < TRACK_MAX:
            break
        if gap > s.T - SQUEEZE + 0.0015:
            rb.move_line(g1 + [0, 0, 0.001], R0, 0.5)
        rb.move_joints(rb.q_des, 0.3, jaw=rb.q_for_gap(gap_open))
        rb.move_line(rb.fk(rb.q_des)[0] + [0, 0, 0.03], R0, 0.6, w_rot=0.08)
        rb.move_joints(HOME, 1.5, jaw=HOME[5])
        rb.hold(0.4)
        if attempt == max_retries:
            return done('grasp_miss')
    result['attempts'] = attempt + 1

    # 4. lift clear, carry across while turning B (wrist roll) to cross A, line up above A's slot
    rb.move_line(o['lift'], R0, max(0.8, h_al / 0.05))
    p0 = o['lift']
    p1 = o['align']
    T_carry = max(1.5, np.linalg.norm(p1 - p0) / V_CARRY)
    rb.follow(lambda u: p0 + min_jerk(u) * (p1 - p0), lambda u: topdown_R(o['az'] + min_jerk(u) * o['dpsi']), T_carry)
    R2 = topdown_R(o['az2'])
    rb.hold(0.3)
    I_free = rb.I.copy()                         # integral term holding B in free air (gravity only), for the release
    # 5. look again with B held above A: B's top edge and A's slot (first look) are measured by the same camera,
    # so the camera's calibration error mostly cancels in their difference (as when a person looks before pushing
    # the parts together). Shift B by the measured offset along A's length.
    p_now, _ = rb.fk(rb.q_des)
    b_top = p_now[2] + GRIP_BELOW_TOP
    grip_xy = p_now[:2] + R2[:2, 0] * s.T / 2
    rgb, P = look(cam, d, rng, ROI)
    uA = (P[:, :2] - A['slot']) @ A['axis']
    wA = (P[:, :2] - A['slot']) @ A['normal']
    w_grip = (grip_xy - A['slot']) @ A['normal']
    E = P[(wA * np.sign(w_grip) < -0.003) & (np.abs(wA) < 0.6 * s.L) & (np.abs(uA) < 0.012)
          & (P[:, 2] > A['top'] + 0.006) & (P[:, 2] < b_top + 0.006)]       # B's half away from the hand, above A
    shift, shift_n = 0.0, 0.0
    f = -np.sign(w_grip) * A['normal']                                 # along B, away from the hand
    if len(E) > 20:
        E = E[E[:, 2] > np.percentile(E[:, 2], 97) - 0.003]              # its top edge
        u = (E[:, :2] - A['slot']) @ A['axis']
        shift = float((np.percentile(u, 5) + np.percentile(u, 95)) / 2)
        # along B: its free end should be half its (first-look) length from the slot; turning B by dpsi breaks
        # the cancellation of the camera error in this direction, so measure it
        shift_n = float(np.percentile((E[:, :2] - A['slot']) @ f, FAR_PCT) - B['length'] / 2)
        if abs(shift) > 0.009 or abs(shift_n) > 0.012 or len(E) < 10:   # implausible: keep the plan
            shift, shift_n = 0.0, 0.0
    pb_, _ = truth(bid)
    log['events'].append(dict(t=rb.t, ev='aligned', n_edge_pts=int(len(E)), shift_mm=round(shift * 1000, 2),
                              true_off_before_mm=round(float((pb_[:2] - truth(aid)[0][:2]) @ A['axis'] * 1000), 2),
                              shift_n_mm=round(shift_n * 1000, 2),
                              true_off_n_before_mm=round(float((pb_[:2] - truth(aid)[0][:2]) @ f * 1000), 2),
                              track_err_mm=round(float(np.linalg.norm(rb.fk(rb.d.qpos[:6].copy())[0] - rb.fk(rb.q_des)[0]) * 1000), 1)))
    if (shift or shift_n) and second_look:
        corr = np.r_[A['axis'] * shift + f * shift_n, 0]
        o['align'] = o['align'] - corr
        o['seat'] = o['seat'] - corr
        rb.move_line(o['align'], R2, 0.6)
        rb.hold(0.2)
    draw_inset(recorder, cam, rgb, polys=[(np.c_[E[:, :2], E[:, 2]][::3], (0, 255, 0), False)] if len(E) > 2 else [],
               texts=[f'B vs slot: {1000 * shift:+.1f} mm along A'])

    # 6. the descent: the video's height-over-time shape and duration
    prof_s = np.array(sk['descent_profile']['s'])
    prof_h = np.array(sk['descent_profile']['h_over_h0'])
    prof_h = (prof_h - prof_h[-1]) / (prof_h[0] - prof_h[-1])           # 1 at the start, 0 when seated
    T_desc = sk['descent_s'] * TIME_SCALE
    za, zs = o['align'][2], o['seat'][2]
    xy = o['seat'][:2]
    # admittance in the horizontal plane (joint encoders): when a lead-in pushes B sideways, the arm is deflected a
    # little; the command follows that deflection, so B slides into the slot instead of the servo fighting it.
    # If B is held up anyway (encoders: the gripper stays > 5 mm above its command for 0.25 s), it is resting on
    # A: back up 6 mm and search sideways along A (+-2.5 mm, then +-5 mm) before going down again.
    seated, p_end, off, worst = descend(rb, xy, za, zs, T_desc, R2, lambda u: np.interp(u, prof_s, prof_h), admittance)
    search = []
    for dx in (0.0025, -0.0025, 0.005, -0.005):
        if seated:
            break
        z_jam = p_end[2]
        base = p_end[:2]
        rb.move_line(np.r_[base, z_jam + 0.006], R2, 0.4)
        xy_try = xy + off + A['axis'] * dx
        rb.move_line(np.r_[xy_try, z_jam + 0.006], R2, 0.4)
        seated, p_end, off2, w2 = descend(rb, xy_try, z_jam + 0.006, zs, 1.5, R2, lambda u: 1 - min_jerk(u), admittance)
        off, worst = (xy_try - xy) + off2, max(worst, w2)
        search.append(dict(dx_mm=dx * 1000, seated=bool(seated), z_jam_mm=round(z_jam * 1000, 1)))
    rb.hold(0.3)
    log['events'].append(dict(t=rb.t, ev='descended', T=round(T_desc, 2), worst_track_mm=round(worst * 1000, 1),
                              admit_offset_mm=np.round(off * 1000, 2).tolist(), jam_free=not search, search=search))

    # 7. release. First let the arm go where the parts have pushed it (command = encoder reading), so it stops
    # pressing sideways - otherwise the fixed pad shoves B round in the slots' play as the jaw lets go. Then open a
    # little, move the fixed pad off B's face, lift straight up (wrist held), go home.
    if soft_release:
        # one-off relax: command the measured horizontal position at the commanded height (following the encoders
        # every tick, as a first version did, let the arm sag 6 mm under gravity and drag B round by ~13 deg)
        p_cmd, _ = rb.fk(rb.q_des)
        p_meas, _ = rb.fk(rb.d.qpos[:6].copy())
        q_rel, _, _ = rb.ik(np.r_[p_meas[:2], p_cmd[2]], R2, rb.q_des)
        if RESET_I:
            # the integral term has wound up against the parts during the descent; keep that force and the fixed
            # pad still pushes B round in the slots' play when the jaw lets go. Restore the free-air value.
            rb.I = I_free.copy()
        rb.move_joints(q_rel[:5], 0.3)
        rb.move_joints(rb.q_des, 0.5, jaw=rb.q_for_gap(s.T + RELEASE_OPEN))
    else:
        rb.move_joints(rb.q_des, 0.4, jaw=rb.q_for_gap(s.T + RELEASE_OPEN))
    rb.hold(0.2)
    p, _ = rb.fk(rb.q_des)
    rb.move_line(p - np.r_[R2[:2, 0] * 0.002, 0], R2, 0.3)
    rb.move_line(p - np.r_[R2[:2, 0] * 0.002, 0] + [0, 0, 0.035], R2, 1.4)
    rb.move_joints(HOME, 1.6, jaw=HOME[5])
    rb.hold(0.8)
    return done(None)


def finish(rb, d, truth, aid, bid, s, log, result, recorder):
    """Scoring: B's height above the table, its tilt, the crossing angle with A and B's offset from A's slot."""
    pa, Ra = truth(aid)
    pb, Rb = truth(bid)
    corners = np.array([[x, y, 0] for x in (-s.L / 2, s.L / 2) for y in (-s.T / 2, s.T / 2)])
    low = float((pb + corners @ Rb.T)[:, 2].mean())
    tilt = float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))))
    cross = float(np.degrees(np.arccos(np.clip(abs(Ra[:2, 0] @ Rb[:2, 0]) / max(1e-9, np.linalg.norm(Rb[:2, 0])), 0, 1))))
    off = pb[:2] - pa[:2]
    slot_err = float(max(abs(off @ Ra[:2, 0]), abs(off @ Ra[:2, 1])))
    result.update(seat_height_mm=round(low * 1000, 1), b_tilt_deg=round(tilt, 1), cross_err_deg=round(90 - cross, 1),
                  slot_err_mm=round(slot_err * 1000, 1), sim_time_s=round(rb.t, 2))
    if result['failure'] is None:
        engaged = slot_err < 0.006 and abs(90 - cross) < 20
        if low < 0.0025 and tilt < 5 and engaged and abs(90 - cross) < 5:
            result['success'] = True
        elif low < 0.0025 and tilt < 5 and engaged:
            result['failure'] = 'twisted'                 # seated, but turned in the slots' play
        elif not engaged and low < 0.01:
            result['failure'] = 'dropped'
        elif engaged and low >= 0.0025:
            result['failure'] = 'jammed'
        else:
            result['failure'] = 'not_seated'
    result['log'] = log
    if recorder:
        recorder.end(result)
    return result
