import numpy as np
import math
from actions import *

def run(r, sk, max_retries=2):
    THICK = 0.007          # board thickness (m)
    CLEAR = 0.004          # grasp clearance (m)

    for attempt in range(max_retries + 1):
        try:
            r.home()
            r.hold(0.2)
            rgb, P = r.look()
            r.log('look', n_pts=int(len(P)), attempt=attempt)

            # ---------------- perception: find the two boards ----------------
            clist = clusters(P, cell=0.004, min_pts=60)
            cands = []
            for cl in clist:
                xy = cl[:, :2]
                if xy.shape[0] < 60:
                    continue
                c = xy.mean(axis=0)
                d = float(np.linalg.norm(c))
                axis, _, (ulo, uhi), _ = principal_axis(xy)
                zlo, zhi = float(cl[:, 2].min()), float(cl[:, 2].max())
                cands.append(dict(c=c, d=d, az=math.atan2(c[1], c[0]),
                                  axis=axis, length=uhi - ulo,
                                  zlo=zlo, zhi=zhi, h=zhi - zlo))

            # Board A: dist 15-19 cm, position azimuth -30 deg .. +5 deg
            A = None
            for b in cands:
                if 0.145 <= b['d'] <= 0.195 and -math.pi / 6 - 0.04 <= b['az'] <= math.pi / 36 + 0.04:
                    if A is None or b['length'] > A['length']:
                        A = b
            if A is None:
                r.log('no_board_A')
                return 'perception'

            # Board B: the other board, dist 13-19 cm, position azimuth 0.55-0.8 rad from A
            B = None
            for b in cands:
                if b is A:
                    continue
                if 0.125 <= b['d'] <= 0.195:
                    da = abs(wrap(b['az'] - A['az']))
                    if 0.50 <= da <= 0.85:
                        if B is None or b['length'] > B['length']:
                            B = b
            if B is None:
                r.log('no_board_B')
                return 'perception'

            r.log('boards', A_c=A['c'].tolist(), B_c=B['c'].tolist(),
                  Bh=float(B['h']), Bzhi=float(B['zhi']))

            # ---------------- grasp board B at its top edge, pinching faces ----------------
            b_axis = B['axis'] / np.linalg.norm(B['axis'])
            b_normal = np.array([-b_axis[1], b_axis[0]])
            Rg = topdown_R(math.atan2(b_normal[1], b_normal[0]))

            z_grasp = B['zhi'] - 0.008          # grasp below the top edge, above holder walls
            center3 = np.array([B['c'][0], B['c'][1], z_grasp])
            at = center3 - b_normal * (THICK / 2.0 + CLEAR)   # fixed pad outside, 3-D
            closed_at = center3 - b_normal * (THICK / 2.0)    # fixed pad at the board face

            ok1, q_pre = r.reach(at + np.array([0.0, 0.0, 0.10]), Rg, r.seed(at))
            ok2, q_at = r.reach(at, Rg, q_pre)
            if not (ok1 and ok2):
                r.log('grasp_unreachable')
                return 'unreachable'

            g = r.grasp(q_pre, at, closed_at, Rg, width=THICK,
                        gap_open=THICK + 0.02, close_s=0.6, lift=0.02,
                        lift_s=0.4, check_before_lift=True)
            r.log('grasp', held=bool(g.held), closed=bool(g.closed),
                  track=float(g.track), gap=float(g.gap))
            if not g.held:
                r.back_off(g, set_down=0.002)
                continue

            # ---------------- lift B straight up out of its holder ----------------
            r.lift(0.17, Rg, T=1.0)
            r.log('lifted')

            # ---------------- reorient B crosswise to A ----------------
            a_axis_az = math.atan2(A['axis'][1], A['axis'][0])
            Rp = topdown_R(a_axis_az)           # closing axis along A's axis -> B crosses A at 90 deg

            H = float(B['h'])
            align_h = 0.164 * (H / 0.133)       # scale the video's align height to our boards
            p_above = np.array([A['c'][0], A['c'][1], z_grasp + align_h])

            ok3, q_ab = r.reach(p_above, Rp, r.q, loose=True)
            if not ok3:
                ok3, q_ab = r.reach(p_above, Rp, r.q)
            if not ok3:
                r.log('place_unreachable')
                r.release(Rg, g.gap_open, up=0.04)
                r.home()
                return 'unreachable'

            # ---------------- compliant descent: seat B's bottom edge on the table ----------------
            z_to = z_grasp                      # TCP at B's top-edge point when B sits on the table
            reached, pos, off, werr = r.descend_compliant(
                A['c'], p_above[2], z_to, 2.0, Rp,
                h_fn=lambda u: 1.0 - u)
            r.log('descent', reached=bool(reached), pos=pos.tolist(),
                  off=off.tolist(), werr=float(werr))

            # ---------------- release and clear ----------------
            r.release(Rp, g.gap_open, up=0.04, T_up=0.8)
            r.home()
            r.report(attempts=attempt + 1)
            return None

        except TimeoutError:
            r.log('timeout', attempt=attempt)
            continue
        except Exception as ex:
            r.log('exception', attempt=attempt, str=str(ex))
            continue

    return 'grasp_miss'
