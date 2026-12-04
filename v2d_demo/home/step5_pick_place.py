"""Step 5: find the object, plan, show the plan, and (with --execute) pick it up and put it down where you say.

Without --execute nothing moves: the plan is drawn on the webcam image (the hand path, the target, and ghosts of
the arm at the start, grasp, lift and set-down) and saved as plan_preview.jpg. The grey start ghost must sit on the
real arm; if it does not, redo step 3.

With --execute you are asked to confirm, then the arm moves at half speed (--speed). Ctrl-C stops it where it is.
After the run the camera looks again and reports where the object ended up.

    python -m home.step5_pick_place --port /dev/ttyACM0 --camera 0                       # dry run, click the target
    python -m home.step5_pick_place --port /dev/ttyACM0 --camera 0 --place-cm 20,-12     # target in robot frame
    python -m home.step5_pick_place --port /dev/ttyACM0 --camera 0 --place-cm 20,-12 --execute

Safety: start with the arm in its rest position, nothing else within reach, your hand near the power switch.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from home.cli import Rig, load_map, parser, save_run  # noqa: E402
from home.executor import Abort, Executor, execute  # noqa: E402
from home.planner import KinRobot, plan_pick_place  # noqa: E402
from home.preview import plan_preview  # noqa: E402
from home.vision import CamModel, ObjectSpec, detect, draw_detection  # noqa: E402


def back_to_start(ex, kin, q0, say=print):
    """After a stop: a slow joint move from where the arm is back to where it started."""
    q = ex.read_q()
    kr = KinRobot(kin.m, q)
    kr.move_joints(q0, max(3.0, float(np.abs(q0[:5] - q[:5]).max()) / 0.3), jaw=q0[5])
    kr.cut('home')
    say('moving slowly back to the start pose')
    ex.run(kr.segments()[0][1], 'back_to_start')


def main():
    ap = parser(__doc__)
    ap.add_argument('--place-cm', default=None, help='target x,y in cm (robot frame); default: click it')
    ap.add_argument('--rim-cm', type=float, default=2.0, help='height to clear on the way (e.g. a bowl rim)')
    ap.add_argument('--speed', type=float, default=0.5, help='fraction of the planned speed (start with 0.5)')
    ap.add_argument('--hz', type=float, default=30.0)
    ap.add_argument('--execute', action='store_true', help='move the arm (otherwise: plan and preview only)')
    ap.add_argument('--yes', action='store_true', help='do not ask for confirmation (simulation only)')
    a = ap.parse_args()
    rig = Rig(a)
    log = dict(args=vars(a))
    try:
        jm = load_map(rig)
        cam = CamModel.load(rig.path('camera.json'))
        obj = ObjectSpec.load(rig.path('object.json'))
        q0 = jm.to_q(rig.arm.read())
        img = rig.cam.read()
        t = time.time()
        det = detect(img, cam, obj)
        log['detect_s'] = round(time.time() - t, 3)
        if det is None:
            rig.show('plan_preview.jpg', draw_detection(img, None, cam))
            raise SystemExit('object not found: check the light, or teach it again (step 4)')
        print(f'object at x {det["center"][0] * 100:.1f} cm, y {det["center"][1] * 100:.1f} cm, '
              f'width {det["width"] * 100:.1f} cm (outline fit {det["iou"]:.2f})')
        if a.place_cm:
            place = np.array([float(v) for v in a.place_cm.split(',')]) / 100
        else:
            uv = rig.user.click(img, 1, 'Click where the object should go (on the table).', key='place')
            place = cam.on_plane(uv, det['table_z'])[0, :2]
        print(f'target at x {place[0] * 100:.1f} cm, y {place[1] * 100:.1f} cm')
        t = time.time()
        plan = plan_pick_place(rig.kin, q0, det, place, rim=a.rim_cm / 100)
        log.update(plan_s=round(time.time() - t, 2), detection={k: v for k, v in det.items() if k != 'outline_px'},
                   place_xy=place, plan={k: plan.get(k) for k in ('ok', 'reason', 'grasp', 'checks', 'carry')})
        print(f'plan ({log["plan_s"]} s): ' + ('OK' if plan['ok'] else 'REFUSED: ' + plan['reason']))
        if plan.get('checks'):
            c = plan['checks']
            print(f'  {c["duration_s"]:.1f} s at full speed, lowest gripper point {c["min_gripper_height_mm"]} mm above the table '
                  f'(away from the rest pose), worst IK error {c["worst_ik_err_mm"]} mm')
        if 'segments' in plan:
            rig.show('plan_preview.jpg', plan_preview(img, cam, plan, det, rig.kin), wait=not a.execute)
            print(f'  preview: {rig.path("plan_preview.jpg")}')
        if not plan['ok'] or not a.execute:
            return
        if rig.sim is None and not rig.user.confirm(
                f'Run it at {a.speed:.0%} speed? The arm will move. Keep clear; Ctrl-C stops it.'):
            return
        ex = Executor(rig.arm, jm, rig.clock, rig.kin, hz=a.hz, speed=a.speed)
        try:
            res = execute(ex, plan)
        except Abort as e:
            print(f'\nSTOPPED: {e}')
            log['result'] = dict(result='stopped', reason=str(e))
            if rig.sim is not None or rig.user.confirm('Move slowly back to the start pose?'):
                back_to_start(ex, rig.kin, q0)
            return
        log['result'] = res
        print(f'result: {res["result"]}')
        rig.clock.sleep_until(rig.clock.now() + 0.5)
        img2 = rig.cam.read()
        det2 = detect(img2, cam, obj)
        if det2 is not None:
            err = float(np.linalg.norm(det2['center'] - place))
            log['after'] = dict(center=det2['center'], err_to_target_mm=round(err * 1000, 1))
            print(f'the camera sees the object at x {det2["center"][0] * 100:.1f}, y {det2["center"][1] * 100:.1f} cm: '
                  f'{err * 1000:.0f} mm from the target')
        rig.show('after.jpg', draw_detection(img2, det2, cam), wait=False)
        if rig.sim is not None:
            p, R = rig.sim.object_pose()
            print(f'(simulation truth: object {np.linalg.norm(p[:2] - rig.sim.place_xy) * 1000:.0f} mm from the '
                  f'clicked target, tilt {np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))):.0f} deg)')
        log['executor'] = ex.log[::3]
    finally:
        if len(log) > 1:
            print(f'run log: {save_run(rig, "pick_place", log)}')
        rig.close()


if __name__ == '__main__':
    main()
