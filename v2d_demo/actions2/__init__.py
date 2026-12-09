"""Action library v2 for SO-101 task programs: everything in `actions` (v1, unchanged) plus generic skills, so that
a task program only holds the decisions that make its task what it is. See API_v2.md.

    from actions2 import *

v2 programs get a Robot2 (actions2/robot2.py): the v1 robot API with forgiving inputs and clear errors.
"""
from actions import *                     # noqa: F401,F403  (the v1 names)
from actions import __all__ as _V1_ALL

from .perceive2 import find_boards, nearest, objects, top_feature
from .robot2 import Robot2
from .watch import check_holding, check_placed, compare, sensors, step, summary
from .skills import (CLEAR, MAX_GRASP_WIDTH, OPEN_EXTRA, V_CARRY, GraspPlan, Held, azimuths, carry, curve,
                     follow_object, free_spot, grab, grasp_z, in_hand_centre, keep_above, let_go, lower, move_object, pick,
                     plan_grasp, pose, radial, tangent, tilt_pose, tilt_R, video_seconds, width_from_gap)

__all__ = list(_V1_ALL) + [
    'find_boards', 'nearest', 'objects', 'top_feature', 'Robot2',
    'check_holding', 'check_placed', 'compare', 'sensors', 'step', 'summary',
    'CLEAR', 'MAX_GRASP_WIDTH', 'OPEN_EXTRA', 'V_CARRY', 'GraspPlan', 'Held', 'azimuths', 'carry', 'curve',
    'follow_object', 'free_spot', 'grab', 'grasp_z', 'in_hand_centre', 'keep_above', 'let_go', 'lower', 'move_object', 'pick',
    'plan_grasp', 'pose', 'radial', 'tangent', 'tilt_pose', 'tilt_R', 'video_seconds', 'width_from_gap']
