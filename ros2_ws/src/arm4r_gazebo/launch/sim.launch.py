"""Launch the 4R-arm Gazebo replay.

Consumes the artifacts prepared by ``plan_offline`` for the given scenario:
``arm4r_gazebo.urdf`` (aligned model), ``gazebo_scene_<scenario>.world``
(obstacles) and ``trajectory_<scenario>.npz`` (the replayed trajectory).

    ros2 run arm4r_gazebo plan_offline --scenario easy   # prepares the above
    ros2 launch arm4r_gazebo sim.launch.py scenario:=easy
"""

import os
import re

import numpy as np
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            OpaqueFunction, RegisterEventHandler, LogInfo)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def _clean_urdf(xml):
    """Return a single-line URDF with declaration/comments removed.

    gazebo_ros2_control forwards ``robot_description`` as a ``--param``
    override; the raw file's declaration/comments/newlines make that override
    unparseable.  A compact single-line string is accepted by both
    robot_state_publisher and gazebo_ros2_control.
    """
    xml = re.sub(r'<\?xml[^>]*\?>', '', xml)
    xml = re.sub(r'<!--.*?-->', '', xml, flags=re.S)
    xml = re.sub(r'>\s+<', '><', xml)
    return xml.strip()


def _launch_setup(context, *args, **kwargs):
    pkg = get_package_share_directory('arm4r_gazebo')
    scenario = LaunchConfiguration('scenario').perform(context)
    data_dir = (LaunchConfiguration('data_dir').perform(context)
                or os.environ.get('ARM4R_DATA_DIR')
                or os.path.join(pkg, 'data'))
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() in ('1', 'true')
    rate_hz = float(LaunchConfiguration('rate_hz').perform(context))
    pitch_sign = float(LaunchConfiguration('pitch_sign').perform(context))
    record = LaunchConfiguration('record').perform(context).lower() in ('1', 'true')
    gui = LaunchConfiguration('gui').perform(context).lower() in ('1', 'true')
    exit_after = LaunchConfiguration('exit_after').perform(context).lower() in ('1', 'true')
    render_gif = LaunchConfiguration('render_gif').perform(context).lower() in ('1', 'true')
    control_mode = LaunchConfiguration('control_mode').perform(context)
    base_kp = float(LaunchConfiguration('base_kp').perform(context))
    base_kp_yaw = float(LaunchConfiguration('base_kp_yaw').perform(context))

    npz_path = os.path.join(data_dir, f'trajectory_{scenario}.npz')
    world_path = os.path.join(data_dir, f'gazebo_scene_{scenario}.world')
    urdf_path = os.path.join(data_dir, 'arm4r_gazebo.urdf')
    for p in (npz_path, world_path, urdf_path):
        if not os.path.isfile(p):
            raise RuntimeError(
                f"missing {p}\n"
                f"Run first:  ros2 run arm4r_gazebo plan_offline --scenario {scenario}")
    if scenario == 'house':
        # the AWS small_house.world resolves its models via model://aws_robomaker_*
        models = os.path.join(data_dir, 'aws_small_house', 'models')
        if os.path.isdir(models):
            os.environ['GAZEBO_MODEL_PATH'] = (
                models + os.pathsep + os.environ.get('GAZEBO_MODEL_PATH', ''))
    npz = np.load(npz_path)
    with open(urdf_path) as f:
        robot_desc = _clean_urdf(f.read())
    # Resolve the plugin's package path (previously done by xacro).
    robot_desc = robot_desc.replace('$(find arm4r_gazebo)', pkg)

    # --- system plugins: /clock + spawn service ---
    gzserver = ExecuteProcess(
        cmd=['gzserver', '--verbose',
             '-s', 'libgazebo_ros_init.so',
             '-s', 'libgazebo_ros_factory.so',
             world_path],
        output='screen')
    gzclient = ExecuteProcess(cmd=['gzclient'], output='screen') if gui else None

    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher',
               parameters=[{'robot_description': robot_desc, 'use_sim_time': use_sim_time}],
               output='screen')

    # The platform is the model root; spawn it at the plan's base pose.
    base = npz['base']
    spawn = Node(package='gazebo_ros', executable='spawn_entity.py',
                 arguments=['-topic', 'robot_description', '-entity', 'arm4r',
                            '-x', f'{float(base[0]):.4f}',
                            '-y', f'{float(base[1]):.4f}',
                            '-z', f'{float(base[2]):.4f}'],
                 output='screen')

    load_jsb = Node(package='controller_manager', executable='spawner',
                    arguments=['joint_state_broadcaster', '--controller-manager',
                               '/controller_manager'],
                    output='screen')
    # Position controller snaps the arm to q_start; the effort controller is
    # loaded but left stopped -- trajectory_controller activates it via switch.
    load_pos = Node(package='controller_manager', executable='spawner',
                    arguments=['arm_pos', '--controller-manager', '/controller_manager'],
                    output='screen')
    load_eff = Node(package='controller_manager', executable='spawner',
                    arguments=['arm_effort_controller', '--controller-manager',
                               '/controller_manager', '--inactive'],
                    output='screen')

    ctrl = Node(package='arm4r_gazebo', executable='trajectory_controller.py',
                parameters=[{'scenario': scenario,
                             'data_dir': data_dir,
                             'rate_hz': rate_hz,
                             'pitch_sign': pitch_sign,
                             'record': record,
                             'exit_after': exit_after,
                             'render_gif': render_gif,
                             'control_mode': control_mode,
                             'base_kp': base_kp,
                             'base_kp_yaw': base_kp_yaw,
                             'use_sim_time': use_sim_time}],
                output='screen')

    actions = [
        LogInfo(msg=f'[arm4r] scenario={scenario} headless={not gui} '
                    f'urdf={urdf_path} world={world_path}'),
        gzserver, rsp, spawn,
        # Sequence the hand-off so the trajectory_controller (which issues its
        # own switch_controller) starts only after arm_pos is active and the
        # effort controller is loaded -- avoids concurrent switch calls.
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[load_jsb, load_pos])),
        RegisterEventHandler(OnProcessExit(target_action=load_pos, on_exit=[load_eff])),
        RegisterEventHandler(OnProcessExit(target_action=load_eff, on_exit=[ctrl])),
        # When the trajectory controller finishes (plan + GIF), end the launch.
        RegisterEventHandler(OnProcessExit(target_action=ctrl,
                                           on_exit=[EmitEvent(event=Shutdown())])),
    ]
    if gzclient is not None:
        actions.insert(2, gzclient)     # GUI client only when gui:=true
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='easy',
                              choices=['easy', 'medium', 'hard',
                                       'shelf_easy', 'shelf_medium', 'shelf_hard', 'house'],
                              description='which offline plan to replay'),
        DeclareLaunchArgument('data_dir', default_value='',
                              description='dir with the plan artifacts'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rate_hz', default_value='500.0',
                              description='trajectory_controller publish rate'),
        DeclareLaunchArgument('pitch_sign', default_value='1.0',
                              description='sign between Gazebo and model pitch joints'),
        DeclareLaunchArgument('record', default_value='true',
                              description='log the run to gazebo_run_<scenario>.csv for gazebo_gif'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='start the Gazebo GUI (gzclient); set false for headless'),
        DeclareLaunchArgument('exit_after', default_value='true',
                              description='end the launch after the plan completes'),
        DeclareLaunchArgument('render_gif', default_value='true',
                              description='render gazebo_<scenario>_{top,3d}.gif at the end of the run'),
        DeclareLaunchArgument('control_mode', default_value='position',
                              choices=['position', 'effort'],
                              description='position = replay planned joint trajectory; effort = computed torque'),
        DeclareLaunchArgument('base_kp', default_value='2.0',
                              description='base position-error gain on /cmd_vel (0 = feedforward only)'),
        DeclareLaunchArgument('base_kp_yaw', default_value='2.0',
                              description='base yaw-error gain on /cmd_vel'),
        OpaqueFunction(function=_launch_setup),
    ])
