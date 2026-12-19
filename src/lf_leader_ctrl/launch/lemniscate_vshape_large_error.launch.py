#!/usr/bin/env python3
"""
lemniscate_vshape_large_error.launch.py

Identical to lemniscate_vshape.launch.py EXCEPT for the follower spawn
poses, which are displaced ~2.5 m (with large heading error) from their
desired formation stations. Purpose: exercise transient convergence, which
the nominal benchmark (followers spawned near-station) does not.

Leader pose, trajectory, formation offsets, controller, APF, obstacles and
world are unchanged. All launch arguments (controller_type, apf_enable,
ff_enable, smc_T1, smc_T2, smc_mu) behave exactly as in the nominal file.
"""
import os
import re
import tempfile

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction, GroupAction, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

offset_d = LaunchConfiguration("offset_d")
offset_L = LaunchConfiguration("offset_L")

leader_x = LaunchConfiguration("leader_x")
leader_y = LaunchConfiguration("leader_y")
leader_yaw = LaunchConfiguration("leader_yaw")

robot1_x = LaunchConfiguration("robot1_x")
robot1_y = LaunchConfiguration("robot1_y")
robot1_yaw = LaunchConfiguration("robot1_yaw")

robot2_x = LaunchConfiguration("robot2_x")
robot2_y = LaunchConfiguration("robot2_y")
robot2_yaw = LaunchConfiguration("robot2_yaw")

# NEW: promoted to a launch argument so the active controller can be
# switched from the CLI without editing this file --
# e.g. `ros2 launch ... controller_type:=ptsmc`
controller_type = LaunchConfiguration("controller_type")
apf_enable = LaunchConfiguration("apf_enable")
ff_enable = LaunchConfiguration("ff_enable")


def generate_launch_description():

    a = '3.6'
    vmax = '0.2'
    wmax = '1.5'

    leader_x_arg = DeclareLaunchArgument("leader_x", default_value="0.0")
    leader_y_arg = DeclareLaunchArgument("leader_y", default_value="0.0")
    leader_yaw_arg = DeclareLaunchArgument("leader_yaw", default_value="0.0")

    # LARGE INITIAL ERROR benchmark: follower 1 spawned ~2.5 m from its
    # desired station with a 90 deg heading error. Nominal station for
    # side=+1, d=1.0, L=1.0 with the leader at (0,0,0) is (-1.0, +1.0, 0.0).
    robot1_x_arg = DeclareLaunchArgument("robot1_x", default_value="-3.0")
    robot1_y_arg = DeclareLaunchArgument("robot1_y", default_value="2.5")
    robot1_yaw_arg = DeclareLaunchArgument("robot1_yaw", default_value="1.57")

    # Follower 2 spawned ~2.5 m away on the opposite side, -90 deg heading
    # error. Nominal station for side=-1 is (-1.0, -1.0, 0.0).
    robot2_x_arg = DeclareLaunchArgument("robot2_x", default_value="2.5")
    robot2_y_arg = DeclareLaunchArgument("robot2_y", default_value="-3.0")
    robot2_yaw_arg = DeclareLaunchArgument("robot2_yaw", default_value="-1.57")

    offset_d_arg = DeclareLaunchArgument("offset_d", default_value="1.0")
    offset_L_arg = DeclareLaunchArgument("offset_L", default_value="1.0")

    # NEW: default "nkf" preserves prior behavior for anyone who doesn't
    # pass this argument; override with controller_type:=ptsmc for Stage 3.
    controller_type_arg = DeclareLaunchArgument("controller_type", default_value="nkf")

    # Default TRUE: Set B/C run with APF enabled (matches "existing/fixed
    # APF" comparisons). Override to false only for isolated tracking-only
    # diagnostics, e.g. apf_enable:=false.
    apf_enable_arg = DeclareLaunchArgument("apf_enable", default_value="true")

    # Diagnostic: disable leader-motion feedforward to isolate u_nom + u_PT
    ff_enable_arg = DeclareLaunchArgument("ff_enable", default_value="true")

    tb3_description_dir = get_package_share_directory('turtlebot3_description')
    tb3_gazebo_dir = get_package_share_directory('turtlebot3_gazebo')

    urdf_path = os.path.join(tb3_description_dir, 'urdf', 'turtlebot3_burger.urdf')
    sdf_path = os.path.join(tb3_gazebo_dir, 'models', 'turtlebot3_burger', 'model.sdf')

    def get_robot_desc(namespace: str) -> str:
        """
        Prefix URDF link/joint names so TF frames are namespaced per robot.
        """
        doc = xacro.process_file(urdf_path)
        xml = doc.toxml()

        xml = re.sub(r'(<(?:link|joint)\s+name=")', rf'\g<1>{namespace}/', xml)
        xml = re.sub(r'(<(?:parent|child)\s+link=")', rf'\g<1>{namespace}/', xml)
        xml = re.sub(r'(<mimic\s+joint=")', rf'\g<1>{namespace}/', xml)

        return xml

    def make_namespaced_sdf(namespace: str) -> str:
        with open(sdf_path, 'r') as f:
            sdf = f.read()

        sdf = re.sub(
            r'<!--\s*<namespace>/tb3</namespace>\s*-->',
            f'<namespace>/{namespace}</namespace>',
            sdf
        )

        sdf = sdf.replace(
            '<robot_base_frame>base_footprint</robot_base_frame>',
            f'<robot_base_frame>{namespace}/base_footprint</robot_base_frame>'
        )

        sdf = sdf.replace(
            '<joint_name>wheel_left_joint</joint_name>',
            f'<joint_name>wheel_left_joint</joint_name>'
        )
        sdf = sdf.replace(
            '<joint_name>wheel_right_joint</joint_name>',
            f'<joint_name>wheel_right_joint</joint_name>'
        )

        tmp = tempfile.NamedTemporaryFile(mode='w', suffix=f'_{namespace}.sdf', delete=False)
        tmp.write(sdf)
        tmp.close()
        print(f"[formation.launch] Namespaced SDF for {namespace}: {tmp.name}")
        return tmp.name

    leader_desc = get_robot_desc('leader')
    robot_desc_1 = get_robot_desc('robot_1')
    robot_desc_2 = get_robot_desc('robot_2')
    leader_sdf = make_namespaced_sdf('leader')
    sdf_robot1 = make_namespaced_sdf('robot_1')
    sdf_robot2 = make_namespaced_sdf('robot_2')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('lf_leader_ctrl'),
                'launch',
                'formation_world.launch.py'
            )
        )
    )

    def make_robot_stack(robot_name: str, x: str, y: str, yaw: str,
                            robot_desc: str, sdf_file: str) -> GroupAction:
        return GroupAction(actions=[
            PushRosNamespace(robot_name),

            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                name='robot_state_publisher',
                parameters=[{
                    'use_sim_time': True,
                    'robot_description': robot_desc,
                }],
                output='screen'
            ),

            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                name=f'spawn_{robot_name}',
                arguments=[
                    '-entity', robot_name,
                    '-file', sdf_file,
                    '-x', x,
                    '-y', y,
                    '-z', '0.05',
                    '-Y', yaw,
                    '-robot_namespace', f'/{robot_name}',
                ],
                output='screen'
            ),
        ])

    leader_stack = make_robot_stack('leader', leader_x, leader_y, leader_yaw, leader_desc, leader_sdf)
    robot1_stack = make_robot_stack('robot_1', robot1_x, robot1_y, robot1_yaw, robot_desc_1, sdf_robot1)
    robot2_stack = make_robot_stack('robot_2', robot2_x, robot2_y, robot2_yaw, robot_desc_2, sdf_robot2)

    leader_and_followers = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='lf_leader_ctrl',
                executable='lemniscate_leader',
                name='lemniscate_leader',
                parameters=[{
                    'use_sim_time': True,
                    'odom_topic': '/leader/odom',
                    'cmd_topic': '/leader/cmd_vel',
                    'scan_topic': '/leader/scan',
                    'ref_mode': 'phase',
                    'freeze_phase_in_avoidance': False,
                    'a': float(a),
                    'vmax': float(vmax),
                    'wmax': float(wmax),
                }],
                output='screen'
            ),

            # ------------------------------------------------------------
            # FIXED: controller_type moved here (was on world_obstacles_
            # publisher, which has no such parameter and silently ignored
            # it -- both followers were defaulting to "nkf" regardless of
            # intent). apf_enable=False added per Stage-3 review guidance
            # for the first PTSMC experiment. smc_T1/T2/mu/smc_ky made
            # explicit (matches PTSMCController's current code defaults)
            # so the experiment's parameters are self-documenting in the
            # launch file rather than implicit in the controller source.
            # ------------------------------------------------------------
            Node(
                package='lf_leader_ctrl',
                executable='vshape_follower',
                name='vshape_follower_1',
                parameters=[{
                    'use_sim_time': True,
                    'robot_id': 1,
                    'side': 1.0,
                    'offset_d': offset_d,
                    'offset_L': offset_L,
                    'vmax': float(vmax),
                    'wmax': float(wmax),
                    'kx': 1.4,
                    'ky': 4.5,
                    'kth': 3.5,
                    'cmd_slew_v': 0.65,
                    'cmd_slew_w': 2.20,
                    'formation_deadband': 0.10,
                    'scan_topic': '/robot_1/scan',
                    'controller_type': controller_type,
                    'apf_enable': apf_enable,
                    'ff_enable': ff_enable,
                    'smc_T1': 12.0,
                    'smc_T2': 3.0,
                    'smc_mu': 2.0,
                    'smc_ky': 1.0,
                }],
                output='screen'
            ),

            Node(
                package='lf_leader_ctrl',
                executable='vshape_follower',
                name='vshape_follower_2',
                parameters=[{
                    'use_sim_time': True,
                    'robot_id': 2,
                    'side': -1.0,
                    'offset_d': offset_d,
                    'offset_L': offset_L,
                    'vmax': float(vmax),
                    'wmax': float(wmax),
                    'kx': 1.4,
                    'ky': 4.5,
                    'kth': 3.5,
                    'cmd_slew_v': 0.65,
                    'cmd_slew_w': 2.20,
                    'formation_deadband': 0.10,
                    'scan_topic': '/robot_2/scan',
                    'controller_type': controller_type,
                    'apf_enable': apf_enable,
                    'ff_enable': ff_enable,
                    'smc_T1': 12.0,
                    'smc_T2': 3.0,
                    'smc_mu': 2.0,
                    'smc_ky': 1.0,
                }],
                output='screen'
            ),

            # ---------------------------------------------------------------
            # Publish the ground-truth obstacle markers from the benchmark
            # world so RViz shows the same obstacles as Gazebo.
            # FIXED: removed the stray 'controller_type' parameter that had
            # no effect on this node (it isn't a follower).
            # ---------------------------------------------------------------
            Node(
                package='lf_leader_ctrl',
                executable='world_obstacles_publisher',
                name='world_obstacles_publisher',
                output='screen',
                parameters=[{
                    'use_sim_time': True,
                }],
            ),
        ]
    )

    return LaunchDescription([
        leader_x_arg,
        leader_y_arg,
        leader_yaw_arg,

        robot1_x_arg,
        robot1_y_arg,
        robot1_yaw_arg,

        robot2_x_arg,
        robot2_y_arg,
        robot2_yaw_arg,

        offset_d_arg,
        offset_L_arg,
        controller_type_arg,
        apf_enable_arg,
        ff_enable_arg,

        gazebo,
        leader_stack,
        robot1_stack,
        robot2_stack,
        leader_and_followers,
    ])
