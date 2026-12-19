#!/usr/bin/env python3
import os
import re
import tempfile

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction, GroupAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    offset_d = '1.0'
    offset_L = '1.2'
    a = '3.6'
    vmax = '0.2'
    wmax = '1.5'

    lx = '0.0'
    ly = '0.0'
    f1x = '-1.0'
    f1y = '1.2'
    f2x = '-1.0'
    f2y = '-1.2'

    turtlebot3_gazebo = FindPackageShare('turtlebot3_gazebo')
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

    robot_desc_1 = get_robot_desc('robot_1')
    robot_desc_2 = get_robot_desc('robot_2')
    sdf_robot1 = make_namespaced_sdf('robot_1')
    sdf_robot2 = make_namespaced_sdf('robot_2')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                turtlebot3_gazebo, 'launch', 'vshape_world.launch.py'
            ])
        ]),
        launch_arguments={'x_pose': lx, 'y_pose': ly}.items()
    )

    def make_follower_stack(robot_name: str, x: str, y: str,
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
                    '-Y', '0.0',
                    '-robot_namespace', robot_name,
                ],
                output='screen'
            ),
        ])

    follower1_stack = make_follower_stack('robot_1', f1x, f1y, robot_desc_1, sdf_robot1)
    follower2_stack = make_follower_stack('robot_2', f2x, f2y, robot_desc_2, sdf_robot2)

    leader_and_followers = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='lf_leader_ctrl',
                executable='lemniscate_leader',
                name='lemniscate_leader',
                parameters=[{
                    'use_sim_time': True,
                    'ref_mode': 'phase',
                    'freeze_phase_in_avoidance': False,
                    'a': float(a),
                    'vmax': float(vmax),
                    'wmax': float(wmax),
                }],
                output='screen'
            ),

            Node(
                package='lf_leader_ctrl',
                executable='vshape_follower',
                name='vshape_follower_1',
                parameters=[{
                    'use_sim_time': True,
                    'robot_id': 1,
                    'side': 1.0,
                    'offset_d': float(offset_d),
                    'offset_L': float(offset_L),
                    'vmax': float(vmax),
                    'wmax': float(wmax),
                    'kx': 1.4,
                    'ky': 4.5,
                    'kth': 3.5,
                    'cmd_slew_v': 0.65,
                    'cmd_slew_w': 2.20,
                    'formation_deadband': 0.10,
                    'scan_topic': '/robot_1/scan',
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
                    'offset_d': float(offset_d),
                    'offset_L': float(offset_L),
                    'vmax': float(vmax),
                    'wmax': float(wmax),
                    'kx': 1.4,
                    'ky': 4.5,
                    'kth': 3.5,
                    'cmd_slew_v': 0.65,
                    'cmd_slew_w': 2.20,
                    'formation_deadband': 0.10,
                    'scan_topic': '/robot_2/scan',
                }],
                output='screen'
            ),
        ]
    )

    return LaunchDescription([
        gazebo,
        follower1_stack,
        follower2_stack,
        leader_and_followers,
    ])
