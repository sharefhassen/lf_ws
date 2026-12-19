#!/usr/bin/env python3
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


def generate_launch_description():
    
    radius = '4.0'
    omega = '0.08'
    vmax = '0.2'
    wmax = '1.5'

    leader_x_arg = DeclareLaunchArgument("leader_x",default_value="0.0")
    leader_y_arg = DeclareLaunchArgument("leader_y",default_value="0.0")
    leader_yaw_arg = DeclareLaunchArgument("leader_yaw",default_value="0.0")
    
    robot1_x_arg = DeclareLaunchArgument("robot1_x",default_value="0.0")
    robot1_y_arg = DeclareLaunchArgument("robot1_y",default_value="1.1")
    robot1_yaw_arg = DeclareLaunchArgument("robot1_yaw",default_value="0.0")
    
    robot2_x_arg = DeclareLaunchArgument("robot2_x",default_value="0.0")
    robot2_y_arg = DeclareLaunchArgument("robot2_y",default_value="-1.1")
    robot2_yaw_arg = DeclareLaunchArgument("robot2_yaw",default_value="0.0")
    
    offset_d_arg = DeclareLaunchArgument("offset_d",default_value="1.0")
    offset_L_arg = DeclareLaunchArgument("offset_L",default_value="1.0")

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
        print(f"[circle_vshape.launch] Namespaced SDF for {namespace}: {tmp.name}")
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
                'circle_world.launch.py'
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
                executable='circle_leader',
                name='circle_leader',
                parameters=[{
                    'use_sim_time': True,
                    'odom_topic': '/leader/odom',
                    'cmd_topic': '/leader/cmd_vel',
                    'scan_topic': '/leader/scan',
                    'ref_mode': 'phase',
                    'freeze_phase_in_avoidance': False,
                    'radius': float(radius),
                    'omega': float(omega),
                    'cx': 0.0,
                    'cy': 0.0,
                    'v_path_nom': 0.14,
                    'vmax': float(vmax),
                    'wmax': float(wmax),
                }],
                output='screen'
            ),

            Node(
                package='lf_leader_ctrl',
                executable='vshape_follower',
                name='circle_follower_1',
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
                }],
                output='screen'
            ),

            Node(
                package='lf_leader_ctrl',
                executable='vshape_follower',
                name='circle_follower_2',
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
                }],
                output='screen'
            ),
            
            # ---------------------------------------------------------------
            # Publish the ground-truth obstacle markers from the benchmark
            # world so RViz shows the same obstacles as Gazebo.
            # ---------------------------------------------------------------
            Node(
            	package='lf_leader_ctrl',
            	executable='world_obstacles_publisher',
            	name='world_obstacles_publisher',
            	output='screen',
            	parameters=[{
            	    'use_sim_time': True,
            	    "controller_type": "ptsmc",
            	    'world_file': os.path.join(
            	        get_package_share_directory('lf_leader_ctrl'),
            	        'worlds',
            	        'circle_formation.world'
            	    ),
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
        
        gazebo,
        leader_stack,
        robot1_stack,
        robot2_stack,
        leader_and_followers,
    ])
