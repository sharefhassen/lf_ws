#!/usr/bin/env python3
"""
circle_leader_only.launch.py

Standalone TurtleBot3 circular trajectory experiment.

Launches:

- Gazebo
- TurtleBot3 Burger
- Robot State Publisher
- circle_leader
- World Obstacles Publisher
"""
import os
import re
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def _make_namespaced_sdf(template_sdf_path: str, ns: str) -> str:
    with open(template_sdf_path, 'r', encoding='utf-8') as f:
        sdf = f.read()

    sdf = re.sub(
        r'<!--\s*<namespace>/tb3</namespace>\s*-->',
        f'<namespace>/{ns}</namespace>',
        sdf
    )
    sdf = sdf.replace(
        '<odometry_frame>odom</odometry_frame>',
        f'<odometry_frame>{ns}/odom</odometry_frame>'
    )
    sdf = sdf.replace(
        '<robot_base_frame>base_footprint</robot_base_frame>',
        f'<robot_base_frame>{ns}/base_footprint</robot_base_frame>'
    )
    sdf = sdf.replace(
        '<frame_name>base_scan</frame_name>',
        f'<frame_name>{ns}/base_scan</frame_name>'
    )

    fd, out_path = tempfile.mkstemp(prefix=f'tb3_{ns}_', suffix='.sdf')
    os.close(fd)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(sdf)

    print(f"[circle_leader_only.launch] Namespaced SDF for {ns}: {out_path}")
    return out_path


def _get_robot_desc(urdf_path: str, namespace: str) -> str:
    doc = xacro.process_file(urdf_path, mappings={'namespace': f'{namespace}/'})
    return doc.toxml()


def generate_launch_description():
    pkg_lf = get_package_share_directory('lf_leader_ctrl')
    pkg_tb3_desc = get_package_share_directory('turtlebot3_description')
    pkg_tb3_gazebo = get_package_share_directory('turtlebot3_gazebo')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')

    world_default = os.path.join(pkg_lf, 'worlds', 'formation_world.world')
    tb3_sdf_template = os.path.join(pkg_tb3_gazebo, 'models', 'turtlebot3_burger', 'model.sdf')
    urdf_path = os.path.join(pkg_tb3_desc, 'urdf', 'turtlebot3_burger.urdf')

    world_arg = DeclareLaunchArgument('world', default_value=world_default)
    use_sim_time_arg = DeclareLaunchArgument('use_sim_time', default_value='true')
    x_arg = DeclareLaunchArgument('x_pose', default_value='-1.0')
    y_arg = DeclareLaunchArgument('y_pose', default_value='0.5')
    yaw_arg = DeclareLaunchArgument('yaw', default_value='0.0')

    world = LaunchConfiguration('world')
    use_sim_time = LaunchConfiguration('use_sim_time')
    x_pose = LaunchConfiguration('x_pose')
    y_pose = LaunchConfiguration('y_pose')
    yaw = LaunchConfiguration('yaw')
    gazebo_launch = os.path.join(pkg_gazebo_ros, 'launch', 'gazebo.launch.py')

    def launch_setup(context, *args, **kwargs):
        ns = 'tb3_0'
        sdf = _make_namespaced_sdf(tb3_sdf_template, ns)
        robot_desc = _get_robot_desc(urdf_path, ns)

        return [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(gazebo_launch),
                launch_arguments={
                    'world': world,
                    'verbose': 'false',
                    'pause': 'false',
                }.items()
            ),

            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                output='screen',
                arguments=[
                    '-entity', ns,
                    '-file', sdf,
                    '-x', x_pose,
                    '-y', y_pose,
                    '-z', '0.033',
                    '-Y', yaw,
                    '-robot_namespace', f'/{ns}',
                ],
            ),

            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                namespace=ns,
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'robot_description': robot_desc,
                }],
            ),

            # Bridge the legacy world frame used by custom RViz markers/paths
            # to the namespaced TurtleBot3 odom frame.
            Node(
                package='tf2_ros',
                executable='static_transform_publisher',
                arguments=['0', '0', '0', '0', '0', '0', 'odom', f'{ns}/odom'],
                output='screen',
            ),

            Node(
                package='lf_leader_ctrl',
                executable='circle_leader',
                name='circle_leader',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'odom_topic': f'/{ns}/odom',
                    'cmd_topic': f'/{ns}/cmd_vel',
                    'scan_topic': f'/{ns}/scan',
                    'radius': 3.0,
                    'omega': 0.08,
                    'cx': 0.0,
                    'cy': 0.0,
                    'ref_mode': 'phase',
                    'freeze_phase_in_avoidance': False,
                    'v_path_nom': 0.14,
                    'kx': 1.4,
                    'ky': 6.5,
                    'kth': 6.0,
                    'vmax': 0.20,
                    'wmax': 1.8,
                    'apf_d0': 0.90,
                    'apf_d_safe': 0.55,
                    'apf_d_stop': 0.32,
                    'apf_k_rep': 0.18,
                    'apf_k_tan': 0.60,
                    'apf_k_v': 0.8,
                    'apf_k_w': 3.0,
                    'apf_min_escape_v': 0.07,
                    'apf_min_escape_w': 1.45,
                    'converge_boost_kx': 3.5,
                    'converge_boost_ky': 5.0,
                    'converge_boost_kth': 2.5,
                    'converge_boost_duration': 5.5,
                    'converge_boost_err_thresh': 0.12,
                }],
            ),

            # ---------------------------------------------------------------
            # Publishes ground-truth obstacle markers from /gazebo/model_states
            # to /lf_leader/world_obstacles so RViz shows the correct shapes,
            # count, and positions matching the Gazebo world.
            # ---------------------------------------------------------------
            Node(
                package='lf_leader_ctrl',
                executable='world_obstacles_publisher',
                name='world_obstacles_publisher',
                output='screen',
                parameters=[{'use_sim_time': use_sim_time}],
            ),
        ]

    return LaunchDescription([
        world_arg,
        use_sim_time_arg,
        x_arg,
        y_arg,
        yaw_arg,
        OpaqueFunction(function=launch_setup),
    ])
