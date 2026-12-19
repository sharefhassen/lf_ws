import os
import tempfile

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node


def _pick_urdf() -> str:
    """
    Pick a URDF that actually exists on your machine (no xacro).
    Prefer turtlebot3_description, otherwise turtlebot3_gazebo if it exports URDF.
    """
    candidates = []

    try:
        pkg_desc = get_package_share_directory('turtlebot3_description')
        candidates += [
            os.path.join(pkg_desc, 'urdf', 'turtlebot3_burger.urdf'),
            os.path.join(pkg_desc, 'urdf', 'turtlebot3_waffle.urdf'),
        ]
    except Exception:
        pass

    try:
        pkg_gz = get_package_share_directory('turtlebot3_gazebo')
        candidates += [
            os.path.join(pkg_gz, 'urdf', 'turtlebot3_burger.urdf'),
            os.path.join(pkg_gz, 'urdf', 'turtlebot3_waffle.urdf'),
        ]
    except Exception:
        pass

    for p in candidates:
        if p and os.path.exists(p):
            return p

    raise RuntimeError(f"Could not find a TB3 URDF. Checked: {candidates}")


def _make_namespaced_sdf(template_sdf_path: str, ns: str) -> str:
    """
    Create a temp SDF with namespaced TF frames.
    This avoids TF collisions across robots.
    """
    with open(template_sdf_path, 'r', encoding='utf-8') as f:
        sdf = f.read()

    # Diff drive TF frames
    sdf = sdf.replace('<odometry_frame>odom</odometry_frame>', f'<odometry_frame>{ns}/odom</odometry_frame>')
    sdf = sdf.replace('<robot_base_frame>base_footprint</robot_base_frame>', f'<robot_base_frame>{ns}/base_footprint</robot_base_frame>')

    # Laser frame
    sdf = sdf.replace('<frame_name>base_scan</frame_name>', f'<frame_name>{ns}/base_scan</frame_name>')

    # Optional: if your model uses base_link in plugins/messages, keep robot_state_publisher frame_prefix consistent.

    fd, out_path = tempfile.mkstemp(prefix=f'tb3_{ns}_', suffix='.sdf')
    os.close(fd)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(sdf)

    return out_path


def generate_launch_description():
    pkg_lf = get_package_share_directory('lf_leader_ctrl')
    pkg_tb3_gazebo = get_package_share_directory('turtlebot3_gazebo')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')

    world_default = os.path.join(pkg_lf, 'worlds', 'lf_obstacles.world')

    # This SDF should exist (TurtleBot3 burger model)
    tb3_sdf_template = os.path.join(pkg_tb3_gazebo, 'models', 'turtlebot3_burger', 'model.sdf')
    if not os.path.exists(tb3_sdf_template):
        raise RuntimeError(f"TB3 model.sdf not found at: {tb3_sdf_template}")

    urdf_file = _pick_urdf()

    world = LaunchConfiguration('world')
    use_sim_time = LaunchConfiguration('use_sim_time')

    gazebo_launch = os.path.join(pkg_gazebo_ros, 'launch', 'gazebo.launch.py')

    # Spawn points (shift away from obstacles)
    x0, y0 = -1.5, 0.0
    x1, y1 = -2.2, 0.6
    x2, y2 = -2.2, -0.6

    def create_rsp(ns: str):
        return Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            namespace=ns,
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'frame_prefix': f'{ns}/',
                'robot_description': Command(['cat',' ', urdf_file]),
            }],
        )

    def launch_setup(context, *args, **kwargs):
        # Create per-robot SDF with unique TF frames
        sdf0 = _make_namespaced_sdf(tb3_sdf_template, 'tb3_0')
        sdf1 = _make_namespaced_sdf(tb3_sdf_template, 'tb3_1')
        sdf2 = _make_namespaced_sdf(tb3_sdf_template, 'tb3_2')

        return [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(gazebo_launch),
                launch_arguments={'world': world, 'verbose': 'false', 'pause': 'false'}.items()
            ),

            # Spawn 3 robots
            Node(
                package='gazebo_ros', executable='spawn_entity.py', output='screen',
                arguments=['-entity', 'tb3_0', '-file', sdf0, '-x', str(x0), '-y', str(y0), '-z', '0.01',
                           '-robot_namespace', '/tb3_0'],
            ),
            Node(
                package='gazebo_ros', executable='spawn_entity.py', output='screen',
                arguments=['-entity', 'tb3_1', '-file', sdf1, '-x', str(x1), '-y', str(y1), '-z', '0.01',
                           '-robot_namespace', '/tb3_1'],
            ),
            Node(
                package='gazebo_ros', executable='spawn_entity.py', output='screen',
                arguments=['-entity', 'tb3_2', '-file', sdf2, '-x', str(x2), '-y', str(y2), '-z', '0.01',
                           '-robot_namespace', '/tb3_2'],
            ),

            # One RSP per robot
            create_rsp('tb3_0'),
            create_rsp('tb3_1'),
            create_rsp('tb3_2'),
        ]

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=world_default),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        OpaqueFunction(function=launch_setup),
    ])

