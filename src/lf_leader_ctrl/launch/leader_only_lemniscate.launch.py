from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch.substitutions import ThisLaunchFileDir
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    use_sim_time = True

    tb3_gazebo_dir = get_package_share_directory('turtlebot3_gazebo')
    tb3_world_launch = os.path.join(tb3_gazebo_dir, 'launch', 'turtlebot3_world.launch.py')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(tb3_world_launch),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    leader = Node(
        package='lf_leader_ctrl',
        executable='leader_apf_tracker',
        name='leader_apf_tracker',
        output='screen',
        parameters=[
            {'use_sim_time': use_sim_time},

            # reference
            {'path.a': 20.0},
            {'path.Tper': 100.0},
            {'path.center_x': 4.5},
            {'path.center_y': 2.0},

            # gains/limits (from your MATLAB leader gains)
            {'kLx': 4.8},
            {'kLy': 4.9},
            {'kLth': 5.9},
            {'vLmax': 2.0},
            {'wLmax': 4.0},
            {'leader_nonnegative_v': True},

            # apf
            {'apf.enabled': True},
            {'apf.d0': 1.05},
            {'apf.safety': 0.40},
            {'apf.eta': 0.20},
            {'apf.eta_safety': 0.95},
            {'apf.swirl': 0.02},
            {'apf.lookahead': 0.35},
            {'apf.alpha_v': 0.25},
            {'apf.alpha_w': 0.75},
            {'apf.tau_beta': 0.10},

            {'control_rate_hz': 50.0},
        ],
    )

    return LaunchDescription([gazebo, leader])

