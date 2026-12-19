from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
import os

def generate_launch_description():

    world_path = os.path.join(
        os.getenv('HOME'),
        'lf_ws/src/lf_leader_ctrl/worlds/lf_obstacles.world'
    )

    tb3_pkg = os.path.join(
        os.getenv('HOME'),
        'turtlebot3_ws/install/turtlebot3_gazebo/share/turtlebot3_gazebo/launch'
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'world',
            default_value=world_path,
            description='Custom world file'
        ),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(tb3_pkg, 'empty_world.launch.py')
            ),
            launch_arguments={'world': LaunchConfiguration('world')}.items(),
        )
    ])

