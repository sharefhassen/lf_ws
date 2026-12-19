#!/usr/bin/env python3

"""
formation_world.launch.py

Shared Gazebo world for all formation-control experiments.

This launch file ONLY starts:

    • Gazebo
    • formation_world.world

No robots are spawned here.
No controllers are started here.

CLOCK RATE
----------
gazebo_ros_init publishes /clock at 10 Hz by default. Under use_sim_time
that caps every controller's achievable rate: a 50 Hz timer ends up firing
~20 Hz, twice per 100 ms clock jump, recomputing on identical sensor data.
The parameter is read once at gzserver startup (setting it at runtime with
`ros2 param set` has no effect), so it must be injected here via
extra_gazebo_args.

Override from the CLI if needed:
    ros2 launch ... clock_publish_rate:=200.0

Used by:
    lemniscate_vshape.launch.py
    lemniscate_column.launch.py
    lemniscate_row.launch.py
    circle_*.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():

    pkg_gazebo_ros = get_package_share_directory("gazebo_ros")
    pkg_lf = get_package_share_directory("lf_leader_ctrl")

    world = os.path.join(
        pkg_lf,
        "worlds",
        "formation_world.world"
    )

    world_arg = DeclareLaunchArgument(
        "world",
        default_value=world
    )

    # 100 Hz gives a 50 Hz control loop real headroom (2 clock updates per
    # control cycle). Raise further only if the simulator keeps RTF ~1.0.
    clock_rate_arg = DeclareLaunchArgument(
        "clock_publish_rate",
        default_value="100.0",
        description="Gazebo /clock publish rate in Hz (gazebo_ros_init default is 10)"
    )

    world_cfg = LaunchConfiguration("world")
    clock_rate_cfg = LaunchConfiguration("clock_publish_rate")

    # Injected into the gzserver command line; gazebo_ros_init parses these
    # as ROS arguments when it initialises rclcpp.
    extra_args = PythonExpression([
        "'--ros-args -p publish_rate:=' + str(", clock_rate_cfg, ")"
    ])

    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                pkg_gazebo_ros,
                "launch",
                "gzserver.launch.py"
            )
        ),
        launch_arguments={
            "world": world_cfg,
            "extra_gazebo_args": extra_args,
        }.items(),
    )

    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                pkg_gazebo_ros,
                "launch",
                "gzclient.launch.py"
            )
        ),
        condition=IfCondition(LaunchConfiguration("gui")),
    )

    # gui:=false runs gzserver only (headless) -- recommended for large N
    gui_arg = DeclareLaunchArgument("gui", default_value="true")

    return LaunchDescription([
        world_arg,
        clock_rate_arg,
        gui_arg,
        gzserver,
        gzclient,
    ])
