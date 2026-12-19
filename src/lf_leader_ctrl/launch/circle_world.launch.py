#!/usr/bin/env python3

"""
formation_world.launch.py

Shared Gazebo world for all formation-control experiments.

This launch file ONLY starts:

    • Gazebo
    • lf_obstacles.world

No robots are spawned here.

No controllers are started here.

"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    pkg_gazebo_ros = get_package_share_directory("gazebo_ros")
    pkg_lf = get_package_share_directory("lf_leader_ctrl")

    world = os.path.join(
        pkg_lf,
        "worlds",
        "circle_formation.world"
    )

    world_arg = DeclareLaunchArgument(
        "world",
        default_value=world
    )

    world_cfg = LaunchConfiguration("world")

    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                pkg_gazebo_ros,
                "launch",
                "gzserver.launch.py"
            )
        ),
        launch_arguments={
            "world": world_cfg
        }.items(),
    )

    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                pkg_gazebo_ros,
                "launch",
                "gzclient.launch.py"
            )
        )
    )

    return LaunchDescription([
        world_arg,
        gzserver,
        gzclient,
    ])
