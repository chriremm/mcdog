"""Gamepad: velocity commands + mode buttons. Runs on the robot or on a laptop in the same ROS domain.

    ros2 launch mcdog_bringup teleop.launch.py
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = str(Path(get_package_share_directory("mcdog_bringup")) / "config" / "teleop.yaml")
    return LaunchDescription([
        Node(package="joy", executable="joy_node", parameters=[cfg]),
        Node(package="teleop_twist_joy", executable="teleop_node", name="teleop_twist_joy_node", parameters=[cfg]),
        Node(package="mcdog_control", executable="joy_modes", parameters=[cfg]),
    ])
