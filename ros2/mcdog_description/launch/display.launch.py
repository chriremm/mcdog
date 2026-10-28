"""Show the robot in RViz with sliders for every joint.

    ros2 launch mcdog_description display.launch.py
    ros2 launch mcdog_description display.launch.py gui:=false   # joint states from the robot
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("mcdog_description"))
    urdf = (share / "urdf" / "mcdog.urdf").read_text()
    gui = LaunchConfiguration("gui")
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true", description="joint_state_publisher_gui sliders"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui", condition=IfCondition(gui)),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(share / "rviz" / "mcdog.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
