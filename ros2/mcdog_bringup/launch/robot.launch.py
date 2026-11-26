"""Everything that runs ON the robot.

    ros2 launch mcdog_bringup robot.launch.py                                  # stand/sit only
    ros2 launch mcdog_bringup robot.launch.py deploy:=/path/to/deploy.yaml     # + RL policy
    ros2 launch mcdog_bringup robot.launch.py virtual:=true                    # no hardware at all

Then: open http://<robot>:8080 on the phone (web remote), or
      ros2 service call /policy_node/stand std_srvs/srv/Trigger
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    urdf = (Path(get_package_share_directory("mcdog_description")) / "urdf" / "mcdog.urdf").read_text()
    arg = LaunchConfiguration

    def text(name):  # keep "" as a string instead of letting YAML turn it into null
        return ParameterValue(LaunchConfiguration(name), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument("config", default_value="", description="robot.yaml (default: repo config/)"),
        DeclareLaunchArgument("calibration", default_value="", description="calibration.yaml"),
        DeclareLaunchArgument("port", default_value="", description="servo bus port (default from robot.yaml)"),
        DeclareLaunchArgument("virtual", default_value="false", description="simulated servos + fake IMU"),
        DeclareLaunchArgument("deploy", default_value="", description="deploy.yaml of the exported policy"),
        DeclareLaunchArgument("policy", default_value="", description="policy.onnx (default: next to deploy)"),
        DeclareLaunchArgument("recovery_deploy", default_value="",
                              description="deploy.yaml of the getting-up policy (optional)"),
        DeclareLaunchArgument("fallback_deploy", default_value="",
                              description="deploy.yaml of a walking policy without IMU, used when the IMU fails"),
        DeclareLaunchArgument("web", default_value="true", description="web remote control on port 8080"),
        DeclareLaunchArgument("odometry", default_value="true", description="leg odometry (/odom)"),
        DeclareLaunchArgument("drive_mode", default_value="", description="position | pwm (default: control.mode)"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        # a dead servo bridge ends the whole launch: systemd then runs tools/servo_safe_off.py
        # (ExecStopPost) - in PWM mode the servos would otherwise keep turning with their last duty
        Node(package="mcdog_driver", executable="servo_bridge", name="servo_bridge", output="screen",
             parameters=[{"config": text("config"), "calibration": text("calibration"), "port": text("port"),
                          "virtual": ParameterValue(arg("virtual"), value_type=bool),
                          "mode": text("drive_mode")}],
             on_exit=Shutdown(reason="servo_bridge exited")),
        Node(package="mcdog_driver", executable="imu_bno055", name="imu_bno055", output="screen",
             parameters=[{"config": text("config"), "fake": ParameterValue(arg("virtual"), value_type=bool)}]),
        Node(package="mcdog_control", executable="policy_node", name="policy_node", output="screen",
             parameters=[{"config": text("config"), "deploy": text("deploy"), "policy": text("policy"),
                         "recovery_deploy": text("recovery_deploy"), "fallback_deploy": text("fallback_deploy")}]),
        # leg odometry (/odom, TF odom -> base_link) for the web app's Go tab, docs/odometry.md
        Node(package="mcdog_control", executable="odometry_node", name="odometry_node", output="screen",
             parameters=[{"config": text("config")}], condition=IfCondition(arg("odometry"))),
        Node(package="mcdog_web", executable="web_node", name="web_node", output="screen",
             condition=IfCondition(arg("web"))),
    ])
