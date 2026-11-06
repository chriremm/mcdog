#!/bin/bash
# Start the robot stack (servo bridge, IMU, policy node, web app) - run by mcdog.service at boot.
#   policy:   ~/policies/current/deploy.yaml if it exists (ln -sfn ~/policies/<name> ~/policies/current)
#   get up:   ~/policies/recovery/deploy.yaml if it exists (Mcdog-Recovery-v0, web app "Get up")
#   no IMU:   ~/policies/fallback/deploy.yaml if it exists: walking policy WITHOUT IMU (Fast-NoImu),
#             policy_node switches to it when the IMU stops sending (ln -sfn ~/policies/<name> ~/policies/fallback)
#   bus:      /dev/mcdog_bus if the udev rule made it, else bus.port from config/robot.yaml
source /opt/ros/jazzy/setup.bash
source "$HOME/mcdog/ros2/install/setup.bash"
export PATH="$HOME/.local/bin:$PATH"
args=()
[ -e /dev/mcdog_bus ] && args+=(port:=/dev/mcdog_bus)
[ -f "$HOME/policies/current/deploy.yaml" ] && args+=(deploy:="$HOME/policies/current/deploy.yaml")
[ -f "$HOME/policies/recovery/deploy.yaml" ] && args+=(recovery_deploy:="$HOME/policies/recovery/deploy.yaml")
[ -f "$HOME/policies/fallback/deploy.yaml" ] && args+=(fallback_deploy:="$HOME/policies/fallback/deploy.yaml")
echo "mcdog: ros2 launch mcdog_bringup robot.launch.py ${args[*]}"
exec ros2 launch mcdog_bringup robot.launch.py "${args[@]}"
