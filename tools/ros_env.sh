# ROS 2 environment of the robot stack - source it for ros2 commands on the Pi, so they see the nodes:
#   source ~/mcdog/tools/ros_env.sh && ros2 topic list
# Fast DDS over UDP on localhost only, no shared memory (why: config/fastdds_udp.xml)
unset ROS_AUTOMATIC_DISCOVERY_RANGE
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/mcdog/config/fastdds_udp.xml"
source /opt/ros/jazzy/setup.bash
source "$HOME/mcdog/ros2/install/setup.bash"
