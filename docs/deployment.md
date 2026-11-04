# Deployment on the robot (Raspberry Pi 5 + ROS 2 Jazzy)

## 1. Operating system

- Flash **Ubuntu Server 24.04 LTS (64-bit)** for Raspberry Pi with the Raspberry Pi Imager.
  Set hostname (`mcdog`), user, Wi-Fi and SSH in the imager.
- `sudo apt update && sudo apt full-upgrade`
- Enable I2C: add `dtparam=i2c_arm=on` to `/boot/firmware/config.txt`, reboot, check with
  `sudo i2cdetect -y 1` (BNO055 at `0x28`).
- Groups for serial and I2C: `sudo usermod -aG dialout,i2c $USER`

## 2. ROS 2 Jazzy

Follow the [official install](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
(`ros-jazzy-ros-base` is enough on the robot), then:

```bash
sudo apt install python3-colcon-common-extensions python3-rosdep python3-pip \
    ros-jazzy-robot-state-publisher ros-jazzy-joy ros-jazzy-teleop-twist-joy ros-jazzy-diagnostic-aggregator
sudo rosdep init && rosdep update
```

## 3. mcdog

```bash
git clone https://github.com/chriremm/mcdog.git ~/mcdog && cd ~/mcdog
# the robot is a dedicated device, so installing into the system Python is fine:
pip3 install --break-system-packages -e "python[policy,web]"
pip3 install --break-system-packages adafruit-circuitpython-bno055 adafruit-blinka
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths ros2 --ignore-src -y --skip-keys "joint_state_publisher_gui rviz2"
cd ros2 && colcon build --symlink-install
echo "source ~/mcdog/ros2/install/setup.bash" >> ~/.bashrc
```

## Serial port

Give the bus adapter a stable name: find its IDs with `udevadm info -a -n /dev/ttyACM0 | grep -E "idVendor|idProduct|serial"`
and create `/etc/udev/rules.d/99-mcdog.rules`:

```
# example for a CH343-based adapter (Waveshare), use your own IDs
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", SYMLINK+="mcdog_bus", MODE="0666"
```

`sudo udevadm control --reload && sudo udevadm trigger`, then set `bus.port: /dev/mcdog_bus`
in `config/robot.yaml`. For FTDI-based adapters also set the latency timer to 1 ms
(`ATTR{device/latency_timer}="1"`).

## 4. Calibrate (once per robot)

See [servo-setup.md](servo-setup.md): `mcdog-servo calibrate`, `verify-signs`, `range-test`.

## 5. Run

```bash
# stand/sit only (no policy) - first test, robot on its stand
ros2 launch mcdog_bringup robot.launch.py
ros2 service call /policy_node/stand std_srvs/srv/Trigger
ros2 service call /policy_node/sit   std_srvs/srv/Trigger
ros2 service call /policy_node/stop  std_srvs/srv/Trigger     # torque off immediately

# with a policy exported by play.py
scp -r logs/rsl_rl/mcdog_flat/<run>/exported mcdog:~/policies/flat
ros2 launch mcdog_bringup robot.launch.py deploy:=$HOME/policies/flat/deploy.yaml
# optional getting-up policy (Mcdog-Recovery-v0): a fall while walking, ~/recover and ~/stand while lying
# tilted run it instead of switching the torque off; after 8 s without getting up the torque goes off
ros2 launch mcdog_bringup robot.launch.py deploy:=$HOME/policies/flat/deploy.yaml \
    recovery_deploy:=$HOME/policies/recovery/deploy.yaml
ros2 launch mcdog_bringup teleop.launch.py        # A stand · B walk · X sit · Y stop · LB+RB stop
                                                  # hold LB + left stick / right stick to drive
```

Whole stack without hardware (laptop): `ros2 launch mcdog_bringup robot.launch.py virtual:=true`.

## Nodes, topics, services

| Node | Publishes | Subscribes | Services |
|---|---|---|---|
| `servo_bridge` | `/joint_states`, `/diagnostics` | `/joint_commands` | `~/enable` (SetBool) |
| `imu_bno055` | `/imu/data` | | |
| `policy_node` | `/joint_commands`, `~/mode` | `/joint_states`, `/imu/data`, `/cmd_vel` | `~/stand`, `~/walk`, `~/sit`, `~/stop` |
| `joy_modes` | | `/joy` | calls `policy_node/*` |
| `robot_state_publisher` | `/tf`, `/robot_description` | `/joint_states` | |

Modes: `idle → standing_up → stand ⇄ walk`, `sit` from stand/walk, `stop` from anywhere
(torque off). `walk` tilting beyond 60° → `fallen` (torque off).

Monitor from a laptop in the same network (same `ROS_DOMAIN_ID`):
`ros2 topic echo /policy_node/mode`, `ros2 run rqt_robot_monitor rqt_robot_monitor`,
`ros2 launch mcdog_description display.launch.py gui:=false`.
