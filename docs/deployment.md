# Deployment on the robot (Raspberry Pi 5 + ROS 2 Jazzy)

## 1. Operating system

- Flash **Ubuntu Server 24.04 LTS (64-bit)** for Raspberry Pi with the Raspberry Pi Imager.
  Set hostname (`mcdog`), user, Wi-Fi and SSH in the imager.
- `sudo apt update && sudo apt full-upgrade`
- IMU on UART2: add `dtoverlay=uart2-pi5` to `/boot/firmware/config.txt` (on its own line, the
  file has no end-of-line comments), reboot, check that `/dev/ttyAMA2` exists. Only for the I2C
  fallback: `dtparam=i2c_arm=on`, BNO055 at `0x28` in `sudo i2cdetect -y 1`.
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
# the repo is private: clone over SSH with a key of the Pi in your GitHub account
#   ssh-keygen -t ed25519 -C mcdog-pi && cat ~/.ssh/id_ed25519.pub   -> GitHub Settings -> SSH keys
git clone git@github.com:chriremm/mcdog.git ~/mcdog && cd ~/mcdog
# the robot is a dedicated device, so installing into the system Python is fine:
pip3 install --break-system-packages -e "python[policy,web]"
# only for the I2C fallback of the IMU (imu.interface: i2c); UART needs nothing extra (pyserial).
# gpiod: Blinka's GPIO backend on the Pi 5 (board/busio fail without it)
pip3 install --break-system-packages adafruit-circuitpython-bno055 adafruit-blinka "gpiod>=2.2.2,<3"
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths ros2 --ignore-src -y --skip-keys "joint_state_publisher_gui rviz2"
cd ros2 && colcon build --symlink-install
echo "source ~/mcdog/ros2/install/setup.bash" >> ~/.bashrc
echo 'export PATH=$HOME/.local/bin:$PATH' >> ~/.bashrc    # mcdog-servo, mcdog-sysid
```

The IMU runs over UART2 ([wiring](../hardware/wiring.md#raspberry-pi-5)): add
`dtoverlay=uart2-pi5` on its own line to `/boot/firmware/config.txt` (no end-of-line comments
there), reboot, check that `/dev/ttyAMA2` exists. `mcdog` must be in the group `dialout`.
On I2C (fallback) the BNO055 answers at `0x28` (`sudo i2cdetect -y 1`); in UART mode it does not.

## Serial port

Give the bus adapter a stable name: find its IDs with `udevadm info -a -n /dev/ttyACM0 | grep -E "idVendor|idProduct|serial"`
and create `/etc/udev/rules.d/99-mcdog.rules`:

```
# example for a CH343-based adapter (Waveshare), use your own IDs
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", ATTRS{serial}=="5AB0159044", SYMLINK+="mcdog_bus", MODE="0666"
```

The HAT and the Bus Servo Adapter use the same chip, so match on the serial number.
`sudo udevadm control --reload && sudo udevadm trigger`, then pass `port:=/dev/mcdog_bus` to the
launch file (`tools/mcdog-robot.sh` does it when the link exists) or set `bus.port` in
`config/robot.yaml`. For FTDI-based adapters also set the latency timer to 1 ms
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
scp -r logs/rsl_rl/mcdog_recovery/<run>/exported mcdog:~/policies/recovery
# optional getting-up policy (Mcdog-Recovery-v0): a fall while walking, ~/recover and ~/stand while lying
# tilted run it instead of switching the torque off; after 8 s without getting up the torque goes off
ros2 launch mcdog_bringup robot.launch.py deploy:=$HOME/policies/flat/deploy.yaml \
    recovery_deploy:=$HOME/policies/recovery/deploy.yaml
ros2 launch mcdog_bringup teleop.launch.py        # A stand · B walk · X sit · Y stop · LB+RB stop
                                                  # hold LB + left stick / right stick to drive
```

Whole stack without hardware (laptop): `ros2 launch mcdog_bringup robot.launch.py virtual:=true`.

## Start at boot

`tools/systemd/mcdog.service` runs `tools/mcdog-robot.sh` at boot: servo bridge, IMU, policy
node and the web app on port 8080 ([web-control.md](web-control.md)). The script uses
`/dev/mcdog_bus` if the udev rule made it, the policy in `~/policies/current` and the
getting-up policy in `~/policies/recovery` if they are there.

With a walking policy that uses the IMU in `~/policies/current`, put one trained WITHOUT IMU
(Fast-NoImu) in `~/policies/fallback`. When `imu/data` stops for 0.2 s (`imu_timeout`) the
policy node walks on with it, also mid-stride; once the IMU sends again for 2 s
(`imu_switch_back`) it returns to the main policy. The web app shows `WALK · no IMU` meanwhile.
Without a fallback policy the robot stops walking and holds the stand pose on IMU loss.

```bash
ln -sfn ~/policies/s1_asym ~/policies/current && ln -sfn ~/policies/s1_noimu ~/policies/fallback
sudo systemctl restart mcdog
```
The servos come up with the torque off; nothing moves until Stand.

```bash
sudo cp ~/mcdog/tools/systemd/mcdog.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now mcdog
ln -sfn ~/policies/flat_noimu ~/policies/current && sudo systemctl restart mcdog   # pick the policy
journalctl -u mcdog -f                                                          # logs
sudo systemctl stop mcdog                                                       # torque off, stack down
```

The unit expects the user `mcdog` and the repo in `/home/mcdog/mcdog`; edit it for another user.
Stop the service before running `mcdog-servo` on the robot: two programs on one bus disturb each other.

### Servo drive mode: PWM (default since 2026-11-07)

`control.mode: pwm` in `config/robot.yaml`: the servos run in their PWM mode (OPERATING_MODE 2)
and the servo bridge closes the loop on the Pi, a PD at ~250 Hz (`control.pwm`: kp, kd in N·m/rad,
max duty, watchdog), instead of the servo firmware. The firmware loop waits ~60 ms after every
new goal and then ramps with a fixed acceleration; without it a 20° step takes 116 ms instead of
366 ms and the robot walks with far less twitching (measurements:
[sim2real.md](sim2real.md#position-mode-vs-pwm-mode-measured-2026-11-07)).
`control.mode: position` (or `ros2 launch ... drive_mode:=position`) switches back.

A servo in PWM mode **keeps turning with its last duty** when nobody writes to it, and **writing
a goal (also duty 0) switches its torque on** ([rules](servo-setup.md#operating-mode-and-torque-rules-measured-2026-11-07)).
Therefore:
- with the torque on, a bus error writes duty 0; with the torque off it writes duty 0 **and**
  torque off (before 2026-11-07 it left the servos braking: stiff joints at "torque off");
  three errors in a row or no control cycle for 50 ms switch the torque off;
- the unit runs `tools/servo_safe_off.py` (torque off, duty 0, position mode, verified) as
  `ExecStartPre` (OPERATING_MODE is EEPROM: a power cut mid-run leaves PWM mode) and as
  `ExecStopPost` after every stop, also after a crash.
  **Install the unit again after updating** (`sudo cp ... && sudo systemctl daemon-reload`);
- the bridge leaves the servos in position mode when it ends, and every `mcdog-servo` command
  checks the mode and puts servos left in PWM mode back (raw ticks without the homing offset
  would make every angle wrong).

The PD gains are the simulation's actuator gains: kp 4.4, kd 0.77 since 2026-11-07 (`control.pwm`
= `actuator.stiffness/damping`; policies trained before were trained with 3.64 / 0.64, preset 1
in the web app). Standing needs almost no duty: the 1:345 gear holds the weight.
Since 2026-11-07 the loop also cancels the motor's back-EMF damping (`backemf: 1`, controller v3):
the joints then act like the simulation's actuator. The feedforward options of v2 (smoother
emotes) made walking shake with the current policies and are off
([sim2real.md](sim2real.md#pwm-controller-on-the-pi)). The loop runs as a
real-time thread (SCHED_FIFO 50 on CPU 3, the unit grants `CAP_SYS_NICE` and `LimitRTPRIO`), and
a missing control cycle first brakes (duty 0 after 50 ms) before the torque goes off (0.5 s).
`tools/actuator_test.py run|record|compare` measures the joints on the robot.

**Joint data while walking:** **● REC** in the web app's header (every view) records every control
cycle (target, angle, velocity, duty, current per joint), the policy's joint commands, the velocity
command, the IMU and the mode changes into `~/act_tests/web_<time>.npz` (about 7 MB per minute, at
most 30 min; tap again to stop and save). `tools/walk_analysis.py <file>.npz` then shows per joint and
phase (stand, walk, turn) how well the joints follow the policy: error RMS / p95, delay, duty at the
limit, stick-slip, as a table and an HTML report next to the file.

## Power off

Web app → Status → **Power off robot** (torque off, then `systemctl poweroff`), or
`ssh mcdog@<robot> sudo poweroff`. Unplug only when the LED is red. A short press on the Pi 5
power button also shuts down cleanly; a long press cuts the power and can lose the last writes
to the SD card. The web app needs passwordless `sudo` for `systemctl` (the Imager image has it).

## Fan

The Pi 5 Active Cooler follows the firmware curve (50 / 60 / 67.5 / 75 °C for stage 1 to 4).
The CPU temperature and throttling are shown in the web app (Status → System).

## Nodes, topics, services

| Node | Publishes | Subscribes | Services |
|---|---|---|---|
| `servo_bridge` | `/joint_states`, `/diagnostics`, `/estop` | `/joint_commands` | `~/enable`, `~/estop` (SetBool) |
| `imu_bno055` | `/imu/data` | | |
| `policy_node` | `/joint_commands`, `~/mode` | `/joint_states`, `/imu/data`, `/cmd_vel`, `/estop` | `~/stand`, `~/walk`, `~/sit`, `~/recover`, `~/stop` |
| `joy_modes` | | `/joy` | calls `policy_node/*` |
| `robot_state_publisher` | `/tf`, `/robot_description` | `/joint_states` | |

Modes: `idle → standing_up → stand ⇄ walk`, `sit` from stand/walk, `stop` from anywhere
(torque off). `walk` tilting beyond 60° → `fallen` (torque off), or `recover` with the
getting-up policy. E-STOP (`servo_bridge/estop`) → torque off, latched until released.

### ROS 2 transport: UDP on localhost (since 2026-11-08)

The stack runs Fast DDS over UDP on 127.0.0.1 only, without the shared-memory transport
(`config/fastdds_udp.xml`, loaded by `tools/mcdog-robot.sh` via `tools/ros_env.sh`). Reason:
systemd-logind (`RemoveIPC=yes`, the Ubuntu default) deletes every `/dev/shm` file of the user
`mcdog` about 10 s after its last login session ends. The nodes run as `mcdog` too; their
shared-memory channels went with it and the data between them stopped: `IMU LOST` in the
policy node, a frozen web app, e-stops without answer - 13 s after the last SSH logout, while
every node kept running (2026-11-07/08). It looked random because a `ros2` daemon or any
background process of an SSH login keeps the user logged in. Measured with the fix: data keeps
flowing after a full logout and after `rm /dev/shm/fastrtps_*`.

- `ros2` commands on the Pi: `source ~/mcdog/tools/ros_env.sh` first, else they see no nodes.
- Do not set `ROS_AUTOMATIC_DISCOVERY_RANGE` for the stack: rmw_fastrtps then chooses its own
  transports, shared memory included, and the profile has no effect.
- A laptop does not see the robot's topics (localhost only); use the web app, or run the
  commands on the Pi over SSH. To monitor from a laptop, a profile with the Wi-Fi interface and
  the laptop as initial peer would be needed.
