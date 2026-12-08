# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- LiDAR shake test (`tools/lidar_shake_record.py`, `mcdog.lidar_shake`, docs/lidar-shake-test.md): records the IMU
  while walking and judges tilt, floor hits and per-scan yaw wobble for a 2D LiDAR (traffic light).
- Web app: **● REC** in the header records the joint data while walking normally (the recorder of
  tests → record, now also with the IMU and the policy's joint commands in joint order, written in
  30 s parts). `tools/walk_analysis.py`: how well the joints follow the policy, per joint and phase.
- Leg odometry without a camera (`mcdog.odometry`, `odometry_node`: `/odom`, TF `odom -> base_link`):
  stance feet from the joint encoders and leg kinematics, tilt and heading from the IMU, calibration
  factors kept on the robot. Web app **Go** tab: closed-loop moves (1 m forward, sideways, turn
  90/180/360°, square), Stop goal, path view, measured values -> suggested factors (docs/odometry.md).
  `sim/mujoco/odometry_test.py` checks it against MuJoCo's ground truth.
- SolidWorks CAD model (`model/cad/`), exporter output (`model/export/`) and import recipe (`model/import.yaml`).
- Repository layout for an open source release: config, Python package, ROS 2, Isaac Lab, docs, BOM.
- `config/robot.yaml` as single source of truth for servo IDs, signs, safety limits, poses and actuator model.
- `mcdog-servo` CLI for the Feetech STS3215: ID assignment, EEPROM setup, calibration,
  sign check, range test, live monitor, system identification; virtual servos for testing.
- `tools/import_urdf.py` to import and validate the CAD export, `tools/urdf_to_mjcf.py` + `sim/mujoco/` for an actuated MuJoCo model.
- ROS 2 Jazzy packages `mcdog_description`, `mcdog_driver`, `mcdog_control`, `mcdog_bringup`.
- Isaac Lab extension `mcdog_lab` with flat/rough velocity tasks, training, play and ONNX export.
- `mcdog-servo mirror [--control]`: MuJoCo model follows the real joints, or drives them.
- Software E-STOP latched in `servo_bridge` (`~/estop`, `/estop`): web app STOP, gamepad LB + RB; release in the web app.
- Web app: Get up button (recovery policy); `mcdog-robot.sh` loads `~/policies/recovery` at boot.
- Servo PWM drive mode (`control.mode: pwm`, default): PD loop on the Pi at ~250 Hz in the servo
  bridge (`mcdog.servo.pwm`), watchdog, `tools/servo_safe_off.py` as systemd `ExecStopPost`,
  launch ends when the servo bridge dies. 3x faster joint response than the servo firmware loop.
- PWM controller v3 (default): back-EMF compensation on the measured velocity, the joint acts like
  the simulation's actuator; walking much calmer than the plain PD and follows better (lag ~190 ->
  ~135 ms). v2 options (extrapolated targets, velocity and friction feedforward, deadband): smoother
  emotes, but walking shook with the current policies, off. Duty write and state read in one USB
  transfer; real-time control thread; watchdog brakes before torque off
  (docs/sim2real.md#pwm-controller-on-the-pi). `tools/actuator_test.py run|record|compare`.
- `tools/gain_test.py` (servo registers, step responses, P/D grid, PWM test), `tools/stand_jitter.py`,
  `tools/plot_gain_test.py`; figures for the website in `docs/media/`.

### Fixed
- Robot stack: the nodes stopped receiving each other's data ~13 s after the last SSH logout
  (systemd-logind removed their Fast DDS shared-memory files). Fast DDS now runs over UDP on
  localhost only (`config/fastdds_udp.xml`, `tools/ros_env.sh`); docs/deployment.md.

### Changed
- Actuator model in `config/robot.yaml` measured on the RH leg (kp 3.64, kd 0.64, armature 0.048,
  latency 50 ms), training uses `delayed_dc_motor` with 30-70 ms delay. Servo P coefficient 64.
  Details: docs/sim2real.md#measured-values-rh-leg.
