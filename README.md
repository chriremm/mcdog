<div align="center">

# mcdog

**An open source, 3D-printed quadruped robot: 12 Feetech STS3215 servos, a Raspberry Pi 5,
locomotion learned in Isaac Lab and run with ROS 2.**

[![Software: Apache-2.0](https://img.shields.io/badge/software-Apache--2.0-blue.svg)](LICENSE)
[![Hardware: CERN-OHL-P-2.0](https://img.shields.io/badge/hardware-CERN--OHL--P--2.0-green.svg)](LICENSE-HARDWARE)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E.svg)](https://docs.ros.org/en/jazzy/)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.x-76B900.svg)](https://isaac-sim.github.io/IsaacLab/)

</div>

<p align="center">
  <img src="docs/media/real_walk.gif" width="190" alt="mcdog walking forward on a parquet floor">
  <img src="docs/media/real_sideways.gif" width="190" alt="mcdog walking sideways">
  <img src="docs/media/real_getup.gif" width="190" alt="mcdog getting up from lying on its side, then walking">
  <img src="docs/media/real_wave.gif" width="190" alt="mcdog waving with a front leg">
</p>
<p align="center"><sub>The real robot, 2026-11-26: walking, walking sideways, getting up from its side (recovery mode), the wave emote. More in <a href="docs/media/README.md">docs/media</a>.</sub></p>

> **Status: v0.1, first steps on hardware.** The robot is built and walks with a policy trained in
> Isaac Lab, driven from the phone web app or a PS5 controller. CAD, simulation (Isaac Lab, MuJoCo) and the
> robot software are in place. See the [roadmap](#roadmap).

## Highlights

| | |
|---|---|
| Size / mass | ≈ 270 × 250 mm footprint, ≈ 1.55 kg (all parts weighed), body ≈ 0.16 m above ground standing |
| Actuators | 12 × Feetech **STS3215 C018 (12 V, 30 kg·cm)** on one serial bus, 3 DoF per leg (HAA / HFE / KFE) |
| Range of motion | HAA ±45°, HFE ±90°, KFE ±135° (from the CAD export) |
| Frame | all load-bearing parts printed in PLA, every joint supported on both sides of the servo (horn + idler) |
| Brain | Raspberry Pi 5, BNO055 IMU, Waveshare Bus Servo Driver HAT (A), 3S LiPo |
| Software | `mcdog-servo` CLI for setup and calibration · ROS 2 Jazzy driver and controller · Isaac Lab RL tasks → ONNX policy on the Pi |

## Repository layout

```
mcdog/
├── config/              robot.yaml: servo IDs, signs, limits, poses, actuator model (single source of truth)
├── model/               mechanical design
│   ├── cad/             SolidWorks sources
│   ├── export/          raw SolidWorks → URDF export
│   ├── import.yaml      recipe: names, masses, limits, collisions applied on import
│   ├── print/           print-ready plates (3MF)
│   └── vendor/          models of bought parts (some must be downloaded, see its README)
├── hardware/            BOM, wiring, servo map
├── python/              `mcdog` package: STS3215 driver, calibration CLI, policy runtime
├── ros2/                ROS 2 packages (description, driver, control, bringup)
├── sim/isaaclab/        Isaac Lab extension `mcdog_lab`: tasks, training, export
├── sim/mujoco/          generated MuJoCo model with actuated joints, stand test
├── tools/               import_urdf.py (CAD export → description + MuJoCo), urdf_to_mjcf.py
└── docs/                guides: conventions, servo setup, simulation, deployment, safety
```

## Quick start

### 1. Try the servo tools without hardware

```bash
git clone https://github.com/chriremm/mcdog.git && cd mcdog
pip install -e "python[dev]"
mcdog-servo --virtual scan
mcdog-servo --virtual --yes calibrate
mcdog-servo --virtual monitor --once
```

### 2. Train a policy in Isaac Lab

Set up the conda environment with Isaac Sim 5.x + Isaac Lab once
([docs/setup-workstation.md](docs/setup-workstation.md)), then:

```bash
conda activate mcdog_lab && pip install -e "python[dev,sim]" -e sim/isaaclab
python sim/mujoco/stand_test.py                          # quick check in MuJoCo
python sim/isaaclab/scripts/check_asset.py --headless
python sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-v0 --headless
python sim/isaaclab/scripts/play.py  --task Mcdog-Velocity-Flat-Play-v0
```

→ [docs/simulation.md: your first training run](docs/simulation.md#your-first-training-run)

### 3. Build the robot and run it

1. Order the parts from the [BOM](hardware/BOM.md) and print the [parts](model/print/).
2. Set up the servos *before* assembly: `mcdog-servo assign`
   → [docs/servo-setup.md](docs/servo-setup.md)
3. Assemble ([docs/assembly.md](docs/assembly.md)), wire up ([hardware/wiring.md](hardware/wiring.md)),
   then `mcdog-servo calibrate` (joint by joint, also per leg: `calibrate LF`), `verify-signs` and `range-test`.
   > **Do not skip `verify-signs`.** The servo directions (`sign`) in `config/robot.yaml` are
   > confirmed on the reference robot, but they depend on how each horn is mounted. Check them on
   > your own build: a wrong sign makes a joint move the opposite way of what the policy commands.
4. Install ROS 2 Jazzy on the Pi and launch:

```bash
ros2 launch mcdog_bringup robot.launch.py deploy:=$HOME/policies/flat/deploy.yaml
ros2 launch mcdog_bringup teleop.launch.py      # gamepad: A stand, B walk, X sit, Y stop
# or on the phone: http://<robot>:8080  (joysticks, emotes, video)
```

→ [docs/deployment.md](docs/deployment.md). **Read [docs/safety.md](docs/safety.md) first.**

## How the pieces fit together

```mermaid
flowchart LR
    CAD["model/export + model/import.yaml"] --> IMP[tools/import_urdf.py]
    IMP --> DESC[ros2/mcdog_description<br/>mcdog.urdf + meshes]
    IMP --> MJ[sim/mujoco<br/>mcdog.xml]
    CFG[config/robot.yaml] --> SIM
    CFG --> DRV
    DESC --> SIM[Isaac Lab<br/>sim/isaaclab]
    SIM -->|policy.onnx + deploy.yaml| CTRL[mcdog_control<br/>policy_node]
    DESC --> RSP[robot_state_publisher]
    CTRL -->|/joint_commands| DRV[mcdog_driver<br/>servo_bridge]
    DRV -->|/joint_states| CTRL
    IMU[imu_bno055] -->|/imu/data| CTRL
    DRV <-->|STS protocol 1 Mbit/s| SERVOS[12 × STS3215]
```

Everything that describes the robot lives in two files: the **URDF** (geometry, masses,
limits) and **`config/robot.yaml`** (hardware mapping, actuator model, poses). Simulation,
servo tools and ROS 2 all read these, so the robot is described once.

## Documentation

| Guide | |
|---|---|
| [Workstation setup](docs/setup-workstation.md) | conda env, Isaac Sim / Isaac Lab, GPU notes, troubleshooting |
| [Conventions](docs/conventions.md) | frames, joint names, servo IDs, signs, units |
| [Model pipeline](docs/model-pipeline.md) | layout of `model/`, CAD → URDF export rules, importing the final model |
| [Assembly](docs/assembly.md) | build order, servo preparation, horn mounting |
| [Servo setup and calibration](docs/servo-setup.md) | `mcdog-servo` step by step, troubleshooting |
| [Simulation and training](docs/simulation.md) | Isaac Lab install, tasks, training, export |
| [Sim-to-real](docs/sim2real.md) | actuator identification, latency, gains, deployment checklist |
| [Deployment](docs/deployment.md) | Raspberry Pi 5, ROS 2 Jazzy, launch, services |
| [Web remote control](docs/web-control.md) | phone joysticks, modes, emotes, video stream |
| [Camera and SLAM recording](docs/camera.md) | camera on the phone, SLAM datasets (camera + IMU + leg odometry) |
| [SLAM on the robot](docs/slam.md) | ORB-SLAM3 live on the Pi with the fisheye camera, the concepts, next steps to navigation |
| [Odometry and closed-loop moves](docs/odometry.md) | leg odometry (feet + IMU, no camera), "1 m forward" / "turn 90°" in the web app, calibration test |
| [Safety](docs/safety.md) | LiPo, stands, e-stop, first power-up |
| [IMU dropouts](docs/imu-issue.md) | BNO055 on I2C stalled (~0.3 s); fixed: UART2 + burst reads in a reader thread. Walk test still to do |
| [Hardware](hardware/README.md) | [BOM](hardware/BOM.md), [wiring](hardware/wiring.md), [servo map](hardware/servo-map.md) |
| [Media](docs/media/README.md) | figures for the project website / showcase (e.g. servo step response: position vs PWM mode) |

## Roadmap

The goal: mcdog walks through the flat on its own and, with an arm on its back, picks things up
from the floor (socks first) and sorts them.

### Done

- [x] CAD model (SolidWorks) with URDF export, import recipe, MuJoCo model
- [x] Servo toolchain (IDs, calibration, tests, sysid) with virtual servos
- [x] Isaac Lab flat / rough velocity tasks + ONNX export
- [x] ROS 2 driver, policy runner, gamepad teleop
- [x] Real masses in the CAD / `model/import.yaml` (all parts weighed)
- [x] Servo directions (`sign`) confirmed on the built robot and written back to `config/robot.yaml`
- [x] First hardware build (2026-11-01) and measured actuator model ([`sysid/`](sysid/))
- [x] First sim-to-real walking policy (videos in [docs/media](docs/media/README.md))
- [x] Recovery policy: getting up from lying on its side
- [x] Phone web remote with emotes and pose editor, gamepad in the browser (e.g. PS5 controller)
- [x] Leg odometry (feet + IMU) and closed-loop moves ([docs/odometry.md](docs/odometry.md))

### 1. Walk better

- [ ] Test newer walking policies on the real robot
- [ ] Calmer body while walking and turning (a stable camera / LiDAR mount needs it)
- [ ] Fix the gait asymmetry (drift to the left when walking backwards)
- [ ] Faster servo bridge and higher position gain (`kp`), free and the first step

### 2. See and navigate (SLAM)

Cheapest first, so the concepts can be learned before buying hardware:

- [ ] Calibrate the fisheye camera (~130°, main camera) together with the BNO055 IMU (Kalibr, AprilGrid)
- [ ] Record bags on the robot and run visual-inertial odometry / SLAM offline (OpenVINS, ORB-SLAM3)
- [ ] Same test with the RealSense D405 as a global-shutter stereo comparison
- [ ] Fuse visual odometry with the leg odometry
- [ ] If the IMU limits it: a fast SPI IMU (ICM-42688) just for SLAM, the BNO055 stays for the policy
- [ ] Only then a better camera if needed (e.g. OAK-D Lite) with RTAB-Map
- [ ] Map the flat and drive to goals in it (ROS 2 Nav2), avoiding obstacles

### 3. Arm and gripper

- [ ] Small arm with gripper on the back (servo based, printed)
- [ ] Walking policy trained with the arm's mass and motion
- [ ] RealSense D405 on the arm for the close range (depth ~7-50 cm) to see and grab

### 4. Pick up and sort

- [ ] Detect objects on the floor (socks first) in the camera image
- [ ] Walk to the object, position the body, grab it with the arm
- [ ] Carry it to a drop place and sort it there (e.g. socks to the laundry)
- [ ] Do a whole tidy-up round through the flat on its own

### Open source release (V1)

- [ ] Printed calibration jig (`model/cad/jigs/`)
- [ ] ros2_control hardware interface (C++) as an alternative to the Python bridge
- [ ] Assembly guide with photos

## Contributing

Issues and pull requests are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## License

- **Software** (`python/`, `ros2/`, `sim/`, `tools/`, `config/`):
  [Apache License 2.0](LICENSE)
- **Hardware** (CAD, meshes, print files, BOM, wiring in `model/` and `hardware/`):
  [CERN-OHL-P-2.0](LICENSE-HARDWARE)
- Third-party content in `model/vendor/` keeps its own licence, see [NOTICE](NOTICE). The
  STS3215 servo model (GrabCAD, may not be redistributed) is not included,
  [`model/vendor/README.md`](model/vendor/README.md) says where to download them.
