# Simulation and training (Isaac Lab)

The Isaac Lab extension lives in [`sim/isaaclab/`](../sim/isaaclab). It spawns the robot
**directly from the description URDF** and takes the actuator model and poses from
`config/robot.yaml`. A new URDF import is all it takes to train on a new design.

## Install

Step by step, including the conda environment and the RTX 50xx notes:
[setup-workstation.md](setup-workstation.md). In short:

```bash
conda create -n mcdog_lab python=3.11 -y && conda activate mcdog_lab
pip install "isaacsim[all,extscache]==5.*" --extra-index-url https://pypi.nvidia.com
git clone https://github.com/isaac-sim/IsaacLab.git && (cd IsaacLab && ./isaaclab.sh --install)
pip install -e "mcdog/python[dev,plot]" -e mcdog/sim/isaaclab
```

The commands below use `./isaaclab.sh -p` (source install of Isaac Lab). With the pip
install above, plain `python` inside the environment does the same:
`python sim/isaaclab/scripts/train.py ...`.

## Tasks

| Task | Terrain | Use |
|---|---|---|
| `Mcdog-Velocity-Flat-v0` | plane | **start here**, first robot policy |
| `Mcdog-Velocity-Rough-v0` | scaled-down stairs, boxes, noise, slopes, curriculum | robustness |
| `...-Play-v0` | same, 50 robots, no pushes, no noise | evaluation / export |

What the policy sees and does (sim-to-real by design):

| | |
|---|---|
| observations | base angular velocity (IMU gyro), projected gravity (IMU), velocity command (vx, vy, wz), joint positions − stand pose, joint velocities, last action. **No** base linear velocity, **no** height scan |
| actions | 12 joint position offsets × 0.25 rad around the stand pose, 50 Hz (dt 5 ms × decimation 4) |
| actuator | `DCMotorCfg`: PD (kp, kd from `robot.yaml`) clipped to the STS3215 torque-speed curve (2.94 Nm stall, 4.4 rad/s). Optionally `delayed_pd` with the measured latency |
| randomization | friction, base mass (−0.1…+0.3 kg), CoM, joint reset, pushes |
| commands | vx −0.3…0.4 m/s, vy ±0.2 m/s, wz ±0.8 rad/s (conservative start, raise once it walks) |
| rewards | Isaac Lab locomotion set (velocity tracking, air time, orientation, smoothness) + mcdog terms: larger torque penalty for small servos, joint speed, deviation from the stand pose, stand still at zero command, base height (flat) |

## Workflow

```bash
# 1. does the asset stand? (after every URDF import)
./isaaclab.sh -p /path/to/mcdog/sim/isaaclab/scripts/check_asset.py --headless

# 2. train (~1500 iterations flat, 4096 envs: about 20-40 min on an RTX 4090)
./isaaclab.sh -p /path/to/mcdog/sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-v0 --headless

# 3. watch it and export policy.onnx + deploy.yaml
./isaaclab.sh -p /path/to/mcdog/sim/isaaclab/scripts/play.py --task Mcdog-Velocity-Flat-Play-v0

# resume / fine-tune on rough terrain
./isaaclab.sh -p .../train.py --task Mcdog-Velocity-Rough-v0 --headless --resume --load_run <run>
```

Logs: `logs/rsl_rl/mcdog_flat/<date>/` (TensorBoard: `tensorboard --logdir logs/rsl_rl`).
Export: `logs/rsl_rl/mcdog_flat/<date>/exported/{policy.onnx, deploy.yaml}`.

Training numbers in this guide are expectations, not measurements. Please report yours.

## What deploy.yaml contains

Everything the robot needs, so nothing is duplicated by hand: the policy joint order, the
default pose, action scale and clip, control dt, the observation terms with their
dimensions/scales/clips, command ranges and the actuator gains. `play.py` refuses to export
an observation the robot cannot produce.

## Tuning hints for a 2 kg robot

- Foot air time threshold is 0.25 s (default 0.5 s is for large robots).
- If it walks on its knees or splays the legs, increase `joint_deviation_haa` / `flat_orientation_l2`.
- If the real servos are slower or softer than simulated, fix the **actuator model** first
  ([sim2real.md](sim2real.md)), not the rewards.
- Self-collisions are off by default. Enable them in `mcdog_lab/assets/mcdog.py` once the
  final collision shapes are checked.
