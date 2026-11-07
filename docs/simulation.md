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
pip install -e "mcdog/python[dev,plot,sim]" -e mcdog/sim/isaaclab
```

The commands below use `./isaaclab.sh -p` (source install of Isaac Lab). With the pip
install above, plain `python` inside the environment does the same:
`python sim/isaaclab/scripts/train.py ...`.

## Tasks

| Task | Terrain | Use |
|---|---|---|
| `Mcdog-Velocity-Flat-v0` | plane | **start here**, first robot policy |
| `Mcdog-Velocity-Flat-Fast-Asym-v0` | plane | faster walking (speed curriculum up to 1 m/s), push recovery while standing, servo delay + torque-speed curve, critic with privileged base velocity. Train with `--max_iterations 4000` |
| `Mcdog-Velocity-Flat-Fast{,-Hist,-Gru}-v0` | plane | same as Fast-Asym with a plain critic / observation history / GRU memory (comparison variants; Hist and Gru need runtime changes before deployment) |
| `Mcdog-Velocity-Flat-Fast-NoImu-v0` | plane | Fast-Asym without IMU inputs in the policy (39 inputs), the critic keeps them |
| `Mcdog-Velocity-Flat-Crawl-v0` | plane | crawling: Fast-Asym around the crouch pose, base height target 0.09 m, up to 0.4 m/s. deploy.yaml carries the crouch pose as default_joint_pos (the controller has no crawl mode yet) |
| `Mcdog-Recovery-v0` | plane | separate getting-up policy: starts tilted (curriculum up to lying on the back), random joints, self-collisions on; ends in the stand pose. Needs the IMU. `Mcdog-Recovery-Full-v0` = all start orientations at once, for fine-tuning. Each episode starts with a random 0-1.5 s lying phase (servos give way). Gets up from belly / side / head-down, not yet from the back |
| `Mcdog-Velocity-Rough-v0` | scaled-down stairs, boxes, noise, slopes, curriculum | robustness |
| `...-Play-v0` | same, 50 robots, no pushes, no noise | evaluation / export |

What the policy sees and does (sim-to-real by design):

| | |
|---|---|
| observations | base angular velocity (IMU gyro), projected gravity (IMU), velocity command (vx, vy, wz), joint positions − stand pose, joint velocities, last action. **No** base linear velocity, **no** height scan |
| actions | 12 joint position offsets × 0.25 rad around the stand pose, 50 Hz (dt 5 ms × decimation 4) |
| actuator | `delayed_dc_motor`: PD (kp 4.4, kd 0.77 = the robot's PWM gains; joint friction 0.08 N·m, armature 0.01; fitted in PWM mode, [sim2real.md](sim2real.md#actuator-model-for-pwm-v3-fitted-2026-11-07)) clipped to the STS3215 torque-speed curve (2.94 Nm stall, 4.4 rad/s), command delay 0-10 ms per episode. Until 2026-11-07: kp 3.64, kd 0.64, armature 0.048, 30-70 ms (position mode) |
| randomization | friction, base mass (−0.1…+0.3 kg) and CoM (±1 cm), leg link masses (±15 %, inertia scaled) and CoMs (±5 mm), joint reset, pushes |
| commands | vx −0.3…0.4 m/s, vy ±0.2 m/s, wz ±0.8 rad/s (conservative start, raise once it walks) |
| rewards | Isaac Lab locomotion set (velocity tracking, air time, orientation, smoothness) + mcdog terms: larger torque penalty for small servos, joint speed, deviation from the stand pose, stand still at zero command, base height (flat) |

## Your first training run

All commands from the **repository root** with the Isaac environment active
(`conda activate mcdog_lab`, see [setup-workstation.md](setup-workstation.md)). Logs and
checkpoints are written to `logs/` in the current directory.

**1. Up to date and imported?**

```bash
git pull
python tools/import_urdf.py --check-only      # 0 error(s)? If model/ changed: run it without --check-only
```

**2. Does the robot stand?** First in MuJoCo (seconds, no GPU), then in Isaac Lab:

```bash
python sim/mujoco/stand_test.py                          # must end with "OK - the model stands"
python sim/isaaclab/scripts/check_asset.py --headless    # must end with "[mcdog] OK - ready to train"
```

`check_asset.py` prints joints, bodies and masses. Check that there are 12 joints and four
`*_foot` bodies. The first Isaac start takes several minutes (caches).

**3. Train on flat ground**

```bash
python sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-v0 --headless
```

Defaults: 4096 parallel robots, 1500 iterations. Lower `--num_envs 2048` on GPUs with < 12 GB.
For a quick test of the whole chain: `--max_iterations 50`.

**4. Watch the training** (second terminal): `tensorboard --logdir logs/rsl_rl`

| Curve | Good sign |
|---|---|
| `Train/mean_episode_length` | rises toward 1000 (= 20 s without falling) |
| `Episode_Reward/track_lin_vel_xy_exp` | rises, ≥ ~1.0 tracks the commands well (weight 1.5) |
| `Episode_Termination/base_contact` | falls toward 0 |
| penalty terms (`dof_torques_l2`, `action_rate_l2`, …) | stay small compared to the tracking rewards |

**5. Look at it and export**

```bash
python sim/isaaclab/scripts/play.py --task Mcdog-Velocity-Flat-Play-v0      # latest run, with viewer
```

This also writes `logs/rsl_rl/mcdog_flat/<run>/exported/policy.onnx` and `deploy.yaml`,
the two files the robot needs ([deployment.md](deployment.md)). Pick another run with
`--load_run <folder name>`.

**6. Next steps**

```bash
# rough terrain, starting from the flat policy
python sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Rough-v0 --headless --resume --load_run <flat run>
```

With a source install of Isaac Lab, prefix every `python` with `<path-to-IsaacLab>/isaaclab.sh -p`.

### When it does not learn

| What you see | What to do |
|---|---|
| episode length stays short, robot falls at once | `check_asset.py` / `stand_test.py` first: masses, collisions, stand pose |
| stands still, does not start walking | penalties too strong: halve `dof_torques_l2` or `stand_still` in `rough_env_cfg.py` |
| hectic trotting, jitter | `action_rate_l2` to −0.05 |
| drags its feet | `feet_air_time` weight up (0.5) |
| odd knee posture | `joint_deviation_all` to −0.05 |
| `CUDA out of memory` | `--num_envs 2048` or 1024 |

Report your curves and numbers in an issue. The training times here are expectations, not measurements.

## MuJoCo

`sim/mujoco/mcdog.xml` is generated together with the URDF (`tools/import_urdf.py`) and has a
position actuator per joint with the servo gains and torque limit, IMU sensors and a `stand`
keyframe. Use it for quick checks without a GPU:

```bash
python sim/mujoco/stand_test.py --view         # stand test with viewer
python -m mujoco.viewer --mjcf sim/mujoco/scene.xml   # free play: actuator sliders in the right panel
```

## What deploy.yaml contains

Everything the robot needs, so nothing is duplicated by hand: the policy joint order, the
default pose, action scale and clip, control dt, the observation terms with their
dimensions/scales/clips, command ranges and the actuator gains. `play.py` refuses to export
an observation the robot cannot produce.

## Tuning hints for a small robot

- Foot air time threshold is 0.25 s (default 0.5 s is for large robots).
- If it walks on its knees or splays the legs, increase `joint_deviation_haa` / `flat_orientation_l2`.
- If the real servos are slower or softer than simulated, fix the **actuator model** first
  ([sim2real.md](sim2real.md)), not the rewards.
- Self-collisions are off by default. Enable them in `mcdog_lab/assets/mcdog.py` once the
  final collision shapes are checked.
