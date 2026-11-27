# Gait symmetry: why does mcdog not walk straight?

When the robot drifts sideways or turns although the command is "straight ahead", there are
three suspects:

1. **The policy itself**: its gait is not mirror-symmetric. Then the clean simulated robot drifts
   as well.
2. **Calibration / hardware**: joint zero offsets, a crooked IMU board, gyro bias, backlash, one
   weaker servo, a foot with less grip. The policy only sees the encoders and the IMU; a joint
   that reads 2 deg too much puts that foot somewhere else than the policy thinks.
3. **The command**: a gamepad stick is never exactly centred (2026-11-26: vy -0.01 m/s together
   with vx 0.2 m/s, i.e. 3 deg off course before the robot does anything wrong).

The tools record the robot and the simulation the same way and compute the same numbers, so they
can be compared.

## Tools

| what | where |
| --- | --- |
| recorder on the robot | `tools/gait_symmetry_record.py` |
| analysis (robot and sim) | `tools/gait_symmetry.py`, `python/mcdog/gait_symmetry.py` |
| simulation | `sim/isaaclab/scripts/gait_symmetry_sim.py` |

### Simulation

```bash
python sim/isaaclab/scripts/gait_symmetry_sim.py --headless \
    --task Mcdog-Velocity-Flat-Gait-PwmV31AirVar-Play-v0 \
    --checkpoint_path logs/rsl_rl/mcdog_gait/2026-11-18_11-17-00_v31_airvarb/model_53099.pt \
    --out logs/gait_symmetry/sim_v7.8.npz
python3 tools/gait_symmetry.py sim  logs/gait_symmetry/sim_v7.8.npz     # the clean robot
python3 tools/gait_symmetry.py sens logs/gait_symmetry/sim_v7.8.npz     # what each error does
```

31 robots in one run (2 min, small next to a training): one clean robot, and 30 robots that each
have one known error: +-2 deg calibration error on one of the 12 joints, gyro z bias +-0.5 deg/s,
IMU board +-2 deg in roll or pitch. No domain randomisation, no pushes, no noise, the same
scripted command for all (stand, forward 0.2 m/s, backward 0.15 m/s, forward 0.4 m/s), open
loop (no heading hold). `--perturb` picks other errors, e.g. `--perturb cal:LF_HAA:+0.05,...`
with tiny errors shows how much the result scatters on its own.

### Robot

The robot stack must run (mcdog service). The recorder only listens, except with `--drive`.

```bash
source ~/mcdog/tools/ros_env.sh
cd ~/mcdog
python3 tools/gait_symmetry_record.py --label stand --secs 20                 # standing
python3 tools/gait_symmetry_record.py --label fwd20 --drive 0.2 --secs 10     # sends vx itself
python3 tools/gait_symmetry_record.py --label back15 --drive -0.15 --secs 8
python3 tools/gait_symmetry_record.py --label free --secs 60                  # you drive
```

`--drive` waits for walk mode (press Walk in the web app), then sends exactly vx with vy = wz = 0
for `--secs`, ramps down and records 2 s more. Do not touch the gamepad / web remote meanwhile.
The e-stop in the web app works as always. Recorded: `/servo_bridge/actuator` (every control
cycle: target and measured angle, velocity, PWM duty), `/imu/data`, `/cmd_vel`, the policy mode,
the leg odometry, plus policy, git revision and `config/calibration.yaml`.

The IMU sees turning, but not a sideways drift. For that, mark the start on the floor, put the
robot on a line (tiles, tape), and measure where it ends: `--note "lateral +12 cm after 2 m"`.

```bash
python3 tools/gait_symmetry.py robot logs/gait_symmetry/fwd20.npz
python3 tools/gait_symmetry.py compare logs/gait_symmetry/fwd20.npz logs/gait_symmetry/sim_v7.8.npz
python3 tools/gait_symmetry.py stand logs/gait_symmetry/stand.npz --sim logs/gait_symmetry/sim_v7.8.npz
```

## What the numbers mean

Per stretch of constant command (the first 1.5 s after a change are cut off):

* **yaw** deg, deg/s and **deg/m** (+ = to the left), from the IMU (sim: ground truth); per metre
  of measured distance (sim) or commanded distance (robot, `yaw_per_m_cmd`).
* **lateral** m per m walked (sim: ground truth; robot: leg odometry, which cannot see foot slip).
* per leg: stride period, **duty** factor, **phase** against LF (trot: RH ~0, RF / LH ~0.5),
  **stroke** = how far the foot moves backwards under the body during the stance (step length
  relative to the body), touchdown / lift-off x, foot y, swing height, stance height.
* per joint: mean angle (as the encoder reads it), mean target, range, tracking error (target -
  measured) mean and RMS, mean load (robot: from the PWM duty, `stall * duty - stall / v_max * qd`).
* **asymmetry**: left minus mirrored right (HAA mirrors with -1), front minus hind.

Contact on the robot is estimated from the joint angles and the IMU: the foot's height in the
gravity frame against that leg's own low / high level. In the sim the force sensor is used; the
kinematic estimate agrees within a few percent of duty (checked on the sim data).

### Standing check

On a level floor all four feet stand at the same height. From the encoders (leg kinematics) and the
IMU:

* **IMU tilt vs kinematic tilt**: the body tilt as the IMU sees it and as the four feet say it. A
  difference is an IMU mounting error or a calibration error (in the clean sim they agree to
  0.01 deg).
* **twist** (LF+RH diagonal vs RF+LH): a plane has none, so only leg calibration / leg length can
  cause it. Small: a 2 deg error on one joint gives 0.3-1 mm twist and 1-3 mm foot height error.
* gyro bias (should be ~0: the BNO055 calibrates itself), joint tracking error and load per leg.

The load split in stand is not a good calibration signal: four legs on the floor are statically
indeterminate, the clean sim already carries 0.07 / 0.17 / 0.28 / 0.20 N*m on the LF / RF / LH /
RH knees.

## Results 2026-11-26

**The walk is chaotic.** In the sim, 0.05 deg calibration error on one joint already changes the
yaw drift of a 10 s run by +-5 deg/m. One run says little: compare the mean of several runs with
the scatter of the sim (`--perturb noise:30`, 31 robots with tiny errors). A +-2 deg error per
joint (`--perturb all`) widens that scatter only a little.

Sim, open loop, 31 robots each (`noise:30`), mean +- std; yaw + = left, lateral + = left:

| policy | fwd 0.2 yaw deg/m | fwd 0.2 lateral mm/m | back 0.15 yaw | back 0.15 lateral | fwd 0.4 yaw | fwd 0.4 lateral |
| --- | --- | --- | --- | --- | --- | --- |
| v7.7_1118_smooth | -2.9 +- 4.8 | -25 +- 84 | -10.0 +- 6.3 | +105 +- 77 | -4.7 +- 5.2 | -59 +- 96 |
| v7.8_1118_airvar | -4.6 +- 3.9 | -40 +- 75 | -2.0 +- 5.1 | +64 +- 71 | -0.7 +- 3.8 | +47 +- 84 |

So the policy has a drift of its own (v7.8 forward: a few deg/m to the right), but small against
the scatter. The sim robot also walks slower than commanded (0.165 m/s at 0.2, 0.25 at 0.4).

The robot (LiDAR shake test recording, v7.7, gamepad, IMU yaw per commanded metre):

* forward 0.2 m/s: -4.3, +1.0; forward 0.4 m/s: 0.0, -2.8, -1.3 deg/m: inside the sim scatter.
* backward 0.15 m/s: +18.3, +18.9, +16.2 deg/m (0.3 m/s: +19.0, +10.7), always to the LEFT. The sim
  turns right (-10 +- 6). That is ~4 standard deviations per run: something on this robot, not
  the policy's own drift.
* standing: gyro bias ~0 (0.002 deg/s), body roll -1.2 deg, pitch -2.7 deg (IMU).
* the gamepad sends vy ~ -0.01 m/s with "straight ahead" (2-4 deg off course by itself).
