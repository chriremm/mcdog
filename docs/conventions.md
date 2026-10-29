# Conventions

Every tool in this repository (import, Isaac Lab, MuJoCo, ROS 2, servo tools) relies
on these conventions. Do not deviate without updating all of them.

## Units

SI everywhere: m, kg, s, rad, N·m, V, °C. The CLIs take angles in **degrees** on the
command line. Files always use radians.

## Frames (REP-103 / REP-105)

- `base_link`: body frame from the CAD (centered, at the bottom of the body tray). **+x forward, +y left, +z up.**
- At the zero pose every link frame is **parallel to `base_link`** (all joint `rpy = 0`)
  and lies on its joint axis, in the mid-plane of the servo case.
- `imu_link`: fixed to `base_link`, pose in `config/robot.yaml → imu`.
- Quaternions: ROS messages are `(x, y, z, w)`, Isaac Lab and `mcdog.policy` use `(w, x, y, z)`.

## Legs, joints, links

| Leg | Name | x | y |
|---|---|---|---|
| left front | `LF` | + | + |
| right front | `RF` | + | − |
| left hind | `LH` | − | + |
| right hind | `RH` | − | − |

| Joint | Meaning | Axis (all legs) | q > 0 |
|---|---|---|---|
| `<leg>_HAA` | hip abduction/adduction | +x | foot moves to the robot's left |
| `<leg>_HFE` | hip flexion/extension | +y | leg swings backward |
| `<leg>_KFE` | knee flexion/extension | +y | shank swings backward |

Links per leg: `<leg>_hip` → `<leg>_thigh` → `<leg>_shank` → `<leg>_foot` (fixed joint
`<leg>_foot_fixed`, sphere collision at the foot center).

**Same axis on every leg**: the same joint angle gives the same rotation in `base_link`.
So mirrored legs need mirrored commands for mirrored motion, e.g. the stand pose
uses HAA = 0 and the same HFE/KFE on all legs, and an outward splay is +HAA left, −HAA right.

## Zero pose and stand pose

- **Zero** (q = 0): all legs straight down. This is the calibration pose.
- **Stand**: HAA 0, HFE +0.70, KFE −1.40 rad (`base_link` ≈ 0.16 m above ground), knees pointing
  backward. This is also the RL default pose.
- Poses are defined in `config/robot.yaml → poses`.

## Servos

- Bus IDs: legs LF, RF, LH, RH × joints HAA, HFE, KFE → IDs 1…12 ([servo map](../hardware/servo-map.md)).
- `q_servo = sign · q_urdf`. In ticks: `tick = zero_tick + sign · q · 4096 / 2π`, `zero_tick = 2048`.
- The homing offset in the servo EEPROM makes the zero pose read 2048, so the full
  ±180° around zero are usable without a wrap-around.
- Calibration (per robot) lives in `config/calibration.yaml` and is never committed.

## Canonical joint order

The order of `config/robot.yaml → joints` (LF_HAA, LF_HFE, LF_KFE, RF_HAA, …) is used for
`/joint_states`, logs and CSVs. Isaac Lab orders joints differently (breadth-first:
all HAA, then all HFE, …). The exported `deploy.yaml` stores the policy's order explicitly,
and the robot side maps **by name**, never by index.
