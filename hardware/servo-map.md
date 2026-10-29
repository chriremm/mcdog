# Servo map

IDs, signs and chains as configured in [`config/robot.yaml`](../config/robot.yaml).
Label every servo with **ID and joint name** while running `mcdog-servo assign`.

| ID | Joint | Leg | Function | Servo case on | Horn + idler on | + direction (q > 0) | Sign |
|---:|---|---|---|---|---|---|---:|
| 1 | LF_HAA | left front | hip ab/adduction | hip block | body fork | foot moves left (outward) | −1 |
| 2 | LF_HFE | left front | hip flexion | hip block | thigh | leg swings backward | −1 |
| 3 | LF_KFE | left front | knee | shank | thigh | shank swings backward | −1 |
| 4 | RF_HAA | right front | hip ab/adduction | hip block | body fork | foot moves left (inward) | −1 |
| 5 | RF_HFE | right front | hip flexion | hip block | thigh | leg swings backward | +1 |
| 6 | RF_KFE | right front | knee | shank | thigh | shank swings backward | +1 |
| 7 | LH_HAA | left hind | hip ab/adduction | hip block | body fork | foot moves left (outward) | +1 |
| 8 | LH_HFE | left hind | hip flexion | hip block | thigh | leg swings backward | −1 |
| 9 | LH_KFE | left hind | knee | shank | thigh | shank swings backward | −1 |
| 10 | RH_HAA | right hind | hip ab/adduction | hip block | body fork | foot moves left (inward) | +1 |
| 11 | RH_HFE | right hind | hip flexion | hip block | thigh | leg swings backward | +1 |
| 12 | RH_KFE | right hind | knee | shank | thigh | shank swings backward | +1 |

- **Sign**: `q_servo = sign · q_urdf`. All horns point inward (toward the body or the leg
  center) and the cable plugs outward, so mirrored joints have opposite signs. The values
  come from the horn orientation of an earlier design (all horns inward) and are **not yet
  confirmed for the current CAD model**. `mcdog-servo verify-signs` checks them on the real
  robot and fixes them in the calibration file.
- **Chain per leg**: distribution board → HAA → HFE → KFE.
- **Zero pose** (q = 0): all legs straight down. Before mounting a horn, center the
  servo with `mcdog-servo center <id>` and fit the horn as close as the spline allows. The
  rest is calibrated in software.
