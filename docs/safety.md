# Safety

A 2 kg robot with 12 × 3 Nm servos can pinch fingers, break printed parts and throw itself
off a table. The LiPo is the most dangerous part.

## LiPo

- Charge only with a balance charger, in a LiPo bag, never unattended.
- Never discharge below 3.2 V/cell (9.6 V for 3S). The servos shut down at 9.5 V
  (`servo.eeprom.min_voltage`), `servo_bridge` warns below 10.0 V.
- Puffy, damaged or hot pack → stop using it, dispose of it properly.
- Fuse (15 A) directly at the battery lead, main switch reachable at all times.

## Working on the robot

- Setup and calibration with a **bench supply, 12 V, 3 A current limit**.
- All motion tests (calibrate, verify-signs, range-test, sysid, first stand) with the robot
  **on a stand, feet free**.
- Keep fingers out of the joints when torque is on. `Ctrl-C` in the tools switches torque off,
  so the robot drops onto the stand.
- Emergency stop: web app **STOP** (or space / Esc, gamepad **Y**), gamepad (joy_modes) **LB + RB**,
  `ros2 service call /servo_bridge/estop std_srvs/srv/SetBool "{data: true}"`, or the main switch.
  See [E-STOP](#e-stop).
- First walking tests on the floor with a soft surface and a tether. Expect falls.
- Watch the servo temperature (`mcdog-servo monitor`, `/diagnostics`). PLA near the servo cases
  softens around 55-60 °C. The software stops at 65 °C.

## Software limits (config/robot.yaml)

| | |
|---|---|
| EEPROM angle limits | URDF joint limits written into every servo by `calibrate`: a hardware stop |
| `safety.soft_limit_margin` | commands stay 0.05 rad inside the limits |
| `safety.command_timeout` | no command for 0.25 s → the bridge stops forwarding (servos hold) |
| `safety.max_temperature` | 65 °C → torque off |
| fall detection | tilt > 60 ° while walking → torque off (or the getting-up policy, if loaded) |

## E-STOP

The software emergency stop lives in `servo_bridge`, the last node before the servos, not in
a node of its own: an extra node would be one more process that can hang, and the torque can
only be switched where the bus is. So it also works when `policy_node` hangs.

- `servo_bridge/estop` (`std_srvs/SetBool`): `true` switches the torque off at once (retried
  every bus cycle if the write fails) and **latches**: joint commands and `~/enable true` are
  refused until `false` releases it. The torque stays off after the release; Stand again.
- `/estop` (`std_msgs/Bool`, transient local): the latched state. `policy_node` goes idle and
  refuses stand / walk / sit / recover while it is true; the web app shows a red banner.
- Triggered by the web app STOP (every device), gamepad LB + RB (joy_modes), or by hand:
  `ros2 service call /servo_bridge/estop std_srvs/srv/SetBool "{data: true}"`.
- Release: web app banner → **Release**, or the same call with `{data: false}`.

A software stop is no replacement for the main switch: with a crashed `servo_bridge` or a
dead Pi the servos hold their last goal. Keep the switch within reach.
