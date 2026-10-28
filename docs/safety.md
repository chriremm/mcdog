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
- Emergency stop: gamepad **Y** or **LB + RB** (torque off), `ros2 service call /policy_node/stop
  std_srvs/srv/Trigger`, or the main switch.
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
| fall detection | tilt > 60 ° while walking → torque off |
