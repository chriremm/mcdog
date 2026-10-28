# Assembly

> Photos and a step-by-step guide follow with the first hardware build. This page
> fixes the **order**, which matters for the servos.

## 0. Before you start

- Print all parts ([model/README.md](../model/README.md#print)) and set the heat-set inserts.
- Bench supply at **12 V, 3 A current limit** for everything below. No LiPo yet.
- Install the tools on a laptop or the Pi: `pip install -e python`.

## 1. Servos, before mechanical assembly

```bash
mcdog-servo assign            # one servo at a time: id, EEPROM defaults, center
```

The wizard asks for each joint in order (LF_HAA = 1 … RH_KFE = 12):
connect **only that servo**, press Enter. It sets the ID, writes the EEPROM defaults
(return delay 0, voltage and temperature limits, PID) and moves the shaft to the
center tick 2048. **Label the servo** with ID and joint name right away.

## 2. Horns at the center position

The horn spline has a tooth step of ≈ 14°. Mount every horn and idler disc while the servo
is at tick 2048, in the orientation of the **zero pose** (leg straight down):

```bash
mcdog-servo center 3          # holds servo 3 at 2048 until you press Enter
```

So the zero pose lands within a few degrees of the middle of the servo range, and
the full ±144° knee range is reachable without the encoder wrapping. The remaining
error is removed by the calibration.

## 3. Legs and body

Follow the joint construction in [model/generator/README.md](../model/generator/README.md#joint-construction):

1. Screw each servo to its cover strips, slide it into its cradle from the front.
2. Horn side first, then the idler side on its 9.8 mm standoff. Route the cables
   (≈ 6 mm bend room between standoff and arm).
3. Thigh halves with 2 × M3×50 through the web.
4. HAA servos into the hip blocks, forks onto the tray.
5. Wiring: one bus chain per leg, HAA → HFE → KFE ([wiring](../hardware/wiring.md)).

## 4. Calibration and tests

Robot on a stand, feet free ([safety](safety.md)):

```bash
mcdog-servo scan              # all 12 present?
mcdog-servo calibrate         # legs straight down -> homing offsets + angle limits
mcdog-servo verify-signs      # direction of every joint
mcdog-servo range-test        # slow, low-torque sweep
mcdog-servo pose stand        # first stand, still on the stand
```

Details: [servo-setup.md](servo-setup.md). Then measure the actuators for the
simulation: [sim2real.md](sim2real.md).
