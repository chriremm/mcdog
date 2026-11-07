# IMU dropouts (BNO055 on I2C) — fixed with UART2 and a new driver

Status: **fixed on the bench** (2026-11-07): BNO055 on **UART2** of the Pi 5 and a new driver
(`python/mcdog/bno055.py`, see [the fix as built](#the-fix-as-built-2026-11-07)). Still to do: the
walk test under servo load (see Verification).

This page is written so that someone (or another agent) picking this up has everything:
symptoms, evidence, cause, what was tried, the current state of the robot, the fix and how
to verify it.

## Hardware involved

| Part | Details |
|---|---|
| IMU | Bosch **BNO055** on the **DFRobot Fermion SEN0374** breakout ([wiki](https://wiki.dfrobot.com/sen0374/), [pinout + PS table](https://wiki.dfrobot.com/sen0374/docs/21868), [BNO055 datasheet](https://dfimg.dfrobot.com/wiki/21796/SEN0374_bno055-intelligent-9-axis-sensor_datasheet_v1.pdf), [board schematic](https://dfimg.dfrobot.com/wiki/21796/SEN0374_bno055-intelligent-9-axis-sensor_schematics_v1.pdf)) |
| Computer | Raspberry Pi 5, Waveshare Bus Servo Driver HAT (A) on the 40-pin header |
| Current wiring (I2C) | VCC → pin 1 (3.3 V), GND → pin 6, SDA → pin 3 (GPIO2), SCL → pin 5 (GPIO3) |
| Driver | `ros2/mcdog_driver/mcdog_driver/imu_bno055.py` (Adafruit `adafruit_bno055`, IMUPLUS mode, 100 Hz), config `config/robot.yaml → imu` |
| Consumer | `policy_node`: no `imu/data` for `imu_timeout` (0.2 s) → walking stops and holds the stand pose (or switches to the no-IMU fallback policy if one is installed) |

## Symptoms

- While **walking**, `/imu/data` stops for **~0.33 s** (always about the same length) 2-6 s after
  the walk starts. The policy node logs
  `IMU LOST: no imu/data for 0.33 s - walking stopped, holding the stand pose` and the robot
  just stands. The user saw this as "the robot does not walk / gets stuck".
- Once the IMU node **hung completely for ~90 s** (2026-11-07 ~05:56 Pi time, during the first
  real test of policy `g4f_asym`). Most of that test therefore ran without IMU.
- After one restart the node published at 100 Hz but the policy node received nothing until
  the stack was restarted again.
- **Standing still** (servos holding, little current) the IMU runs cleanly at 100 Hz. The
  dropouts only appear when the servos work (walking).
- The IMU node itself logs **no read error** during the 0.33 s gaps: the I2C read does not fail,
  it **blocks** and then returns.

Counted on 2026-11-07: 6 `IMU LOST` events in one session (`journalctl -u mcdog | grep "IMU LOST"`).

## Cause

The BNO055 uses **I2C clock stretching** (it holds SCL low while it prepares data), longer
than the Raspberry Pi I2C controller handles cleanly. This is a long-known BNO055 + Raspberry
Pi problem. A stretched / disturbed transfer ends in a bus timeout and recovery (the fixed
~0.33 s), in the worst case the bus hangs until the sensor is set up again (the 90 s).
That it happens under servo load suggests electrical disturbance from the servo currents
(ground bounce, coupling into SDA/SCL) triggers the bad transfers; the clock stretching is
what turns them into long stalls.

## What was tried

| Change | Result |
|---|---|
| I2C clock 100 kHz → **50 kHz** (`dtparam=i2c_arm_baudrate=50000` in `/boot/firmware/config.txt`, backup `config.txt.bak-2026-11-07` next to it) | **not enough**: still 0.33 s gaps while walking. IMU rate dropped to ~84 Hz (longer transfers) |
| `imu_timeout` 0.2 → **0.6 s** in `policy_node.py` | workaround only: the robot walks through the gaps on stale IMU values. **Changed locally on the Pi only, NOT committed** (`git diff` on the Pi shows it). Revert after the fix |

## Fix (decided): BNO055 over UART2

UART has no clock stretching. The BNO055 supports UART natively; the protocol is selected by
pins PS1 / PS0 (on the SEN0374 silkscreen **PS1 / PS2**) at power-up:

| SEN0374 PS1 | SEN0374 PS2 | Interface |
|---|---|---|
| 0 | 0 | I2C (default: PS1 has a 10 kΩ pull-down on the board) |
| **1** | **0** | **UART, 115200 baud, 8N1** |

In UART mode the I2C pins change role (BNO055 datasheet, pin table COM0/COM1):
**SDA = sensor TX**, **SCL = sensor RX**. COM3 (= ADDR on the board) must stay low (default).

The Pi's usual UART0 (GPIO14/15, pins 8/10) is used by the HAT (it goes to the HAT's ESP32),
so the IMU goes on the Pi 5's **UART2: GPIO4 = TX (pin 7), GPIO5 = RX (pin 29)**. According
to the HAT schematic the HAT does not use GPIO4/5; **verify on the robot before enabling**
(see below). Alternatives if they are taken: UART3 GPIO8/9 (pins 24/21), UART4 GPIO12/13
(pins 32/33), overlays `uart3-pi5` / `uart4-pi5`.

### Hardware steps (robot off, battery unplugged)

1. Wire **PS1 → VCC** on the IMU board (jumper; or a short wire if PS1 is a pad). Leave PS2
   alone. PS1 is read only at power-up.
2. Rewire the data lines:

| IMU board | before (I2C) | after (UART2) |
|---|---|---|
| VCC | pin 1 (3.3 V) | unchanged |
| GND | pin 6 | unchanged |
| SDA (sensor TX) | pin 3 | **pin 29** (GPIO5, UART2 RX) |
| SCL (sensor RX) | pin 5 | **pin 7** (GPIO4, UART2 TX) |

### Software steps (on the Pi, after the hardware change)

1. Check GPIO4/5 are free: `pinctrl get 4,5`, then switch the internal pulls
   (`pinctrl set 4 ip pu`, read, `pinctrl set 4 ip pd`, read; same for 5). A free pin follows
   the pull, a pin driven by something else does not. (With the IMU already on them, do this
   before rewiring, or expect GPIO5 to be driven by the sensor's TX idle-high.)
2. `/boot/firmware/config.txt`: add `dtoverlay=uart2-pi5` → device `/dev/ttyAMA2`. The I2C
   lines (`dtparam=i2c_arm=on`, `i2c_arm_baudrate=50000`) can stay; nothing else uses them.
   Reboot.
3. `config/robot.yaml → imu`: `interface: uart`, `uart_port: /dev/ttyAMA2`. The driver already
   supports UART (`adafruit_bno055.BNO055_UART`). The user `mcdog` must be in group `dialout`.
4. Revert the local `imu_timeout` change on the Pi
   (`git checkout ros2/mcdog_control/mcdog_control/policy_node.py`), rebuild, restart.
5. Update `hardware/wiring.md` (Raspberry Pi 5 table and the note "keep the IMU on I2C").

### Verification

- `ros2 topic hz /imu/data` ≥ 50 Hz steady (the policy runs at 50 Hz; the Adafruit UART
  driver reads quaternion, gyro and acceleration in three transactions, ~100 Hz may not be
  reached — 50 Hz is enough, set `imu.rate` accordingly).
- Walk test (`walk_run.sh`-style: 8 s forward, 8 s back at 0.15 m/s, see
  `tools/stand_jitter.py`) **with `imu_timeout` back at 0.2 s**: no `IMU LOST` in
  `journalctl -u mcdog`, several runs, also the longer `tools/actuator_excite.py walk` program.
- Check tilt sign / axes once (lean the robot forward: `projected_gravity` x changes as before);
  the sensor frame does not depend on the bus, but confirm.

## The fix as built (2026-11-07)

Hardware: PS1 → VCC on the SEN0374, SDA pad (sensor TX) → pin 29 (GPIO5), SCL pad (sensor RX) →
pin 7 (GPIO4), VCC / GND unchanged. `dtoverlay=uart2-pi5` in `/boot/firmware/config.txt`, **on its
own line**: config.txt has no end-of-line comments, `dtoverlay=uart2-pi5  # ...` silently loads
nothing. Then `/dev/ttyAMA2` exists. Without PS1 high the sensor stays on I2C (0x28 answers);
with it, 0x28 is gone from `i2cdetect`, which is the first check that the mode switch worked.

Driver (`mcdog.bno055`, used by `imu_bno055`):

| | |
|---|---|
| protocol | own UART register protocol, **one burst read** of 0x08..0x27 (accel, gyro, quaternion) per sample; retries on `BUS_OVER_RUN` / no reply |
| reader | a **background thread** reads as fast as `imu.rate`; the ROS timer only publishes the latest sample, once. A blocking or failing read never stops the node, it shows up as a gap on `/imu/data` (the policy node's `imu_timeout` catches it), never as frozen data |
| recovery | no valid sample for `imu.reopen_after` (0.1 s): port opened and sensor set up again; 1 s grace after each setup while the fusion starts |
| stamps | `header.stamp` = time the read started |
| fallback | `imu.interface: i2c` uses the same reader with the Adafruit I2C driver |

Measured on the Pi (Adafruit `BNO055_UART` for comparison):

| | samples/s | slowest sample |
|---|---|---|
| Adafruit driver over UART (one transaction per value, mode read each time) | 16 | 115 ms |
| burst read over UART | **198** | 6.5 ms |
| I2C at 50 kHz (before) | 83 | stalls of 0.2-0.33 s |

The I2C stalls were not limited to walking: some happened idle (torque off) and once 3 s after
start, so servo current was a trigger but not the only one. The old driver read in the ROS timer
itself, so one blocking read stopped publishing; that is what the background reader removes for
any bus.

## Further improvements (independent of the bus)

- ~~Burst read~~, ~~separate reader thread~~, ~~reopen after 0.1 s~~: done (above).
- Long term: an IMU without these issues (e.g. ICM-42688 / ICM-20948 over SPI, or BNO085 over
  UART-RVC).

## Related

- `hardware/wiring.md` (Raspberry Pi 5 table, clock-stretching note)
- `docs/deployment.md` (start at boot, `imu_timeout`, fallback policy without IMU)
- `logs/tuning/journal.md` (local, not in git): measurements of 2026-11-07
