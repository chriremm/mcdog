# Servo setup and calibration (Feetech STS3215)

`mcdog-servo` (from `pip install -e python`) does everything from a brand-new servo to
a calibrated robot. Every command takes `--virtual` to try it without hardware, and
`--port` / `--config` / `--calibration` to override the defaults from `config/robot.yaml`.

## The STS3215 in 30 seconds

| | |
|---|---|
| Protocol | Feetech SCS/STS, half-duplex TTL serial, factory 1 Mbit/s, factory ID 1 |
| Position | 12-bit magnetic encoder, 4096 ticks / rev (0.088°) |
| Registers | EEPROM (ID, baud, limits, PID, homing offset; locked, unlock with `LOCK = 0`) and SRAM (torque enable, goal, torque limit, present position/speed/load/voltage/temperature) |
| Feedback | position, speed, load (0.1 % of max), voltage (0.1 V), temperature (°C), current |
| Speed-up | `RETURN_DELAY = 0` (factory 500 µs per reply). `assign` / `configure` set it |

The full control table: `python/mcdog/servo/registers.py`, live values: `mcdog-servo dump <id>`.

## Commands

| Command | What it does |
|---|---|
| `scan [--all-bauds]` | list servos (ID, model, position, voltage) |
| `ping <id>`, `dump <id>` | check one servo / print its whole control table |
| `set-id <old> <new>`, `set-baud <id> <rate>` | low-level, only one servo on the bus |
| `assign [joints]` | wizard for new servos: ID, EEPROM defaults, center |
| `configure [joints]` | write the EEPROM defaults from `robot.yaml → servo.eeprom` again |
| `center [ids]` | hold the center tick (2048) to mount the horns |
| `calibrate [joints]` | zero pose → homing offsets + angle limits → `config/calibration.yaml` |
| `verify-signs [joints]` | move every joint +15°, you confirm the direction, wrong signs are fixed |
| `range-test [joints]` | slow sweep through 80 % of each range at 35 % torque, detects blocking |
| `monitor` | live table: angle, speed, torque, voltage, temperature |
| `torque on/off [joints]`, `move <joint> <deg>`, `pose <name>` | manual control |

Joint selections accept names (`LF_KFE`), legs (`LF`), types (`KFE`) or IDs (`3`).

## Calibration in detail

1. Torque off, robot on its stand.
2. Hold all legs in the **zero pose**: straight down, hip ab/adduction 0. A printed
   calibration jig (planned in `model/cad/jigs/`) makes this repeatable. Without one, use
   a square against the body side and the floor.
3. `mcdog-servo calibrate`. For each servo it
   - clears the homing offset, reads the raw position,
   - writes `HOMING_OFFSET = raw − 2048` (EEPROM), so the zero pose now reads 2048,
   - verifies the reading (fails loudly if the firmware uses another offset convention),
   - writes the URDF joint limits as EEPROM angle limits, a hardware stop that also
     holds when the software misbehaves,
   - saves `config/calibration.yaml` (offset, sign, zero tick per joint).
4. `mcdog-servo verify-signs`. For every joint, the tool tells you what +15° must look
  like (e.g. "the whole leg swings BACKWARD"). Answer `n` and the sign is flipped in
   the calibration and the limits are rewritten.

> The signs in `config/robot.yaml` come from the horn orientation of an earlier design and
> are **not yet confirmed** for the current CAD model. Run `verify-signs` on every build. Once
> a build is confirmed, copy the signs from `config/calibration.yaml` into `config/robot.yaml`
> so the next builds start from correct values.

Re-calibrate after re-mounting a horn, after replacing a servo or after a URDF import
with new limits. Calibrate a single joint with `mcdog-servo calibrate LF_KFE`.

## Troubleshooting

| Symptom | Check |
|---|---|
| `scan` finds nothing | power on? adapter port (`ls /dev/ttyACM* /dev/ttyUSB*`)? try `scan --all-bauds`; only data + GND from the adapter, common GND |
| several servos with ID 1 | new servos all have ID 1: connect them one at a time (`assign`) |
| timeouts on some IDs | cable chain, connector seated? `RETURN_DELAY` set to 0 on all? (`configure`) |
| `calibrate` says reading ≠ 2048 | firmware with a different offset convention: report your `FIRMWARE_MAJOR/MINOR` (`dump`) in an issue |
| joint stops early in `range-test` | collision or cable, horn mounted one tooth off, wrong sign (`verify-signs`) |
| voltage error bit / servo limp | supply below `min_voltage` (9.5 V) or above `max_voltage`, check under load |
| hot servos (> 60 °C) | PLA near the case softens: reduce stand time, check for mechanical binding |
