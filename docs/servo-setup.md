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
| `assign [joints]` | wizard for new servos: ID, EEPROM defaults (nothing moves) |
| `configure [joints]` | write the EEPROM defaults from `robot.yaml → servo.eeprom` again |
| `center [ids]` | hold the center tick (2048) to mount the horns |
| `calibrate [joints]` | joint by joint: zero position → homing offset + angle limits → `config/calibration.yaml` |
| `verify-signs [joints]` | move every joint +15°, you confirm the direction, wrong signs are fixed |
| `range-test [joints]` | slow sweep through 80 % of each range at 35 % torque, detects blocking |
| `monitor` | live table: angle, speed, torque estimate, motor current, voltage, temperature |
| `mirror [--control]` | torque off, the MuJoCo model follows the legs you move by hand. `--control`: the actuator sliders in MuJoCo drive the real joints (35 % torque, 1 rad/s). Needs `pip install -e "python[sim]"` |
| `torque on/off [joints]`, `move <joint> <deg>`, `pose <name>` | manual control |

Joint selections accept names (`LF_KFE`), legs (`LF`), types (`KFE`) or IDs (`3`).

## One leg at a time

The robot does not have to be complete. Every command that works on joints only uses the
servos that answer, and says so (`note: 3/12 servos answer, working with LF_HAA, …`).
Calibrating a leg later keeps the calibration of the legs done before.

Example: only the left front leg is built, servos still brand new (all ID 1).

```bash
# 0. bench supply 12 V, current limit ~3 A; adapter / HAT bus port on USB
mcdog-servo scan --all-bauds          # new servos answer as ID 1 at 1 Mbit/s

# 1. IDs: connect ONE servo at a time (unplug the chain), the wizard asks for each joint
mcdog-servo assign LF                 # LF_HAA -> 1, LF_HFE -> 2, LF_KFE -> 3, EEPROM defaults

# 2. reconnect the chain, all three should answer
mcdog-servo scan                      # ids 1, 2, 3

# 3. zero positions, joint by joint (HAA, HFE, KFE): align, Enter, next joint
mcdog-servo calibrate LF

# 4. directions, range, live values (leg hanging free!)
mcdog-servo verify-signs LF
mcdog-servo range-test LF --base-pose zero
mcdog-servo monitor
mcdog-servo mirror                    # move the leg by hand, the MuJoCo model must follow
mcdog-servo mirror --control          # the other way round: sliders in MuJoCo move the leg
mcdog-servo move LF_KFE -45           # single moves
mcdog-sysid suite LF_KFE --q0 -45     # actuator identification for the simulation
```

`--base-pose zero` keeps the other joints of the leg straight while one joint sweeps.
The horns do not have to be mounted at exactly the center tick: the homing offset can
compensate any mounting angle. Mounting near the center (`mcdog-servo center`) only keeps the
offset small. Try the whole sequence without hardware: add `--virtual --virtual-legs LF`.

## Motor current and current-based calibration

The STS3215 reports its motor current (`Present_Current`, 6.5 mA per unit, shown in
`mcdog-servo monitor` in A) and a load estimate (`Present_Load`, 0.1 % of maximum, shown as
`tau[Nm]`). Both are servo-internal estimates, good for plausibility, protection and
system identification, not a precise torque sensor.

**Calibrating with the current (hard-stop homing)** would work like this: drive each joint
slowly with a low torque limit against a mechanical end stop, detect the current/load rise,
and set the zero from the known angle of that stop. It is **not the default here** because:

- the encoder is absolute (12 bit, single turn): the zero only has to be found **once** per
  servo and stays in the EEPROM through power cycles; there is no drift to re-home,
- it needs a defined, stiff end stop per joint with a known angle in the CAD, while the joint
  limits in the URDF are motion limits, not physical stops,
- pressing printed PLA parts against a stop repeatedly costs accuracy (the parts flex, a few
  degrees at 20-30 % torque) and wears the parts.

The zero-pose calibration with the leg held straight (ideally with a printed jig) is simpler and
at least as accurate. Hard-stop homing becomes worthwhile if the robot gets real end stops,
e.g. to re-check the calibration automatically after a horn slipped.

## Calibration in detail

`mcdog-servo calibrate` goes **joint by joint**, for the whole dog, one leg or any selection:

```bash
mcdog-servo calibrate            # all 12 joints, LF_HAA ... RH_KFE
mcdog-servo calibrate LF         # one leg: LF_HAA, LF_HFE, LF_KFE
mcdog-servo calibrate KFE        # all knees
mcdog-servo calibrate LF_KFE     # a single joint
```

The torque of the selected joints is switched off (robot or leg on its stand, legs hanging
free). Then, for every joint in turn:

```
[3/12] LF_KFE (id 3): the LOWER LEG is in line with the thigh (knee fully straight)
    now   +2.4 deg (current calibration), tick 2075
```

1. Bring **this joint** to its zero position and hold it. The second line shows the joint
   angle live (from the previous calibration, if there is one), handy to see whether a
   recalibration is needed at all.

   | Joint | Zero position |
   |---|---|
   | HAA | leg not splayed: its plane is vertical seen from the front |
   | HFE | thigh points straight down (vertical, seen from the side) |
   | KFE | lower leg in line with the thigh (knee fully straight) |

   A printed calibration jig (planned in `model/cad/jigs/`) makes this repeatable. Without
   one, use a square against the body side and the table.
2. **Enter** calibrates the joint, **s** skips it, **q** stops. Every calibrated joint is
   written to `config/calibration.yaml` immediately, so stopping or a crash loses nothing,
   and joints/legs calibrated earlier stay in the file.
3. For each calibrated joint the tool
   - clears the homing offset, reads the raw position,
   - writes `HOMING_OFFSET = raw − 2048` (EEPROM), so the zero pose now reads 2048,
   - verifies the reading (fails loudly if the firmware uses another offset convention),
   - writes the URDF joint limits as EEPROM angle limits, a hardware stop that also
     holds when the software misbehaves,
   - saves `config/calibration.yaml` (offset, sign, zero tick per joint).
4. Power the servos off and on once (some firmware applies the new offset to the goal only
   after a restart), then `mcdog-servo verify-signs` (same selection). For every joint, the tool tells you what +15° must look
  like (e.g. "the whole leg swings BACKWARD"). Answer `n` and the sign is flipped in
   the calibration and the limits are rewritten.

> The signs in `config/robot.yaml` come from the horn orientation of an earlier design and
> are **not yet confirmed** for the current CAD model. Run `verify-signs` on every build. Once
> a build is confirmed, copy the signs from `config/calibration.yaml` into `config/robot.yaml`
> so the next builds start from correct values.

Re-calibrate after re-mounting a horn, after replacing a servo or after a URDF import
with new limits, only the joints concerned: `mcdog-servo calibrate LF_KFE`.
`--all-at-once` keeps the old behaviour (hold all selected legs straight, one Enter for all).

## Operating mode and torque: rules (measured 2026-11-07)

Two properties of the STS3215 that every program on the bus has to respect:

1. **Writing a goal switches the torque on.** `GOAL_POSITION` in position mode, `GOAL_PWM` in PWM
   mode (same address as `GOAL_TIME`, 44), also when `TORQUE_ENABLE` was 0 (measured on servo 12:
   torque 0 → write duty 0 → torque 1). In PWM mode "torque on + duty 0" brakes the motor: the
   joint is stiff while every log says "torque off". In position mode the servo holds the goal.
2. **`OPERATING_MODE` is EEPROM.** It survives power cuts. A servo left in PWM mode (the servo
   bridge did not stop cleanly) reports **raw encoder ticks without the homing offset**, so every
   angle read by a program that assumes position mode is off by the calibration offset (up to
   ~±170°), and position goals mean nothing to it.

How the code handles it (`mcdog.servo.robot`):

| | |
|---|---|
| `safe_off(bus, ids)` | torque off for all first, then duty 0 **only** for servos in PWM mode (in position mode the same address is `GOAL_TIME` and would arm the servo towards its old goal), torque off again, **read back** and retry |
| `set_mode(bus, ids, mode)` | `safe_off`, EEPROM mode only where different, read back, `safe_off` again; raises `ModeError` if a servo is not in the mode or keeps its torque |
| `Robot.set_operating_mode` | `set_mode` + the homing offsets for PWM mode (`read_state` subtracts them from the raw ticks) |
| `Robot.torque(True)` | lowers the torque limit to the check value **before** the goal write (that write already switches the torque on), then the jump check |
| `calibrate` | the goal write after the new offset is followed by torque off |

Who sets the mode, always verified:

| | when |
|---|---|
| `mcdog-servo` / `mcdog-sysid` (every joint command, and `center`) | at start: servos found in PWM mode go back to position mode (duty 0, torque off) with a note |
| servo bridge | at start the mode from `control.mode`, at the end position mode; with the torque off a bus error writes duty 0 **and** torque off |
| `tools/servo_safe_off.py` | systemd `ExecStartPre` (defined start, also after a power cut mid-run) and `ExecStopPost` (also after a crash); exit code 1 if a servo could not be made safe |

Rule for new code: never write a goal to a servo that should stay off; switch the torque off
**after** any goal write; change the mode only through `set_mode`.

## Troubleshooting

| Symptom | Check |
|---|---|
| `scan` finds nothing | power on? adapter port (`ls /dev/ttyACM* /dev/ttyUSB*`)? try `scan --all-bauds`; only data + GND from the adapter, common GND |
| several servos with ID 1 | new servos all have ID 1: connect them one at a time (`assign`) |
| timeouts on some IDs | cable chain, connector seated? `RETURN_DELAY` set to 0 on all? (`configure`) |
| `calibrate` says reading ≠ 2048 | firmware with a different offset convention: report your `FIRMWARE_MAJOR/MINOR` (`dump`) in an issue |
| "joints moved when the torque was switched on" | right after `calibrate`: the firmware applies the new homing offset to the goal only after a restart. Switch the servo power off and on once |
| joints stiff although "torque off" | a goal was written after the torque-off (see the rules above): `mcdog-servo dump <id>` shows `TORQUE_ENABLE 1`. Until 2026-11-07 every bus error of the PWM servo bridge did that |
| angles off by tens of degrees, `monitor` looks wrong | servos left in PWM mode (raw ticks without the homing offset): any `mcdog-servo` command puts them back and says so; `sudo systemctl stop mcdog` runs `servo_safe_off` |
| joint stops early in `range-test` | collision or cable, horn mounted one tooth off, wrong sign (`verify-signs`) |
| voltage error bit / servo limp | supply below `min_voltage` (9.5 V) or above `max_voltage`, check under load |
| hot servos (> 60 °C) | PLA near the case softens: reduce stand time, check for mechanical binding |
