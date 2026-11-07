# Sim-to-real and system identification

The policy only transfers if the simulated actuator behaves like the real STS3215. Measure
it with `mcdog-sysid`, put the numbers into `config/robot.yaml → actuator`, check them in
Isaac Lab with `sysid_replay.py`, then train.

```mermaid
flowchart LR
    REC[mcdog-sysid suite<br/>real servo] --> FIT[mcdog-sysid fit<br/>servo model]
    FIT --> CFG[config/robot.yaml<br/>actuator]
    REC --> REPLAY[sysid_replay.py<br/>Isaac Lab]
    CFG --> REPLAY
    REPLAY -->|rms ok| TRAIN[train.py]
```

## The model

`mcdog.sysid.ServoModel` is the same structure Isaac Lab simulates (`DCMotorCfg`):

```
tau = clip( kp·(q_cmd(t − delay) − q) − kd·q̇ ,  DC-motor envelope )
      envelope: stall·(−1 − q̇/v_max) … stall·(1 − q̇/v_max)
J·q̈ = tau − friction·sign(q̇) − viscous·q̇ + tau_ext
```

| Parameter | robot.yaml | Meaning |
|---|---|---|
| `kp`, `kd` | `actuator.stiffness`, `damping` | effective PD of the servo's internal loop (depends on its P/D EEPROM values!) |
| `inertia` | `actuator.armature` + link inertia | reflected rotor inertia + leg segment about the axis |
| `friction` | `actuator.friction` | gearbox Coulomb friction |
| `delay` | `actuator.latency` | bus round trip + servo update |
| `stall`, `v_max` | `servo.stall_torque`, `max_velocity` | torque-speed curve |

## Excitation signals

| Signal | `--signal` | Shows |
|---|---|---|
| step | `step` | dead time, rise time (T63/T90), overshoot |
| staircase | `staircase` | steps of growing size: torque/speed saturation, friction dead band |
| linear chirp | `chirp` | frequency response, f0 → f1 linearly |
| log chirp | `log_chirp` | same time per octave, better low frequencies |
| constant-velocity chirp | `cv_chirp` | amplitude falls with 1/f so the speed limit is never hit: **best for Bode plots** |
| multisine | `multisine` | all frequencies at once, Schroeder phases (low crest factor) |
| PRBS | `prbs` | broad-band random steps: delay, friction, fitting |
| sine dwell | `sine` | one frequency, long, e.g. to check heating |

All signals fade in and out smoothly and are checked against the joint limits before
anything moves.

## Procedure

Robot on its stand, the tested leg hanging free, 12 V supply.

```bash
# 1. record the standard suite (step, staircase, cv_chirp, multisine, prbs) around -60 deg
mcdog-sysid suite LF_KFE --q0 -60            # -> sysid/LF_KFE/*.csv  (≈ 1 min)
mcdog-sysid suite LF_HFE --q0 40
mcdog-sysid suite LF_HAA --q0 0

# 2. look at it
mcdog-sysid step sysid/LF_KFE/step.csv
mcdog-sysid frf  sysid/LF_KFE/cv_chirp.csv --plot bode_kfe.png    # gain, phase, -3 dB bandwidth, delay

# 3. fit the model (takes a minute or two)
mcdog-sysid fit sysid/LF_KFE/*.csv -o sysid/LF_KFE/model.yaml
#    -> prints the actuator block for config/robot.yaml

# 4. check the fit on data it was not fitted on
mcdog-sysid compare sysid/LF_KFE/prbs.csv --model sysid/LF_KFE/model.yaml --plot prbs_fit.png

# 5. check Isaac Lab itself with the same command (grid over kp/kd)
./isaaclab.sh -p sim/isaaclab/scripts/sysid_replay.py sysid/LF_KFE/prbs.csv --headless \
    --kp 4 6 8 12 16 --kd 0.1 0.25 0.5
```

Single recordings with your own parameters:
`mcdog-sysid record LF_KFE --signal log_chirp --amplitude 8 --f0 0.2 --f1 15 --duration 30`.

Notes:

- **Present_Load is not a torque sensor.** It is the servo's own estimate (≈ PWM duty), so
  use it for plausibility, and fit on positions.
- The fitted `inertia` includes the leg segment. For `actuator.armature` subtract the link
  inertia about the joint axis (from the URDF), or keep the fitted value for joints that carry
  little mass beyond the servo.
- Use the same EEPROM P/D values on the robot as during identification, they **are** the gains.
- Check the voltage in the CSV: a sagging supply makes the servo look weak.
- With `actuator.sim_model: delayed_pd` the training samples a random command delay of
  0…`latency` (no torque-speed curve). Train both variants if the robot stumbles.

## Measured values (RH leg)

Measured on 2026-11-01 on the right hind leg (RH_HAA, RH_HFE, RH_KFE), bench setup: leg
hanging free, 12 V lab supply (15 A), STS3215-C018 firmware 3.10, EEPROM P/I/D 64/0/32,
acceleration and goal speed 0. Recordings: `sysid/RH_*_p64/` (and `sysid/RH_KFE_p32/` with the
factory P = 32), fitted model: `sysid/RH_model_p64.yaml`.

| Step 15° | dead time | t63 | t90 | peak speed | peak drive (Present_Load) |
|---|---|---|---|---|---|
| RH_HAA (q0 0°) | 85 ms | 225 ms | 305 ms | 1.46 rad/s | 29 % |
| RH_HFE (q0 0°) | 70 ms | 220 ms | 295 ms | 1.38 rad/s | 33 % |
| RH_KFE (q0 −45°), P = 64 | 85 ms | 225 ms | 300 ms | 1.38 rad/s | 31 % |
| RH_KFE (q0 −45°), P = 32 | 105 ms | 245 ms | 325 ms | 1.30 rad/s | 29 % |

What this shows:

- **All three joints respond the same**, although HAA and HFE swing the whole leg and KFE
  only the shank: the dynamics are the servo's own, not the load's. The link inertia about the
  axes is only 0.0001-0.002 kg·m² (MuJoCo model), the fitted inertia 0.05 kg·m² is the rotor
  reflected through the ~345:1 gearbox.
- **The motor reaches the datasheet speed**: joint speed is proportional to the servo drive
  (correlation 0.95), extrapolated ≈ 4.5 rad/s at 100 % (datasheet ≈ 4.7, `max_velocity` 4.4).
  In these tests the servo never drove more than 46 %, it is slow because its own loop is soft
  and the rotor heavy, not because the motor is weak.
- **P = 64 instead of 32 helps only a little** (fitted kp +15 %, t90 325 → 300 ms).
  Acceleration 254 instead of 0, and register 85 (= 50) set to 254, changed nothing measurable.
- The step responses are triangular velocity profiles (speed peaks halfway), with 70-105 ms dead time (first 5 % of the step; the fitted pure delay is ≈ 50 ms)
  before anything moves.

One model for all joints, fitted on all 15 recordings, inertia bounded to ≤ 0.05 kg·m²:

| | before (pre-hardware guess) | measured |
|---|---|---|
| `stiffness` (kp) | 8.0 | **3.64** N·m/rad |
| `damping` (kd) | 0.25 | **0.64** N·m·s/rad |
| `armature` | 0.005 | **0.048** kg·m² |
| `friction` | 0.02 | **0.0065** N·m |
| `latency` | 0.01 | **0.05** s (training: 30-70 ms, `latency_spread`) |
| `sim_model` | `dc_motor` | `delayed_dc_motor` |

Fit quality: rms 2.5° (from 5.6° with the old values). Without the inertia bound the fit
finds kp 60, kd 5, inertia 0.26 at rms 1.3°: better on paper, but 0.26 kg·m² per joint would
make the legs flywheels against ground impacts, so it was not used. Freeing `v_max` gives
1.5 rad/s (rms 2.3°), which contradicts the speed measurement above.

Comparison with other projects: SO-101 arm models with the same servo use armature
0.021-0.028 and damping 0.60 (same order as here). Other quadrupeds with STS3215 report
joints lagging ~100 ms behind their targets. Still to do: the other legs (servo spread), a
`sysid_replay.py` check in Isaac Lab, and a measurement under load (leg on the ground).

The servo's temperature reading has glitches (up to 150 °C reported while the servo stayed
at 31-32 °C, single samples or bursts of up to 3). The CSV keeps the raw values;
`mcdog-sysid`, `mcdog-servo monitor` and the ROS servo bridge use a running median over 9
samples (`mcdog.servo.temperature`) for what they show and for the over-temperature stop, so a
glitch neither shows up as a hot servo nor switches the torque off.

## Position mode vs PWM mode (measured 2026-11-07)

![Step response of an STS3215 joint: position mode vs PWM mode](media/servo_step_response_light.png)

Right hind knee (RH_KFE), leg in the air, 12.5 V, `tools/gain_test.py` (raw data and all
settings: `logs/tuning/hw_2026-11-07/`, figure also in dark: `media/servo_step_response_dark.png`).

| Mode | 20° step, t90 | 40° step, t90 | 3° step, t90 |
|---|---|---|---|
| Position mode, P32 D32 (factory) | 366 ms | 494 ms | 170 ms |
| Position mode, P32 D0 | – | – | 166 ms |
| PWM mode (mode 2), PD on the Pi, kp 4000 duty/rad, kd 100 | 184 ms | 253 ms | – |
| PWM mode, PD on the Pi, kp 8000 duty/rad, kd 150, \|duty\| ≤ 800 | **116 ms** | **185 ms** | 113-237 ms |

- In position mode the servo does not move for ~60 ms after a new goal, then follows a fixed
  acceleration profile (~8.5 rad/s², as measured by jounw/OpenRoboticDog-RL). The P/D EEPROM
  values and the hidden register 85 change almost nothing. Our fitted `latency` 0.05 s and the
  low `stiffness` 3.64 approximate exactly this profile.
- PWM mode skips the firmware profile: motion starts after ~10 ms. Reading and writing all 12
  servos runs at 235-250 Hz on the one bus. PWM mode reports raw ticks (no homing offset, the
  value can wrap at 0/4095), the host must apply the calibration itself.
- Walking with `g4f_asym` on the floor (0.15 m/s, forward and back): D0 made the joints move
  more abruptly (high-frequency joint speed 1.83 vs 1.00 rad/s) - keep P32 D32 in position mode.

## PWM controller on the Pi

The servo bridge runs this loop for every joint in PWM mode (`mcdog.servo.pwm.PwmController`,
parameters in `config/robot.yaml` → `control.pwm`). Motor model of the STS3215 through its
1:345 gear: `tau = stall · (duty − qd / v_max)`, stall 2.94 N·m, v_max 4.4 rad/s.

```
q*, v*  = 50 Hz joint_commands, extrapolated with the velocity of the last two commands
          (at most one command period ahead; after 1.5 periods without a command: hold, v* = 0)
e       = deadband(q* − q, 0.004 rad)                 backlash: no hunting around the target
v       = low-pass(qd, 10 ms)                          qd comes in 0.077 rad/s steps
duty    = (kp·e + kd·(v* − v)) / stall                 PD, kp 3.64 N·m/rad, kd 0.64 N·m·s/rad
        + ff · v* / v_max                              back-EMF feedforward, ff 1.0
        + friction[type] · tanh(v* / 0.1 rad/s)        Coulomb feedforward: HAA/HFE 0.03, KFE 0.05
duty    = clip(duty, ±0.9)
```

Until 2026-11-07 (v1) only the PD ran, with D on the measured velocity. Measured with
`tools/actuator_test.py` (stand, wave, bow, nod, wave, sit; robot on its feet): while the
target moved the joints stood still 17-29 % of the time (stick-slip: break-away duty 5-15 %,
the PD needed 3-9° of error to get there) and reached only ~90 % of the commanded range. That
was the visible "jerky" motion of the emotes, not a PD oscillation (little high-frequency duty,
few sign changes).

| Emotes, mean over the 4 joints of a type | v1 (PD) | v2 |
|---|---|---|
| loop rate / cycle p95 / worst cycle | 162 Hz / 7.4 ms / 511 ms | 166 Hz / 7.0 ms / 12 ms |
| HAA stuck while moving / lag / hold error | 29 % / 3.3° / 1.2° | 0.7 % / 0.6° / 0.7° |
| HFE stuck / lag / hold error | 22 % / 6.3° / 1.4° | 2.7 % / 1.1° / 1.1° |
| KFE stuck / lag / hold error | 17 % / 9.4° / 2.5° | 3.9 % / 2.2° / 1.3° |
| range reached (HAA / HFE / KFE) | 100 / 91 / 89 % | 124 / 106 / 105 % |

Above 100 %: v2 overshoots a little at the reversal points (HAA ~2°), the extrapolation and the
friction feedforward still push for a moment. Raw data: `~/act_tests/{before,after_v2}.npz` on
the robot (`actuator_test.py compare`).

Timing: the CH343 USB-UART works in 1 ms USB frames. A SYNC_READ of 12 servos takes ~4 ms, a
separate SYNC_WRITE ~1 ms. v2 sends the duty and the read request in one USB transfer
(`ServoBus.sync_read_raw(write_first=...)`), so the duty applied in a cycle is based on the
state read in the previous one: ~6 ms (p50) from measurement to applied duty. The loop thread
runs with SCHED_FIFO 50 on CPU 3 (`rt_priority`, `cpu`; the unit grants `CAP_SYS_NICE`).
Missing cycles: after 50 ms the watchdog brakes (duty 0, the gear holds the robot), after 0.5 s
the torque goes off. The loop reaches 166 Hz, not 250 Hz; the rest is Python overhead, not the bus.

### What the simulation must model for a policy trained against v2

- **Actuator**: the same law instead of the plain PD of `delayed_dc_motor`: PD on the target
  error with D on the velocity error, back-EMF feedforward (with `ff = 1` the motor model's
  `− qd / v_max` term cancels for `qd = v*`, so the actuator tracks a moving target with almost
  no lag), Coulomb friction in the joint (≈ duty 0.03-0.05 · stall ≈ 0.09-0.15 N·m) and its
  feedforward, the deadband, clip at ±0.9 duty.
- **Target**: the policy's 50 Hz action held and extrapolated as above (a staircase plus a ramp),
  the actuator stepped at ~166 Hz (6 ms) with one cycle of measurement delay. The 30-70 ms
  command delay of `delayed_dc_motor` comes from the position-mode firmware and is too long
  for PWM mode: ~5-10 ms.
- **Velocity**: quantized to 0.077 rad/s (1 tick per 20 ms in the servo), then 10 ms low-pass.
- **Re-identify** kp, kd, armature and friction in PWM mode with v2 on (`mcdog-sysid`, procedure
  above), then retrain. The old policies were trained against the slow position-mode model and
  run on v2 unchanged, but with a faster actuator than they know.
- Going back to v1 on the robot: `ff_velocity: 0.0`, `friction: {}`, `deadband: 0.0`,
  `velocity_filter: 0.0`.

## Deployment checklist

- [ ] `mcdog-servo calibrate` + `verify-signs` done, `range-test` passes
- [ ] actuator parameters identified, `sysid_replay.py` rms within ~1-2°
- [ ] policy trained with these parameters, `play.py` looks calm (no jitter, no knee walking)
- [ ] `deploy.yaml` control_dt = 0.02 s, joint order by name
- [ ] IMU orientation checked: robot level → `projected_gravity ≈ (0, 0, −1)`, left side tilted down → y > 0
- [ ] first runs on the stand, then on the floor with a tether, battery full

## Foot friction

The feet are natural rubber hemispheres (elastomer, 55 Shore A). The walking tasks (Fast and
derived) sample the friction of every robot body per robot, set in
`sim/isaaclab/mcdog_lab/tasks/locomotion/velocity/fast_env_cfg.py`:

| | range |
|---|---|
| static friction | 0.3 - 1.3 (`STATIC_FRICTION`) |
| dynamic friction | 0.6 - 0.9 × static, never above static (`DYNAMIC_RATIO`) |

Wide on purpose, the robot should walk on any floor: rubber on dry wood, tiles or linoleum is
around 0.6-1.0, polished or dusty floors go down to ~0.4, rough floors above 1. Before
2026-11-06 it was Isaac Lab's fixed default (static 0.8, dynamic 0.6), no randomisation.

To check a floor that is critical (the robot slips there), measure it with a spare foot and
make sure it lies inside the range:

- **Pull test (on the real floor):** 2-4 spare feet under a small box loaded to ~1.5 kg, pull it
  horizontally with a luggage / kitchen scale. μ = F / (m · g), F in N (kg reading × 9.81), read
  just before it moves; the force while it keeps sliding gives the dynamic friction.
- **Tilt test (with a board of the floor material):** tilt until the box slides, μ = tan θ
  (30° → 0.58, 40° → 0.84).

## Domain randomisation (walking tasks, Fast and derived)

| What | Range | Where |
|---|---|---|
| foot / body friction | static 0.3-1.3, dynamic 0.6-0.9 × static | `fast_env_cfg.py` `STATIC_FRICTION` |
| motor strength (stall torque, torque limit, no-load speed) | 0.8-1.1 per robot and episode (battery 10-12.6 V, servo spread) | `MOTOR_STRENGTH` |
| servo gains kp / kd | 0.8-1.2 × measured | `actuator_gains` |
| command delay | 30-70 ms (measured 50 ± 20) | `robot.yaml` `actuator.latency*` |
| calibration error per joint | ±2° per episode, in the action and the observation | `CAL_OFFSET` |
| joint friction / armature | 0.5-2 × / 0.8-1.2 × measured | `JOINT_FRICTION_SCALE`, `ARMATURE_SCALE` |
| base mass / CoM | -0.1..+0.3 kg, ±1 cm | `rough_env_cfg.py` |
| leg link masses / CoMs | ±15 %, ±5 mm | `rough_env_cfg.py` |
| joint / IMU reading delay | 0-20 ms | `MAX_OBS_DELAY` |
| gyro bias, IMU mounting tilt | ±0.03 rad/s, ±2° | `GYRO_BIAS`, `IMU_TILT` |
| observation noise | Isaac Lab defaults per term | `velocity_env_cfg.py` |
| pushes | every 4-8 s, ±0.3 m/s forward, ±0.5 m/s sideways | `fast_env_cfg.py` |

Not randomised (yet): uneven floors (the walking tasks train on a flat plane), the softness of the
rubber feet (rigid contact in the simulation), timing jitter of the 50 Hz loop on the Pi.
