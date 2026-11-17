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
1:345 gear: `tau = stall · (duty − qd / v_max)`, stall 2.94 N·m, v_max 4.4 rad/s. The motor
brakes itself with `stall / v_max` = 0.67 N·m·s/rad (back-EMF), as much as the PD's kd again.

**v3, the default since 2026-11-07:**

```
q*    = newest 50 Hz joint_command, held until the next one
v     = low-pass(qd, 10 ms)                       qd comes in 0.077 rad/s steps
duty  = (kp·(q* − q) − kd·v) / stall              PD, kp 3.64 N·m/rad, kd 0.64 N·m·s/rad
      + backemf · v / v_max                       backemf 1.0: cancels the motor's back-EMF
duty  = clip(duty, ±0.9)
```

With `backemf` 1 the motor produces the PD torque at any speed, clipped to the torque-speed
curve: this is the simulation's `delayed_dc_motor` actuator, which the policies are trained with.

### Three controllers measured (2026-11-07)

`tools/actuator_test.py record` while walking with `flat_noimu` (forward, backward, held in the
air; raw data `~/act_tests/walk_v{1,2,3}.npz` on the robot), and `actuator_test.py run` for the
emotes (stand, wave, bow, nod, wave, sit; `before.npz`, `after_v2.npz`).

- **v1**: the plain PD (`backemf: 0`). The joints move with kd plus the motor's back-EMF, twice
  the damping of the simulation: slow, joints stuck in stick-slip during the emotes.
- **v2**: v1 plus the commands extrapolated between the 50 Hz steps, D on the velocity error
  `v* − v`, back-EMF feedforward `v*/v_max`, Coulomb friction feedforward
  (`0.03-0.05 · tanh(v*/0.1)`), deadband 0.004 rad. Options `extrapolate`, `ff_velocity`,
  `friction`, `deadband`.
- **v3**: v1 plus `backemf: 1`.

| Walking, mean over the joints | v1 | v2 | v3 |
|---|---|---|---|
| duty change from cycle to cycle (std) | 0.04 | 0.24 | **0.01** |
| fast joint motion (std of the 2nd difference) | 0.09° | 0.46° | **0.06°** |
| duty at the limit (0.9) | 0 % | 7 % | 0 % |
| lag behind the command | ~190 ms | ~25 ms | ~135 ms |
| amplitude reached HAA / HFE / KFE | 65 / 77 / 64 % | 129 / 127 / 135 % | 75 / 86 / 78 % |
| policy actions: velocity sign changes per 50 Hz step | 19 % | 35 % | |
| felt | trembling when walking backward and held in the air, joints "do not keep up" | strong shaking when walking and in the air | **much better** |

| Emotes, HAA / HFE / KFE | v1 | v2 |
|---|---|---|
| joint stuck while the target moves | 29 / 22 / 17 % | 0.7 / 2.7 / 3.9 % |
| lag | 3.3 / 6.3 / 9.4° | 0.6 / 1.1 / 2.2° |
| range reached | 100 / 91 / 89 % | 124 / 106 / 105 % |

What this shows:
- v2 tracks the commands closely but overshoots by ~30 %. The policy was trained against the
  slower actuator of the simulation; on the faster real joint its actions became twice as
  jittery, and the feedforward passed that jitter to the motors: actuator and policy rocked each
  other up. A 60 ms filter on `v*` did not help (tested). Not a controller instability: the
  joints followed their targets within 1.3-2.5°.
- v1 is calm but has twice the damping of the simulation: ~190 ms lag, two thirds of the motion.
- v3 matches the actuator the policy knows: calmer than v1, follows clearly better. The rest
  (~135 ms, 75-86 %) is the low kp 3.64, fitted on the slow position mode: see below.
- The emotes were not measured with v3 yet (`actuator_test.py run`); they are smooth sequences,
  v2's feedforward helps them most. Joint stick-slip (break-away duty 5-15 %) is not compensated in v3.

Timing: the CH343 USB-UART works in 1 ms USB frames; the bridge sends the duty and the read
request in one USB transfer (`ServoBus.sync_read_raw(write_first=...)`), so the duty of a cycle is
computed from the state read in the cycle before. Profiled in the bridge (`control.pwm.profile`,
2026-11-07, torque on):

| per cycle | with current (15 B per servo) | without (8 B), 0.1 ms yield |
|---|---|---|
| bus: duty write + state read | 5.0 ms | **3.8 ms** |
| control law / checks / ROS publish | 0.14 / 0.22 / 0.30 ms | 0.13 / 0.20 / 0.25 ms |
| forced sleep (lets the services take the bus lock) | 0.54 ms | 0.14 ms |
| cycle, rate | 6.2 ms, 161 Hz | **4.5 ms, 221 Hz** |

The bus is the limit, not Python (parsing 12 replies: 0.04 ms): the shorter reply fits one USB
frame earlier. The 15-byte block also gave servo 11 bad checksums (1.4 % of the reads, 0 with
8 bytes), so `read_current` is off and only meant for recordings. The loop is a SCHED_FIFO 50
thread on CPU 3 (`rt_priority`, `cpu`; the unit grants `CAP_SYS_NICE`). Missing cycles: after
50 ms the watchdog brakes (duty 0, the gear holds the robot), after 0.5 s the torque goes off.
Worst cycle during the emotes: 511 ms before the real-time thread, 6-13 ms with it.

### Gain sweep: stiffer is not sharper (measured 2026-11-07)

`tools/gain_sweep.py run` with the robot held in the air: for every (kp, kd) preset of
`control.pwm.presets` a constant-velocity chirp (0.5-4 Hz, at most 4°), ±3° steps and the wave
emote, diagonal leg pairs in opposite directions. The gains change live (servo_bridge parameters
`pwm_kp`, `pwm_kd`, `pwm_backemf`); a joint that starts to oscillate (duty changes sign ≥ 7× in
0.3 s) ends the run with the default gains. Raw data `~/act_tests/sweep3.npz`, `sweep4.npz`.

| v3, mean of the joint types | 3.64 / 0.64 | 4.4 / 0.77 | 5.5 / 1.0 | 7 / 1.3 |
|---|---|---|---|---|
| sine 1 Hz, gain | −4.4 dB | −4.4 dB | −4.6 dB | −4.8 dB |
| sine 2 Hz, gain | −10.4 dB | −9.8 dB | −9.9 dB | −9.5 dB |
| ±3° step, share of the way reached | 70 % | 71 % | 73 % | 77 % |
| wave, mean lag | 1.6-1.9° | 1.3-1.9° | 1.2-1.5° | – |
| stable | yes | yes | yes | **no**: HAA limit cycle 8-9 Hz (LF_HAA 0.7°), aborted |

- Twice the stiffness hardly changes small motions: the joints stop ~1.5° short whatever kp is.
  That is the gear's static friction and backlash: at 1.5° error kp 3.64 gives ~3 % duty, the
  break-away duty is 5-15 %. On ±4° that dead zone eats ~40 % of the motion.
- kp 7 / kd 1.3 oscillates on the hip abduction joints (smallest load), as the phase-margin
  estimate predicts for v3 (≈ 6-7 N·m/rad). Usable: kp ≤ 5.5.
- So the policy's small corrections get partly stuck in friction: the "does not keep up" when
  walking. What helps is the friction in the simulation (and/or a friction compensation in the
  controller trained with it), not more kp.

### Actuator model for PWM v3 (fitted 2026-11-07)

`tools/pwm_sysid.py fit` on the gain sweeps (`logs/tuning/hw_2026-11-07/pwm_v3/sweep{3,4}.npz`,
local copies of `~/act_tests/` on the robot): every joint and gain set (3.64/0.64, 4.4/0.77,
5.5/1.0) as one recording of chirp + steps, command = the target the servo bridge used, the
gravity offset of the lifted leg removed. Model: `mcdog.sysid.ServoModel`, the structure of Isaac
Lab's `delayed_dc_motor`, with kp / kd **fixed to the gains that were set** (in v3 the joint
torque is that PD) and inertia, Coulomb friction, viscous damping, delay free. Full result per
joint: `sysid/pwm_v3_2026-11-07.yaml`.

| joint type | friction (N·m) | inertia (kg·m²) | viscous | delay | rms |
|---|---|---|---|---|---|
| HAA | 0.069 (0.057-0.08) | 0.008 (0.0002-0.012) | 0 | 0 | 0.37° |
| HFE | 0.067 (0.057-0.077) | 0.007 (0.0002-0.012) | 0 | 0 | 0.35° |
| KFE | 0.078 (0.061-0.104) | 0.011 (0.0002-0.021) | 0 | 0 | 0.34° |

- **Friction is the robust result**: 0.06-0.10 N·m on all 12 joints and all gain sets, 10× the
  old model (0.0065). It explains the gain sweep: at kp 3.64 a 1.5° error gives 0.095 N·m, just
  the friction - the joint stops there.
- **The model carries over between gain sets**: a fit at one set predicts the others within
  0.24-0.41° rms. Freeing kp and kd as well lowers the rms only to 0.20-0.33° and trades kp
  against friction (kp 6-17 with friction 0.2-0.5): the data cannot separate them, the set gains
  are the physically right choice.
- **Inertia is poorly determined** (the sweep is slow, ≤ 4 Hz, friction dominates): 0.0002-0.02.
  Train with 0.01 and a wide spread (0.5-2 ×).
- **No delay** beyond the control cycle shows up: the joint reacts to the target within the
  4.5 ms cycle. The policy's command reaches the bridge over ROS in ~1-2 ms more. Train with 0-10 ms.
- Not in the model: gear backlash (part of what the Coulomb friction stands for), the velocity
  quantisation (0.077 rad/s) and the duty limit 0.9 (the envelope uses stall 2.94 N·m; the fit
  used 0.9 × 2.94).

### Retraining for PWM v3: what is set, how to start

Already in the repo (2026-11-07), nothing to edit by hand:

| | before | now | where |
|---|---|---|---|
| kp / kd in training (randomised 0.8-1.2 ×) | 3.64 / 0.64 | **4.4 / 0.77** (3.5-5.3 / 0.6-0.9) | `robot.yaml` `actuator.stiffness/damping` |
| joint Coulomb friction (0.5-2 ×) | 0.0065 N·m | **0.08 N·m** (0.04-0.16) | `actuator.friction` |
| armature | 0.048 (0.8-1.2 ×) | **0.01 (0.5-2 ×)** | `actuator.armature`, `ARMATURE_SCALE` |
| command delay | 30-70 ms | **0-10 ms** | `actuator.latency`, `latency_spread` |
| gains on the robot | 3.64 / 0.64 | **4.4 / 0.77** = the training centre | `control.pwm.kp/kd` |

Start (Isaac Lab machine, repo up to date): the task of the policy in use (`g4f_asym` =
`Mcdog-Velocity-Flat-Gait4-Filt-v0`, the asymmetric-critic variant), fresh, not resumed - the
actuator changed:

```bash
python sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-Gait4-Filt-v0 --headless
python sim/isaaclab/scripts/play.py --task Mcdog-Velocity-Flat-Gait4-Filt-Play-v0   # check, export
```

Do not train above kp ≈ 5.5 on the robot side: kp 7 / kd 1.3 starts a limit cycle (gain sweep);
with the 0.8-1.2 × randomisation the centre 4.4 stays below.

Check before the robot:
- `deploy.yaml` → `stiffness: 4.4`; the robot's `control.pwm.kp` must be the same (today the
  robot does not compare them: check by hand).
- `play.py`: calm joints, no fast stepping. **Watch the step rate**: with no command delay an
  earlier run learned to step at up to 6.8 Hz per foot, which the servos cannot follow (comment
  in `fast_env_cfg.py`). If it does: `latency` 0.01 ± 0.005, or a stronger action-rate / gait
  reward.
- On the robot with the web app test settings, recording on: preset 2, forward / backward /
  held in the air, then preset 3.

Still open (for later rounds): the velocity quantisation in the joint-velocity observation noise,
gear backlash as its own model term, the v2 features (friction compensation, feedforward) -
only together with training against them, a check of the joint friction units in Isaac Lab with
`sysid_replay.py` (PhysX joint friction vs. the N·m of the fit).

### Joint friction in Isaac Sim 5: static only (found 2026-11-07)

Isaac Lab writes `actuator.friction` as PhysX's **static** joint friction (it only holds a joint
at rest). Since Isaac Sim 5 PhysX also has a **dynamic** and a viscous joint friction; the
actuator config does not set them, so they stay 0 (`robot.data.joint_dynamic_friction_coeff`
reads 0.0). A moving joint therefore had no Coulomb friction at all in training, also with the
fitted 0.08 N·m - and in every task with `delayed_dc_motor` before. The PWM tasks
(`Gait-Pwm*`, `PwmDCMotor` in `sim/isaaclab/mcdog_lab/assets/actuators.py`) add it to the motor
torque instead: `torque -= coulomb · tanh(qd / 0.1 rad/s)`, coulomb = `actuator.friction` ×
0.5-2 per joint and episode; the static part stays PhysX's. All other tasks (`DelayedDCMotor`,
e.g. Gait4-Filt, Fast, Recovery): the actuator now sets PhysX's dynamic friction to
`actuator.friction` as well (`dynamic_friction_from_static`, default on), the joint-parameter
randomisation then spreads it with the static one (dynamic ≤ static). Policies trained before
2026-11-07 23:00 never saw friction while moving.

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
| servo gains kp / kd | 0.8-1.2 × robot.yaml (4.4 / 0.77 since 2026-11-07) | `actuator_gains` |
| command delay | 0-10 ms (PWM v3; position mode was 30-70 ms) | `robot.yaml` `actuator.latency*` |
| calibration error per joint | ±2° per episode, in the action and the observation | `CAL_OFFSET` |
| joint friction / armature | 0.5-2 × / 0.5-2 × robot.yaml (0.08 N·m / 0.01 kg·m²) | `JOINT_FRICTION_SCALE`, `ARMATURE_SCALE` |
| base mass / CoM | -0.1..+0.3 kg, ±1 cm | `rough_env_cfg.py` |
| leg link masses / CoMs | ±15 %, ±5 mm | `rough_env_cfg.py` |
| joint / IMU reading delay | 0-20 ms | `MAX_OBS_DELAY` |
| gyro bias, IMU mounting tilt | ±0.03 rad/s, ±2° | `GYRO_BIAS`, `IMU_TILT` |
| observation noise | Isaac Lab defaults per term | `velocity_env_cfg.py` |
| pushes | every 4-8 s, ±0.3 m/s forward, ±0.5 m/s sideways | `fast_env_cfg.py` |

Not randomised (yet): uneven floors (the walking tasks train on a flat plane), the softness of the
rubber feet (rigid contact in the simulation), timing jitter of the 50 Hz loop on the Pi.
