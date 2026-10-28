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

## Deployment checklist

- [ ] `mcdog-servo calibrate` + `verify-signs` done, `range-test` passes
- [ ] actuator parameters identified, `sysid_replay.py` rms within ~1-2°
- [ ] policy trained with these parameters, `play.py` looks calm (no jitter, no knee walking)
- [ ] `deploy.yaml` control_dt = 0.02 s, joint order by name
- [ ] IMU orientation checked: robot level → `projected_gravity ≈ (0, 0, −1)`, left side tilted down → y > 0
- [ ] first runs on the stand, then on the floor with a tether, battery full
