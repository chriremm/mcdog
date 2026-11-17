# Walking policy history

This page traces how the walking gait evolved, from the first flat policy to the current one, so it can
become a "progress" page on the website. Every policy listed is on the Pi in `~/policies/<name>` and can be
picked in the web app's Tests tab. Discarded variants are in `~/policies_archive/`; the mapping from old to
new names is in `~/policies_archive/RENAMED.txt`.

Naming: `v<era>.<n>_<MMDD>_<short description>`. Sorted by name, this is also chronological order.

All "sim" numbers come from `logs/tuning/tests/gait_test.py`: nominal gains, 64 robots, the last 5 s of an 8 s
run at a fixed command.

- **speed**: actual / commanded forward velocity.
- **front / hind**: foot height above ground at the top of the swing.
- **landing**: downward foot speed at touchdown.
- **da**: mean action change per step (jitter).

The full log with every run is `logs/tuning/journal.md` (local, not in git).

## Overview

| Policy | Date | Controller | Speed at 0.2 / 0.3 m/s | Top speed | Front / hind feet | Landing | On the robot |
|---|---|---|---|---|---|---|---|
| v0.1_1101_flat_noimu | 11-01 | position mode | – | – | – | – | first flat policy, no IMU |
| v0.2_1103_fast_s1 | 11-03 | position mode | (0.18 at 0.2, 0.35 at 0.4) | ~0.5 (sim) | – | – | not usable on the robot |
| v0.3_1106_fast_s2 | 11-06 | position mode | – | – | – | – | wild forward swings, legs twitch, toes catch |
| v0.4_1107_gait_g4f | 11-07 | position mode | 0.18 / 0.26 | – | ~1 / ~1 cm | – | calm stand, but walks with jitter and gets stuck |
| v1.1_1107_pwm_p4_even | 11-07 | PWM v1 (backemf 0, kp 3.64) | 0.15 / 0.21 | – | 3.5-4.2 / – | hard | **first gait "as wanted"**, no catching, but hard, rough landings |
| v2.1_1108_pwm3_midfast_soft | 11-08 | PWM v3 (backemf 1, kp 4.4) | 0.17 / 0.23 | – | 2.8-3.7 / **0** | 0.09-0.17 | good gait, but the right hind leg catches: the hind feet never lift |
| v3.1_1108_sym | 11-08 | PWM v3 | 0.14 / 0.18 | – | 1.6-2.3 / 2.4-3.2 | 0.24-0.30 | **all four feet lift**; a bit hard, catches slightly walking forward |
| v3.2_1108_mirror | 11-08 | PWM v3 | 0.14 / 0.17 | – | 1.3-2.1 / 2.4-3.0 | 0.23-0.26 | nicest-looking gait at the time |
| v4.1_1108_soft | 11-08 | PWM v3 | 0.12 / 0.14 | – | 0.7-1.3 / 2.3-2.8 | 0.14-0.21 | softest and calmest, but the front feet barely lift |
| v4.2_1108_front_high | 11-08 | PWM v3 | 0.10 / 0.12 | – | 2.8-3.6 / 2.2-2.9 | 0.23-0.26 | lifts the feet high but **steps in place**, hardly gets forward |
| v5.1_1108_mirror_track | 11-08 | PWM v3 | 0.14 / 0.18 | 0.18 | 1.9-2.0 / 1.8-2.4 | 0.21-0.23 | **best real gait** on 11-08 |
| v6.1_1109_fine | 11-09 | PWM v3 | 0.15 / 0.18 | 0.18 | 2.0-2.7 / 2.2-2.5 | 0.21-0.24 | – |
| v6.2_1109_knee | 11-09 | PWM v3 | 0.14 / 0.17 | 0.17 | 1.6-2.2 / 1.8-2.6 | 0.18-0.21 | – (straighter knees, base 18 cm) |
| v6.3_1109_speed | 11-09 | PWM v3 | 0.16 / 0.19 | 0.195 | 1.5-2.6 / 2.0-2.8 | 0.19-0.25 | – |
| v6.4_1109_knee_fast | 11-09 | PWM v3 | 0.18 / 0.23 | 0.245 | 1.6-2.9 / 2.0-2.5 | 0.18-0.23 | – |
| v6.5_1109_knee_soft | 11-09 | PWM v3 | 0.17 / 0.22 | 0.231 | 1.4-2.3 / 1.6-2.4 | 0.17-0.19 | – |
| **v6.6_1109_front** | 11-09 | PWM v3 | 0.18 / 0.23 | **0.246** | **2.0-3.2** / 2.3-2.6 | 0.21-0.25 | **best so far**: good gait; the front feet slip at touchdown, mostly the right one |

## Eras

### v0: position mode (11-01 to 11-07)

The servos ran in their own position mode. The firmware adds ~60 ms of dead time and a fixed acceleration
ramp of ~8.5 rad/s² to every move, and no P/D setting changes that (measured 11-07).

- In simulation the policies reached up to ~0.5-0.9 m/s (fast task, s1).
- On the robot they were wild. s2 swung its legs far forward, its legs twitched, and it caught its toes.
- The gait task g4f ("calm trot at low speed") was the first calm one. It still lifted its feet only ~1 cm
  and got stuck.

### v1: PWM mode (11-07)

The Pi now closes the loop itself. It runs a PD at ~220 Hz and sends the motor duty directly
(`python/mcdog/servo/pwm.py`, `docs/sim2real.md`). That is 3× faster and has no dead time.

- New rewards: swing apex (a high step pays), a heavy or tilted front in the domain randomization, and
  action smoothness.
- **p4_even** was the first policy that walked "the way it should": it lifted its feet and did not catch.
  But it landed hard and rough.

### v2: PWM v3 actuator model (11-07/08)

Controller v3 compensates the motor's back-EMF (`backemf 1`, kp 4.4 / kd 0.77). The simulation got a matching
motor model fitted on measured data:

- Coulomb friction, inertia, supply sag, latency and joint-velocity lag.
- Isaac Sim 5 had silently dropped dynamic joint friction. That was fixed too.

New rewards for soft landings, a calm base and a medium step height (~3 cm). **midfast_soft** was the
best real gait. The right hind leg still caught: in simulation the hind feet were pushed along and never lifted.

### v3: symmetry (11-08)

Rewarding hind-foot height alone did not work in either form we tried:

- **Per touchdown:** a foot that never lifts never lands, so the reward never fires.
- **Dense, per step:** the policy cheated. It held one hind leg up and walked on three legs.

The fix was a **left-right symmetry** in training (rsl_rl symmetry augmentation / mirror loss,
`sim/isaaclab/mcdog_lab/tasks/locomotion/velocity/symmetry.py`). With it, a policy that lifts LH must lift
RH the same way, and all four feet lift in a real trot. **v7_sym** and **v7_mirror** came out of this.

### v4: softer, higher front feet (11-08)

- **Soft:** stronger landing and smoothness penalties gave soft, calm steps (v8), but the front feet nearly
  dragged.
- **Front lift:** a dense front-lift reward (v9) lifted the front feet high, but the robot stepped in place.
  Lifting paid whether or not it moved forward.

### v5: lifting only counts while walking (11-08)

Both lift rewards were multiplied by the velocity-tracking kernel. Lifting now pays only while the robot
walks at the commanded speed. **v11_mirror (model 19100)** kept the v7_mirror gait and was slightly softer and
calmer. It was the best real gait on 11-08.

### v6: night run, speed (11-09)

Two paths started from v5.1:

- **Path A, fine** (v12_fine): same gait, a little faster, longer steps.
- **Path B, straighter knees** (v12_knee): a new penalty keeps the knee from bending past −1.15 rad (stand pose
  −1.4), and the base-height target went up. The base stands ~18.5 cm instead of 17 cm. The default pose in
  `deploy.yaml` is unchanged, so standing up and sitting down still work.

On top of both:

1. **Slow speed curriculum.** The command grows by 0.05 m/s after 6 good episodes. Speed stayed at
   ~0.19 m/s: about 9.5 cm strides at ~1.9 steps/s.
2. **Looser smoothness penalties (v14).** These broke the plateau and reached 0.245 m/s, with jumpier actions.
3. **Smoothness halfway back (v15/v16).** Calmer, and v16 lands the softest.
4. **Stronger front lift (v17_front).** The front feet stay at 2 cm or more at every speed. This is the
   fastest policy so far, about 40 % faster than v5.1.

## Open points (11-09)

- **v6.6_1109_front:** the front feet slip at touchdown, mostly the right one. They still move forward when
  they land. Next fine-tune:
  - a penalty on horizontal foot velocity at touchdown;
  - a stronger slip penalty for the front feet;
  - a steadier speed within a stride;
  - checking the floor-friction range.

  The right front hip (RF_HFE) has known play, which may add to it.
- **Walking backward:** lift the legs higher. In sim the hind feet reach only 1.5-1.8 cm backward.

## Lessons

- Any penalty per step without a foot on the ground makes standing still the cheapest option. Rewards per
  step taken work better (g2/g5 collapsed).
- A reward for something a policy never does gives no gradient (hind-foot apex per touchdown).
- Dense rewards get exploited: three legs, high steps in place. Symmetry and the tracking kernel close
  those loopholes.
- Sim-to-real mattered more than reward tuning. Position mode had dead time; PWM mode and an actuator
  model fitted on measured data made the gait transfer.
