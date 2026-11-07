# Kinematics, dynamics and model-based control

A complete rigid-body model of mcdog in the notation of the ETH lecture *Robot Dynamics*
(151-0851-00, FS26), and which of the lecture's controllers the STS3215 servos can run.

- Code: [`python/mcdog/dynamics/`](../python/mcdog/dynamics/) (numpy only; `mujoco` for the checks)
- Tests: [`python/tests/test_dynamics.py`](../python/tests/test_dynamics.py), against MuJoCo, finite differences and physics
- Numbers in this page: [`tools/dynamics_report.py`](../tools/dynamics_report.py) (`--sim` adds the closed-loop MuJoCo runs)

```bash
cd python && pytest -q tests/test_dynamics.py tests/test_gait.py   # 41 tests (pinocchio one skipped), ~15 s
.venv/bin/python tools/dynamics_report.py --sim         # from the repository root, ~1 min
```

Slide references like **S7 p25** mean slide set 7 (`7-floatingbase - S7all.pdf`), slide number
printed bottom right. In S5-S7 the PDF page is one or two lower (S7 p25 = PDF page 24).

## Summary

- **The model is exact w.r.t. the URDF.** FK, Jacobians, `M`, `b`, `g` agree with MuJoCo to 1e-9
  (kinematics) and 1e-6 (dynamics; the MJCF rounds masses to 6 digits). A MuJoCo simulation with
  ground contact satisfies `M u̇ + b + g = Sᵀτ + τ_passive + Σ J_Pᵀ F` at every step.
- **The rotor inertia dominates the legs.** The reflected rotor inertia (armature, PWM fit
  2026-11-07: 0.01 kg m², poorly determined, 0.0002-0.02) is 6× (HAA), 8× (HFE) and 73× (KFE) the
  link inertia about the joint axis (with the earlier position-mode value 0.048: 27-352×). `M` is
  close to diagonal, Coriolis terms are negligible (≤ 0.03 N m even at full speed on all joints). Gravity
  is tiny: standing needs ≤ 0.23 N m per knee (8 % of stall), a hanging leg ≤ 0.16 N m.
- **What limits model-based control is the actuator, not the model:** no torque sensor, an
  unsigned current reading, a loop that ran at 81 Hz with 0.33 s stalls, and above all the
  **gearbox friction**: the measured break-away duty of 5-15 % (docs/sim2real.md#pwm-controller-on-the-pi)
  is 0.15-0.44 N m, as large as or larger than every gravity torque. With 0.3 N m the robot stands
  in simulation with zero motor torque. The torque model of the motor (duty ↔ torque) is not
  identified yet.
- **Crawl gait (section 7):** a statically stable crawl, solved only with the kinematics (body
  shift into the support triangle, each foot on a half circle, then the body forward), walks in
  MuJoCo with the PWM-fitted position actuators: 3 cm per cycle, ≥ 19 mm CoM margin, ≤ 1° tilt.
  Not run on the robot yet.
- **What works now:** everything kinematic (IK, inverse differential kinematics, prioritized
  kinematic tasks) in either drive mode, and gravity compensation as a *feed-forward* (in
  position mode as a shifted set point), with a small effect next to the friction. **Next:** identify the PWM actuator from the existing
  `actuator_excite.py air` recordings (no new measurement), then PD + g in PWM mode on the stand.
  Whole-body control with contact forces comes later, as a feed-forward on top of joint PD.

## 1. Notation

Same as the lecture and exercise 2a (`generate_eom.m`):

| Symbol | Meaning | Code |
|---|---|---|
| `A_r_BP` | vector from B to P, expressed in frame A | `I_r_IB`, `B_r_BF` |
| `C_AB` | rotation, `A_r = C_AB B_r` (passive, S1 p11-12) | `C_IB`, `fk.C_Ik[k]` |
| `ξ = (ξ₀, ξ₁, ξ₂, ξ₃)` | unit quaternion, Hamilton, `(w, x, y, z)` (S2 p16-17) | `rotations.quat_*` |
| `I`, `B`, `k` | world, `base_link`, link k (on its joint axis, parallel to `B` at q = 0) | |
| `q = (I_r_IB, ξ_IB, q_j) ∈ ℝ³×SO(3)×ℝ¹²` | generalized coordinates, n_q = 19 (S7 p6) | `q` |
| `u = (I_v_B, B_ω_IB, q̇_j)` | generalized velocities, n_u = 18 (S7 p6) | `u` |
| `S = [0₁₂ₓ₆ I₁₂]` | selection matrix, `q̇_j = S u` (S7 p20) | `model.S` |
| `J_P`, `J_R` | geometric (basic) Jacobian, `v = J_P u`, `ω = J_R u` (S3 p25-26) | `point_jacobian` |
| `F_c` | contact force **acting on the robot** (ground reaction, +z) (S7 p20) | `F_c` |

`u` is exactly MuJoCo's `qvel` of a free joint (world linear velocity, body angular velocity), and
`q` its `qpos`. Only the joint order differs: the code uses the canonical order of
`config/robot.yaml` (LF, RF, LH, RH × HAA, HFE, KFE), MuJoCo the body order of the MJCF (RF, LF,
RH, LH). `RobotModel.mujoco_index()` maps by name.

## 2. The model

`load_model()` reads `ros2/mcdog_description/urdf/mcdog.urdf` (masses weighed, 1.553 kg) and
builds a tree of 18 bodies: the base, 4 × (hip, thigh, shank) on revolute joints, 4 fixed feet
(2 g each) and the massless `imu_link`. The armature comes from `config/robot.yaml → actuator`.

| | value (URDF) |
|---|---|
| HAA joints `B_r_BH` | (±0.106, ±0.052, 0.018) m |
| HAA → HFE | `(0, d_y, −d_z)`, `d_y = ±0.0392` (LH: +0.03925), `d_z = 0.020` m |
| thigh `l₁` (HFE → KFE) | 0.100 m |
| shank `l₂` (KFE → foot centre) | 0.094 m, foot sphere r = 0.01 m |
| masses | base 0.498 kg, leg 0.264 kg (hip 0.142, thigh 0.029, shank 0.090, foot 0.002) |
| joint axes | HAA +x, HFE +y, KFE +y on every leg (docs/conventions.md) |

Stand pose (HAA 0, HFE 0.70, KFE −1.40): `base_link` 0.160 m above the ground, CoM at
(−15.4, −0.4, 149) mm in the world frame with `B` at the origin of x/y, i.e. 15 mm behind the
geometric centre. That is why the hind feet carry more (see 4.3).

## 3. Kinematics

### 3.1 Forward kinematics of a leg (S1 p14-15, S3 p15)

Homogeneous transforms `T_IB T_BH T_H,thigh T_thigh,shank T_shank,F`, every joint a pure rotation
about its axis. For the foot centre in `B`:

$$
{}_B\mathbf r_{BF} = {}_B\mathbf r_{BH} + \mathbf C_x(q_1)\Big[\begin{pmatrix}0\\ d_y\\ -d_z\end{pmatrix}
+ \underbrace{\begin{pmatrix}-l_1\sin q_2 - l_2\sin(q_2+q_3)\\ 0\\ -l_1\cos q_2 - l_2\cos(q_2+q_3)\end{pmatrix}}_{\mathbf C_y(q_2)\left[(0,0,-l_1)^T + \mathbf C_y(q_3)(0,0,-l_2)^T\right]}\Big]
$$

`kinematics.leg_fk` (closed form) and `forward_kinematics` (generic tree, floating base) agree to
1e-12, and the generic one agrees with MuJoCo's `xpos`/`xmat` for all bodies to 1e-9.

### 3.2 Inverse kinematics (S4 p10)

Closed form, `kinematics.leg_ik(geo, B_r_BF, knee=-1, below=True)`, with `(x, y, z) = B_r_BF − B_r_BH`:

1. **HAA.** `C_x(q₁)` only rotates y-z. In the leg plane the foot is at `(d_y, w)` with
   `w² = y² + z² − d_y²`, so `w = −√(y² + z² − d_y²)` (foot below the hip, `below=True`) and
   `q₁ = atan2(z, y) − atan2(w, d_y)`. The other root (foot folded above the HAA axis) is the
   second solution.
2. **KFE**, law of cosines with `h = w + d_z` (foot below HFE):
   `cos q₃ = (x² + h² − l₁² − l₂²) / (2 l₁ l₂)`, `q₃ = knee · arccos(…)`, `knee = −1` = knee behind
   the foot (stand pose, `q₃ < 0`).
3. **HFE.** With `a = l₁ + l₂ cos q₃`, `b = l₂ sin q₃`: `(−x, −h) = (a s₂ + b c₂, a c₂ − b s₂)`, so
   `q₂ = atan2(−x, −h) − atan2(b, a)`.

Out of reach (`|cos q₃| > 1` or `y² + z² < d_y²`) raises `ValueError`. `whole_body_ik` does
this per leg for a given base pose (`B_r_BF = C_IBᵀ (I_r_IF − I_r_IB)`): the kinematic
"stand with the feet fixed, move the body" task. The numerical IK of S4 p39
(`leg_ik_numeric`, damped pseudo-inverse S4 p24) converges to the same solution in < 20 iterations.

### 3.3 Jacobians (S3 p19-26)

Geometric Jacobian of a revolute chain (S3 p25-26), joint j with axis `n_j` through `r_j`:
`J_P,j = n_j × (r_F − r_j)`, `J_R,j = n_j`. For the leg in `B` (`kinematics.leg_jacobian`):

$$
{}_B\mathbf J_P = \Big[\ \mathbf e_x \times \mathbf C_x(q_1)\mathbf v,\quad
\mathbf C_x(q_1)\begin{pmatrix}-l_1c_2-l_2c_{23}\\0\\l_1s_2+l_2s_{23}\end{pmatrix},\quad
\mathbf C_x(q_1)\begin{pmatrix}-l_2c_{23}\\0\\l_2s_{23}\end{pmatrix}\ \Big],\qquad
{}_B\mathbf J_R = [\,\mathbf e_x,\ \mathbf C_x(q_1)\mathbf e_y,\ \mathbf C_x(q_1)\mathbf e_y\,]
$$

with `v = (−l₁s₂ − l₂s₂₃, d_y, −d_z − l₁c₂ − l₂c₂₃)` (foot relative to the HAA joint before the
HAA rotation). At the stand pose (LF) it is

```
J_P = [[ 0.     -0.1484 -0.0719]
       [ 0.1684  0.      0.    ]
       [ 0.0392  0.0039 -0.0606]]   cond 3.2
```

- **Analytical vs. geometric** (S3 p22): for the point foot the position part is the same
  (Cartesian coordinates, `E_P = I`). For an orientation in ZYX Euler angles,
  `J_A,R = E_R(χ)⁻¹ J_R` (`analytical_jacobian_rotation`, `E_R` from S2 p32); tested by finite
  differences on the shank orientation.
- **Singularities** (S4 p14): `det J_P = 0` for the stretched knee (`q₃ = 0`, boundary
  singularity) and when the foot lies on the HAA axis (not reachable with `d_y ≠ 0`). Keep
  `|q₃| ≳ 0.2 rad` (the IK and the policies do).
- **Floating base** (S7 p7): `I_J_Q = [ I₃,  −C_IB [B_r_BQ]×,  C_IB B_J_P,q_j ]`, 6 more columns
  than the leg Jacobian. `point_jacobian(model, fk, k, k_r_kP)` gives it for any point on any body.
- **Time derivative** `J̇` (needed for `J̇u` in every task-space controller): column by column,
  `ṅ_j = ω_parent × n_j`, `ṙ_j = v_j`, `Ċ_IB = [I_ω_B]× C_IB` (`point_jacobian_dot`). Checked
  against central differences of `J` along `q(t)`.
- `E_fb`: `u = E_fb q̇` with `E_χR = 2 H̄(ξ)` for the body angular velocity (S7 p6, S2 p35).

### 3.4 Contact Jacobian (S7 p9, p13-18)

Point feet: `J_c` = the stacked `I_J_P` of the foot centres in contact (3 rows each). The rank
analysis of S7 p17-18 for a quadruped with point feet comes out exactly on mcdog
(`contact_rank_analysis`, tested):

| feet in contact | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| rank `J_c` | 0 | 3 | 6 | 9 | 12 |
| rank `J_c,b` | 0 | 3 | 5 | 6 | 6 |
| internal constraints | 0 | 0 | 1 | 3 | 6 |
| unconstrained base DoF | 6 | 3 | 1 | 0 | 0 |

The real foot is a 1 cm sphere: the material contact point rolls, so a point-foot model at the
centre is off by up to `r · Δθ_shank` (1 cm × angle). For the MuJoCo check the Jacobian is
taken at MuJoCo's actual contact point.

## 4. Dynamics

### 4.1 Equations of motion (S5 p23, S7 p20)

$$
\mathbf M(\mathbf q)\dot{\mathbf u} + \mathbf b(\mathbf q,\mathbf u) + \mathbf g(\mathbf q) = \mathbf S^T\boldsymbol\tau + \mathbf J_c^T\mathbf F_c
$$

Projected Newton-Euler (S5 p23), the same loop as exercise 2a but numeric, over all bodies k with
CoM Jacobians `J_S,k`, rotation Jacobians `J_R,k`, `Θ_k = C_Ik kΘ_k C_Ikᵀ`, `Ω_k = J_R,k u`:

$$
\mathbf M = \sum_k \mathbf J_{S_k}^T m_k \mathbf J_{S_k} + \mathbf J_{R_k}^T\boldsymbol\Theta_k\mathbf J_{R_k} + \mathrm{diag}(0_6, \Theta_{\mathrm{rotor}})
$$
$$
\mathbf b = \sum_k \mathbf J_{S_k}^T m_k \dot{\mathbf J}_{S_k}\mathbf u + \mathbf J_{R_k}^T\big(\boldsymbol\Theta_k\dot{\mathbf J}_{R_k}\mathbf u + \boldsymbol\Omega_k\times\boldsymbol\Theta_k\boldsymbol\Omega_k\big),\qquad
\mathbf g = -\sum_k \mathbf J_{S_k}^T m_k\, {}_I\mathbf g_{acc}
$$

The last term of `M` is the servo's reflected rotor inertia (armature, `N² Θ_rotor`), added to the
joint diagonal like MuJoCo does (the gyroscopic coupling of the rotor is neglected, as in MuJoCo
and Isaac Lab). `eom(model, q, u, armature=True)` returns `M, b, g`; 2.3 ms in numpy on the laptop.

Checks (all in `test_dynamics.py`):

| check | result |
|---|---|
| `M` vs `mj_fullM`, `b + g` vs `qfrc_bias`, `g` vs `qfrc_bias(u=0)` | < 2e-6 (MJCF rounding) |
| `M = Mᵀ`, eig(M) > 0, `M[:3,:3] = m I₃` | yes, 1.5529 kg |
| `b(q, 0) = 0`, `b(q, 2u) = 4 b(q, u)` | yes |
| `g = ∂U/∂q` (finite differences on SO(3)) | 1e-7 |
| energy `H = T + U` in free flight, RK4, 0.2 s | drift < 1e-5 |
| momentum without gravity, random internal torques | linear 1e-8, angular 1e-6 |
| full EoM in a MuJoCo run with ground contact, `M u̇ + b + g = Sᵀτ + τ_passive + Σ J_P(contact)ᵀ F` | 1e-4 |
| pinocchio (`crba`) | test exists, skipped: pinocchio is not installed in `.venv` |

### 4.2 What the numbers say (stand pose, `tools/dynamics_report.py`)

| quantity | value | consequence |
|---|---|---|
| link inertia about the joint (LF HAA / HFE / KFE) | 1.8e-3 / 1.3e-3 / 1.4e-4 kg m² | |
| armature / link inertia (armature 0.01) | 6 / 8 / 73 (with 0.048: 27 / 38 / 352) | `M_jj` dominated by the armature: the joints are nearly decoupled, the configuration dependence (S6 p12) is small for KFE, noticeable for HAA/HFE |
| max \|b\| at 4.4 rad/s on all joints | 0.028 N m | Coriolis can be dropped |
| max \|g_j\| (stand, base fixed) | 0.064 N m | |
| armature torque at 50 rad/s² | 0.5 N m (17 % of stall; 2.4 N m with 0.048) | fast motions need more torque than gravity does |
| apparent foot mass `Λ = (J M⁻¹ Jᵀ)⁻¹` (base fixed, S6 p20) | eig 0.38 / 0.42 / 3.5 kg (with 0.048: 1.6 / 1.8 / 16.5; without armature 0.015 / 0.06 / 0.1) | along the leg the foot is heavier than the whole robot (1.55 kg) |

### 4.3 Contacts, constraint-consistent dynamics (S7 p25)

With hard contacts `J_c u̇ + J̇_c u = 0`:

$$
\mathbf F_c = -\boldsymbol\Lambda_c\big(\mathbf J_c\mathbf M^{-1}(\mathbf S^T\boldsymbol\tau - \mathbf b - \mathbf g) + \dot{\mathbf J}_c\mathbf u\big),\quad
\boldsymbol\Lambda_c = (\mathbf J_c\mathbf M^{-1}\mathbf J_c^T)^{-1},\quad
\mathbf N_c = \mathbf I - \mathbf M^{-1}\mathbf J_c^T\boldsymbol\Lambda_c\mathbf J_c
$$

(the slide has the force the robot *exerts*, hence the sign) and the constraint-consistent
dynamics `N_cᵀ (M u̇ + b + g) = N_cᵀ Sᵀ τ` without `F_c`. `contact_dynamics`, `contact_forces`,
`forward_dynamics_contact`; tested: `J_c N_c = 0`, `N_c² = N_c`, `N_cᵀ J_cᵀ = 0`, the feet do not
accelerate, the projected EoM holds.

**Standing still** (`control.static_torques`: `Sᵀτ + J_cᵀF_c = g`, minimal ‖τ‖, S7 p32-34):

| leg | τ HAA / HFE / KFE [N m] | % of stall | F_c [N] |
|---|---|---|---|
| LF | 0.001 / 0.044 / 0.189 | 0 / 1.5 / 6.4 | (0.06, −0.41, 3.37) |
| RF | 0.001 / 0.044 / 0.191 | 0 / 1.5 / 6.5 | (0.06, 0.41, 3.41) |
| LH | 0.001 / 0.024 / 0.231 | 0 / 0.8 / 7.9 | (−0.06, −0.61, 4.21) |
| RH | 0.001 / 0.023 / 0.233 | 0 / 0.8 / 7.9 | (−0.06, 0.60, 4.24) |

Σ F_z = 15.233 N = m g. The minimal-torque solution pushes the feet slightly inwards
(|F_t|/F_n ≤ 0.15, inside any friction cone): these are the internal forces of S7 p32-33, the six
free directions with four feet. Crouch: knees 0.25-0.33 N m (11 %). **In position mode**
(stiffness 3.64 N m/rad) these torques sag the knees by 3.7° standing and 5.2° crouched.

### 4.4 Touchdown (S7 p29)

Perfectly inelastic impact, `u⁺ = N_c u⁻`, `E_loss = −½ ṙ_c⁻ᵀ Λ_c ṙ_c⁻`. Dropping flat on four
feet at 0.3 m/s (`dynamics.impact`):

| | energy lost | joint speed after | impulse per foot (z) |
|---|---|---|---|
| with armature 0.01 | 63 of 70 mJ (91 %) | 0.53 rad/s | 0.10-0.11 N s |
| with armature 0.048 | 68 of 70 mJ (98 %) | 0.13 rad/s | 0.11-0.12 N s |
| without armature | 12 of 70 mJ (17 %) | 4.9 rad/s | 0.02 N s |

The rotor inertia makes the legs act almost rigid at impact: 5× the impulse goes through the
gearbox. Soft touchdowns (low foot speed at contact) matter more on this robot than the lecture's
"light feet" argument suggests.

## 5. The actuator

### 5.1 Two drive modes

| | position mode (OPERATING_MODE 0) | PWM mode (OPERATING_MODE 2, `control.mode: pwm`) |
|---|---|---|
| who closes the loop | servo firmware | the Pi (`python/mcdog/servo/pwm.py`, `servo_bridge.py`) |
| measured behaviour | ~60 ms dead time, fixed acceleration ramp (~8.5 rad/s²), fitted as PD kp 3.64 N m/rad, kd 0.64, 50 ms delay | motion after ~10 ms, 20° in 116 ms (position mode 366 ms) |
| what the host sets | goal position | motor voltage `duty · V_supply` |
| loop rate | firmware | measured ~81 Hz with 0.33 s stalls before; now ~160 Hz real-time thread, ~6 ms from measurement to duty (docs/sim2real.md) |
| torque | not commandable (only via the goal offset) | open loop through the motor model (5.2) |

### 5.2 DC-motor model (`dynamics/actuator.py`)

A DC motor behind the 345:1 gearbox, at the joint (`tau = N k_t i`, `V_m = R i + k_e N q̇`):

$$
\tau = \tau_{stall}\Big(d\,\frac{V_s}{V_n} - \frac{\dot q}{\omega_0}\Big)
\qquad\Longleftrightarrow\qquad
d = \frac{V_n}{V_s}\Big(\frac{\tau}{\tau_{stall}} + c_{emf}\,\frac{\dot q}{\omega_0}\Big)
$$

`τ_stall = 2.94 N m` (12 V datasheet), `ω₀ ≈ 4.5 rad/s` (extrapolated, docs/sim2real.md). The
back-EMF acts as damping `τ_stall/ω₀ = 0.65 N m s/rad`. One duty LSB (1/1000) = 2.9 mN m.

**Friction.** The position-mode fit gave 6.5 mN m (the firmware hides it). In PWM mode the
break-away duty is 5-15 % (docs/sim2real.md#pwm-controller-on-the-pi), i.e. **0.15-0.44 N m**, and
the PWM-mode fit of 2026-11-07 (`sysid/pwm_v3_2026-11-07.yaml`) gives a Coulomb friction of
0.06-0.10 N m, now `actuator.friction: 0.08` in `config/robot.yaml` and in the MJCF. Break-away: 2-3× the largest gravity torque of a hanging leg (0.16 N m) and about the
standing knee torque (0.19-0.23 N m). The gearbox is effectively not back-drivable for the
torques gravity produces. MuJoCo results with this friction are in 6.2.

What is **not** known yet, and the reason "torque control" is open loop for now:

1. **τ_stall and ω₀ at our supply** were never measured on their own (datasheet / extrapolation;
   the PWM fit keeps them fixed and fits kp, kd, armature, friction).
2. **Armature.** 0.048 kg m² came from position-mode data, where the firmware's acceleration ramp
   dominates. The PWM fit gives 0.01 with a spread of 0.0002-0.02: it is poorly determined. The
   two PWM step times alone do not pin it down either: on the DC-motor model anything from
   J = 0.003 to 0.03 reproduces 116 ms / 185 ms with ω₀ 4.7-6 rad/s and τ_stall 2.9-4 N m (the
   steps are speed limited). Other STS3215 models use 0.021-0.028.
3. **Current → torque.** Present_Current (6.5 mA/LSB) has **no sign** on the STS3215
   (`mcdog.servo.robot`), and `k_τ` (N m/A at the joint) and the no-load current are unknown.
   `ServoMotorModel.torque_from_current(current, sign)` takes the sign from the duty and refuses
   to run without a calibrated `k_τ`.
4. **Friction**: the break-away duty is known (5-15 %), the friction while moving (Coulomb +
   viscous, direction and load dependence) is not.

`identify_pwm_actuator` fits all four (τ_stall, back-EMF damping, friction, armature) in one linear
least-squares problem from a PWM recording of a leg hanging free, with the link torques from the
model (`link_torques` = `M q̈ + b + g` with the base fixed). Tested on synthetic data
(recovers the parameters to 0.1 %).

### 5.3 Loop rate, delay and damping

PD on the joint, plant `J s² + c s`, delay `T` (a sampled loop at f Hz adds ~1.5/f for zero-order
hold and one sample of computation, plus the bus). Largest kp for 45° phase margin, kd = 0.44
(= 150 duty/(rad/s)), `actuator.max_kp_for_margin`:

| | delay | J = 0.048, back-EMF kept | J = 0.048, back-EMF compensated | J = 0.025, back-EMF kept |
|---|---|---|---|---|
| PWM, 81 Hz | 28.5 ms | kp ≤ 12.9 N m/rad (2.4 Hz) | kp ≤ 2.4 | kp ≤ 16.1 |
| PWM, 250 Hz | 10 ms | kp ≤ 21.5 N m/rad (3.2 Hz) | kp ≤ 4.1 | kp ≤ 30.8 |

- The gains of `tools/gain_test.py` (8000 duty/rad = 23.5 N m/rad) have 42° phase margin at
  250 Hz but only **20° at 81 Hz**: the slow loop costs more than half of the usable stiffness.
- **Back-EMF compensation on the measured velocity costs stiffness.** The motor's back-EMF is
  damping that acts without delay; cancelling it with the measured (delayed) velocity leaves only
  the delayed kd. Controller v3 does this on purpose (`control.pwm.backemf: 1`, so that the joint
  acts like the simulation's `delayed_dc_motor`, docs/sim2real.md#pwm-controller-on-the-pi). With
  its gains it is fine, but it limits how far kp can be raised (kd 0.64, ~160 Hz, ~6 ms bus,
  i.e. ~15 ms total delay):

  | | phase margin at kp 3.64 | largest kp for 45° |
  |---|---|---|
  | v3, `backemf: 1`, J = 0.048 / 0.025 | 56° / 55° | 6.1 / 6.7 N m/rad |
  | v1, `backemf: 0`, J = 0.048 / 0.025 | 108° / 121° | 22.8 / 29.4 N m/rad |

  With the PWM-fitted armature J = 0.01 the limit moves from kp to **kd**: the crossover sits near
  kd/J (~12 Hz at kd 0.77), where a few ms of delay cost a lot of phase. kp 4.4 / kd 0.77 (the
  current preset): 59° / 42° / 19° phase margin at 6 / 10 / 15 ms delay; kp 7 / kd 1.3: 43° / 13° / −24°.
  The gain sweep found a limit cycle at kp 7 / kd 1.3 on HAA (docs/sim2real.md "Gain sweep"),
  which agrees qualitatively; the measured 8-9 Hz is lower than this model's ~20 Hz crossover
  (friction, the 0.077 rad/s velocity quantization and the 10 ms filter are not in the model).

  To get a stiffer joint (the "raise kp" step in docs/sim2real.md), either keep part of the
  back-EMF (`backemf` < 1, and fit/train the actuator with it) or raise kd together with kp and
  shorten the delay. Feed-forward on the *reference* velocity (`ff_velocity`, v2) has no such
  limit, but needs a policy trained for it.
- At ~160-250 Hz the margins are close to the 250 Hz row of the table above.
- For model torques on the robot use `mcdog.servo.pwm.duty_for_torque(tau, qd, gains, friction, v_dir)`,
  the same inverse as `ServoMotorModel.duty`. Pass the **reference** velocity as `qd` (or 0 for
  gravity compensation at rest), not the measured one: v3's `backemf` term already handles the
  measured velocity.
- The bandwidth of any joint loop is a few Hz. This bounds every controller below.

## 6. The controllers of the lecture on mcdog

All of them are in `dynamics/control.py` (names C0-C9 as in the midterm-2 cheatsheet) and run in
MuJoCo through `dynamics/mjsim.py` (`TorqueSim`: position actuators turned into torque
actuators, clipped at 2.94 N m, controller rate and command delay as parameters).

### 6.1 Feasibility

✔ works with what we have · ◐ partly / as feed-forward / after a calibration · ✘ not with these actuators

| controller | slides | ✔◐✘ | mode | missing measurement | what it needs |
|---|---|---|---|---|---|
| **Closed-form / numerical IK**, foot trajectories → joint goals | S4 p10, p39 | ✔ | position or PWM (PD on Pi) | – | done: `leg_ik`, `whole_body_ik`, the crawl gait of section 7 |
| **Inverse differential kinematics / trajectory control** `q̇* = J⁺(ṙ* + K(r* − r))` | S4 p12-13, p45 | ✔ | position (integrate q̇* to a goal) | – | joint goals at ≥ 50 Hz. Position mode adds ~60 ms lag, so K ≲ 5/s |
| **Multi-task kinematics, prioritized** (feet fixed > base pose > posture) | S4 p21-31 | ✔ | position | base pose (IMU + leg odometry) | `prioritized_accelerations` / `hierarchical_lsq` on velocity level |
| **C0 joint PD / impedance** `τ = kp e + kd ė` | S6 p12 | ✔ | position: fixed by the firmware (≈ kp 3.64, P-coefficient only); PWM: free | – | PWM already does it (`pwm.py`). kp ≤ 13 (81 Hz) / 21 (250 Hz) N m/rad |
| **C1 PD + gravity compensation** `τ = kp e + kd ė + ĝ(q)` | S6 p12 | ◐ → ✔ | PWM: `duty = d_PD + ĝ/τ_stall`. Position mode: shift the goal, `q_goal = q* + ĝ/kp_eff` | duty→torque scale (τ_stall) | identify the actuator (5.2). On the floor `ĝ` = `static_torques` (contact distribution), not `g[6:]`. Small effect: the static error is dominated by the friction band ±f/kp (±2.4-6.9° at kp 3.64), `ĝ` only moves its centre (6.2) |
| **C2 joint inverse dynamics / computed torque** `τ = M(q̈* + kp e + kd ė) + b + g` | S6 p13 | ◐ | PWM | armature (it *is* M), τ_stall | ≈ `J_a q̈* + ĝ` because M is diagonal and b ≈ 0: an acceleration feed-forward. Bandwidth limit as C0 |
| **C3 task-space inverse dynamics** (one foot, path 1) | S6 p14, p21 | ◐ | PWM, swing leg | as C2 | foot trajectories in swing; feedback better kept in joint space (cond J = 3) |
| **C4 operational space** `τ = Jᵀ(Λẇ* + μ + p)` | S6 p20-21 | ◐ | PWM | as C2 | Λ is dominated by the armature (foot 0.4-3.5 kg), so the "dynamically consistent" weighting is just the armature: no gain over C3 |
| **Task-space impedance** `τ = Jᵀ(K Δr − D v) + ĝ` | S6 p12, p21 | ◐ | PWM | τ_stall, friction | foot stiffness ≈ kp_joint / (lever 0.07-0.17 m)² → 500-4000 N/m at kp 13. Useful for soft touchdown (4.4) |
| **C5 hybrid force/motion** (selection matrices) | S6 p27-28 | ✘ (◐ later) | PWM | contact force: no foot sensor, unsigned current | the standing foot force is ~4 N = 0.2 N m at the knee, inside the static friction band (0.15-0.44 N m): an open-loop force command is off by ±100 %. Needs a current-based torque estimate after the motor (the current sees the motor torque, before the gearbox friction) and a scale to check |
| **C6/C7 null space, hierarchical tasks (dynamic level)** | S6 p14, p35-38 | ◐ | PWM | as C2 | the algebra is done; with 4 feet down the base task uses up all motion DoF (only the 6 internal forces are left) |
| **C8 inverse dynamics as QP / hierarchical LSQ** `x = (u̇, F_c, τ)` | S6 p35-38, S7 p35-37 | ◐ | PWM, as feed-forward | base pose & twist (IMU + leg kinematics), contact state, τ_stall | `stand_wbc` (no inequality solver: check `friction_cone_ok`). 3.4 ms on the laptop, est. 2-4× on the Pi 5 → 50-100 Hz in its own thread, not inside the 250 Hz bus loop |
| **C9 constraint-consistent inverse dynamics, contact force distribution** | S7 p25, p32-34 | ◐ | PWM, as feed-forward on a joint PD | as C8 | `constraint_consistent_id` / `static_torques`. Null-space term = internal forces |
| **Whole-body control with contact forces** for walking | S7 p30-37 | ✘ (for now) | – | contact detection, foot forces, torque accuracy | joint loop ≥ 250 Hz without stalls, identified actuator, contact estimate (from `F_c` vs. joint torque or kinematics), an inequality QP (OSQP) |

The RL policy of this repository is not a lecture controller. It is trained on the identified
position-mode actuator (`config/robot.yaml → actuator`) and should keep running it. The
model-based controllers here are for standing, posing, soft landing, feed-forward torques and
for understanding what the policy has to deal with.

### 6.2 Simulation results (MuJoCo, `tools/dynamics_report.py --sim`)

**Stand WBC** (C8, base height step −15 mm, base PD kp 100 1/s², kd 20 1/s, perfect state):

Armature 0.01 (PWM fit), the MJCF joint damping compensated:

| loop | delay | torque scale | joint friction | error after 1 s | tilt |
|---|---|---|---|---|---|
| 250 Hz | 4 ms | 1.0 | 0.0065 N m | 0.3 mm | 0.02° |
| 81 Hz | 12 ms | 1.0 | 0.0065 | 0.4 mm | 0.04° |
| 81 Hz | 50 ms | 1.0 | 0.0065 | 1.5 mm | 0.13° |
| 250 Hz | 4 ms | 0.7 | 0.0065 | 5.2 mm | 0.03° |
| 250 Hz | 4 ms | 1.3 | 0.0065 | 3.1 mm | 0.34° |
| 250 Hz | 4 ms | 1.0 | 0.05 | 3.0 mm | 0.17° |
| 220 Hz | 5 ms | 1.0 | **0.15** | 8.7 mm | 0.24° |
| 220 Hz | 5 ms | 1.0 | **0.30** | 13.0 mm | 0.02° |
| 220 Hz | 5 ms | 1.0 | **0.44** | 13.0 mm | 0.02° |

The slow base task (1.6 Hz) tolerates delay, as long as base pose and velocity are known. With
the smaller armature a ±30 % torque error costs 3-5 mm. The WBC has no joint friction model: from
0.15 N m friction on, the base stops 8-13 mm short of the 15 mm step (the WBC torques, 0.15-0.2 N m,
are below the friction), so a friction feed-forward or an integrator on the base task is needed
before it is useful on the robot. Base pose and velocity are not measured directly on the robot:
orientation and angular velocity come from the IMU, position and velocity from leg kinematics
with the feet in contact.

**Hanging leg** (fixed base, q* = (0.3, 1.2, −0.6), start 10° below, kd 0.3, static error of LF HFE):

| kp [N m/rad] | friction [N m] | PD | PD + g |
|---|---|---|---|
| 3.64 | 0.0065 | −1.81° | −0.11° |
| 23.5 | 0.0065 | −0.27° | 0.00° |
| 3.64 | 0.15 | −3.58° | −1.97° |
| 3.64 | 0.30 | −5.10° | −3.60° |
| 23.5 | 0.30 | −0.29° | −0.02° |

With the real friction, gravity compensation removes the gravity part (~1.6° at kp 3.64) and
leaves the friction band ±f/kp (0.3/3.64 = ±4.7°, 0.3/23.5 = ±0.7°). At the PWM gains the effect
of `ĝ` is a few encoder ticks (1 tick = 0.088°). What helps more on this robot: higher kp (needs
the fast loop, 5.3) and friction feed-forward (`control.pwm.friction`, on in v2, off in v3).

**Standing with zero motor torque** (MuJoCo, 1 s): friction 0.0065 N m → the base drops 23 mm,
0.15 N m → 6 mm, 0.3 N m → 1.7 mm. The gearbox carries the robot on its own.

## 7. Crawl gait

A statically stable crawl, solved only with the kinematics of section 3 (`dynamics/gait.py`).
The base keeps its height and orientation, the feet are planned in the world frame, and every
sample is one `whole_body_ik` call (closed-form leg IK in the base frame, S4 p10).

One cycle, the legs in the order **LH → LF → RH → RF** (each swing is followed by the front leg of
the same side, so the body moves little between them):

1. **Shift.** Move the base, feet fixed, until the CoM lies inside the triangle of the other three
   feet with `margin` (default 20 mm) to every edge. The target is the closest point on the line
   from the current CoM to the triangle's incentre that has this margin (`com_target`); the base
   moves by the CoM error, iterated because the CoM moves with the legs.
2. **Swing.** That foot moves forward by `step_length` on a half circle,
   `p(φ) = p₀ + (L/2 (1 − cos φ), 0, h sin φ)`, `h = L/2`, with `φ = π (1 − cos(π s))/2` so the
   foot starts and lands with zero speed.
3. After the four swings, **body**: the base moves forward by `step_length` with all four feet down.

Why the shift is needed: in the stand pose the CoM is 15 mm behind the centre, almost on the
diagonals of the support. Its distance to the tipping edge when one foot lifts:

| foot in the air | LF | RF | LH | RH |
|---|---|---|---|---|
| CoM margin, no shift | +7.9 mm | +7.2 mm | **−7.2 mm** (tips) | **−7.9 mm** (tips) |

With position control (servo position mode, the PD on the Pi, or MuJoCo's position actuators)
the joints sag under load by `g/kp`. `goal_offsets` adds the static torque of the current support
(`static_torques`) divided by the stiffness to the goals: the gravity compensation of S6 p12 for
a position-controlled joint.

Results in MuJoCo (`sim/mujoco/crawl_demo.py`; MJCF position actuators = the PWM-fitted actuator,
kp 4.4, damping 0.77, armature 0.01, joint friction 0.08 N m; 2 cycles of 3 cm, 25.5 s):

| variant | base moved (planned 7.6 cm incl. the final centring) | sideways | lowest base | max tilt |
|---|---|---|---|---|
| with goal offsets | +8.0 cm | +0.9 cm | 0.159 m | 0.8° |
| without goal offsets | +6.0 cm | +0.9 cm | 0.154 m | 1.9° |
| with offsets, 50 ms command delay | +7.7 cm | +0.9 cm | 0.159 m | 0.8° |
| 4 cm steps, no offsets, 50 ms delay | +8.6 cm (planned 9.8) | +0.9 cm | 0.153 m | 2.3° |

The stance feet do not slip (6.1-6.2 cm per foot for 6.0 planned). The minimal CoM margin on
three feet is 19 mm (the swinging leg moves the CoM by ~1 mm). Joint tracking error up to 8°
(at the swing lift-off, kp 4.4 is soft). `tests/test_gait.py` checks the plan (margin, IK, feet
fixed in stance, half circle) and one cycle in MuJoCo with 20 ms delay.

```bash
.venv/bin/python sim/mujoco/crawl_demo.py --viewer                  # watch it
.venv/bin/python sim/mujoco/crawl_demo.py --step 0.04 --delay 0.05  # longer steps, slower servo
```

**Not run on the robot.** Before that: replay the saved trajectory (`--save`) with the robot on
the stand (legs in the air), then on the floor with a tether; the 50 Hz joint targets go to the
servo bridge like the policy's `/joint_commands`. Open points: the real CoM (kitchen scale test,
8.2 step 4), friction-induced sag beyond `g/kp` (±0.08/4.4 = ±1°), and the IMU to check that
the base stays level.

## 8. Recommendation: what to try first, and how to test it safely

### 8.1 Preconditions

- The PWM loop at ~250 Hz **without the 0.33 s stalls**. With the 50 ms watchdog a stall switches
  the torque off: harmless for a hanging leg, a fall when standing on torque control. Before
  that is fixed, only test on the stand.
- The bus error of servo 11 (~1/min): one missed read must not turn into a wrong velocity
  estimate (hold the last value, do not differentiate across the gap). A missed write leaves the
  last duty applied until the next cycle.
- Safety as in docs/safety.md: robot on its stand, legs hanging free, `max_duty` low
  (0.15 ≙ 0.44 N m at standstill, enough for twice the hanging-leg gravity torque), one joint,
  then one leg, then four. `tools/servo_safe_off.py` ready, soft limits on.
- Every step runs in MuJoCo first (`TorqueSim` with the measured rate, delay and a ±30 % torque
  error) before it runs on the robot.

### 8.2 Steps

1. **No new measurement: identify the PWM actuator from the existing recordings.** The bag of
   `tools/actuator_excite.py air` has q, q̇, duty and current per joint at every cycle, legs hanging
   free. For each joint: filter q, differentiate, `tau_link = link_torques(model, q, q̇, q̈)`, then
   `identify_pwm_actuator(tau_link, q̇, q̈, duty, v_supply)` → τ_stall, ω₀, armature, friction.
   A regression of `tau_link + J_a q̈ + friction` on the measured current gives `k_τ` and
   the no-load current. Put the result into `config/robot.yaml → actuator` (pwm part) and check
   it against docs/sim2real.md's position-mode values.
2. **Calibration on the stand** (needs your OK, moves motors). The break-away duty is known
   (5-15 %); what is missing is the scale duty → torque. Leg horizontal backwards (HFE 1.5 rad,
   KFE 0: the model says `g_HFE = 0.135 N m` = 4.6 % duty), duty ramp up and down very slowly with
   the PD off: the duties where the leg starts to move up and down are `ĝ ± f` in duty units,
   their centre is the gravity torque (known from the model), their half width the static
   friction. Repeat with a known mass at the foot (100 g at 0.19 m: +0.19 N m) → τ_stall from the
   shift of the centre, `k_τ` from Present_Current.
3. **PD + g in PWM mode on the hanging leg**: `duty = clip(d_PD + duty_for_torque(ĝ(q), 0, gains))`. Approach the
   same goal from above and from below, with and without `ĝ`: without `ĝ` the two static errors
   are centred on `−g/kp`, with `ĝ` on 0, the spread is the friction band (6.2). This separates
   gravity and friction on the robot and checks the sign and scale of `ĝ`.
4. **Feet on a kitchen scale, position mode** (no torque control needed): the model predicts
   344 / 348 / 429 / 432 g under LF / RF / LH / RH in the stand pose. A mismatch means the CoM or
   the masses of the URDF are off, and every feed-forward torque with them.
5. **Standing with a feed-forward**: joint PD (position mode or PWM) plus `static_torques` as
   feed-forward (in position mode as a goal offset `τ_ff / 3.64`: removes the 3.7° knee sag).
6. **Later**: `stand_wbc` / `constraint_consistent_id` at 50-100 Hz as feed-forward, joint PD at
   250 Hz underneath, base state from IMU + leg kinematics; soft touchdown with task-space
   impedance on the swing foot. Hybrid force control and torque-based walking only with a
   current-based torque estimate that is checked against a scale.

## 9. Module overview

| file | content |
|---|---|
| `dynamics/rotations.py` | C_x/C_y/C_z, ZYX Euler, quaternions (Shepperd), rotation vector, E/H matrices, orientation error |
| `dynamics/model.py` | URDF → `RobotModel` (bodies, legs, armature, `S`, poses, MuJoCo index maps) |
| `dynamics/kinematics.py` | floating-base FK, body velocities, point Jacobians and their derivatives, contact Jacobian, CoM, `E_fb`, integration on SO(3); leg FK/IK/Jacobian closed form, numerical IK, whole-body IK |
| `dynamics/dynamics.py` | `eom` (M, b, g), energy, momentum, forward dynamics, contact dynamics (Λ_c, N_c, F_c), impacts, foot apparent mass |
| `dynamics/control.py` | C0-C9, `static_torques`, `stand_wbc`, `friction_cone_ok`, `pinv_tol` (absolute tolerance like MATLAB `pinv(A, tol)`, needed for null-space projections) |
| `dynamics/actuator.py` | `ServoMotorModel` (duty ↔ torque, back-EMF, current), loop margins, `link_torques`, `identify_pwm_actuator` |
| `dynamics/mjsim.py` | `TorqueSim`: MuJoCo with torque actuators (or the MJCF position actuators, `torque_actuators=False`), controller rate and delay, fixed or floating base |
| `dynamics/gait.py` | kinematic crawl gait: `plan_crawl`, `support_margin`, `com_target`, `goal_offsets`, `sample` |
| `sim/mujoco/crawl_demo.py` | the crawl gait in MuJoCo (headless or `--viewer`, `--delay`, `--save`) |
