"""Gait: a calm, regular trot at low speed first, speed later (round g1, 2026-11-06).

Built on ``McdogFlatFastAsymEnvCfg`` (measured servo model, sensor realism, wide domain
randomisation, privileged critic). The real robot on s2 (video 2026-11-06): big swings that
fling the lower leg forward, constant twitching of the legs, no regular step pattern, the body
rolling, legs splayed. Differences:
  * low, fixed command ranges, no speed curriculum: vx -0.2..0.3 m/s, vy +-0.15, wz +-0.6
  * trot reward: diagonal feet in the same contact state, the two diagonals alternating
  * foot clearance as a target (TARGET_CLEARANCE), too high costs like too low: no flinging
  * shorter steps (feet_air_time 1.0 -> 0.25), calmer actions and joints (action_rate,
    joint acceleration and velocity penalties up), legs less splayed (HAA deviation up)
  * no toe catching (feet_stumble), no scraping (feet_slide up), no sagging (base_height up):
    on the real robot the toes caught the floor and the legs folded back
"""
from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import curriculums as mcdog_curriculums
from . import rewards as mcdog_rewards
from .fast_env_cfg import McdogFlatFastAsymEnvCfg, _play

TARGET_CLEARANCE = 0.04   # m, gap foot ball <-> ground in the swing (s2: >= 0.06 one-sided -> flinging)
FEET_ORDERED = ["LF_foot", "RF_foot", "LH_foot", "RH_foot"]
RANGES = {"lin_vel_x": (-0.2, 0.3), "lin_vel_y": (-0.15, 0.15), "ang_vel_z": (-0.6, 0.6)}


def _ranges(cfg):
    r = cfg.commands.base_velocity.ranges
    r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = RANGES["lin_vel_x"], RANGES["lin_vel_y"], RANGES["ang_vel_z"]
    cfg.curriculum.forward_vel = None


@configclass
class McdogFlatGaitEnvCfg(McdogFlatFastAsymEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ranges(self)
        r = self.rewards
        # regular step pattern
        r.trot = RewTerm(func=mcdog_rewards.trot, weight=0.5,
                         params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED,
                                                              preserve_order=True)})
        # foot height: a target band instead of a minimum
        r.foot_clearance.params["target_height"] = TARGET_CLEARANCE
        r.foot_clearance.params["two_sided"] = True
        # shorter, calmer steps
        r.feet_air_time.weight = 0.25            # fast: 1.0 (long flights -> big swings)
        r.action_rate_l2.weight = -0.5           # fast: -0.2
        r.dof_acc_l2.weight = -1.0e-6            # fast: -2.5e-7
        r.joint_vel_l2.weight = -5.0e-4          # fast: -1e-4
        # legs under the body, not splayed
        r.joint_deviation_haa.weight = -0.3      # fast: -0.1
        # the real s2 caught the floor with its toes and the legs folded back: no toe catching,
        # no scraping the foot forward on the ground, and do not sag into the folded legs
        r.feet_stumble = RewTerm(func=mcdog_rewards.feet_stumble, weight=-1.0,
                                 params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED)})
        r.feet_slide.weight = -0.5               # fast: -0.1
        r.base_height.weight = -20.0             # fast: -10


@configclass
class McdogFlatGait2EnvCfg(McdogFlatGaitEnvCfg):
    """Round g2: g1 trotted cleanly but shuffled (apex ~1 cm, 1.8 steps/s, air 0.2 s): the
    speed-weighted clearance let slow feet off. Clearance now counts for every foot without
    ground contact (one-sided minimum, so a short lift is penalised all the way), and longer
    steps are worth more again."""

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.foot_clearance.params["two_sided"] = False
        r.foot_clearance.params["target_height"] = TARGET_CLEARANCE
        r.foot_clearance.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=FEET_ORDERED,
                                                               preserve_order=True)
        r.foot_clearance.params["asset_cfg"] = SceneEntityCfg("robot", body_names=FEET_ORDERED,
                                                              preserve_order=True)
        r.foot_clearance.weight = -20.0          # g1: -10 (tanh-weighted)
        r.feet_air_time.weight = 0.5             # g1: 0.25


@configclass
class McdogFlatGait2EnvCfg_PLAY(McdogFlatGait2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


@configclass
class McdogFlatGaitEnvCfg_PLAY(McdogFlatGaitEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


@configclass
class McdogFlatGaitNoImuEnvCfg(McdogFlatGaitEnvCfg):
    """Gait without IMU in the policy (the critic keeps it), like Fast-NoImu."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base_ang_vel = None
        self.observations.policy.projected_gravity = None


@configclass
class McdogFlatGaitNoImuEnvCfg_PLAY(McdogFlatGaitNoImuEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


# ------------------------------------------------------------------ action low-pass
FILTER_ALPHA = 0.5  # weight of the previous joint target (~5 Hz cut-off at 50 Hz, ~20 ms extra lag)


@configclass
class McdogFlatGaitFiltEnvCfg(McdogFlatGaitEnvCfg):
    """Gait + low-pass on the joint targets, the same filter runs on the robot (deploy.yaml
    action_filter). Against the twitching on the real robot that the simulation does not show:
    the targets cannot jump from one step to the next, whatever the real sensors feed the policy."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.filter_alpha = FILTER_ALPHA


@configclass
class McdogFlatGaitFiltEnvCfg_PLAY(McdogFlatGaitFiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


@configclass
class McdogFlatGait2FiltEnvCfg(McdogFlatGait2EnvCfg):
    """g2 + the same low-pass on the joint targets as Gait-Filt (g1f: no loss in the simulation)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.filter_alpha = FILTER_ALPHA


@configclass
class McdogFlatGait2FiltEnvCfg_PLAY(McdogFlatGait2FiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


# ------------------------------------------------------------------ round g3
APEX_WEIGHT = -4.0   # per landing and metre below the target, x dt (feet_air_time is 0.25 per landing and second)


@configclass
class McdogFlatGait3FiltEnvCfg(McdogFlatGaitFiltEnvCfg):
    """Round g3: g1f (clean trot, filter) + a penalty at each touchdown for how far that swing's
    highest point stayed below TARGET_CLEARANCE. g1/g1f shuffled at ~1 cm apex, g2 (penalty for
    every foot in the air) stopped stepping."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex = RewTerm(
            func=mcdog_rewards.swing_apex, weight=APEX_WEIGHT,
            params={"target_height": TARGET_CLEARANCE,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)})


@configclass
class McdogFlatGait3FiltEnvCfg_PLAY(McdogFlatGait3FiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


@configclass
class McdogFlatGait3FiltStrongEnvCfg(McdogFlatGait3FiltEnvCfg):
    """g3 with the apex penalty twice as strong."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex.weight = 2 * APEX_WEIGHT


@configclass
class McdogFlatGait3FiltStrongEnvCfg_PLAY(McdogFlatGait3FiltStrongEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


# ------------------------------------------------------------------ round g4
TRACK_STD_LIN, TRACK_STD_YAW = 0.1, 0.2   # fast: 0.25 / 0.3


@configclass
class McdogFlatGait4FiltEnvCfg(McdogFlatGait3FiltEnvCfg):
    """Round g4: g3f with tighter velocity tracking. With std 0.25 m/s standing still on a
    0.2 m/s command still earned 53 % of the tracking reward: g1 reached only 0.13 of 0.2 m/s,
    g2 stopped walking at no real cost. std 0.1: standing earns 2 %, 0.07 m/s error still 61 %."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params["std"] = TRACK_STD_LIN
        self.rewards.track_ang_vel_z_exp.params["std"] = TRACK_STD_YAW


@configclass
class McdogFlatGait4FiltEnvCfg_PLAY(McdogFlatGait4FiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


# ------------------------------------------------------------------ round g5
APEX_WEIGHT_G5 = -100.0


@configclass
class McdogFlatGait5FiltEnvCfg(McdogFlatGait4FiltEnvCfg):
    """Round g5: g4f with an apex penalty that matters. Per-landing terms are scaled by dt (0.02 s):
    -4 cost a shuffling g3f (~3 cm short, ~7 landings/s) 0.02/s against 1.8/s tracking, the apex
    did not change. -100: ~0.4/s while shuffling, 0 at 4 cm."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex.weight = APEX_WEIGHT_G5


@configclass
class McdogFlatGait5FiltEnvCfg_PLAY(McdogFlatGait5FiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


@configclass
class McdogFlatGait5FiltStrongEnvCfg(McdogFlatGait5FiltEnvCfg):
    """g5f with apex -250 (~1/s while shuffling): brackets the weight."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex.weight = 2.5 * APEX_WEIGHT_G5


@configclass
class McdogFlatGait5FiltStrongEnvCfg_PLAY(McdogFlatGait5FiltStrongEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


# ------------------------------------------------------------------ round g6
APEX_REWARD = 4.0   # per touchdown at >= TARGET_CLEARANCE, x dt: ~0.5/s at ~7 touchdowns/s


@configclass
class McdogFlatGait6FiltEnvCfg(McdogFlatGait4FiltEnvCfg):
    """Round g6: g4f (strict tracking, filter) with the swing apex as a REWARD per touchdown,
    min(apex, 4 cm) / 4 cm. g2 and g5 (penalties for low or any swing) stopped stepping."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex.weight = APEX_REWARD
        self.rewards.swing_apex.params["positive"] = True


@configclass
class McdogFlatGait6FiltEnvCfg_PLAY(McdogFlatGait6FiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


@configclass
class McdogFlatGait6FiltStrongEnvCfg(McdogFlatGait6FiltEnvCfg):
    """g6f with the apex reward twice as large."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex.weight = 2 * APEX_REWARD


@configclass
class McdogFlatGait6FiltStrongEnvCfg_PLAY(McdogFlatGait6FiltStrongEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)


# ------------------------------------------------------------------ PWM drive mode (2026-11-07)
def _pwm_actuators(cfg):
    """The servos in PWM mode as on the robot since 2026-11-07 (control.mode: pwm): the PD runs
    on the Pi (gains known exactly), a fitted DC motor model turns the duty into torque, 5-15 ms
    actuation delay instead of the firmware's ~60 ms dead time and acceleration ramp, and the
    joint velocity observation lags 15-35 ms like the servo's Present_Velocity."""
    from mcdog_lab.assets import pwm_actuator_cfg
    from mcdog_lab.paths import robot_config

    from .fast_env_cfg import MOTOR_STRENGTH

    act = pwm_actuator_cfg()
    act.strength_range = MOTOR_STRENGTH          # supply voltage 10.5-12.6 V, servo spread
    act.motor_damping_range = (0.7, 1.3)          # back-EMF over- / under-compensated
    act.coulomb_range = (0.5, 2.0)                # PWM v3 fit 0.057-0.104 N*m, backlash on top
    act.supply_sag_range = (0.0, 0.08)            # 3S LiPo + wiring under full load (user, 2026-11-07)
    act.supply_noise_std = 0.02
    act.supply_noise_tau = 2.0
    cfg.scene.robot.actuators = {"legs": act}
    # PD gains: software, but the web app has presets (kp 3.64-5.5): train 0.8-1.2 x around 4.4 / 0.77
    cfg.events.actuator_gains.params["stiffness_distribution_params"] = (0.8, 1.2)
    cfg.events.actuator_gains.params["damping_distribution_params"] = (0.8, 1.2)
    lo, hi = robot_config()["actuator_pwm"]["velocity_obs_lag"]
    cfg.observations.policy.joint_vel.params["min_delay"] = float(lo)
    cfg.observations.policy.joint_vel.params["max_delay"] = float(hi)
    _gravity(cfg)


GRAVITY_ADD = ([-0.3, -0.3, -0.8], [0.3, 0.3, 0.8])  # m/s^2 added to (0, 0, -9.81): |g| 9.0-10.6, tilt <= ~1.7 deg


def _gravity(cfg):
    """Gravity randomisation (2026-11-07, user request). Isaac Lab sets it for the whole scene at
    once, so it changes globally every 8-15 s instead of per episode. z +-8 % acts like extra load /
    motor strength on top of the mass randomisation, x/y like a gentle slope the IMU does not see."""
    from isaaclab.envs import mdp as base_mdp
    from isaaclab.managers import EventTermCfg as EventTerm

    cfg.events.gravity = EventTerm(
        func=base_mdp.randomize_physics_scene_gravity,
        mode="interval",
        is_global_time=True,
        interval_range_s=(8.0, 15.0),
        params={"gravity_distribution_params": GRAVITY_ADD, "operation": "add"},
    )


@configclass
class McdogFlatGaitPwmEnvCfg(McdogFlatGait4FiltEnvCfg):
    """Round p1: g4f (best real-robot gait so far: strict tracking, action filter) on the PWM
    actuator model."""

    def __post_init__(self):
        super().__post_init__()
        _pwm_actuators(self)


@configclass
class McdogFlatGaitPwmEnvCfg_PLAY(McdogFlatGaitPwmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None  # nominal 9.81 for viewing and gait_test


@configclass
class McdogFlatGaitPwmApexEnvCfg(McdogFlatGaitPwmEnvCfg):
    """p1 + the swing apex as a reward (g6 idea: lift the feet, the real robot caught the floor)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex.weight = APEX_REWARD
        self.rewards.swing_apex.params["positive"] = True


@configclass
class McdogFlatGaitPwmApexEnvCfg_PLAY(McdogFlatGaitPwmApexEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None  # nominal 9.81 for viewing and gait_test


# ------------------------------------------------------------------ round p2: heavy front (2026-11-07)
FRONT_FEET = ["LF_foot", "RF_foot"]
FRONT_HIPS = ["LF_hip", "RF_hip"]
HIND_HIPS = ["LH_hip", "RH_hip"]
BASE_COM_RANGE = {"x": (-0.015, 0.03), "y": (-0.02, 0.02), "z": (-0.01, 0.01)}  # m, forward-biased, lopsided
FRONT_MASS_ADD = (0.0, 0.1)  # kg per front hip, drawn per hip: left and right differ
HIND_MASS_ADD = (0.0, 0.05)  # kg per hind hip


@configclass
class McdogFlatGaitPwmFrontEnvCfg(McdogFlatGaitPwmApexEnvCfg):
    """Round p2. Real robot (user, 2026-11-07): lifting the front a little makes it walk well; without
    that the front legs do not swing forward and catch the floor. The front carries more than in the
    model (base CoM there 8 mm BEHIND the middle). So: base centre of mass -1.5..+3 cm along x (was
    +-1 cm, behind the middle still possible) and +-2 cm sideways (lopsided load), extra mass drawn
    per hip (front 0-100 g, hind 0-50 g: front heavier on average, left/right uneven), and the swing
    apex of the FRONT feet rewarded on top of the all-feet apex reward (front steps count twice).
    Gravity randomised as in all PWM rounds."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.envs import mdp as base_mdp
        from isaaclab.managers import EventTermCfg as EventTerm

        self.events.base_com.params["com_range"] = BASE_COM_RANGE
        self.events.front_mass = EventTerm(
            func=base_mdp.randomize_rigid_body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=FRONT_HIPS),
                    "mass_distribution_params": FRONT_MASS_ADD, "operation": "add", "recompute_inertia": True},
        )
        self.events.hind_mass = EventTerm(
            func=base_mdp.randomize_rigid_body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=HIND_HIPS),
                    "mass_distribution_params": HIND_MASS_ADD, "operation": "add", "recompute_inertia": True},
        )
        self.rewards.swing_apex_front = RewTerm(
            func=mcdog_rewards.swing_apex, weight=APEX_REWARD,
            params={"target_height": TARGET_CLEARANCE, "positive": True,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FRONT_FEET, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FRONT_FEET, preserve_order=True)})


@configclass
class McdogFlatGaitPwmFrontEnvCfg_PLAY(McdogFlatGaitPwmFrontEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


# ------------------------------------------------------------------ round p3: smoother actions
@configclass
class McdogFlatGaitPwmFrontSmoothEnvCfg(McdogFlatGaitPwmFrontEnvCfg):
    """Round p3: p2 lifts the front feet 3-4 cm also with a heavy front, but its actions got
    jumpier with every round (gait_test da 0.12-0.22 vs g4f 0.05-0.13); twitching was the main
    complaint on the real robot. Action rate and joint acceleration penalties doubled."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate_l2.weight = -1.0   # p2: -0.5
        self.rewards.dof_acc_l2.weight = -2.0e-6    # p2: -1e-6


@configclass
class McdogFlatGaitPwmFrontSmoothEnvCfg_PLAY(McdogFlatGaitPwmFrontSmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontSmooth2EnvCfg(McdogFlatGaitPwmFrontEnvCfg):
    """p3 with 4x the p2 smoothness penalties."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate_l2.weight = -2.0
        self.rewards.dof_acc_l2.weight = -4.0e-6


@configclass
class McdogFlatGaitPwmFrontSmooth2EnvCfg_PLAY(McdogFlatGaitPwmFrontSmooth2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontSmoothF7EnvCfg(McdogFlatGaitPwmFrontSmoothEnvCfg):
    """p3 + a stronger low-pass on the joint targets: alpha 0.7 (weight of the PREVIOUS target,
    ~2.8 Hz cut-off, ~45 ms lag; 0.5 before). User 2026-11-07: twitching still strong on the
    robot, wants a clean motion. Exported to deploy.yaml action_filter, the robot filters alike."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.filter_alpha = 0.7


@configclass
class McdogFlatGaitPwmFrontSmoothF7EnvCfg_PLAY(McdogFlatGaitPwmFrontSmoothF7EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


# ------------------------------------------------------------------ round p4: long, even motions
@configclass
class McdogFlatGaitPwmFrontEvenEnvCfg(McdogFlatGaitPwmFrontSmoothF7EnvCfg):
    """Round p4 (user 2026-11-07: long, even motions, no clusters of direction or acceleration
    changes): p3_smooth_f7 (filter 0.7, action rate / joint acceleration x2) plus
      action_smoothness_2   ||a_t - 2 a_t-1 + a_t-2||^2: kinks and back-and-forth, not steady sweeps
      joint_short_reversals joints reversing < 0.15 s after their last reversal (twitching)"""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_smoothness_2 = RewTerm(func=mcdog_rewards.action_smoothness_2, weight=-1.0)
        self.rewards.joint_short_reversals = RewTerm(func=mcdog_rewards.joint_short_reversals, weight=-2.0,
                                                     params={"min_interval": 0.15, "vel_threshold": 0.2})


@configclass
class McdogFlatGaitPwmFrontEvenEnvCfg_PLAY(McdogFlatGaitPwmFrontEvenEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


# ------------------------------------------------------------------ round p5: arc-shaped swing
@configclass
class McdogFlatGaitPwmFrontArcEnvCfg(McdogFlatGaitPwmFrontEvenEnvCfg):
    """Round p5 (user 2026-11-07): lift the foot back and up first, then forward in an arc, so the
    front feet stop catching the floor. p4 + swing_low_drag: horizontal foot speed in the air while
    the foot is still below 1.5 cm costs, the lower the more."""

    DRAG_WEIGHT = -3.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_low_drag = RewTerm(
            func=mcdog_rewards.swing_low_drag, weight=self.DRAG_WEIGHT,
            params={"low_height": 0.015,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)})


@configclass
class McdogFlatGaitPwmFrontArcEnvCfg_PLAY(McdogFlatGaitPwmFrontArcEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontArcStrongEnvCfg(McdogFlatGaitPwmFrontArcEnvCfg):
    """p5 with the low-drag penalty twice as strong."""

    DRAG_WEIGHT = -6.0


@configclass
class McdogFlatGaitPwmFrontArcStrongEnvCfg_PLAY(McdogFlatGaitPwmFrontArcStrongEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


# ------------------------------------------------------------------ round v3: soft landings
@configclass
class McdogFlatGaitPwmFrontSoftEnvCfg(McdogFlatGaitPwmFrontArcEnvCfg):
    """User 2026-11-07, robot with p4_even: walks as wanted, the feet go up and no longer catch,
    but land hard and rough. p5 (arc swing, smooth actions, heavy front) + feet_landing_velocity:
    downward foot speed squared in the last 2 cm before touchdown."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_landing_velocity = RewTerm(
            func=mcdog_rewards.feet_landing_velocity, weight=-10.0,
            params={"low_height": 0.02,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)})


@configclass
class McdogFlatGaitPwmFrontSoftEnvCfg_PLAY(McdogFlatGaitPwmFrontSoftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontMidEnvCfg(McdogFlatGaitPwmFrontSoftEnvCfg):
    """User 2026-11-07: the steps need not be that high, softer landings, and on the robot the
    base wobbles a lot. Soft with a medium step height (3 cm instead of 4), the landing penalty
    doubled and the base held calmer (tilt x3, roll/pitch rate x5, vertical bobbing x2)."""

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        for term in (r.swing_apex, r.swing_apex_front):
            term.params["target_height"] = 0.03
        r.foot_clearance.params["target_height"] = 0.03
        r.feet_landing_velocity.weight = -20.0      # Soft: -10
        r.flat_orientation_l2.weight = -3.0          # -1
        r.ang_vel_xy_l2.weight = -0.1                # -0.02
        r.lin_vel_z_l2.weight = -2.0                 # -1


@configclass
class McdogFlatGaitPwmFrontMidEnvCfg_PLAY(McdogFlatGaitPwmFrontMidEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontMidTrotEnvCfg(McdogFlatGaitPwmFrontMidEnvCfg):
    """v3_mid walks softly and calmly but slower (0.3 m/s -> 0.17) and hardly trots any more
    (5-25 %, 1 step/s): trot reward doubled."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.trot.weight = 1.0   # 0.5


@configclass
class McdogFlatGaitPwmFrontMidTrotEnvCfg_PLAY(McdogFlatGaitPwmFrontMidTrotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontMidFastEnvCfg(McdogFlatGaitPwmFrontMidEnvCfg):
    """v3_mid / v3_mid_long: soft and calm but stuck at 0.15-0.17 m/s for 0.2-0.3 m/s commands (trot
    reward x2 did not help). Speed is too expensive: tracking 2.25 -> 3.0, landing -20 -> -15."""

    TRACK, LANDING, TILT = 3.0, -15.0, -3.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = self.TRACK
        self.rewards.feet_landing_velocity.weight = self.LANDING
        self.rewards.flat_orientation_l2.weight = self.TILT


@configclass
class McdogFlatGaitPwmFrontMidFastEnvCfg_PLAY(McdogFlatGaitPwmFrontMidFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontMidFast2EnvCfg(McdogFlatGaitPwmFrontMidFastEnvCfg):
    """MidFast with tracking 3.5 and the tilt penalty x2 instead of x3 (still calmer than p4_even)."""

    TRACK, LANDING, TILT = 3.5, -15.0, -2.0


@configclass
class McdogFlatGaitPwmFrontMidFast2EnvCfg_PLAY(McdogFlatGaitPwmFrontMidFast2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontMidFastSoftEnvCfg(McdogFlatGaitPwmFrontMidFastEnvCfg):
    """v3_midfast reaches the speed (0.18 / 0.24 m/s for 0.2 / 0.3) but lands a bit harder at 0.3 m/s
    (0.17 vs 0.13 m/s): keep tracking 3.0, landing back to -20."""

    TRACK, LANDING, TILT = 3.0, -20.0, -3.0


@configclass
class McdogFlatGaitPwmFrontMidFastSoftEnvCfg_PLAY(McdogFlatGaitPwmFrontMidFastSoftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


# ------------------------------------------------------------------ round v4: hind feet step too (2026-11-08)
HIND_FEET = ["LH_foot", "RH_foot"]


@configclass
class McdogFlatGaitPwmHindEnvCfg(McdogFlatGaitPwmFrontMidFastSoftEnvCfg):
    """User 2026-11-08: v3_midfast_soft walks well on the robot, but the right hind leg catches (all
    three v3 policies tested). In simulation its hind feet never leave the ground at all (gait_test:
    no touchdowns, they are pushed along) - only the front feet had the extra apex reward. Swing apex
    reward for the HIND feet as for the front (target 3 cm) and the foot-slide penalty up, so pushing a
    foot along costs more than lifting it."""

    HIND_APEX, SLIDE = 4.0, -1.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_apex_hind = RewTerm(
            func=mcdog_rewards.swing_apex, weight=self.HIND_APEX,
            params={"target_height": 0.03, "positive": True,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=HIND_FEET, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=HIND_FEET, preserve_order=True)})
        self.rewards.feet_slide.weight = self.SLIDE     # -0.5


@configclass
class McdogFlatGaitPwmHindEnvCfg_PLAY(McdogFlatGaitPwmHindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmHind2EnvCfg(McdogFlatGaitPwmHindEnvCfg):
    """v4 with the hind apex reward and the slide penalty doubled."""

    HIND_APEX, SLIDE = 8.0, -2.0


@configclass
class McdogFlatGaitPwmHind2EnvCfg_PLAY(McdogFlatGaitPwmHind2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmLiftEnvCfg(McdogFlatGaitPwmHindEnvCfg):
    """v5 (2026-11-08): v4 left the hind feet on the ground (gait_test hind LH/RH 0.0-0.4 cm): the apex
    reward pays only per touchdown, a foot that never lifts never lands. Dense shaping on top:
    diagonal_hind_lift pays the hind foot height (cap 3 cm) while the diagonal front foot swings."""

    LIFT = 1.5

    def __post_init__(self):
        super().__post_init__()
        self.rewards.diagonal_hind_lift = RewTerm(
            func=mcdog_rewards.diagonal_hind_lift, weight=self.LIFT,
            params={"target_height": 0.03,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)})


@configclass
class McdogFlatGaitPwmLiftEnvCfg_PLAY(McdogFlatGaitPwmLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmLift2EnvCfg(McdogFlatGaitPwmLiftEnvCfg):
    """v5 with the dense hind lift doubled."""

    LIFT = 3.0


@configclass
class McdogFlatGaitPwmLift2EnvCfg_PLAY(McdogFlatGaitPwmLift2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmLiftCapEnvCfg(McdogFlatGaitPwmLiftEnvCfg):
    """v6 (2026-11-08): v5_lift (+1.5) changed nothing (hind 0.0 cm), v5_lift2 (+3.0) held LH up 5-7 cm
    for good and stood still (three legs). Lift reward only in the first 0.35 s of each hind swing
    (v3_midfast_soft swings last ~0.25 s): a foot must land to earn again."""

    LIFT, MAX_AIR = 3.0, 0.35

    def __post_init__(self):
        super().__post_init__()
        self.rewards.diagonal_hind_lift.params["max_air_time"] = self.MAX_AIR


@configclass
class McdogFlatGaitPwmLiftCapEnvCfg_PLAY(McdogFlatGaitPwmLiftCapEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmLiftCap2EnvCfg(McdogFlatGaitPwmLiftCapEnvCfg):
    """v6 with a weaker lift (2.0) and the same 0.35 s cap."""

    LIFT = 2.0


@configclass
class McdogFlatGaitPwmLiftCap2EnvCfg_PLAY(McdogFlatGaitPwmLiftCap2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmSoftSymEnvCfg(McdogFlatGaitPwmLiftCapEnvCfg):
    """v8 (2026-11-08): user on the robot with v7_sym: front and hind feet lift now, but it walks rather
    hard (gait_test landing 0.24-0.30 m/s, v3_midfast_soft 0.09-0.17; actions da 0.14-0.17). Fine-tune
    v7_sym with the left-right symmetry runner and stronger landing / smoothness / vertical-bounce penalties."""

    LANDING, SMOOTH, LIN_VEL_Z = -40.0, -2.0, -2.0

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.feet_landing_velocity.weight = self.LANDING      # v7: -20
        r.action_smoothness_2.weight = self.SMOOTH         # v7: -1
        r.lin_vel_z_l2.weight = self.LIN_VEL_Z             # v7: -2


@configclass
class McdogFlatGaitPwmSoftSymEnvCfg_PLAY(McdogFlatGaitPwmSoftSymEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmSoftSym2EnvCfg(McdogFlatGaitPwmSoftSymEnvCfg):
    """v8 stronger: landing -60, smoothness -3, base bounce -4."""

    LANDING, SMOOTH, LIN_VEL_Z = -60.0, -3.0, -4.0


@configclass
class McdogFlatGaitPwmSoftSym2EnvCfg_PLAY(McdogFlatGaitPwmSoftSym2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontLiftEnvCfg(McdogFlatGaitPwmSoftSym2EnvCfg):
    """v9 (2026-11-08): v8_soft2 lands soft (0.14-0.21 m/s) and calm, but its front feet barely lift
    (0.7-1.5 cm, 53-88 % of swings below 1.5 cm); on the robot v7_sym (front 1.6-2.3 cm) already
    catches slightly walking forward. Dense front lift as for the hind feet (height of a front foot,
    cap 3.5 cm, while the diagonal hind foot swings, first 0.35 s of each swing), soft-landing weights of
    v8_soft2 kept."""

    FRONT_LIFT, FRONT_TARGET = 3.0, 0.035

    def __post_init__(self):
        super().__post_init__()
        self.rewards.diagonal_front_lift = RewTerm(
            func=mcdog_rewards.diagonal_hind_lift, weight=self.FRONT_LIFT,
            params={"target_height": self.FRONT_TARGET, "front": True, "max_air_time": self.MAX_AIR,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)})
        self.rewards.swing_apex_front.params["target_height"] = self.FRONT_TARGET


@configclass
class McdogFlatGaitPwmFrontLiftEnvCfg_PLAY(McdogFlatGaitPwmFrontLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontLift2EnvCfg(McdogFlatGaitPwmFrontLiftEnvCfg):
    """v9 with landing -40 / smoothness -2 / bounce -2 (v8_soft weights): a little more room to lift."""

    LANDING, SMOOTH, LIN_VEL_Z = -40.0, -2.0, -2.0


@configclass
class McdogFlatGaitPwmFrontLift2EnvCfg_PLAY(McdogFlatGaitPwmFrontLift2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


def _slow_speed_curriculum(cfg, max_vx: float, threshold: float = 0.6):
    """Forward speed up slowly from the gait range (0.3 m/s): +0.05 m/s after 6 good windows in a row
    (one window = one episode length, good = robots commanded within 0.1 m/s of the top reach more than
    ``threshold`` of their command). 0.85 never let v13_speed move: v12_fine reaches 0.62-0.64 there,
    and 0.7 did not either (1000 iterations at 0.62-0.64). Speed tasks also track harder (SPEED_TRACK)."""
    cfg.curriculum.forward_vel = CurrTerm(
        func=mcdog_curriculums.forward_vel_levels,
        params={"max_lin_vel_x": max_vx, "step": 0.05, "threshold": threshold, "windows_per_step": 6})


@configclass
class McdogFlatGaitPwmFrontLiftSpeedEnvCfg(McdogFlatGaitPwmFrontLiftEnvCfg):
    """v10 (prepared 2026-11-08, user: once the gait is good, a SLOW speed curriculum): the v9 gait with
    the forward command growing from 0.3 to at most 0.5 m/s in 0.05 m/s steps."""

    MAX_VX = 0.5

    def __post_init__(self):
        super().__post_init__()
        _slow_speed_curriculum(self, self.MAX_VX)


@configclass
class McdogFlatGaitPwmFrontLiftSpeedEnvCfg_PLAY(McdogFlatGaitPwmFrontLiftSpeedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmFrontLift2SpeedEnvCfg(McdogFlatGaitPwmFrontLift2EnvCfg):
    """v10 on the v9_front2 weights."""

    MAX_VX = 0.5

    def __post_init__(self):
        super().__post_init__()
        _slow_speed_curriculum(self, self.MAX_VX)


@configclass
class McdogFlatGaitPwmFrontLift2SpeedEnvCfg_PLAY(McdogFlatGaitPwmFrontLift2SpeedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


def _gate_lift_by_tracking(cfg, std: float):
    for term in (cfg.rewards.diagonal_front_lift, cfg.rewards.diagonal_hind_lift):
        term.params["track_std"] = std


@configclass
class McdogFlatGaitPwmLiftTrackEnvCfg(McdogFlatGaitPwmFrontLift2EnvCfg):
    """v11 (2026-11-08): user on the robot with v9_front: "lifts the feet, but does not get forward";
    v7_sym walked forward much better. Both lift terms now only pay while the robot walks at the
    commanded speed (tracking kernel, std 0.1 m/s). Landing -40 / smoothness -2 / bounce -2 (v8_soft);
    meant to be fine-tuned from v7_sym, which walks forward well but lifts the front feet only ~2 cm."""

    TRACK_STD = 0.1

    def __post_init__(self):
        super().__post_init__()
        _gate_lift_by_tracking(self, self.TRACK_STD)


@configclass
class McdogFlatGaitPwmLiftTrackEnvCfg_PLAY(McdogFlatGaitPwmLiftTrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmLiftTrack2EnvCfg(McdogFlatGaitPwmFrontLiftEnvCfg):
    """v11 on the v9_front weights (landing -60 / -3 / -4), meant to be fine-tuned from v9_front: keep its
    high, soft steps and learn to get forward with them."""

    TRACK_STD = 0.1

    def __post_init__(self):
        super().__post_init__()
        _gate_lift_by_tracking(self, self.TRACK_STD)


@configclass
class McdogFlatGaitPwmLiftTrack2EnvCfg_PLAY(McdogFlatGaitPwmLiftTrack2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmMirrorFineEnvCfg(McdogFlatGaitPwmLiftTrackEnvCfg):
    """v12 path A (2026-11-08): user: v11_mirror model_19100 has the best gait so far. Gentle fine-tune:
    a wider tracking kernel on the lift terms (0.15 instead of 0.1 m/s: lifting the front feet pays more,
    walking forward still required) and the speed tracking a little stronger (v11_mirror got slower
    after 19100)."""

    TRACK_STD, TRACK = 0.15, 3.5

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = self.TRACK


@configclass
class McdogFlatGaitPwmMirrorFineEnvCfg_PLAY(McdogFlatGaitPwmMirrorFineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmKneeEnvCfg(McdogFlatGaitPwmMirrorFineEnvCfg):
    """v12 path B (2026-11-08): the v11_mirror gait with straighter knees (user). Penalty on knees folded
    beyond -1.15 rad (stand pose -1.4) and the base height target up from 0.158 to 0.172 m (HFE 0.55 /
    KFE -1.1 gives ~0.177 m with the 0.10 / 0.094 m thigh / shank)."""

    MAX_FOLD, KNEE_WEIGHT, BASE_HEIGHT = -1.15, -5.0, 0.172

    def __post_init__(self):
        super().__post_init__()
        self.rewards.knee_fold = RewTerm(func=mcdog_rewards.knee_fold, weight=self.KNEE_WEIGHT,
                                         params={"max_fold": self.MAX_FOLD,
                                                 "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_KFE"])})
        self.rewards.base_height.params["target_height"] = self.BASE_HEIGHT


@configclass
class McdogFlatGaitPwmKneeEnvCfg_PLAY(McdogFlatGaitPwmKneeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmMirrorFineSpeedEnvCfg(McdogFlatGaitPwmMirrorFineEnvCfg):
    """v13 path A: the v12_fine gait with the slow forward speed curriculum (0.3 -> 0.5 m/s, +0.05 after
    6 good windows)."""

    MAX_VX = 0.5

    def __post_init__(self):
        super().__post_init__()
        _slow_speed_curriculum(self, self.MAX_VX)
        self.rewards.track_lin_vel_xy_exp.weight = 4.5    # v12: 3.5


@configclass
class McdogFlatGaitPwmMirrorFineSpeedEnvCfg_PLAY(McdogFlatGaitPwmMirrorFineSpeedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmKneeSpeedEnvCfg(McdogFlatGaitPwmKneeEnvCfg):
    """v13 path B: straighter knees with the slow forward speed curriculum."""

    MAX_VX = 0.5

    def __post_init__(self):
        super().__post_init__()
        _slow_speed_curriculum(self, self.MAX_VX)
        self.rewards.track_lin_vel_xy_exp.weight = 4.5    # v12: 3.5


@configclass
class McdogFlatGaitPwmKneeSpeedEnvCfg_PLAY(McdogFlatGaitPwmKneeSpeedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


def _faster(cfg):
    """v14 (2026-11-09): v13 tops out at ~0.19 m/s whatever the command (stride ~9.5 cm, ~1.9 steps/s).
    Looser smoothness penalties so the cadence / stride can grow, speed tracking up."""
    r = cfg.rewards
    r.action_smoothness_2.weight = -1.0      # v12/v13: -2
    r.action_rate_l2.weight = -0.5           # -1
    r.joint_short_reversals.weight = -1.0    # -2
    r.track_lin_vel_xy_exp.weight = 5.0      # v13: 4.5


@configclass
class McdogFlatGaitPwmMirrorFastEnvCfg(McdogFlatGaitPwmMirrorFineSpeedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _faster(self)


@configclass
class McdogFlatGaitPwmMirrorFastEnvCfg_PLAY(McdogFlatGaitPwmMirrorFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmKneeFastEnvCfg(McdogFlatGaitPwmKneeSpeedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _faster(self)


@configclass
class McdogFlatGaitPwmKneeFastEnvCfg_PLAY(McdogFlatGaitPwmKneeFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


def _faster_smooth(cfg):
    """v15 (2026-11-09): v14 reached 0.24 m/s (v13 0.19) but its actions got jumpier (da 0.16-0.23 vs
    0.11-0.17): smoothness half-way back between v13 and v14, speed tracking kept at 5.0."""
    r = cfg.rewards
    r.action_smoothness_2.weight = -1.5
    r.action_rate_l2.weight = -0.75
    r.joint_short_reversals.weight = -1.5


@configclass
class McdogFlatGaitPwmMirrorFastSmoothEnvCfg(McdogFlatGaitPwmMirrorFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _faster_smooth(self)


@configclass
class McdogFlatGaitPwmMirrorFastSmoothEnvCfg_PLAY(McdogFlatGaitPwmMirrorFastSmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmKneeFastSmoothEnvCfg(McdogFlatGaitPwmKneeFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _faster_smooth(self)


@configclass
class McdogFlatGaitPwmKneeFastSmoothEnvCfg_PLAY(McdogFlatGaitPwmKneeFastSmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmKneeFrontEnvCfg(McdogFlatGaitPwmKneeFastSmoothEnvCfg):
    """v17 (2026-11-09): v16_knee (best overall) lifts the front feet only 1.4-1.5 cm at 0.3-0.5 m/s, where
    the user saw them catch. Front lift (still gated by tracking) up from 3."""

    FRONT_LIFT = 5.0


@configclass
class McdogFlatGaitPwmKneeFrontEnvCfg_PLAY(McdogFlatGaitPwmKneeFrontEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


@configclass
class McdogFlatGaitPwmKneeFront2EnvCfg(McdogFlatGaitPwmKneeFrontEnvCfg):
    FRONT_LIFT = 7.0


@configclass
class McdogFlatGaitPwmKneeFront2EnvCfg_PLAY(McdogFlatGaitPwmKneeFront2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        _ranges(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, self.MAX_VX)
        self.events.gravity = None


# ------------------------------------------------------------------ round v18: front slip, backward lift (2026-11-14)
FRONT_FEET = ["LF_foot", "RF_foot"]


def _play_gait(cfg):
    _play(cfg)
    _ranges(cfg)
    cfg.commands.base_velocity.ranges.lin_vel_x = (-0.2, cfg.MAX_VX)
    cfg.events.gravity = None


@configclass
class McdogFlatGaitPwmSlipEnvCfg(McdogFlatGaitPwmKneeFrontEnvCfg):
    """v18 (2026-11-14), fine-tuned from v17_front: user on the robot - good gait, but the front feet
    slip when they set down, mostly the right one, they still move forward at touchdown. Penalty on
    the horizontal foot speed in the first 80 ms of contact (front feet) and an extra stance-slide
    penalty for the front feet."""

    TD_SLIP, FRONT_SLIDE, TD_WINDOW = -4.0, -1.0, 0.08

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_tasks.manager_based.locomotion.velocity import mdp as loco_mdp
        self.rewards.touchdown_slip = RewTerm(
            func=mcdog_rewards.touchdown_slip, weight=self.TD_SLIP,
            params={"window": self.TD_WINDOW,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FRONT_FEET, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FRONT_FEET, preserve_order=True)})
        self.rewards.feet_slide_front = RewTerm(
            func=loco_mdp.feet_slide, weight=self.FRONT_SLIDE,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FRONT_FEET),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FRONT_FEET)})


@configclass
class McdogFlatGaitPwmSlipEnvCfg_PLAY(McdogFlatGaitPwmSlipEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmSlipBackEnvCfg(McdogFlatGaitPwmSlipEnvCfg):
    """v18 + user 2026-11-09: walking backward, lift the legs higher (v17 sim: hind 1.5-1.8 cm backward).
    Extra hind lift only while a backward speed is commanded (cap 4 cm, tracking-gated)."""

    BACK_LIFT, BACK_TARGET = 3.0, 0.04

    def __post_init__(self):
        super().__post_init__()
        self.rewards.backward_hind_lift = RewTerm(
            func=mcdog_rewards.diagonal_hind_lift, weight=self.BACK_LIFT,
            params={"target_height": self.BACK_TARGET, "max_air_time": self.MAX_AIR, "vx_sign": -1.0,
                    "track_std": self.TRACK_STD,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)})


@configclass
class McdogFlatGaitPwmSlipBackEnvCfg_PLAY(McdogFlatGaitPwmSlipBackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmSlipSteadyEnvCfg(McdogFlatGaitPwmSlipBackEnvCfg):
    """v18 experimental: + a steadier speed within a stride (penalty on the base's horizontal acceleration)."""

    BASE_ACC = -0.02

    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_lin_acc_xy = RewTerm(func=mcdog_rewards.base_lin_acc_xy, weight=self.BASE_ACC)


@configclass
class McdogFlatGaitPwmSlipSteadyEnvCfg_PLAY(McdogFlatGaitPwmSlipSteadyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


def _backlash(cfg, max_deg: float):
    """Gear backlash 0..max_deg per joint and episode (PwmDCMotor.backlash_range). All joints, not
    only RF_HFE: the mirror symmetry assumes left = right, and any servo can wear."""
    import math
    cfg.scene.robot.actuators["legs"].backlash_range = (0.0, math.radians(max_deg))


@configclass
class McdogFlatGaitPwmSlipStrongEnvCfg(McdogFlatGaitPwmSlipBackEnvCfg):
    """v19: v18 slip penalties came out tiny (touchdown_slip -0.03..-0.05 per episode against tracking
    ~3): three times stronger."""

    TD_SLIP, FRONT_SLIDE = -12.0, -3.0


@configclass
class McdogFlatGaitPwmSlipStrongEnvCfg_PLAY(McdogFlatGaitPwmSlipStrongEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmLashEnvCfg(McdogFlatGaitPwmSlipBackEnvCfg):
    """v19 experimental: gear backlash 0-1.5 deg on every joint (RF_HFE has felt play on the robot)."""

    LASH_DEG = 1.5

    def __post_init__(self):
        super().__post_init__()
        _backlash(self, self.LASH_DEG)


@configclass
class McdogFlatGaitPwmLashEnvCfg_PLAY(McdogFlatGaitPwmLashEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmSlipStrongLashEnvCfg(McdogFlatGaitPwmSlipStrongEnvCfg):
    LASH_DEG = 1.5

    def __post_init__(self):
        super().__post_init__()
        _backlash(self, self.LASH_DEG)


@configclass
class McdogFlatGaitPwmSlipStrongLashEnvCfg_PLAY(McdogFlatGaitPwmSlipStrongLashEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmKneeFrontLashEnvCfg_PLAY(McdogFlatGaitPwmKneeFrontEnvCfg_PLAY):
    """Test only: v17's task with 0-1.5 deg backlash, to see how v17 copes with play."""

    def __post_init__(self):
        super().__post_init__()
        _backlash(self, 1.5)


@configclass
class McdogFlatGaitPwmLashSlipEnvCfg(McdogFlatGaitPwmLashEnvCfg):
    """v20 (2026-11-14), from v19_lash: robust to backlash (v18_slipback shuffles with 0-1.5 deg play,
    v19_lash walks), faster and higher front feet, but its touchdown slip went back to v17's level.
    Slip penalties x2 (v19_strong's x3 broke walking backward: it sat back at -0.2 m/s)."""

    TD_SLIP, FRONT_SLIDE = -8.0, -2.0


@configclass
class McdogFlatGaitPwmLashSlipEnvCfg_PLAY(McdogFlatGaitPwmLashSlipEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmLashSlipTrackEnvCfg(McdogFlatGaitPwmLashSlipEnvCfg):
    """v20 + speed tracking 5 -> 6 (the slip terms have cost speed every time)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 6.0


@configclass
class McdogFlatGaitPwmLashSlipTrackEnvCfg_PLAY(McdogFlatGaitPwmLashSlipTrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmLash25SlipEnvCfg(McdogFlatGaitPwmLashSlipEnvCfg):
    """v20 experimental: more backlash, 0-2.5 deg per joint."""

    LASH_DEG = 2.5


@configclass
class McdogFlatGaitPwmLash25SlipEnvCfg_PLAY(McdogFlatGaitPwmLash25SlipEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmLashHindEnvCfg(McdogFlatGaitPwmLashSlipTrackEnvCfg):
    """v21 (2026-11-14), from v20_lashtrack: as fast as v17 (0.247), front feet 2.7-3.9 cm, RF slips less,
    but the hind feet walking forward dropped to 0.3-1.8 cm (v17 1.9-2.4; low hind feet caught on the
    robot in v2). Hind lift 3 -> 5."""

    HIND_LIFT = 5.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.diagonal_hind_lift.weight = self.HIND_LIFT


@configclass
class McdogFlatGaitPwmLashHindEnvCfg_PLAY(McdogFlatGaitPwmLashHindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmLash25HindEnvCfg(McdogFlatGaitPwmLashHindEnvCfg):
    LASH_DEG = 2.5


@configclass
class McdogFlatGaitPwmLash25HindEnvCfg_PLAY(McdogFlatGaitPwmLash25HindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmLashHindTrackEnvCfg(McdogFlatGaitPwmLashHindEnvCfg):
    """v21 experimental: hind lift 5 and speed tracking 6 -> 7 (more than v17's top speed?)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 7.0


@configclass
class McdogFlatGaitPwmLashHindTrackEnvCfg_PLAY(McdogFlatGaitPwmLashHindTrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


# ------------------------------------------------------------------ round v22: rubber feet, uneven floor (2026-11-14)
def _real_contact(cfg, floor: bool = True, compliant: bool = True):
    """Compliant 55 Shore A rubber feet (friction drawn in the same USD material) and a floor that is
    not perfectly flat (contact.py). Per-robot USD materials need replicate_physics = False."""
    from isaaclab.managers import EventTermCfg as EventTerm

    from . import contact
    from .fast_env_cfg import DYNAMIC_RATIO, STATIC_FRICTION

    if compliant:
        cfg.scene.replicate_physics = False
        cfg.events.physics_material = None       # would overwrite the feet's material at runtime
        cfg.events.foot_contact = EventTerm(
            func=contact.foot_contact_material, mode="prestartup",
            params={"foot_names": tuple(FEET_ORDERED), "static_range": STATIC_FRICTION,
                    "dynamic_ratio": DYNAMIC_RATIO})
    if floor:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = contact.uneven_floor()
        cfg.scene.terrain.max_init_terrain_level = None


@configclass
class McdogFlatGaitPwmContactTestEnvCfg_PLAY(McdogFlatGaitPwmLashHindEnvCfg_PLAY):
    """Test only: compliant feet on a flat floor (contact_test.py)."""

    def __post_init__(self):
        super().__post_init__()
        _real_contact(self, floor=False)


@configclass
class McdogFlatGaitPwmRubberEnvCfg(McdogFlatGaitPwmLash25HindEnvCfg):
    """v22 (2026-11-14), from v21_hind25: compliant thin-rubber feet (k 4e4-4e5 N/m, 20 % rigid), flat floor."""

    FLOOR = False

    def __post_init__(self):
        super().__post_init__()
        _real_contact(self, floor=self.FLOOR)


@configclass
class McdogFlatGaitPwmRubberEnvCfg_PLAY(McdogFlatGaitPwmRubberEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmRubberFloorEnvCfg(McdogFlatGaitPwmRubberEnvCfg):
    """v22: rubber feet and an uneven floor (bumps 0-4 / 0-8 mm, slopes up to 3 deg, 30 % flat)."""

    FLOOR = True


@configclass
class McdogFlatGaitPwmRubberFloorEnvCfg_PLAY(McdogFlatGaitPwmRubberFloorEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmRubberRoughEnvCfg(McdogFlatGaitPwmRubberEnvCfg):
    """v22 experimental: rubber feet and a rougher floor (bumps 0-6 / 0-12 mm, slopes up to 5 deg)."""

    def __post_init__(self):
        super().__post_init__()
        from . import contact
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = contact.uneven_floor(bump=0.006, rough=0.012, slope=0.09)
        self.scene.terrain.max_init_terrain_level = None


@configclass
class McdogFlatGaitPwmRubberRoughEnvCfg_PLAY(McdogFlatGaitPwmRubberRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


# ------------------------------------------------------------------ round v23: 65 % speed, lower front feet (2026-11-14)
def _speed65_front(cfg, front_target: float, front_lift: float):
    """User on the robot with v7.1_1114_hind25 (= v21_hind25): good up to 65 % of the joystick speed
    (web ranges lin_vel_x 0.4 -> 0.26 m/s), above that the forward gait catches. The front feet need
    not lift that high (v21_hind25 sim: 3.1-3.8 cm). Curriculum and command range only up to MAX_VX,
    front lift target and weight down."""
    cfg.commands.base_velocity.ranges.lin_vel_x = (cfg.commands.base_velocity.ranges.lin_vel_x[0], cfg.MAX_VX)
    r = cfg.rewards
    r.diagonal_front_lift.weight = front_lift
    r.diagonal_front_lift.params["target_height"] = front_target
    r.swing_apex_front.params["target_height"] = front_target


@configclass
class McdogFlatGaitPwmV23FloorEnvCfg(McdogFlatGaitPwmRubberFloorEnvCfg):
    """v23: rubber feet + uneven floor, forward speed only up to 0.26 m/s, front target 2.8 cm / lift 3.5."""

    MAX_VX, FRONT_T, FRONT_W = 0.26, 0.028, 3.5

    def __post_init__(self):
        super().__post_init__()
        _speed65_front(self, self.FRONT_T, self.FRONT_W)


@configclass
class McdogFlatGaitPwmV23FloorEnvCfg_PLAY(McdogFlatGaitPwmV23FloorEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmV23RubberEnvCfg(McdogFlatGaitPwmRubberEnvCfg):
    """v23: rubber feet, flat floor, 0.26 m/s, front 2.8 cm / 3.5."""

    MAX_VX, FRONT_T, FRONT_W = 0.26, 0.028, 3.5

    def __post_init__(self):
        super().__post_init__()
        _speed65_front(self, self.FRONT_T, self.FRONT_W)


@configclass
class McdogFlatGaitPwmV23RubberEnvCfg_PLAY(McdogFlatGaitPwmV23RubberEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmV23FloorLowEnvCfg(McdogFlatGaitPwmV23FloorEnvCfg):
    """v23 experimental: front feet lower still, target 2.4 cm / lift 2.5."""

    FRONT_T, FRONT_W = 0.024, 2.5


@configclass
class McdogFlatGaitPwmV23FloorLowEnvCfg_PLAY(McdogFlatGaitPwmV23FloorLowEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


# ------------------------------------------------------------------ round v24: from v23_floor (2026-11-14)
@configclass
class McdogFlatGaitPwmV24TrackEnvCfg(McdogFlatGaitPwmV23FloorEnvCfg):
    """v24, from v23_floor: realistic test (rubber, floor, backlash 2.5 deg) tracks only 0.20 of 0.26 m/s
    (nominal 0.236). Speed tracking 6 -> 7.5 to close the gap at the top of the real range."""

    TRACK = 7.5

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = self.TRACK


@configclass
class McdogFlatGaitPwmV24TrackEnvCfg_PLAY(McdogFlatGaitPwmV24TrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmV24SteadyEnvCfg(McdogFlatGaitPwmV24TrackEnvCfg):
    """v24 experimental: + steadier speed within a stride (horizontal base acceleration penalty);
    the real forward gait 'catches' - a hitch shows up as a speed dip."""

    TRACK, BASE_ACC = 7.0, -0.02

    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_lin_acc_xy = RewTerm(func=mcdog_rewards.base_lin_acc_xy, weight=self.BASE_ACC)


@configclass
class McdogFlatGaitPwmV24SteadyEnvCfg_PLAY(McdogFlatGaitPwmV24SteadyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmV24Lash35EnvCfg(McdogFlatGaitPwmV24TrackEnvCfg):
    """v24 experimental: backlash up to 3.5 deg (RF_HFE play on the robot may be more than 2.5),
    track 7."""

    TRACK, LASH_DEG = 7.0, 3.5


@configclass
class McdogFlatGaitPwmV24Lash35EnvCfg_PLAY(McdogFlatGaitPwmV24Lash35EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


# ------------------------------------------------------------------ round v25: from v24_lash35 (2026-11-14)
@configclass
class McdogFlatGaitPwmV25ClearEnvCfg(McdogFlatGaitPwmV24Lash35EnvCfg):
    """v25, from v24_lash35. User on the robot with v7.2 (v23_floor): "very good, feet good height", but
    the right hind leg grazes the floor now and then (not every step). In sim the hind feet spend 11-30 %
    of their swing distance below 1 cm. Low-drag penalty for the hind feet: horizontal foot speed in the
    air while below 1.2 cm costs, the lower the more (swing_low_drag on all feet has low_height 1.5 cm,
    weight -3, but the hind feet barely move fast there)."""

    HIND_DRAG, HIND_DRAG_H = -4.0, 0.012

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_low_drag_hind = RewTerm(
            func=mcdog_rewards.swing_low_drag, weight=self.HIND_DRAG,
            params={"low_height": self.HIND_DRAG_H,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=HIND_FEET, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=HIND_FEET, preserve_order=True)})


@configclass
class McdogFlatGaitPwmV25ClearEnvCfg_PLAY(McdogFlatGaitPwmV25ClearEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmV25ClearSteadyEnvCfg(McdogFlatGaitPwmV25ClearEnvCfg):
    """v25: hind clearance + steadier speed (v24_steady: fastest and least slip, but low hind feet)."""

    BASE_ACC = -0.02

    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_lin_acc_xy = RewTerm(func=mcdog_rewards.base_lin_acc_xy, weight=self.BASE_ACC)


@configclass
class McdogFlatGaitPwmV25ClearSteadyEnvCfg_PLAY(McdogFlatGaitPwmV25ClearSteadyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)


@configclass
class McdogFlatGaitPwmV25SideEnvCfg(McdogFlatGaitPwmV25ClearSteadyEnvCfg):
    """v25 experimental: user wants good sideways and diagonal walking too. Sideways command range
    +-0.15 -> +-0.2 m/s (x, y and yaw are drawn independently, so diagonals are in there)."""

    MAX_VY = 0.2

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV25SideEnvCfg_PLAY(McdogFlatGaitPwmV25SideEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


# ------------------------------------------------------------------ round v26: from v25_clearsteady (2026-11-17)
@configclass
class McdogFlatGaitPwmV26YawEnvCfg(McdogFlatGaitPwmV25ClearSteadyEnvCfg):
    """v26, from v25_clearsteady. User on the robot with v7.3 (v24_lash35): diagonal and sideways walking
    not good yet, backward stumbles a bit, RH still catches now and then, wants it smoother.
    gait_test (wz commanded 0): sideways / diagonal the robot turns at 0.08-0.15 rad/s and rolls 6-9 deg.
    In training every robot had heading control (rel_heading_envs 1.0): the command term corrects the
    heading, so the policy never had to hold wz = 0 itself; the web joystick sends wz directly.
    Now 70 % of the robots get a direct wz command, yaw tracking 1 -> 2 with std 0.2 -> 0.15, and the
    sideways range +-0.2 (joystick web.ranges)."""

    REL_HEADING, YAW_W, YAW_STD, MAX_VY = 0.3, 2.0, 0.15, 0.2

    def __post_init__(self):
        super().__post_init__()
        c = self.commands.base_velocity
        c.rel_heading_envs = self.REL_HEADING
        c.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)
        self.rewards.track_ang_vel_z_exp.weight = self.YAW_W
        self.rewards.track_ang_vel_z_exp.params["std"] = self.YAW_STD


@configclass
class McdogFlatGaitPwmV26YawEnvCfg_PLAY(McdogFlatGaitPwmV26YawEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV26YawBackEnvCfg(McdogFlatGaitPwmV26YawEnvCfg):
    """v26: + front feet lift walking backward (user: backward stumbles a bit; v25_clearsteady's front
    feet walking backward only 1.5-1.6 cm nominal - walking backward they are the trailing feet that
    catch) and less roll (flat_orientation -3 -> -5)."""

    BACK_FRONT, ORIENT = 2.5, -5.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.backward_front_lift = RewTerm(
            func=mcdog_rewards.diagonal_hind_lift, weight=self.BACK_FRONT,
            params={"target_height": 0.03, "front": True, "max_air_time": 0.35, "vx_sign": -1.0,
                    "track_std": 0.15,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET_ORDERED, preserve_order=True)})
        self.rewards.flat_orientation_l2.weight = self.ORIENT


@configclass
class McdogFlatGaitPwmV26YawBackEnvCfg_PLAY(McdogFlatGaitPwmV26YawBackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV26SmoothEnvCfg(McdogFlatGaitPwmV26YawBackEnvCfg):
    """v26 experimental: + smoother (user: "noch smoother"): action rate -0.75 -> -1.2, action
    smoothness (2nd difference) -1.5 -> -2.5, base acceleration -0.02 -> -0.04."""

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.action_rate_l2.weight = -1.2
        r.action_smoothness_2.weight = -2.5
        r.base_lin_acc_xy.weight = -0.04


@configclass
class McdogFlatGaitPwmV26SmoothEnvCfg_PLAY(McdogFlatGaitPwmV26SmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


# ------------------------------------------------------------------ round v27: from v26_yawback (2026-11-17)
@configclass
class McdogFlatGaitPwmV27RollEnvCfg(McdogFlatGaitPwmV26YawBackEnvCfg):
    """v27, from v26_yawback (yaw drift sideways / diagonal halved, 0.03-0.05 rad/s; front feet higher
    walking backward). Left: roll walking sideways up to 9 deg, RH still scrapes 17-25 % of its swing
    sideways. Less roll and roll rate (flat_orientation -5 -> -8, ang_vel_xy -0.1 -> -0.3), hind
    low-drag -4 -> -6."""

    ORIENT, ANG_XY, HIND_DRAG = -8.0, -0.3, -6.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.ang_vel_xy_l2.weight = self.ANG_XY


@configclass
class McdogFlatGaitPwmV27RollEnvCfg_PLAY(McdogFlatGaitPwmV27RollEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV27SmoothEnvCfg(McdogFlatGaitPwmV27RollEnvCfg):
    """v27: + smoother, half of v26_smooth's step (v26_smooth was smoother but its hind feet dropped to
    0.9-1.5 cm, scrape up to 44 %): action rate -0.75 -> -0.95, smoothness -1.5 -> -2.0, hind lift 5 -> 6."""

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.action_rate_l2.weight = -0.95
        r.action_smoothness_2.weight = -2.0
        r.diagonal_hind_lift.weight = 6.0


@configclass
class McdogFlatGaitPwmV27SmoothEnvCfg_PLAY(McdogFlatGaitPwmV27SmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV27TrackEnvCfg(McdogFlatGaitPwmV27RollEnvCfg):
    """v27: + speed tracking 7 -> 8 (v26_yawback lost a little: 0.208 at 0.26 and -0.161 at -0.2 m/s,
    v7.3 0.215 / -0.175; sideways it reaches only 0.75 of the command)."""

    TRACK = 8.0


@configclass
class McdogFlatGaitPwmV27TrackEnvCfg_PLAY(McdogFlatGaitPwmV27TrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


# ------------------------------------------------------------------ round v28: from v27_smooth (2026-11-17)
@configclass
class McdogFlatGaitPwmV28SmoothEnvCfg(McdogFlatGaitPwmV27SmoothEnvCfg):
    """v28, from v27_smooth (v7.5: smoother, da 0.15-0.23, RH scrape 12-21 %, roll sideways 6-7 deg).
    Another small smoothing step: action rate -0.95 -> -1.1, smoothness -2.0 -> -2.3, hind lift 6 -> 6.5."""

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.action_rate_l2.weight = -1.1
        r.action_smoothness_2.weight = -2.3
        r.diagonal_hind_lift.weight = 6.5


@configclass
class McdogFlatGaitPwmV28SmoothEnvCfg_PLAY(McdogFlatGaitPwmV28SmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV28RollEnvCfg(McdogFlatGaitPwmV27SmoothEnvCfg):
    """v28: still 6-7 deg roll walking sideways, the robot stumbles sideways/diagonal.
    flat_orientation -8 -> -11, ang_vel_xy -0.3 -> -0.5."""

    ORIENT, ANG_XY = -11.0, -0.5


@configclass
class McdogFlatGaitPwmV28RollEnvCfg_PLAY(McdogFlatGaitPwmV28RollEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV28LashEnvCfg(McdogFlatGaitPwmV27SmoothEnvCfg):
    """v28: the real robot stumbles sideways/diagonal but the sim does not; train against more gear
    backlash (3.5 -> 4.5 deg) for robustness."""

    LASH_DEG = 4.5


@configclass
class McdogFlatGaitPwmV28LashEnvCfg_PLAY(McdogFlatGaitPwmV28LashEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


# ------------------------------------------------------------------ round v29: hind feet slip (2026-11-18)
_V29_BASE = McdogFlatGaitPwmV27SmoothEnvCfg   # v28 brought nothing (gait_test 2026-11-18); v7.5 = v27_smooth


@configclass
class McdogFlatGaitPwmV29HSlipEnvCfg(_V29_BASE):
    """v29 (2026-11-18). User on the robot with v7.5_1117_smooth: best forward gait so far, but walking
    backward and diagonally the hind feet SLIDE on the floor and then catch (mostly LH). Since v18 only
    the FRONT feet had touchdown_slip (-8) and an extra stance slide (-2); the hind feet only the general
    feet_slide (-1). Same two terms for the hind feet. Plus per-joint servo strength 0.85-1.1 (one weak
    servo) on top of the per-robot strength. Smoothness weights unchanged (v7.5 must stay smooth)."""

    H_TD_SLIP, H_SLIDE, H_TD_WINDOW = -8.0, -2.0, 0.08
    JOINT_STRENGTH = (0.85, 1.1)

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_tasks.manager_based.locomotion.velocity import mdp as loco_mdp
        self.rewards.touchdown_slip_hind = RewTerm(
            func=mcdog_rewards.touchdown_slip, weight=self.H_TD_SLIP,
            params={"window": self.H_TD_WINDOW,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=HIND_FEET, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=HIND_FEET, preserve_order=True)})
        self.rewards.feet_slide_hind = RewTerm(
            func=loco_mdp.feet_slide, weight=self.H_SLIDE,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=HIND_FEET),
                    "asset_cfg": SceneEntityCfg("robot", body_names=HIND_FEET)})
        self.scene.robot.actuators["legs"].joint_strength_range = self.JOINT_STRENGTH


@configclass
class McdogFlatGaitPwmV29HSlipEnvCfg_PLAY(McdogFlatGaitPwmV29HSlipEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV29HSlipHardEnvCfg(McdogFlatGaitPwmV29HSlipEnvCfg):
    """v29: hind slip penalties stronger (touchdown -14, stance slide -4)."""

    H_TD_SLIP, H_SLIDE = -14.0, -4.0


@configclass
class McdogFlatGaitPwmV29HSlipHardEnvCfg_PLAY(McdogFlatGaitPwmV29HSlipHardEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


@configclass
class McdogFlatGaitPwmV29HSlipTrotEnvCfg(McdogFlatGaitPwmV29HSlipEnvCfg):
    """v29: + regular trot (user: diagonal forward is unperiodic, RF sets down, then the other two;
    sim trot 76-81 %). trot 0.5 -> 1.5."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.trot.weight = 1.5


@configclass
class McdogFlatGaitPwmV29HSlipTrotEnvCfg_PLAY(McdogFlatGaitPwmV29HSlipTrotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_gait(self)
        self.commands.base_velocity.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)


# ------------------------------------------------------------------ round v30: from v29_hslip_hard (2026-11-18)
def _play_v30(cfg):
    _play_gait(cfg)
    cfg.commands.base_velocity.ranges.lin_vel_y = (-cfg.MAX_VY, cfg.MAX_VY)


@configclass
class McdogFlatGaitPwmV30HSlip3EnvCfg(McdogFlatGaitPwmV29HSlipHardEnvCfg):
    """v30, from v29_hslip_hard (v7.6). gait_test real: hind slip at -0.2 m/s 17/16 -> 6.6/5.5 mm at
    touchdown, 31/30 -> 12/12 mm over the stance; backward diagonal 15-17 -> 6-7 mm. The penalties are
    still small per episode (-0.16 / -0.12 against tracking 4.4): stronger again, -14/-4 -> -24/-7."""

    H_TD_SLIP, H_SLIDE = -24.0, -7.0


@configclass
class McdogFlatGaitPwmV30HSlip3EnvCfg_PLAY(McdogFlatGaitPwmV30HSlip3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV30SmoothEnvCfg(McdogFlatGaitPwmV29HSlipHardEnvCfg):
    """v30: v29_hslip_hard got a bit jerkier (da +3-5 % vs v7.5); user: must stay smooth.
    action rate -0.95 -> -1.1, smoothness -2.0 -> -2.3 (v28_smooth: da -5 %)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate_l2.weight = -1.1
        self.rewards.action_smoothness_2.weight = -2.3


@configclass
class McdogFlatGaitPwmV30SmoothEnvCfg_PLAY(McdogFlatGaitPwmV30SmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV30FrontEnvCfg(McdogFlatGaitPwmV29HSlipHardEnvCfg):
    """v30: the front feet still slip 7 mm at touchdown at 0.26 m/s (hind now 3-4): front touchdown
    slip -8 -> -14, front stance slide -2 -> -4 (same as the hind feet)."""

    TD_SLIP, FRONT_SLIDE = -14.0, -4.0


@configclass
class McdogFlatGaitPwmV30FrontEnvCfg_PLAY(McdogFlatGaitPwmV30FrontEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


# ------------------------------------------------------------------ round v31: from v30_smooth (2026-11-18)
@configclass
class McdogFlatGaitPwmV31SmoothSlipEnvCfg(McdogFlatGaitPwmV30SmoothEnvCfg):
    """v31, from v30_smooth (v7.7: da at/below v7.5, hind slip at -0.2 m/s 5.9/6.2 mm touchdown, 11/12 mm
    stance; v30_hslip3 had 4.5/4.5 and 9/10 but was slower and jerkier). Smooth + hind slip -24/-7."""

    H_TD_SLIP, H_SLIDE = -24.0, -7.0


@configclass
class McdogFlatGaitPwmV31SmoothSlipEnvCfg_PLAY(McdogFlatGaitPwmV31SmoothSlipEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV31SmoothFrontEnvCfg(McdogFlatGaitPwmV30SmoothEnvCfg):
    """v31: v30_front was the fastest of round v30 (0.193 / -0.169 m/s real) with less front slip at
    0.26 (5.7/6.6 mm). Smooth + front touchdown slip -14, front slide -4."""

    TD_SLIP, FRONT_SLIDE = -14.0, -4.0


@configclass
class McdogFlatGaitPwmV31SmoothFrontEnvCfg_PLAY(McdogFlatGaitPwmV31SmoothFrontEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV31AirVarEnvCfg(McdogFlatGaitPwmV30SmoothEnvCfg):
    """v31: diagonal walking is unperiodic on the robot (front period_cv 0.65-0.69 forward-diagonal).
    New term air_time_variance: variance of swing and stance time across the four feet."""

    AIR_VAR = -2.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.air_time_variance = RewTerm(func=mcdog_rewards.air_time_variance, weight=self.AIR_VAR,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET_ORDERED, preserve_order=True)})


@configclass
class McdogFlatGaitPwmV31AirVarEnvCfg_PLAY(McdogFlatGaitPwmV31AirVarEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


# ------------------------------------------------------------------ round v32: from v31_airvar (2026-11-18)
def _diag_commands(cfg, fraction: float = 0.35):
    """Swap the uniform velocity command for DiagVelocityCommand (a share of exact 45 deg diagonals)."""
    from .commands import DiagVelocityCommandCfg
    old = cfg.commands.base_velocity
    new = DiagVelocityCommandCfg()
    for k in old.__dataclass_fields__:
        if k != "class_type":
            setattr(new, k, getattr(old, k))
    new.diag_fraction = fraction
    cfg.commands.base_velocity = new


@configclass
class McdogFlatGaitPwmV32DiagEnvCfg(McdogFlatGaitPwmV31AirVarEnvCfg):
    """v32, from v31_airvar. 45 deg test (2026-11-18, real): v7.7 tilts more forward-left (3.9-5.0 deg)
    than forward-right (2.7-3.7), backward-diagonal 5.6-8.3 deg; tracks only 0.11 of 0.2 m/s per axis.
    User: v7.7 falls now and then diagonally forward, mostly left. 35 % exact diagonal commands +
    less roll (flat_orientation -8 -> -11, ang_vel_xy -0.3 -> -0.5)."""

    DIAG_FRACTION = 0.35

    def __post_init__(self):
        super().__post_init__()
        _diag_commands(self, self.DIAG_FRACTION)
        self.rewards.flat_orientation_l2.weight = -11.0
        self.rewards.ang_vel_xy_l2.weight = -0.5


@configclass
class McdogFlatGaitPwmV32DiagEnvCfg_PLAY(McdogFlatGaitPwmV32DiagEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV32DiagSoftEnvCfg(McdogFlatGaitPwmV32DiagEnvCfg):
    """v32: user wants an ever smoother, softer gait. Diag + softer touchdown (landing -40 -> -60) and
    smoother actions (action rate -1.1 -> -1.3, smoothness -2.3 -> -2.7)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_landing_velocity.weight = -60.0
        self.rewards.action_rate_l2.weight = -1.3
        self.rewards.action_smoothness_2.weight = -2.7


@configclass
class McdogFlatGaitPwmV32DiagSoftEnvCfg_PLAY(McdogFlatGaitPwmV32DiagSoftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV32DiagSlipEnvCfg(McdogFlatGaitPwmV32DiagEnvCfg):
    """v32: v31_smoothslip had the least roll forward-diagonal (2.4-3.8 deg). Diag + hind slip -24/-7."""

    H_TD_SLIP, H_SLIDE = -24.0, -7.0


@configclass
class McdogFlatGaitPwmV32DiagSlipEnvCfg_PLAY(McdogFlatGaitPwmV32DiagSlipEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)
