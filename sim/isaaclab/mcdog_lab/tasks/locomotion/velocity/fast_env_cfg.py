"""Flat ground, faster forward walking and push recovery while standing.

Differences to ``McdogFlatEnvCfg`` (numbers from the tuning rounds in logs/tuning/journal.md):
  * forward speed curriculum: the vx command starts at the flat task's 0.4 m/s and grows
    in 0.1 m/s stages up to 1.0 m/s while the robots track it well
  * tighter tracking kernels, smoother actions, longer steps, no foot sliding and joint
    speeds kept below the servo's no-load speed
  * actuator with torque-speed curve AND a random command delay, kp/kd randomised
  * sensor realism: joint and IMU readings delayed, gyro bias and IMU mounting tilt per episode
  * looser base penalties (orientation, height, vertical / roll-pitch motion), so the
    body may pitch and bob as needed for a faster gait
  * more robots with a zero command and more frequent, mostly sideways pushes;
    stand_still pauses while the base is moving so recovery steps are allowed
"""
from __future__ import annotations

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp

from mcdog_lab.assets import actuator_cfg
from mcdog_lab.paths import robot_config

from . import curriculums as mcdog_curriculums
from . import observations as mcdog_obs
from . import rewards as mcdog_rewards
from .flat_env_cfg import McdogFlatEnvCfg
from .rough_env_cfg import FEET

SERVO_MAX_VELOCITY = float(robot_config()["servo"]["max_velocity"])  # rad/s, no-load speed

MAX_OBS_DELAY = 0.02             # s, joint and IMU readings lag by 0..20 ms per episode
GYRO_BIAS = 0.03                 # rad/s, constant gyro offset per episode (+-)
IMU_TILT = math.radians(2.0)     # rad, IMU board mounting error per episode (+- roll / pitch)

MAX_FORWARD_VEL = 1.0  # m/s, upper end of the curriculum; the servo speed limit will stop it earlier
HISTORY = 5            # policy steps (0.1 s) in the observation-history variant


@configclass
class McdogFlatFastEnvCfg(McdogFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ----------------------------------------------------------- commands
        self.commands.base_velocity.rel_standing_envs = 0.2
        self.curriculum.forward_vel = CurrTerm(
            func=mcdog_curriculums.forward_vel_levels,
            params={"max_lin_vel_x": MAX_FORWARD_VEL, "step": 0.1, "threshold": 0.8},
        )

        # Isaac Lab's std 0.5 m/s is sized for large robots: with it, walking at 40 % of a
        # 0.4 m/s command still earns ~80 % of the tracking reward
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.25
        # same for turning: yaw error stayed ~0.37 rad/s with yaw commands of at most 0.8 rad/s
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.3

        # feet sliding on the ground: wears the TPU feet and does not transfer to the real floor
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.1,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET)},
        )

        # at up to 1 m/s the actions got ~4x more jittery than at 0.4 m/s, and the actuator
        # delay made it worse again: smoother actions for the real servos
        # (measured servo model, e2: still ~40-60 % more jitter than n1 -> doubled again)
        self.rewards.action_rate_l2.weight = -0.2            # flat: -0.02
        self.rewards.track_ang_vel_z_exp.weight = 1.0        # flat: 0.75
        # steps stayed below the 0.25 s air-time threshold (5-7 steps/s per foot), so every
        # touchdown costs reward and a larger weight penalises the quick shuffle
        self.rewards.feet_air_time.weight = 1.0              # flat: 0.25
        # at 1 m/s the joints reached 5.6 rad/s and spent 32 % of the time above 90 % of the
        # servo's no-load speed (tuning round 7); keep the gait within what the servo can do
        self.rewards.joint_vel_over_limit = RewTerm(
            func=mcdog_rewards.joint_vel_over_limit,
            weight=-1.0,
            params={"limit": SERVO_MAX_VELOCITY, "soft_ratio": 0.9},
        )

        # efficient gait: in the measured model (n1) the servos put out 8 W at 0.4 m/s and
        # 13.5 W at 0.6 m/s (cost of transport 1.4-1.7); penalise the mechanical power directly
        # (-0.03 saved another 6-10 % energy per metre but made the Asym policy fall in 19 % of
        # the 1 m/s sideways pushes instead of 3 %, round e4)
        self.rewards.joint_power = RewTerm(func=mcdog_rewards.joint_power, weight=-0.02)
        # with the power penalty alone the robot got lazy (~90 % of the commanded speed, e1):
        # make tracking worth the energy again
        self.rewards.track_lin_vel_xy_exp.weight = 2.25      # flat: 1.5

        # torque-speed curve AND a random command delay (robot.yaml: measured 50 +- 20 ms; before
        # the measurement 0..20 ms): without any delay round 8 escaped the joint speed limit by
        # stepping at up to 6.8 Hz per foot, which a bus servo cannot follow
        self.scene.robot.actuators = {"legs": actuator_cfg("delayed_dc_motor")}
        # kp/kd in robot.yaml are measured on one leg only: +-20 % per episode for the servo spread
        self.events.actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                    "stiffness_distribution_params": (0.8, 1.2),
                    "damping_distribution_params": (0.8, 1.2),
                    "operation": "scale"},
        )

        # ------------------------------------------------------ sensor realism
        # the policy saw joints and IMU without any delay, offset or mounting error; on the robot
        # they come over the servo bus / I2C + ROS, the gyro has a bias and the board may sit
        # slightly crooked. Per-step noise stays as before (ObsTerm.noise).
        for name, extra in (("base_ang_vel", {"bias": GYRO_BIAS}), ("projected_gravity", {"tilt": IMU_TILT}),
                            ("joint_pos", {}), ("joint_vel", {})):
            term = getattr(self.observations.policy, name)
            term.params = {"func": term.func, "func_params": dict(term.params),
                           "max_delay": MAX_OBS_DELAY, **extra}
            term.func = mcdog_obs.sensor_obs

        # ------------------------------------------------------- base penalties
        self.rewards.flat_orientation_l2.weight = -1.0       # flat: -2.5
        self.rewards.base_height.weight = -10.0              # flat: -20
        self.rewards.lin_vel_z_l2.weight = -1.0              # flat: -2
        self.rewards.ang_vel_xy_l2.weight = -0.02            # flat: -0.05

        # ---------------------------------------------------------- push recovery
        self.events.push_robot.interval_range_s = (4.0, 8.0)
        # (+-0.7 m/s sideways made neither variant measurably more robust, round e5)
        self.events.push_robot.params["velocity_range"] = {"x": (-0.3, 0.3), "y": (-0.5, 0.5)}
        self.rewards.stand_still.params["max_base_speed"] = 0.1


def _play(cfg):
    cfg.scene.num_envs = 50
    cfg.scene.env_spacing = 1.0
    cfg.episode_length_s = 40.0
    cfg.observations.policy.enable_corruption = False
    cfg.curriculum.forward_vel = None
    cfg.commands.base_velocity.ranges.lin_vel_x = (-0.3, MAX_FORWARD_VEL)
    # keep the sideways pushes in play to see the recovery
    cfg.events.base_external_force_torque = None


@configclass
class McdogFlatFastEnvCfg_PLAY(McdogFlatFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ------------------------------------------------------------------ architecture variants
@configclass
class CriticCfg(ObsGroup):
    """Privileged observations for the critic only (simulation ground truth, no noise).

    The critic is not exported, so it may see what the robot cannot measure."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)
    base_height = ObsTerm(func=mdp.base_pos_z)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class McdogFlatFastAsymEnvCfg(McdogFlatFastEnvCfg):
    """Asymmetric actor-critic: same policy inputs, the critic also sees base velocity and height."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.critic = CriticCfg()


@configclass
class McdogFlatFastHistEnvCfg(McdogFlatFastAsymEnvCfg):
    """Asymmetric critic + the policy sees its last HISTORY observations (flattened)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = HISTORY


@configclass
class McdogFlatFastNoImuEnvCfg(McdogFlatFastAsymEnvCfg):
    """Fast-Asym without IMU in the policy: velocity command, joint positions / velocities and
    the last action only. The critic keeps the IMU terms (and base velocity / height)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base_ang_vel = None
        self.observations.policy.projected_gravity = None


@configclass
class McdogFlatFastNoImuEnvCfg_PLAY(McdogFlatFastNoImuEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class McdogFlatFastAsymEnvCfg_PLAY(McdogFlatFastAsymEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class McdogFlatFastHistEnvCfg_PLAY(McdogFlatFastHistEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
