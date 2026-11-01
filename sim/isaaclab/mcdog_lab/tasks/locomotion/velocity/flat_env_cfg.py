"""Velocity tracking on flat ground - the first policy to train and deploy."""
from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp

from .rough_env_cfg import BASE, McdogRoughEnvCfg

# base_link height in the stand pose is ~0.158 m (sim/mujoco/stand_test.py); walking slightly lower is fine
TARGET_BASE_HEIGHT = 0.15


@configclass
class McdogFlatEnvCfg(McdogRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.feet_air_time.weight = 0.25
        # only on flat ground: without a height scanner the height is measured in the world frame
        self.rewards.base_height = RewTerm(
            func=mdp.base_height_l2,
            weight=-20.0,
            params={"target_height": TARGET_BASE_HEIGHT, "asset_cfg": SceneEntityCfg("robot", body_names=BASE)},
        )


def _play(cfg) -> None:
    cfg.scene.num_envs = 50
    cfg.scene.env_spacing = 1.0
    cfg.episode_length_s = 40.0
    cfg.observations.policy.enable_corruption = False
    cfg.events.base_external_force_torque = None
    cfg.events.push_robot = None


@configclass
class McdogFlatEnvCfg_PLAY(McdogFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class ImuCriticCfg(ObsGroup):
    """What the flat policy sees (IMU included), without noise. For the critic only, which is
    not exported, so a policy without IMU is compared against the same value function inputs."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class McdogFlatNoImuEnvCfg(McdogFlatEnvCfg):
    """Flat task, the policy without IMU: velocity command, joint positions / velocities and the
    last action only. How much does the IMU help on flat ground?"""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base_ang_vel = None
        self.observations.policy.projected_gravity = None
        self.observations.critic = ImuCriticCfg()


@configclass
class McdogFlatNoImuEnvCfg_PLAY(McdogFlatNoImuEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
