"""Velocity tracking on flat ground - the first policy to train and deploy."""
from __future__ import annotations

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


@configclass
class McdogFlatEnvCfg_PLAY(McdogFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 1.0
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
