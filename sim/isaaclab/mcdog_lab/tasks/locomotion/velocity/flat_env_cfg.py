"""Velocity tracking on flat ground - the first policy to train and deploy."""
from __future__ import annotations

from isaaclab.utils import configclass

from .rough_env_cfg import McdogRoughEnvCfg


@configclass
class McdogFlatEnvCfg(McdogRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.feet_air_time.weight = 0.25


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
