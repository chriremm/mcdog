"""Crawl: walk with the body low, around the crouch pose instead of the stand pose.

Built on ``McdogFlatFastAsymEnvCfg`` (efficient gait, measured servo model, sensor realism,
privileged critic). Differences:
  * default joint pose = crouch from config/robot.yaml (actions are offsets around it, the
    exported deploy.yaml carries it as default_joint_pos)
  * base height target 0.09 m (stand: 0.16 m, crouch: 0.10 m from the MuJoCo model), held
    more strictly; the belly must still not touch the ground (base_contact terminates)
  * slower commands: vx starts at +-0.2 m/s, the speed curriculum goes up to 0.4 m/s
"""
from __future__ import annotations

from isaaclab.utils import configclass

from mcdog_lab.paths import expand_pose, joint_names, robot_config

from .fast_env_cfg import McdogFlatFastAsymEnvCfg, _play

CROUCH_POSE = expand_pose(robot_config()["poses"]["crouch"], joint_names())
CRAWL_HEIGHT = 0.09     # m, base_link above the ground while crawling
MAX_CRAWL_VEL = 0.4     # m/s, upper end of the speed curriculum


@configclass
class McdogFlatCrawlEnvCfg(McdogFlatFastAsymEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        robot = self.scene.robot
        self.scene.robot = robot.replace(init_state=robot.init_state.replace(pos=(0.0, 0.0, 0.12),
                                                                             joint_pos=CROUCH_POSE))

        c = self.commands.base_velocity.ranges
        c.lin_vel_x, c.lin_vel_y, c.ang_vel_z = (-0.2, 0.2), (-0.15, 0.15), (-0.6, 0.6)
        self.curriculum.forward_vel.params["max_lin_vel_x"] = MAX_CRAWL_VEL

        self.rewards.base_height.params["target_height"] = CRAWL_HEIGHT
        self.rewards.base_height.weight = -20.0   # fast: -10; staying low is the point here


@configclass
class McdogFlatCrawlEnvCfg_PLAY(McdogFlatCrawlEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.2, MAX_CRAWL_VEL)
