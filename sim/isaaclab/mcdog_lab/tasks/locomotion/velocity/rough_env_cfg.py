"""Velocity tracking on rough terrain, scaled down to a ~1.55 kg robot standing ~0.16 m tall.

Built on Isaac Lab's ``LocomotionVelocityRoughEnvCfg`` (same as ANYmal / Go1).
Sim-to-real choices:
  * observations only contain what the robot can measure: IMU gyro, gravity
    direction, joint encoders, last action and the velocity command
    (no base linear velocity, no height scan)
  * actuator model from config/robot.yaml (measured: DC motor torque-speed curve + command delay)
  * randomised friction, pushes, base mass / CoM and leg link masses / CoMs (CAD masses are
    partly estimated)
"""
from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from mcdog_lab.assets import MCDOG_CFG

from . import rewards as mcdog_rewards

BASE = "base_link"
FEET = ".*_foot"
LEG_LINKS = ".*_(hip|thigh|shank)"  # each carries a servo; the feet are 2 g helper links


@configclass
class McdogRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ---------------------------------------------------------------- scene
        self.scene.robot = MCDOG_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner = None  # the real robot is blind
        gen = self.scene.terrain.terrain_generator
        if gen is not None:
            sub = gen.sub_terrains
            for k in ("pyramid_stairs", "pyramid_stairs_inv"):
                if k in sub:
                    sub[k].step_height_range = (0.01, 0.05)
                    sub[k].step_width = 0.15
            if "boxes" in sub:
                sub["boxes"].grid_height_range = (0.01, 0.04)
            if "random_rough" in sub:
                sub["random_rough"].noise_range = (0.005, 0.03)
                sub["random_rough"].noise_step = 0.005
            if "hf_pyramid_slope" in sub:
                sub["hf_pyramid_slope"].slope_range = (0.0, 0.3)
            if "hf_pyramid_slope_inv" in sub:
                sub["hf_pyramid_slope_inv"].slope_range = (0.0, 0.3)

        # ------------------------------------------------------- observations
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None

        # ------------------------------------------------------------ actions
        self.actions.joint_pos.scale = 0.25

        # ----------------------------------------------------------- commands
        r = self.commands.base_velocity.ranges
        # conservative start: 0.2 m legs, ~4.4 rad/s servos. Raise once it walks.
        r.lin_vel_x = (-0.3, 0.4)
        r.lin_vel_y = (-0.2, 0.2)
        r.ang_vel_z = (-0.8, 0.8)

        # ------------------------------------------------------------- events
        self.events.add_base_mass.params["asset_cfg"].body_names = BASE
        self.events.add_base_mass.params["mass_distribution_params"] = (-0.1, 0.3)
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com.params["asset_cfg"].body_names = BASE
            self.events.base_com.params["com_range"] = {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.005, 0.005)}
        # leg links: masses +-15 % (inertia scaled with them), CoM +-5 mm. Hwangbo et al. 2019
        # (ANYmal): +-15 % and +-2 cm; the CoM range is scaled down to the ~10x smaller legs
        self.events.leg_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=LEG_LINKS),
                    "mass_distribution_params": (0.85, 1.15), "operation": "scale", "recompute_inertia": True},
        )
        if hasattr(mdp, "randomize_rigid_body_com"):  # Isaac Lab >= 2.1
            self.events.leg_com = EventTerm(
                func=mdp.randomize_rigid_body_com,
                mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=LEG_LINKS),
                        "com_range": {"x": (-0.005, 0.005), "y": (-0.005, 0.005), "z": (-0.005, 0.005)}},
            )
        self.events.base_external_force_torque.params["asset_cfg"].body_names = BASE
        self.events.reset_robot_joints.params["position_range"] = (0.8, 1.2)
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.push_robot.params["velocity_range"] = {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}

        # ------------------------------------------------------------ rewards
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = FEET
        self.rewards.feet_air_time.params["threshold"] = 0.25
        self.rewards.feet_air_time.weight = 0.1
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [".*_thigh", ".*_hip"]
        # torques are ~1 N*m here (Go1: ~10 N*m), so the penalty has to be much larger to
        # matter; it keeps the hobby servos from overheating
        self.rewards.dof_torques_l2.weight = -1.0e-2
        self.rewards.dof_acc_l2.weight = -2.5e-7
        # real servos dislike jitter: smoother actions and joint speeds
        self.rewards.action_rate_l2.weight = -0.02
        self.rewards.joint_vel_l2 = RewTerm(
            func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": SceneEntityCfg("robot")}
        )
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.dof_pos_limits.weight = -1.0
        self.rewards.joint_deviation_haa = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_HAA"])},
        )
        # stay near the stand pose: the +-144 deg knee range allows odd postures (flipped knees, crouch walking)
        self.rewards.joint_deviation_all = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.02,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
        )
        # do not trot in place when the command is zero
        self.rewards.stand_still = RewTerm(
            func=mcdog_rewards.stand_still,
            weight=-0.5,
            params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
        )

        # -------------------------------------------------------- terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = BASE


@configclass
class McdogRoughEnvCfg_PLAY(McdogRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 1.0
        self.episode_length_s = 40.0
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.max_init_terrain_level = None
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
