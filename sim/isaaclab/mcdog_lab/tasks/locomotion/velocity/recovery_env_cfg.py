"""Get up from any position (side, back, head down) and end in the stand pose.

A separate policy from the walking one: the controller runs it after a fall and hands over
to the walking policy once the robot stands. Needs the IMU (it has to know which way is up).
Built on ``McdogFlatFastAsymEnvCfg`` for the same scene, measured servo model, sensor realism
and privileged critic; start state, rewards and terminations are replaced:
  * start: random roll / pitch (curriculum up to lying on the back), random joint angles,
    placed on or just above the ground, then lying still for a random 0-1.5 s with the
    servos giving way (SettleJointPositionAction) before the policy acts; zero command
  * self-collisions on (checked: no contacts in the stand, crouch, zero and folded poses)
  * no termination on base contact, the base is supposed to touch the ground here
  * rewards: upright, base height and stand pose once upright, standing still at the end;
    the servo-sparing terms of the walking task (power, jitter, joint speed, torque)
"""
from __future__ import annotations

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp

from . import curriculums as mcdog_curriculums
from . import rewards as mcdog_rewards
from . import terminations as mcdog_terminations
from .actions import SettleJointPositionActionCfg
from .fast_env_cfg import SERVO_MAX_VELOCITY, McdogFlatFastAsymEnvCfg

STAND_HEIGHT = 0.155       # m, base_link in the stand pose (check_asset: 0.159)
START_ROLL = 0.5           # rad, first curriculum stage of the start orientation (+-)
EPISODE_S = 8.0


@configclass
class McdogRecoveryEnvCfg(McdogFlatFastAsymEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ---------------------------------------------------------------- scene
        robot = self.scene.robot
        # one velocity iteration: steadier contacts with the legs folding against the body
        props = robot.spawn.articulation_props.replace(enabled_self_collisions=True,
                                                       solver_velocity_iteration_count=1)
        self.scene.robot = robot.replace(spawn=robot.spawn.replace(articulation_props=props))
        self.episode_length_s = EPISODE_S

        # -------------------------------------------------------------- actions
        # getting up needs large joint motions; first lie still for a random 0..1.5 s (servos
        # give way, the robot sags into a resting pose), then get up from rest
        a = self.actions.joint_pos
        self.actions.joint_pos = SettleJointPositionActionCfg(asset_name=a.asset_name, joint_names=a.joint_names,
                                                              scale=0.5, use_default_offset=True,
                                                              max_settle_time=1.5)

        # ------------------------------------------------------------- commands
        c = self.commands.base_velocity
        c.rel_standing_envs, c.heading_command = 1.0, False
        c.ranges.lin_vel_x = c.ranges.lin_vel_y = c.ranges.ang_vel_z = (0.0, 0.0)
        self.observations.policy.velocity_commands = None  # always zero here
        self.curriculum.forward_vel = None

        # --------------------------------------------------------------- events
        self.events.reset_base.params = {
            # z is added to the 0.18 m default base height: base at 0.13-0.28 m, i.e. lying down
            # or a short drop (r1-r3 used +0.10..+0.25 = 0.28-0.43 m, always a fall); slight
            # penetrations at spawn are pushed out by PhysX (max_depenetration_velocity 1 m/s)
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.05, 0.1),
                           "roll": (-START_ROLL, START_ROLL), "pitch": (-0.25 * START_ROLL, 0.25 * START_ROLL),
                           "yaw": (-math.pi, math.pi)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.reset_robot_joints.func = mdp.reset_joints_by_offset
        self.events.reset_robot_joints.params = {"position_range": (-0.8, 0.8), "velocity_range": (0.0, 0.0)}
        self.events.push_robot = None
        self.curriculum.start_orientation = CurrTerm(
            func=mcdog_curriculums.recovery_levels,
            params={"max_roll": math.pi, "max_pitch": 0.5 * math.pi, "step": 0.25, "threshold": 0.8},
        )

        # ---------------------------------------------------------- terminations
        self.terminations.base_contact = None
        # r1 diverged after ~520 iterations (action_rate penalty -2e7, then NaN): drop blown-up
        # simulations and clip what the policy sees of the joint speeds
        self.terminations.unstable = DoneTerm(func=mcdog_terminations.unstable_state)
        self.observations.policy.joint_vel.clip = (-30.0, 30.0)
        self.observations.policy.base_ang_vel.clip = (-20.0, 20.0)

        # -------------------------------------------------------------- rewards
        for name in list(vars(self.rewards)):
            if not name.startswith("_"):
                setattr(self.rewards, name, None)
        r = self.rewards
        r.upright = RewTerm(func=mcdog_rewards.upright, weight=1.0)
        r.base_height = RewTerm(func=mcdog_rewards.base_height_upright, weight=1.5,
                                params={"target_height": STAND_HEIGHT})
        r.stand_pose = RewTerm(func=mcdog_rewards.stand_pose_upright, weight=1.0)
        r.still = RewTerm(func=mcdog_rewards.still_when_up, weight=-0.5)
        # every failed get-up from the side ended on the back (r3, side_test): keep off it
        r.on_back = RewTerm(func=mcdog_rewards.on_back, weight=-1.0)
        # same servo care as the walking task, torque a bit stricter (getting up is the
        # hardest load case for the PLA parts and the servos)
        r.joint_power = RewTerm(func=mcdog_rewards.joint_power, weight=-0.02)
        r.action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
        r.dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-0.02)
        r.dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
        r.joint_vel_over_limit = RewTerm(func=mcdog_rewards.joint_vel_over_limit, weight=-1.0,
                                         params={"limit": SERVO_MAX_VELOCITY, "soft_ratio": 0.9})
        r.joint_deviation_haa = RewTerm(func=mdp.joint_deviation_l1, weight=-0.02,
                                        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_HAA"])})


@configclass
class McdogRecoveryFullEnvCfg(McdogRecoveryEnvCfg):
    """All start orientations from the first iteration (no curriculum), for fine-tuning a
    policy that already gets up from the side: r2's curriculum stopped at +-2.75 rad and never
    practised lying flat on the back."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.start_orientation = None
        p = self.events.reset_base.params["pose_range"]
        p["roll"], p["pitch"] = (-math.pi, math.pi), (-0.5 * math.pi, 0.5 * math.pi)


@configclass
class McdogRecoveryEnvCfg_PLAY(McdogRecoveryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 1.0
        self.observations.policy.enable_corruption = False
        self.curriculum.start_orientation = None
        p = self.events.reset_base.params["pose_range"]
        p["roll"], p["pitch"] = (-math.pi, math.pi), (-0.5 * math.pi, 0.5 * math.pi)
