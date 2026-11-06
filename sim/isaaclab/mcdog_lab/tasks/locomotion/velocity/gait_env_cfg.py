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

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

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
