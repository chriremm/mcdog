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
