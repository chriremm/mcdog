"""Round v34 (2026-11-27, overnight): four variants of v33's training fixes on top of v7.8_1118_airvar
(v31_airvar = v30_smooth + air_time_variance, the newest policy on the robot), each one change of direction,
all fine-tuned from v7.8 (2026-11-18_11-17-00_v31_airvarb/model_53099.pt, W&B artifact v7_8_1118_airvar:v0).
Base = McdogFlatGaitPwmV33AirVarFixEnvCfg (V31AirVar + v33 fixes 1-3, gait_v33_env_cfg.py).

LiDAR shake test with v7.7 (2026-11-26, 0.20 m mount): standing fine, walking and turning tilt p95 ~8-9 deg,
mostly a slow rocking at ~0.7 Hz. In the v33 logs the body terms are tiny against tracking (~2.5):
flat_orientation -0.06, ang_vel_xy -0.016, base_lin_acc_xy -0.02 per episode.

calm    body still: roll/pitch rate (ang_vel_xy -0.3 -> -2.0), tilt (flat_orientation -8 -> -20),
        vertical speed (lin_vel_z -2 -> -4), horizontal base acceleration (-0.02 -> -0.05).
nav     for Nav2 with a diff-drive model: sideways +-0.2 -> +-0.05 m/s, forward up to 0.22 (0.26),
        backward to -0.15 (-0.2), commands resampled every 4-8 s (10 s), half of calm's body terms.
arm     future arm (budget <= 300 g incl. gripper) as payload on the base: added base mass -0.1..0.3 ->
        -0.05..0.35 kg, base CoM higher and further forward (z -1..1 -> 0..2.5 cm, x -1.5..3 -> -1..4 cm),
        plus a constant force / torque per robot and episode on the base (arm moving, cable pull;
        also review B4: the gravity DR is global for all robots).
robust  wider DR: foot friction 0.3-1.3 -> 0.2-1.5, leg mass +-15 -> +-20 %, servo gains +-20 -> +-30 %,
        base mass -0.1..0.4 kg, pushes x +-0.3 -> +-0.4, y +-0.5 -> +-0.6 m/s, the same constant base
        force as arm.

Train (fine-tune of v7.8, same observations and actions):
    python sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-Gait-PwmV34Calm-v0 --headless --seed 1 \\
        --resume --load_run 2026-11-18_11-17-00_v31_airvarb --checkpoint model_53099.pt \\
        --max_iterations 2500 --run_name v34_calm
"""
from __future__ import annotations

from isaaclab.utils import configclass

from .gait_env_cfg import _play_v30
from .gait_v33_env_cfg import McdogFlatGaitPwmV33AirVarFixEnvCfg

BASE_FORCE = (-0.3, 0.3)     # N per axis, base frame, constant over the episode (~1 deg slope for 1.8 kg)
BASE_TORQUE = (-0.03, 0.03)  # N*m per axis


def _calm(cfg, scale: float = 1.0):
    """Body-motion penalties; scale 1 = calm, 0.5 = halfway between v33 and calm."""
    r = cfg.rewards
    for term, v33, calm in (("ang_vel_xy_l2", -0.3, -2.0), ("flat_orientation_l2", -8.0, -20.0),
                            ("lin_vel_z_l2", -2.0, -4.0), ("base_lin_acc_xy", -0.02, -0.05)):
        getattr(r, term).weight = v33 + scale * (calm - v33)


def _base_force(cfg):
    ev = cfg.events.base_external_force_torque
    ev.params["force_range"] = BASE_FORCE
    ev.params["torque_range"] = BASE_TORQUE


# base = v33 on v31_airvar (task Mcdog-Velocity-Flat-Gait-PwmV33AirVarFix-v0, the control)
McdogFlatGaitPwmV34BaseEnvCfg = McdogFlatGaitPwmV33AirVarFixEnvCfg


@configclass
class McdogFlatGaitPwmV34CalmEnvCfg(McdogFlatGaitPwmV34BaseEnvCfg):
    """v34 calm: base + body-motion penalties (module docstring)."""

    def __post_init__(self):
        super().__post_init__()
        _calm(self)


@configclass
class McdogFlatGaitPwmV34CalmEnvCfg_PLAY(McdogFlatGaitPwmV34CalmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV34NavEnvCfg(McdogFlatGaitPwmV34BaseEnvCfg):
    """v34 nav: forward / turn / slow backward for Nav2, little sideways, calmer (module docstring)."""

    MAX_VX, MAX_VY, MIN_VX = 0.22, 0.05, -0.15

    def __post_init__(self):
        super().__post_init__()
        c = self.commands.base_velocity
        c.ranges.lin_vel_x = (self.MIN_VX, self.MAX_VX)
        c.ranges.lin_vel_y = (-self.MAX_VY, self.MAX_VY)
        c.resampling_time_range = (4.0, 8.0)
        if self.curriculum.forward_vel is not None:
            self.curriculum.forward_vel.params["max_lin_vel_x"] = self.MAX_VX
        _calm(self, 0.5)


@configclass
class McdogFlatGaitPwmV34NavEnvCfg_PLAY(McdogFlatGaitPwmV34NavEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)
        self.commands.base_velocity.ranges.lin_vel_x = (self.MIN_VX, self.MAX_VX)


@configclass
class McdogFlatGaitPwmV34ArmEnvCfg(McdogFlatGaitPwmV34BaseEnvCfg):
    """v34 arm: payload on top of the base (module docstring)."""

    def __post_init__(self):
        super().__post_init__()
        ev = self.events
        ev.add_base_mass.params["mass_distribution_params"] = (-0.05, 0.35)
        com = dict(ev.base_com.params["com_range"])
        com["x"], com["z"] = (-0.01, 0.04), (0.0, 0.025)
        ev.base_com.params["com_range"] = com
        _base_force(self)


@configclass
class McdogFlatGaitPwmV34ArmEnvCfg_PLAY(McdogFlatGaitPwmV34ArmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV34RobustEnvCfg(McdogFlatGaitPwmV34BaseEnvCfg):
    """v34 robust: wider domain randomisation (module docstring)."""

    def __post_init__(self):
        super().__post_init__()
        ev = self.events
        ev.foot_contact.params["static_range"] = (0.2, 1.5)
        ev.leg_mass.params["mass_distribution_params"] = (0.8, 1.2)
        ev.actuator_gains.params["stiffness_distribution_params"] = (0.7, 1.3)
        ev.actuator_gains.params["damping_distribution_params"] = (0.7, 1.3)
        ev.add_base_mass.params["mass_distribution_params"] = (-0.1, 0.4)
        ev.push_robot.params["velocity_range"] = {"x": (-0.4, 0.4), "y": (-0.6, 0.6)}
        _base_force(self)


@configclass
class McdogFlatGaitPwmV34RobustEnvCfg_PLAY(McdogFlatGaitPwmV34RobustEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)
