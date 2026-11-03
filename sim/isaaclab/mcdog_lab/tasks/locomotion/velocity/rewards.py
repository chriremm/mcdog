"""mcdog-specific reward terms (the rest comes from Isaac Lab's locomotion mdp)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_power(env: ManagerBasedRLEnv,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """Mechanical power of the joints, sum of |torque * joint velocity| (W).

    Penalises the servo work itself: torque the servos hold without moving is free (that is
    what dof_torques_l2 is for), fast motion against a load is expensive."""
    asset = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(tau * qd), dim=1)


def joint_vel_over_limit(env: ManagerBasedRLEnv, limit: float, soft_ratio: float = 0.9,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """Sum over joints of how far |joint velocity| exceeds ``soft_ratio * limit`` (rad/s).

    The DC motor model only stops producing torque above the servo's no-load speed, so a
    swinging leg can still overshoot it in simulation; a geared STS3215 cannot."""
    asset = env.scene[asset_cfg.name]
    qd = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    return torch.sum(torch.clamp(qd - soft_ratio * limit, min=0.0), dim=1)


def stand_still(env: ManagerBasedRLEnv, command_name: str, threshold: float = 0.1,
                max_base_speed: float | None = None,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """L1 distance of the joints from the default pose, only while the velocity
    command is (almost) zero. Stops the policy from trotting in place at rest.

    With ``max_base_speed`` the penalty is also off while the base moves faster than
    that (m/s, horizontal), e.g. right after a push, so recovery steps are not punished."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    dev = torch.sum(torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids]
                              - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1)
    idle = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < threshold
    if max_base_speed is not None:
        idle &= torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1) < max_base_speed
    return dev * idle
