"""mcdog-specific reward terms (the rest comes from Isaac Lab's locomotion mdp)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def stand_still(env: ManagerBasedRLEnv, command_name: str, threshold: float = 0.1,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """L1 distance of the joints from the default pose, only while the velocity
    command is (almost) zero. Stops the policy from trotting in place at rest."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    dev = torch.sum(torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids]
                              - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1)
    idle = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < threshold
    return dev * idle
