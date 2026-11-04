"""mcdog-specific termination terms."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def unstable_state(env: ManagerBasedRLEnv, max_lin_vel: float = 10.0, max_ang_vel: float = 50.0,
                   max_joint_vel: float = 60.0,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """End episodes whose simulation blew up (NaN or physically impossible velocities).

    With self-collisions and random start poses an occasional penetration at spawn can launch
    the robot; left running, such states feed huge observations into PPO until it diverges."""
    asset = env.scene[asset_cfg.name]
    d = asset.data
    bad = ~torch.isfinite(d.joint_pos).all(dim=1) | ~torch.isfinite(d.joint_vel).all(dim=1)
    bad |= ~torch.isfinite(d.root_state_w).all(dim=1)
    bad |= torch.norm(d.root_lin_vel_w, dim=1) > max_lin_vel
    bad |= torch.norm(d.root_ang_vel_w, dim=1) > max_ang_vel
    bad |= torch.abs(d.joint_vel).max(dim=1).values > max_joint_vel
    return bad
