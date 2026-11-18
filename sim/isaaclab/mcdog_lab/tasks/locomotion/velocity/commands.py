"""mcdog velocity commands."""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class DiagVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command, but a share of the resampled envs gets an exact diagonal
    (45, 135, 225 or 315 deg, optionally jittered) with speed uniform in ``diag_speed``, clipped to
    the x/y ranges.

    v32: user 2026-11-18, v7.7 falls now and then walking diagonally forward (mostly forward-left) and
    wants 45 deg tested. With vx and vy drawn independently, steep fast diagonals (|vx| and |vy| both
    above 0.15) are only ~15 % of the commands."""

    cfg: DiagVelocityCommandCfg

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        if n == 0:
            return
        pick = torch.rand(n, device=self.device) < self.cfg.diag_fraction
        ids = env_ids[pick]
        m = len(ids)
        if m == 0:
            return
        quad = torch.randint(0, 4, (m,), device=self.device).float()
        jitter = (torch.rand(m, device=self.device) * 2 - 1) * math.radians(self.cfg.diag_jitter_deg)
        ang = math.pi / 4 + quad * math.pi / 2 + jitter
        speed = torch.empty(m, device=self.device).uniform_(*self.cfg.diag_speed)
        rx, ry = self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y
        self.vel_command_b[ids, 0] = torch.clamp(speed * torch.cos(ang), rx[0], rx[1])
        self.vel_command_b[ids, 1] = torch.clamp(speed * torch.sin(ang), ry[0], ry[1])


@configclass
class DiagVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = DiagVelocityCommand
    diag_fraction: float = 0.35
    """Share of resampled envs that get a diagonal command."""
    diag_speed: tuple[float, float] = (0.08, 0.28)
    """Speed range (m/s) along the diagonal before clipping to the x/y ranges."""
    diag_jitter_deg: float = 8.0
    """Uniform jitter around the exact diagonal (deg)."""
