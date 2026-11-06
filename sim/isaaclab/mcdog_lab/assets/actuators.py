"""DC motor actuator with a random command delay.

Isaac Lab ships either a torque-speed curve (``DCMotor``) or a command delay
(``DelayedPDActuator``). A bus servo like the STS3215 has both: the commands reach it
over a serial bus and its motor slows down under load.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions


class DelayedDCMotor(DCMotor):
    """``DCMotor`` whose position/velocity/effort targets are delayed by a random number of
    physics steps in ``[min_delay, max_delay]``, drawn per environment at every reset
    (same mechanism as ``DelayedPDActuator``)."""

    cfg: DelayedDCMotorCfg

    def __init__(self, cfg: DelayedDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)

        # motor strength per environment: stall torque, torque limit and no-load speed all scale
        # with the supply voltage (3S LiPo 12.6 V full -> 10 V empty) and differ servo to servo
        self._strength = torch.ones(self._num_envs, 1, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        num_envs = self._num_envs if env_ids is None or env_ids == slice(None) else len(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        lo, hi = self.cfg.strength_range
        self._strength[ids] = lo + (hi - lo) * torch.rand(num_envs, 1, device=self._device)
        lags = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (num_envs,), dtype=torch.int,
                             device=self._device)
        for buf in (self.positions_delay_buffer, self.velocities_delay_buffer, self.efforts_delay_buffer):
            buf.set_time_lag(lags, env_ids)
            buf.reset(env_ids)

    def compute(self, control_action: ArticulationActions, joint_pos: torch.Tensor,
                joint_vel: torch.Tensor) -> ArticulationActions:
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        """DCMotor torque-speed clipping with saturation, torque limit and speed scaled per env."""
        s = self._strength
        sat, lim, vmax = self._saturation_effort * s, self.effort_limit * s, self.velocity_limit * s
        v = torch.clip(self._joint_vel, min=-self._vel_at_effort_lim * s, max=self._vel_at_effort_lim * s)
        max_effort = torch.minimum(sat * (1.0 - v / vmax), lim)
        min_effort = torch.maximum(sat * (-1.0 - v / vmax), -lim)
        return torch.clip(effort, min=min_effort, max=max_effort)


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    class_type: type = DelayedDCMotor

    min_delay: int = 0
    """Minimum command delay in physics steps."""

    max_delay: int = 0
    """Maximum command delay in physics steps."""

    strength_range: tuple[float, float] = (1.0, 1.0)
    """Per-environment scale of stall torque, torque limit and no-load speed, drawn at reset."""
