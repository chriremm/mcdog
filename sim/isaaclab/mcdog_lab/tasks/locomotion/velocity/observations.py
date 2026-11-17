"""mcdog-specific observation terms."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from collections.abc import Sequence

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg


class sensor_obs(ManagerTermBase):
    """Wraps an observation function the way a real sensor reports it.

    Params:
      func, func_params: the wrapped observation (e.g. ``mdp.base_ang_vel``) and its arguments
      max_delay: s, the value lags by a random min_delay..max_delay per episode (linear
                 interpolation between policy steps), like a reading that crosses the servo bus
                 or I2C + ROS
      min_delay: s, default 0 (e.g. the servo's own velocity estimate lags ~25 ms)
      bias:      constant offset per episode, uniform +-bias on every element (gyro bias)
      tilt:      rad, constant random roll / pitch of the 3-vector per episode (an IMU board
                 mounted slightly crooked, seen in ``projected_gravity``)
    Per-step noise is still added by the observation manager (``ObsTerm.noise``).
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self._max_lag = float(p.get("max_delay", 0.0)) / env.step_dt  # policy steps
        self._min_lag = min(float(p.get("min_delay", 0.0)) / env.step_dt, self._max_lag)
        self._depth = int(math.ceil(self._max_lag)) + 1
        self._bias_range = float(p.get("bias", 0.0))
        self._tilt_range = float(p.get("tilt", 0.0))
        n = env.num_envs
        self._lag = torch.zeros(n, device=env.device)
        self._fresh = torch.ones(n, dtype=torch.bool, device=env.device)
        self._buf = None   # (depth, envs, dim), allocated on the first call
        self._bias = None  # (envs, dim)
        self._rot = None   # (envs, 3, 3)

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        num = self.num_envs if env_ids is None else len(env_ids)
        self._lag[ids] = self._min_lag + torch.rand(num, device=self.device) * (self._max_lag - self._min_lag)
        self._fresh[ids] = True
        if self._buf is not None:
            self._sample_offsets(ids, num)

    def _sample_offsets(self, ids, num: int):
        dim = self._bias.shape[1]
        self._bias[ids] = (2 * torch.rand(num, dim, device=self.device) - 1) * self._bias_range
        if self._rot is not None:
            roll, pitch = ((2 * torch.rand(2, num, device=self.device) - 1) * self._tilt_range)
            cr, sr, cp, sp = torch.cos(roll), torch.sin(roll), torch.cos(pitch), torch.sin(pitch)
            zero, one = torch.zeros_like(cr), torch.ones_like(cr)
            rx = torch.stack([one, zero, zero, zero, cr, -sr, zero, sr, cr], dim=1).view(num, 3, 3)
            ry = torch.stack([cp, zero, sp, zero, one, zero, -sp, zero, cp], dim=1).view(num, 3, 3)
            self._rot[ids] = rx @ ry

    def __call__(self, env: ManagerBasedRLEnv, func, func_params: dict | None = None, max_delay: float = 0.0,
                 bias: float = 0.0, tilt: float = 0.0, min_delay: float = 0.0) -> torch.Tensor:
        v = func(env, **(func_params or {}))
        if self._buf is None:
            self._buf = torch.zeros(self._depth, self.num_envs, v.shape[1], device=self.device)
            self._bias = torch.zeros(self.num_envs, v.shape[1], device=self.device)
            if self._tilt_range > 0.0 and v.shape[1] == 3:
                self._rot = torch.eye(3, device=self.device).repeat(self.num_envs, 1, 1)
            self._sample_offsets(slice(None), self.num_envs)
        if self._rot is not None:
            v = torch.bmm(self._rot, v.unsqueeze(-1)).squeeze(-1)
        v = v + self._bias
        self._buf = torch.roll(self._buf, 1, dims=0)
        self._buf[0] = v
        if torch.any(self._fresh):  # new episode: no older readings yet
            self._buf[:, self._fresh] = v[self._fresh]
            self._fresh[:] = False
        k = self._lag.floor().long()
        a = (self._lag - k).unsqueeze(1)
        envs = torch.arange(self.num_envs, device=self.device)
        return (1 - a) * self._buf[k, envs] + a * self._buf[(k + 1).clamp(max=self._depth - 1), envs]


def joint_pos_rel_calibrated(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Joint angles relative to the default pose as a hand-calibrated robot reads them: plus the
    per-episode calibration error of the action term (actions.CalibratedJointPositionAction)."""
    q = mdp.joint_pos_rel(env)
    bias = getattr(env.action_manager.get_term(action_name), "bias", None)
    return q if bias is None else q + bias
