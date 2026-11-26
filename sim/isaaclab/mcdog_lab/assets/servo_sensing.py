"""What the servo bridge's PD sees of a joint (v33, 2026-11-26). Plain torch, no Isaac Lab imports.

On the robot (mcdog.servo.pwm.PwmController) the duty of a cycle is computed from the state read in the
cycle before, and the velocity is the servo's Present_Velocity: a position difference over ~20 ms, in
0.077 rad/s steps, read over the bus, then low-passed by the bridge (control.pwm.velocity_filter, 10 ms).
That velocity goes into the D term AND into the back-EMF compensation. Up to v32 the simulated PD used
the true joint velocity; only the policy observation had a lag (actuator_pwm.velocity_obs_lag 20-40 ms).

    v_raw = (q_t - q_{t - window}) / window          servo's own estimate, lag ~window / 2
    v_q   = round(v_raw / quant) * quant              Present_Velocity resolution
    v_d   = v_q delayed by d (per episode, delay_range)   bus / read timing
    v     = v + min(dt / filter, 1) * (v_d - v)       the bridge's low-pass
    q     = q_{t - pos_delay}                         state of the previous control cycle

With the defaults of gait_v33_env_cfg (window 20 ms, delay 0-15 ms, filter 10 ms) the total lag is
20-35 ms, the range measured for the observation.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch


class ServoStateSensor:
    def __init__(self, num_envs: int, num_joints: int, dt: float, window: float, quant: float = 0.0,
                 delay_range: tuple[float, float] = (0.0, 0.0), filter_tau: float = 0.0, pos_delay: int = 0,
                 device: str | torch.device = "cpu"):
        self.dt = float(dt)
        self.n_w = max(1, int(round(window / dt)))
        self.quant = float(quant)
        self.d_lo = max(0, int(round(delay_range[0] / dt)))
        self.d_hi = max(self.d_lo, int(round(delay_range[1] / dt)))
        self.alpha = 1.0 if filter_tau <= 0.0 else min(self.dt / float(filter_tau), 1.0)
        self.pos_delay = max(0, int(pos_delay))
        n_pos = max(self.n_w, self.pos_delay) + 1
        self.device = device
        self.pos_hist = torch.zeros(n_pos, num_envs, num_joints, device=device)
        self.vel_hist = torch.zeros(self.d_hi + 1, num_envs, num_joints, device=device)
        self.delay = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.v = torch.zeros(num_envs, num_joints, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._envs = torch.arange(num_envs, device=device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        n = self.delay.shape[0] if isinstance(ids, slice) else len(ids)
        self.delay[ids] = torch.randint(self.d_lo, self.d_hi + 1, (n,), device=self.device)
        self.fresh[ids] = True

    def update(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Feed the true joint positions of this physics step; returns (q, v) as the bridge sees them."""
        if torch.any(self.fresh):   # new episode: the joint has been at rest at q
            f = self.fresh
            self.pos_hist[:, f] = q[f]
            self.vel_hist[:, f] = 0.0
            self.v[f] = 0.0
            self.fresh[:] = False
        self.pos_hist = torch.roll(self.pos_hist, 1, dims=0)
        self.pos_hist[0] = q
        v_raw = (self.pos_hist[0] - self.pos_hist[self.n_w]) / (self.n_w * self.dt)
        if self.quant > 0.0:
            v_raw = torch.round(v_raw / self.quant) * self.quant
        self.vel_hist = torch.roll(self.vel_hist, 1, dims=0)
        self.vel_hist[0] = v_raw
        v_d = self.vel_hist[self.delay, self._envs]
        self.v = self.v + self.alpha * (v_d - self.v)
        return self.pos_hist[self.pos_delay].clone(), self.v.clone()
