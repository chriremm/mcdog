"""Single-joint servo model, the same structure Isaac Lab simulates.

    tau_pd  = kp * (q_cmd(t - delay) - q) - kd * dq            (position PD)
    tau     = clip(tau_pd, DC-motor torque-speed envelope)      (Isaac DCMotorCfg)
    J ddq   = tau - friction * sign(dq) - viscous * dq + tau_ext

With ``J`` = armature (reflected rotor inertia) + link inertia about the axis.
The envelope follows Isaac Lab's DCMotor actuator:
    tau_max(dq) = stall * (1 - dq / v_max),  tau_min(dq) = stall * (-1 - dq / v_max)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np


@dataclass
class ServoModel:
    kp: float = 8.0          # N*m/rad
    kd: float = 0.25         # N*m*s/rad
    inertia: float = 0.006   # kg*m^2 (armature + link)
    friction: float = 0.02   # N*m Coulomb
    viscous: float = 0.0     # N*m*s/rad
    delay: float = 0.01      # s
    stall: float = 2.94      # N*m
    v_max: float = 4.4       # rad/s
    tau_ext: float = 0.0     # N*m constant load (gravity of a lifted leg)

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> ServoModel:
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in d.items() if k in names})

    def torque_envelope(self, dq: np.ndarray | float):
        hi = self.stall * (1.0 - dq / self.v_max)
        lo = self.stall * (-1.0 - dq / self.v_max)
        return np.clip(lo, -self.stall, self.stall), np.clip(hi, -self.stall, self.stall)

    def simulate(self, t: np.ndarray, q_cmd: np.ndarray, q0: float | None = None, dq0: float = 0.0,
                 substeps: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate the model on the (possibly irregular) sample times ``t``.
        Returns (q, dq, tau) at every sample."""
        t = np.asarray(t, dtype=float)
        q_cmd = np.asarray(q_cmd, dtype=float)
        n = len(t)
        q = np.empty(n)
        dq = np.empty(n)
        tau = np.empty(n)
        x, v = (q_cmd[0] if q0 is None else q0), dq0
        J = max(self.inertia, 1e-6)
        if n > 1:  # enough sub-steps for a stable integration of stiff parameter sets
            omega = math.sqrt(max(self.kp, 0.0) / J) + max(self.kd, 0.0) / J
            substeps = int(min(60, max(substeps, math.ceil(float(np.diff(t).max()) * omega / 0.2))))
        targets = np.interp(t - self.delay, t, q_cmd, left=q_cmd[0]).tolist()  # command as seen by the servo
        tt = t.tolist()
        kp, kd, stall, vmax = float(self.kp), float(self.kd), float(self.stall), float(self.v_max)
        fric, visc, ext = float(self.friction), float(self.viscous), float(self.tau_ext)
        x, v = float(x), float(v)

        def torque(target, x, v):  # PD clipped to the DC-motor envelope (pure floats: fast)
            hi = min(max(stall * (1.0 - v / vmax), -stall), stall)
            lo = min(max(stall * (-1.0 - v / vmax), -stall), stall)
            return min(max(kp * (target - x) - kd * v, lo), hi)

        for i in range(n):
            q[i], dq[i] = x, v
            target = targets[i]
            tau[i] = torque(target, x, v)
            if i == n - 1:
                break
            h = (tt[i + 1] - tt[i]) / substeps
            for _ in range(substeps):  # semi-implicit Euler, command held between samples
                a = (torque(target, x, v) - fric * math.tanh(v / 0.02) - visc * v + ext) / J
                v += h * a
                x += h * v
        return q, dq, tau
