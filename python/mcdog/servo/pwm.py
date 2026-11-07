"""PD controller on the host for the servos' PWM mode (OPERATING_MODE 2).

In position mode the STS3215 firmware closes the loop itself: ~60 ms dead time after a new goal,
then a fixed acceleration ramp (~8.5 rad/s^2), whatever the P/D EEPROM values are. In PWM mode
the servo only applies a motor duty and reports its encoder; the servo bridge runs this PD at
~250 Hz instead (docs/sim2real.md#position-mode-vs-pwm-mode-measured-2026-11-07): a 20 deg step
takes 116 ms instead of 366 ms.

The gains are in torque units (N*m/rad, N*m*s/rad) like the simulation's actuator model and are
turned into a duty with the stall torque: duty = tau / stall (duty 1.0 = full supply voltage =
stall torque at standstill). The motor's own back-EMF adds damping on top (about stall /
no-load speed, ~0.6 N*m*s/rad), as in the DC motor model of the simulation.

A servo in PWM mode keeps the LAST duty until it gets a new one (measured: it kept turning with
no further commands). Whoever drives it must stop it: duty 0 / torque off on every error, a
watchdog, and torque off when the process ends (tools/servo_safe_off.py in systemd ExecStopPost).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PwmGains:
    kp: float = 3.64        # N*m/rad
    kd: float = 0.64        # N*m*s/rad
    max_duty: float = 0.9   # fraction of the supply voltage
    stall: float = 2.94     # N*m at duty 1.0 (servo.stall_torque)

    @classmethod
    def from_config(cls, control: dict, stall: float) -> PwmGains:
        p = control.get("pwm", {}) or {}
        return cls(kp=float(p.get("kp", cls.kp)), kd=float(p.get("kd", cls.kd)),
                   max_duty=float(p.get("max_duty", cls.max_duty)), stall=float(stall))


def pd_duty(g: PwmGains, q_target: np.ndarray, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Duty per joint (-max_duty..max_duty, positive = towards positive joint angles)."""
    tau = g.kp * (np.asarray(q_target) - np.asarray(q)) - g.kd * np.asarray(qd)
    return np.clip(tau / g.stall, -g.max_duty, g.max_duty)
