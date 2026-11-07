"""Controller on the host for the servos' PWM mode (OPERATING_MODE 2).

In position mode the STS3215 firmware closes the loop itself: ~60 ms dead time after a new goal,
then a fixed acceleration ramp (~8.5 rad/s^2), whatever the P/D EEPROM values are. In PWM mode
the servo only applies a motor duty and reports its encoder; the servo bridge runs this
controller instead (docs/sim2real.md#pwm-controller-on-the-pi).

Motor model (DC motor through the 1:345 gear, as in the simulation's DCMotor):
    tau = stall * (duty - qd / v_max)          duty 1.0 = full supply voltage
so a duty for a wanted torque at a speed is   duty = tau / stall + qd / v_max  (+ friction).

Control law, per joint (v3 default since 2026-11-07, docs/sim2real.md#pwm-controller-on-the-pi):
    q*       the newest 50 Hz joint_command, held (extrapolate: false)
    v        servo velocity, low-pass filtered (it comes in 0.077 rad/s steps)
    tau      kp * (q* - q) - kd * v            the PD of the simulation's actuator model
    duty     tau / stall                       the PD
           + backemf * v / v_max               cancels the motor's own back-EMF damping: the joint
                                               then acts like the simulation's actuator (torque =
                                               PD, clipped to the torque-speed curve)
Options measured and not the default (all in control.pwm):
    extrapolate: true   q* extrapolated between the commands, v* = command velocity, D on v* - v
    ff_velocity         back-EMF feedforward ff * v* / v_max
    friction            Coulomb friction feedforward friction * tanh(v* / v_friction)
    deadband            no P action for |q* - q| below it
With those (v2) the emotes got much smoother (joints stuck 17-29 % -> 1-4 % of the time), but
walking shook: the joints overshot by ~30 %, the policy answered with twice as jittery actions.
The plain PD (v1, backemf 0) lags ~190 ms and reaches only 64-77 % of the commanded motion.

The gains are in torque units (N*m/rad, N*m*s/rad) like the simulation's actuator model.

A servo in PWM mode keeps the LAST duty until it gets a new one. Whoever drives it must stop
it: duty 0 / torque off on every error, a watchdog, torque off when the process ends
(tools/servo_safe_off.py in systemd ExecStartPre / ExecStopPost).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PwmGains:
    kp: float = 3.64        # N*m/rad
    kd: float = 0.64        # N*m*s/rad
    max_duty: float = 0.9   # fraction of the supply voltage
    stall: float = 2.94     # N*m at duty 1.0 (servo.stall_torque)
    v_max: float = 4.4      # rad/s no-load speed at duty 1.0 (servo.max_velocity)
    ff_velocity: float = 0.0        # back-EMF feedforward on the TARGET velocity (v2 option)
    friction: dict = field(default_factory=dict)   # duty per joint type, e.g. {"HFE": 0.03}
    v_friction: float = 0.1         # rad/s: tanh width of the friction feedforward
    deadband: float = 0.0           # rad: |error| below this gives no P action
    velocity_filter: float = 0.0    # s: time constant of the velocity low-pass (0 = off)
    backemf: float = 0.0            # back-EMF compensation on the MEASURED velocity, backemf * v / v_max:
                                    # 1.0 cancels the motor's own damping, the joint then acts like the
                                    # simulation's actuator (torque = PD, clipped to the torque-speed curve)

    @classmethod
    def from_config(cls, control: dict, stall: float, v_max: float = 4.4) -> PwmGains:
        p = control.get("pwm", {}) or {}
        return cls(kp=float(p.get("kp", cls.kp)), kd=float(p.get("kd", cls.kd)),
                   max_duty=float(p.get("max_duty", cls.max_duty)), stall=float(stall), v_max=float(v_max),
                   ff_velocity=float(p.get("ff_velocity", 0.0)),
                   friction={k.upper(): float(v) for k, v in (p.get("friction") or {}).items()},
                   v_friction=float(p.get("v_friction", cls.v_friction)),
                   deadband=float(p.get("deadband", 0.0)),
                   velocity_filter=float(p.get("velocity_filter", 0.0)),
                   backemf=float(p.get("backemf", 0.0)))

    def friction_per_joint(self, names: list[str]) -> np.ndarray:
        return np.array([self.friction.get(n.rsplit("_", 1)[-1].upper(), 0.0) for n in names])


def pd_duty(g: PwmGains, q_target: np.ndarray, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """The plain PD (v1): duty per joint (-max_duty..max_duty, positive = towards positive angles)."""
    tau = g.kp * (np.asarray(q_target) - np.asarray(q)) - g.kd * np.asarray(qd)
    return np.clip(tau / g.stall, -g.max_duty, g.max_duty)


def duty_for_torque(tau, qd, g: PwmGains, friction=0.0, v_dir=None) -> np.ndarray:
    """Duty that makes the motor produce joint torque ``tau`` (N*m) while turning at ``qd`` (rad/s):
    DC motor inverse, tau / stall + qd / v_max, plus a Coulomb friction duty in the direction of
    ``v_dir`` (default: qd). For model-based controllers (gravity compensation, computed torque):
    they compute tau, this turns it into the servo's PWM command. Not clipped."""
    qd = np.asarray(qd, dtype=float)
    v_dir = qd if v_dir is None else np.asarray(v_dir, dtype=float)
    return (np.asarray(tau, dtype=float) / g.stall + qd / g.v_max
            + np.asarray(friction) * np.tanh(v_dir / max(g.v_friction, 1e-6)))


def deadband(e: np.ndarray, width: float) -> np.ndarray:
    if width <= 0:
        return e
    return np.sign(e) * np.maximum(np.abs(e) - width, 0.0)


class TargetFilter:
    """Turns the 50 Hz joint_commands into a smooth target for a ~250 Hz loop: the newest command
    is extrapolated with the velocity of the last two (at most one command period ahead, so a
    stopped stream holds). No extra delay, unlike interpolating between the last two."""

    def __init__(self, n: int, period: float = 0.02, extrapolate: bool = True):
        self.q_new = None
        self.q_old = None
        self.t_new = 0.0
        self.period = period          # running estimate of the command period
        self.v = np.zeros(n)
        # False: the newest command as it is and v* = 0, with ff_velocity 0 and no friction the
        # controller is then exactly the v1 PD (D on the measured velocity)
        self.extrapolate = extrapolate

    def reset(self, q: np.ndarray) -> None:
        self.q_new, self.q_old, self.v = np.array(q, dtype=float), None, np.zeros(len(q))

    def update(self, q_cmd: np.ndarray, t: float) -> None:
        q_cmd = np.array(q_cmd, dtype=float)
        if self.q_new is not None and self.t_new > 0:
            dt = t - self.t_new
            if 0.005 < dt < 0.1:
                self.period = 0.9 * self.period + 0.1 * dt
                self.v = (q_cmd - self.q_new) / max(dt, self.period * 0.5)
            else:                     # first command after a pause: no velocity guess
                self.v = np.zeros(len(q_cmd))
        self.q_old, self.q_new, self.t_new = self.q_new, q_cmd, t

    def target(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(q*, v*) at time ``t``."""
        if self.q_new is None:
            raise ValueError("no target yet")
        ahead = min(max(t - self.t_new, 0.0), self.period)
        if not self.extrapolate or t - self.t_new > 1.5 * self.period:   # stream stopped: hold, v* = 0
            return self.q_new.copy(), np.zeros(len(self.q_new))
        return self.q_new + self.v * ahead, self.v.copy()


class PwmController:
    """The control law (module docstring) with its state: velocity filter."""

    def __init__(self, g: PwmGains, names: list[str]):
        self.g = g
        self.names = list(names)
        self.friction = g.friction_per_joint(self.names)
        self.v_f = None
        self.t_last = None

    def reset(self) -> None:
        self.v_f, self.t_last = None, None

    def filtered_velocity(self, qd: np.ndarray, t: float) -> np.ndarray:
        qd = np.asarray(qd, dtype=float)
        tau_f = self.g.velocity_filter
        if self.v_f is None or tau_f <= 0 or self.t_last is None:
            self.v_f = qd.copy()
        else:
            a = min(max(t - self.t_last, 0.0) / tau_f, 1.0)
            self.v_f = self.v_f + a * (qd - self.v_f)
        self.t_last = t
        return self.v_f

    def duty(self, q_t: np.ndarray, v_t: np.ndarray, q: np.ndarray, qd: np.ndarray, t: float) -> np.ndarray:
        g = self.g
        v = self.filtered_velocity(qd, t)
        e = deadband(np.asarray(q_t) - np.asarray(q), g.deadband)
        tau = g.kp * e + g.kd * (np.asarray(v_t) - v)
        d = (tau / g.stall + g.ff_velocity * np.asarray(v_t) / g.v_max + g.backemf * v / g.v_max
             + self.friction * np.tanh(np.asarray(v_t) / max(g.v_friction, 1e-6)))
        return np.clip(d, -g.max_duty, g.max_duty)
