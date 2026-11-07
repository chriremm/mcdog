"""DC-motor model of the STS3215 for torque control in PWM mode (docs/kinematics-dynamics.md).

The lecture assumes that the robot commands joint torques (S6 p8-9). The STS3215 has no torque
sensor and no current loop we can use. In PWM mode (OPERATING_MODE 2) the host only sets the
motor voltage ``V_m = duty * V_supply``. A DC motor behind the gearbox (ratio N) gives at the joint::

    tau = N k_t i,     V_m = R i + k_e N q_dot
    =>  tau = tau_stall (duty V_s / V_n  -  q_dot / omega_0)

with ``tau_stall = N k_t V_n / R`` (2.94 N m at 12 V, datasheet) and the no-load speed
``omega_0 = V_n / (k_e N)`` (~4.5 rad/s, extrapolated in docs/sim2real.md). The second term is the
back-EMF damping ``tau_stall / omega_0 ~ 0.65 N m s/rad``. Inverting it gives the duty for a
desired torque (feed-forward torque control without a sensor)::

    duty = V_n / V_s (tau / tau_stall + c_emf q_dot / omega_0)     (c_emf = 1: full back-EMF compensation)

Not modelled: gearbox friction beyond a Coulomb term, efficiency, the current limit of the servo,
the inductance (electrical time constant << 1 ms). ``torque_from_current`` needs ``k_tau`` from a
calibration (hang a known mass, docs/kinematics-dynamics.md#calibration), Present_Current has no sign.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ServoMotorModel:
    stall_torque: float = 2.94      # N m at duty 1, nominal voltage, standstill (servo.stall_torque)
    no_load_speed: float = 4.5      # rad/s at duty 1, nominal voltage (docs/sim2real.md: ~4.5 measured)
    v_nominal: float = 12.0         # V
    friction: float = 0.0065        # N m Coulomb (actuator.friction, fitted on position data)
    max_duty: float = 0.9
    k_tau: float | None = None      # N m / A at the joint, from a calibration (None = not calibrated)
    current_offset: float = 0.0     # A at zero torque (no-load current)
    current_lsb: float = 0.0065     # A per Present_Current LSB (6.5 mA, mcdog.servo.robot.CURRENT_UNIT)

    @property
    def back_emf_damping(self) -> float:
        """``tau_stall / omega_0`` in N m s/rad: damping the motor adds at any duty."""
        return self.stall_torque / self.no_load_speed

    def torque(self, duty, qd, v_supply: float | None = None) -> np.ndarray:
        """Joint torque for a duty (static DC-motor model, no friction)."""
        s = (v_supply or self.v_nominal) / self.v_nominal
        return self.stall_torque * (np.asarray(duty) * s - np.asarray(qd) / self.no_load_speed)

    def duty(self, tau, qd, v_supply: float | None = None, c_emf: float = 1.0,
             friction_comp: float = 0.0, v_eps: float = 0.05) -> np.ndarray:
        """Duty for a desired joint torque.

        ``c_emf`` in [0, 1] compensates the back-EMF (1 = the motor behaves like a pure torque
        source; < 1 keeps some of its damping, safer with a delayed / noisy velocity estimate).
        ``friction_comp`` in [0, 1] adds that fraction of the Coulomb friction (smoothed by ``v_eps``).
        """
        s = (v_supply or self.v_nominal) / self.v_nominal
        qd = np.asarray(qd, float)
        tau = np.asarray(tau, float) + friction_comp * self.friction * np.tanh(qd / v_eps)
        d = (tau / self.stall_torque + c_emf * qd / self.no_load_speed) / s
        return np.clip(d, -self.max_duty, self.max_duty)

    def max_torque(self, qd, v_supply: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Torque range at the speed ``qd`` with ``|duty| <= max_duty`` (torque-speed envelope)."""
        lo = self.torque(-self.max_duty, qd, v_supply)
        hi = self.torque(self.max_duty, qd, v_supply)
        return lo, hi

    def torque_from_current(self, current, sign) -> np.ndarray:
        """Torque estimate from the motor current in A (``Robot.read_state().current``).

        Present_Current of the STS3215 is a magnitude without sign (mcdog.servo.robot), so the
        direction has to come from elsewhere: ``sign`` = sign of the duty (the current flows in
        the direction of ``duty - q_dot / omega_0``). Needs ``k_tau`` from a calibration.
        """
        if self.k_tau is None:
            raise ValueError("k_tau not calibrated, see docs/kinematics-dynamics.md#calibration")
        i = np.maximum(np.abs(np.asarray(current, float)) - self.current_offset, 0.0)
        return self.k_tau * np.sign(sign) * i


def pd_loop_margins(kp: float, kd: float, inertia: float, delay: float, damping: float = 0.0,
                    w=None) -> dict:
    """Crossover and phase margin of a joint PD with a pure delay (continuous-time estimate).

    Open loop ``L(jw) = (kp + kd jw) e^(-jw T) / (J (jw)^2 + c jw)``, ``J`` = armature + link,
    ``c`` = damping that acts anyway (back-EMF if not compensated). A sampled loop at rate f adds
    about ``1 / (2 f)`` (zero-order hold) plus one sample of computation to ``T``.
    """
    w = np.logspace(-2, 3, 20000) if w is None else w
    s = 1j * w
    L = (kp + kd * s) * np.exp(-s * delay) / (inertia * s ** 2 + damping * s)
    mag = np.abs(L)
    phase = np.unwrap(np.angle(L))           # starts at -90 deg (damping) or near -180 deg (none)
    while phase[0] > 0.0:                    # just below -180 deg np.angle reports +180 deg
        phase -= 2 * np.pi
    above = np.where(mag >= 1.0)[0]
    i = int(above[-1]) if len(above) else 0  # highest gain crossover
    pm = 180.0 + np.degrees(phase[i])
    j = np.where(phase < -np.pi)[0]
    gm = -20 * np.log10(mag[j[0]]) if len(j) else np.inf
    return {"w_c": float(w[i]), "f_c": float(w[i] / (2 * np.pi)), "phase_margin_deg": float(pm),
            "gain_margin_db": float(gm)}


def max_kp_for_margin(kd: float, inertia: float, delay: float, damping: float = 0.0,
                      phase_margin_deg: float = 45.0) -> float:
    """Largest ``kp`` (bisection) with at least the given phase margin."""
    lo, hi = 1e-3, 1e4
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if pd_loop_margins(mid, kd, inertia, delay, damping)["phase_margin_deg"] >= phase_margin_deg:
            lo = mid
        else:
            hi = mid
    return float(lo)


def link_torques(model, q_j, qd_j, qdd_j) -> np.ndarray:
    """Joint torques the links need, ``M(q) q_dd + b + g`` with the base fixed and *without* armature.

    For recordings on the stand (legs hanging free, no contact): this is what the motors must
    have delivered on top of their own rotor inertia and friction. Arrays (T, n_j).
    """
    from mcdog.dynamics.dynamics import eom
    out = np.zeros_like(np.asarray(q_j, float))
    for t in range(len(out)):
        q = model.q_from_joints(q_j[t])
        u = np.concatenate([np.zeros(6), qd_j[t]])
        e = eom(model, q, u, armature=False)
        out[t] = e.M[6:, 6:] @ qdd_j[t] + e.h[6:]
    return out


def identify_pwm_actuator(tau_link, qd, qdd, duty, v_supply=None, v_nominal: float = 12.0,
                          v_eps: float = 0.02) -> dict:
    """Least-squares fit of the DC-motor model of one joint from a PWM-mode recording.

    Model: ``tau_stall s d - c q_dot - f sign(q_dot) = J_a q_dd + tau_link``, ``s = V / V_n``, which
    is linear in ``theta = (tau_stall, c, f, J_a)``. ``c = tau_stall / omega_0`` (back-EMF), ``J_a``
    = reflected rotor inertia (armature), ``tau_link`` from ``link_torques``. Excite with a duty
    chirp / PRBS around a pose (leg hanging free), filter q before differentiating.
    """
    qd, qdd, duty, tau_link = (np.asarray(a, float) for a in (qd, qdd, duty, tau_link))
    s = np.ones_like(duty) if v_supply is None else np.asarray(v_supply, float) / v_nominal
    A = np.column_stack([s * duty, -qd, -np.tanh(qd / v_eps), -qdd])
    theta, *_ = np.linalg.lstsq(A, tau_link, rcond=None)
    res = A @ theta - tau_link
    st, c, f, J = theta
    return {"stall_torque": float(st), "back_emf_damping": float(c), "no_load_speed": float(st / c) if c else np.inf,
            "friction": float(f), "armature": float(J), "rms": float(np.sqrt(np.mean(res ** 2))),
            "cond": float(np.linalg.cond(A))}
