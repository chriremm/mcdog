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

from .servo_sensing import ServoStateSensor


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

        # Isaac Sim 5: actuator.friction becomes PhysX's STATIC joint friction only; the dynamic one
        # (Coulomb while moving) stays 0 unless set, so moving joints had no friction at all
        # (docs/sim2real.md#joint-friction-in-isaac-sim-5-static-only). The articulation writes
        # self.dynamic_friction after building the actuators: give it the fitted value as well.
        if cfg.dynamic_friction_from_static:
            self.dynamic_friction = self.friction.clone()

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


class PwmDCMotor(DelayedDCMotor):
    """The servos in PWM mode with the servo bridge's controller (mcdog.servo.pwm, control.pwm):

        duty   = clip(PD / stall + backemf * qd / v_max, +-max_duty)       what the bridge computes,
                                                                          nominal stall / v_max
        torque = stall * strength * v * duty - backemf_damping * qd       DC motor through the gear

    backemf_damping = stall / v_max * scale (the motor's own back-EMF; scale drawn per episode
    in motor_damping_range). With the controller's backemf = 1 (v3, default on the robot since
    2026-11-07) and scale 1 the two cancel: torque = PD, clipped where the duty saturates - as
    on the robot. scale != 1 is a motor that the compensation over- or under-corrects.
    backemf = 0 is the plain PD (v1): the motor brakes with ~0.67 N*m*s/rad on top of kd.
    Inertia from ``armature``. Joint Coulomb friction: ``friction`` is only PhysX's STATIC friction
    (stiction at rest); Isaac Sim 5 keeps the dynamic friction at 0 unless set, so a moving joint
    had none. The friction while moving (the PWM v3 fit: 0.06-0.10 N*m) is added here:
        torque -= coulomb * tanh(qd / coulomb_v)      coulomb drawn per joint and episode

    Supply voltage v within the episode (on top of ``strength``, the state of charge):
        v = 1 - sag * load_lp + n
      sag     per episode in supply_sag_range: fractional drop at full load (LiPo internal
              resistance + wiring; all 12 motors at duty 1 ~ 10 A)
      load_lp mean |duty| over the joints, low-passed with supply_sag_tau (supply dynamics)
      n       Ornstein-Uhlenbeck noise, std supply_noise_std, time constant supply_noise_tau
    """

    cfg: PwmDCMotorCfg

    def __init__(self, cfg: PwmDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        n = self._num_envs
        self._md_scale = torch.ones(n, 1, device=self._device)
        self._fc = torch.full((n, self.num_joints), float(cfg.coulomb), device=self._device)
        self._sag = torch.zeros(n, 1, device=self._device)
        self._load = torch.zeros(n, 1, device=self._device)
        self._vnoise = torch.zeros(n, 1, device=self._device)
        self._backlash = torch.zeros(n, self.num_joints, device=self._device)
        self._slack = torch.zeros(n, self.num_joints, device=self._device)
        self._joint_strength = torch.ones(n, self.num_joints, device=self._device)
        # v33: the PD sees the joint as the servo bridge does (servo_sensing.py); None = true q / qd (<= v32)
        self._sense = None
        if cfg.servo_vel_window > 0.0:
            self._sense = ServoStateSensor(
                n, self.num_joints, cfg.dt, cfg.servo_vel_window, quant=cfg.servo_vel_quant,
                delay_range=cfg.servo_vel_delay_range, filter_tau=cfg.servo_vel_filter,
                pos_delay=cfg.servo_pos_delay, device=self._device)
        self._qd_true = torch.zeros(n, self.num_joints, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        num_envs = self._num_envs if env_ids is None or env_ids == slice(None) else len(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        if self._sense is not None:
            self._sense.reset(ids)
        lo, hi = self.cfg.motor_damping_range
        self._md_scale[ids] = lo + (hi - lo) * torch.rand(num_envs, 1, device=self._device)
        lo, hi = self.cfg.coulomb_range
        self._fc[ids] = self.cfg.coulomb * (lo + (hi - lo) * torch.rand(num_envs, self.num_joints, device=self._device))
        lo, hi = self.cfg.supply_sag_range
        self._sag[ids] = lo + (hi - lo) * torch.rand(num_envs, 1, device=self._device)
        self._load[ids] = 0.0
        self._vnoise[ids] = 0.0
        lo, hi = self.cfg.backlash_range
        self._backlash[ids] = lo + (hi - lo) * torch.rand(num_envs, self.num_joints, device=self._device)
        self._slack[ids] = 0.0
        lo, hi = self.cfg.joint_strength_range
        self._joint_strength[ids] = lo + (hi - lo) * torch.rand(num_envs, self.num_joints, device=self._device)

    def compute(self, control_action: ArticulationActions, joint_pos: torch.Tensor,
                joint_vel: torch.Tensor) -> ArticulationActions:
        """With the servo state model (v33) the PD and the back-EMF compensation get the bridge's view of
        the joint (previous cycle's position, Present_Velocity: windowed, quantised, delayed, filtered);
        the motor physics in ``_clip_effort`` keep the true joint velocity (``_qd_true``)."""
        self._qd_true = joint_vel
        if self._sense is None:
            return super().compute(control_action, joint_pos, joint_vel)
        q_ctrl, v_ctrl = self._sense.update(joint_pos)
        return super().compute(control_action, q_ctrl, v_ctrl)   # DCMotor stores v_ctrl as _joint_vel

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        c, dt = self.cfg, self.cfg.dt
        stall = self._saturation_effort
        v_ctrl = self._joint_vel                       # what the controller uses (= true qd without _sense)
        qd = self._qd_true if self._sense is not None else self._joint_vel
        duty = torch.clip(effort / stall + c.backemf * v_ctrl / c.v_max, -c.max_duty, c.max_duty)
        # supply voltage: sag under load (low-passed) + slow noise, from the previous step's load
        self._load += (duty.abs().mean(dim=1, keepdim=True) - self._load) * min(1.0, dt / c.supply_sag_tau)
        if c.supply_noise_std > 0.0:
            a = dt / c.supply_noise_tau
            self._vnoise += -a * self._vnoise + c.supply_noise_std * (2 * a) ** 0.5 * torch.randn_like(self._vnoise)
        v = torch.clip(1.0 - self._sag * self._load + self._vnoise, 0.7, 1.1)
        stall_eff = stall * self._strength * self._joint_strength * v
        tau = stall_eff * duty - (stall / c.v_max) * self._md_scale * qd
        tau = torch.clip(tau, -stall_eff, stall_eff)
        if c.backlash_range[1] > 0.0:
            tau = self._through_backlash(tau, stall_eff, qd)
        return tau - self._fc * torch.tanh(qd / c.coulomb_v)

    def _through_backlash(self, tau: torch.Tensor, stall_eff: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """Gear backlash (v18 experiment, 2026-11-14; RF_HFE has play on the robot): the motor side
        moves through a slack of +-backlash/2 around the joint (the encoder sits on the output, so the
        PD sees the joint). Unloaded the motor crosses the slack at ~duty * v_max; torque only gets
        through while the motor presses on the side it pushes towards."""
        b = 0.5 * self._backlash
        v_m = torch.clip(tau / stall_eff, -1.0, 1.0) * self.cfg.v_max
        self._slack = torch.maximum(torch.minimum(self._slack + (v_m - qd) * self.cfg.dt, b), -b)
        engaged = ((self._slack >= b - 1e-6) & (tau > 0)) | ((self._slack <= -b + 1e-6) & (tau < 0))
        return tau * engaged


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    class_type: type = DelayedDCMotor

    min_delay: int = 0
    """Minimum command delay in physics steps."""

    max_delay: int = 0
    """Maximum command delay in physics steps."""

    strength_range: tuple[float, float] = (1.0, 1.0)
    """Per-environment scale of stall torque, torque limit and no-load speed, drawn at reset."""

    dynamic_friction_from_static: bool = True
    """Set PhysX's dynamic joint friction (Coulomb while moving) to ``friction`` as well; Isaac
    Sim 5 leaves it at 0 otherwise. False where the friction is modelled in the torque itself."""


@configclass
class PwmDCMotorCfg(DelayedDCMotorCfg):
    class_type: type = PwmDCMotor

    max_duty: float = 0.9
    """|duty| limit of the servo bridge (control.pwm.max_duty)."""

    backemf: float = 1.0
    """Back-EMF compensation of the servo bridge's controller (control.pwm.backemf)."""

    v_max: float = 4.4
    """rad/s, no-load speed at duty 1 (servo.max_velocity): back-EMF damping = stall / v_max."""

    motor_damping_range: tuple[float, float] = (1.0, 1.0)
    """Per-environment scale of the motor's back-EMF damping, drawn at reset."""

    dynamic_friction_from_static: bool = False
    """The Coulomb friction while moving is in the torque (``coulomb``), not in PhysX."""

    coulomb: float = 0.0
    """N*m, joint Coulomb friction while moving (PhysX's dynamic joint friction stays 0)."""

    coulomb_range: tuple[float, float] = (1.0, 1.0)
    """Per joint and episode scale of ``coulomb``."""

    coulomb_v: float = 0.1
    """rad/s, tanh width of the Coulomb friction (smooth sign, keeps the explicit term stable)."""

    dt: float = 0.005
    """s, physics step (the actuator is computed every physics step)."""

    supply_sag_range: tuple[float, float] = (0.0, 0.0)
    """Fractional supply voltage drop at full load (mean |duty| = 1), drawn per episode."""

    supply_sag_tau: float = 0.05
    """s, low-pass of the load that makes the voltage sag."""

    supply_noise_std: float = 0.0
    """Std of the slow supply voltage fluctuation (fraction)."""

    supply_noise_tau: float = 2.0
    """s, time constant of that fluctuation."""

    backlash_range: tuple[float, float] = (0.0, 0.0)
    """rad, total gear backlash per joint, drawn per joint and episode (0: none)."""

    servo_vel_window: float = 0.0
    """s, v33: window of the servo's own velocity estimate seen by the PD (servo_sensing.py). 0 = the PD
    uses the true joint position and velocity (all rounds up to v32)."""

    servo_vel_quant: float = 0.0
    """rad/s, resolution of Present_Velocity (0.077 on the STS3215)."""

    servo_vel_delay_range: tuple[float, float] = (0.0, 0.0)
    """s, extra delay of the velocity reading (bus / read timing), drawn per episode."""

    servo_vel_filter: float = 0.0
    """s, the bridge's low-pass on the velocity (control.pwm.velocity_filter)."""

    servo_pos_delay: int = 0
    """physics steps: the duty is computed from the state of the previous control cycle."""

    joint_strength_range: tuple[float, float] = (1.0, 1.0)
    """Per-joint scale of the stall torque on top of ``strength``, drawn per joint and episode
    (servo-to-servo spread, one worn servo). v29, 2026-11-18."""
