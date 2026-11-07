"""Mode state machine of the robot, independent of ROS so it can be unit tested.

    IDLE --stand--> STANDING_UP --(done)--> STAND --walk--> WALK
      ^                                      |  ^             |
      |                                      |  +----stand----+
      +-------- SITTING_DOWN <-----sit-------+-------sit------+
    any --stop--> IDLE (torque off)          WALK --tilt > max--> FALLEN (torque off)
    STAND --emote--> EMOTE --(done)--> STAND (keyframes, then back to the stand pose)
    STAND --pose--> POSE (joints follow pose targets, rate limited) --stand/sit/stop--> ...

  with a recovery policy (getting up, trained in Isaac Lab as Mcdog-Recovery-v0):
    WALK --tilt > max--> RECOVER (torque stays on) instead of FALLEN
    IDLE --stand, robot tilted--> RECOVER (instead of the scripted stand-up ramp)
    IDLE / FALLEN --recover--> RECOVER
    RECOVER --upright + near the stand pose for recover_hold s--> STANDING_UP (short ramp) --> STAND
    RECOVER --not up after recover_timeout s--> FALLEN (torque off; e.g. lying on its back)

  with a fallback walking policy (e.g. one trained without IMU inputs):
    set_fallback(True) swaps the walking policy in any mode, WALK keeps walking (the last
    action carries over); set_fallback(False) swaps back. policy_node does it on IMU loss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .config import RobotConfig
from .policy import DeploySpec, ObservationBuilder, RobotObservation, projected_gravity


class Mode(str, Enum):
    IDLE = "idle"
    STANDING_UP = "standing_up"
    STAND = "stand"
    WALK = "walk"
    SITTING_DOWN = "sitting_down"
    FALLEN = "fallen"
    EMOTE = "emote"
    POSE = "pose"
    RECOVER = "recover"


@dataclass
class Output:
    targets: dict[str, float] | None  # None = send nothing
    torque: bool | None = None        # request a torque change from the driver


class _Ramp:
    """Cosine interpolation through a list of poses."""

    def __init__(self, start: dict[str, float], waypoints: list[dict[str, float]], durations: list[float], t0: float):
        self.points = [start, *waypoints]
        self.durations = durations
        self.t0 = t0

    def __call__(self, t: float) -> tuple[dict[str, float], bool]:
        dt = t - self.t0
        for k, d in enumerate(self.durations):
            if dt < d:
                s = 0.5 - 0.5 * math.cos(math.pi * dt / d)
                a, b = self.points[k], self.points[k + 1]
                return {n: a[n] + s * (b[n] - a[n]) for n in b}, False
            dt -= d
        return dict(self.points[-1]), True


class Controller:
    def __init__(self, cfg: RobotConfig, spec: DeploySpec | None = None, policy=None,
                 max_tilt: float = math.radians(60), stand_time: float = 1.5, pose_rate: float = 1.5,
                 recovery_spec: DeploySpec | None = None, recovery_policy=None,
                 recover_timeout: float = 8.0, recover_hold: float = 0.5,
                 upright_tilt: float = math.radians(20), recover_pose_tol: float = 1.2,
                 fallback_spec: DeploySpec | None = None, fallback_policy=None):
        self.cfg = cfg
        self.spec = spec
        self.policy = policy
        self.obs_builder = ObservationBuilder(spec) if spec else None
        self._primary = (spec, policy, self.obs_builder)
        self._fallback = ((fallback_spec, fallback_policy, ObservationBuilder(fallback_spec))
                          if fallback_policy is not None and fallback_spec is not None else None)
        self.using_fallback = False
        self.recovery_spec = recovery_spec
        self.recovery_policy = recovery_policy
        self.recovery_obs = ObservationBuilder(recovery_spec) if recovery_spec else None
        self.recover_timeout = recover_timeout
        self.recover_hold = recover_hold          # s upright and near the stand pose before handing over
        self.upright_tilt = upright_tilt          # rad, counts as upright below this tilt
        self.recover_pose_tol = recover_pose_tol  # rad, sum |q - q_stand| that counts as "standing"
        self._recover_t0: float | None = None
        self._recover_ok_since: float | None = None
        self.max_tilt = max_tilt
        self.stand_time = stand_time
        self.mode = Mode.IDLE
        self.ramp: _Ramp | None = None
        self._pending: str | None = None
        self._pending_emote: tuple[str, list[dict[str, float]], list[float]] | None = None
        self.emote_name: str | None = None
        self.pose_rate = pose_rate  # rad/s, how fast the joints follow pose targets
        self._pose_target: dict[str, float] | None = None
        self._pose_q: dict[str, float] | None = None
        self._last_t: float | None = None
        self.last_targets: dict[str, float] | None = None

    # ---------------------------------------------------------------- fallback
    @property
    def has_fallback(self) -> bool:
        return self._fallback is not None

    def set_fallback(self, on: bool) -> bool:
        """Walk with the fallback policy (on) or the main one (off). Works in every mode, also
        mid-stride: the last action carries over so the targets do not jump. True if it changed."""
        if on == self.using_fallback or (on and self._fallback is None) or (not on and self._primary[1] is None):
            return False
        old = self.obs_builder
        self.spec, self.policy, self.obs_builder = self._fallback if on else self._primary
        if old is not None:
            self.obs_builder.last_action = np.array(old.last_action, dtype=np.float32)
            self.obs_builder.filtered = np.array(old.filtered, dtype=np.float32)
        self.using_fallback = on
        return True

    def set_policy(self, spec: DeploySpec | None, policy) -> tuple[bool, str]:
        """Replace the main walking policy (test settings in the web app). Idle only: a new
        policy mid-stride would start from a different action history."""
        if self.mode != Mode.IDLE:
            return False, f"switch the policy only while idle (mode {self.mode.value})"
        if spec is not None and self._fallback is not None and self._fallback[0].joint_names != spec.joint_names:
            return False, "the new policy and the fallback policy have different joint orders"
        self._primary = (spec, policy, ObservationBuilder(spec) if spec else None)
        if not self.using_fallback:
            self.spec, self.policy, self.obs_builder = self._primary
        return True, "policy loaded"

    # ---------------------------------------------------------------- requests
    def request(self, what: str) -> tuple[bool, str]:
        allowed = {
            "stand": (Mode.IDLE, Mode.WALK, Mode.STAND, Mode.EMOTE, Mode.POSE),
            "walk": (Mode.STAND,),
            "sit": (Mode.STAND, Mode.WALK, Mode.STANDING_UP, Mode.EMOTE, Mode.POSE),
            "recover": (Mode.IDLE, Mode.FALLEN),
            "stop": tuple(Mode),
        }
        if what not in allowed:
            return False, f"unknown request {what!r}"
        if self.mode not in allowed[what]:
            return False, f"cannot {what} while {self.mode.value}"
        if what == "walk" and self.policy is None:
            return False, "no policy loaded"
        if what == "recover" and self.recovery_policy is None:
            return False, "no recovery policy loaded"
        self._pending = what
        return True, f"{what} requested"

    def request_pose(self, targets: dict[str, float]) -> tuple[bool, str]:
        """Let the joints follow ``targets`` (rad, any subset; clamped to the limits) from the
        stand pose; missing joints keep their current target. ``stand`` ends it."""
        if self.mode not in (Mode.STAND, Mode.POSE):
            return False, f"posing only from the stand pose (now {self.mode.value})"
        base = dict(self._pose_target or self.last_targets or self.cfg.pose("stand"))
        for name, q in targets.items():
            try:
                j = self.cfg.joint(name)
            except KeyError:
                return False, f"unknown joint {name!r}"
            base[name] = min(max(float(q), j.lower), j.upper)
        self._pose_target = base
        return True, "pose"

    def request_emote(self, name: str, poses: list[dict[str, float]], durations: list[float],
                      holds: list[float] | None = None, return_time: float = 0.8) -> tuple[bool, str]:
        """Play keyframe poses (full joint dicts, rad) from the stand pose, then return to it."""
        if self.mode != Mode.STAND:
            return False, f"emotes only from the stand pose (now {self.mode.value})"
        if not poses or len(poses) != len(durations):
            return False, "emote needs keyframes with a duration each"
        points, times = [], []
        for k, (pose, d) in enumerate(zip(poses, durations)):
            points.append(pose)
            times.append(max(0.05, float(d)))
            hold = (holds or [0.0] * len(poses))[k]
            if hold > 0:
                points.append(pose)
                times.append(float(hold))
        points.append(self.cfg.pose("stand"))
        times.append(return_time)
        self._pending_emote = (name, points, times)
        return True, f"emote {name} requested"

    # -------------------------------------------------------------------- step
    def step(self, t: float, obs: RobotObservation) -> Output:
        req, self._pending = self._pending, None
        current = dict(obs.joint_pos)
        stand, crouch = self.cfg.pose("stand"), self.cfg.pose("crouch")

        emote, self._pending_emote = self._pending_emote, None
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if req == "stop":
            self.mode, self.ramp, self.last_targets, self.emote_name = Mode.IDLE, None, None, None
            self._pose_target = self._pose_q = None
            self._recover_t0 = self._recover_ok_since = None
            return Output(None, torque=False)
        if req in ("stand", "sit"):
            self._pose_target = self._pose_q = None

        if self._pose_target is not None and self.mode in (Mode.STAND, Mode.POSE):
            if self.mode == Mode.STAND:
                self.mode, self._pose_q = Mode.POSE, dict(self.last_targets or stand)
            step_max = self.pose_rate * dt
            self._pose_q = {n: q + max(-step_max, min(step_max, self._pose_target[n] - q))
                            for n, q in self._pose_q.items()}
            return self._out(dict(self._pose_q))

        if emote is not None and self.mode == Mode.STAND:
            self.emote_name, points, times = emote
            self.ramp = _Ramp(self.last_targets or stand, points, times, t)
            self.mode = Mode.EMOTE

        if req == "recover" or (req == "stand" and self.mode == Mode.IDLE and self.recovery_policy is not None
                                and self._tilt(obs) > self.upright_tilt):
            return self._start_recover(t, obs)

        if req == "stand":
            start = self.last_targets or current
            if self.mode == Mode.IDLE:
                self.ramp = _Ramp(current, [crouch, stand], [self.stand_time, self.stand_time], t)
                self.mode = Mode.STANDING_UP
                torque = True
            else:
                self.ramp = _Ramp(start, [stand], [0.5], t)
                self.mode = Mode.STANDING_UP
                torque = None
            targets, _ = self.ramp(t)
            return self._out(targets, torque)

        if req == "sit":
            self.ramp = _Ramp(self.last_targets or current, [crouch], [self.stand_time], t)
            self.mode = Mode.SITTING_DOWN

        if req == "walk":
            self.obs_builder.reset()
            self.mode = Mode.WALK

        if self.mode == Mode.IDLE or self.mode == Mode.FALLEN:
            return Output(None)

        if self.mode == Mode.RECOVER:
            return self._step_recover(t, obs)

        if self.mode in (Mode.STANDING_UP, Mode.SITTING_DOWN, Mode.EMOTE):
            targets, done = self.ramp(t)
            if done:
                if self.mode in (Mode.STANDING_UP, Mode.EMOTE):
                    self.mode, self.emote_name = Mode.STAND, None
                else:
                    self.mode, self.ramp, self.last_targets = Mode.IDLE, None, None
                    return Output(None, torque=False)
            return self._out(targets)

        if self.mode == Mode.STAND:
            return self._out(stand)

        # WALK
        if self._tilt(obs) > self.max_tilt:
            if self.recovery_policy is not None:
                return self._start_recover(t, obs)
            self.mode, self.last_targets = Mode.FALLEN, None
            return Output(None, torque=False)
        x = self.obs_builder.build(obs)
        action = np.asarray(self.policy(x))
        return self._out(self.obs_builder.targets(action))

    # ---------------------------------------------------------------- recovery
    @staticmethod
    def _tilt(obs: RobotObservation) -> float:
        """Angle between the base z axis and straight up (rad): 0 upright, pi on the back."""
        g = projected_gravity(obs.R_world_base)
        return math.acos(max(-1.0, min(1.0, -float(g[2]))))

    def _start_recover(self, t: float, obs: RobotObservation) -> Output:
        torque = True if self.mode in (Mode.IDLE, Mode.FALLEN) else None
        self.mode, self.ramp, self._pose_target = Mode.RECOVER, None, None
        self._recover_t0, self._recover_ok_since = t, None
        self.recovery_obs.last_action[:] = 0.0
        out = self._step_recover(t, obs)
        return Output(out.targets, torque if out.torque is None else out.torque)

    def _step_recover(self, t: float, obs: RobotObservation) -> Output:
        stand = self.cfg.pose("stand")
        dev = sum(abs(obs.joint_pos[n] - stand[n]) for n in stand)
        if self._tilt(obs) < self.upright_tilt and dev < self.recover_pose_tol:
            self._recover_ok_since = t if self._recover_ok_since is None else self._recover_ok_since
            if t - self._recover_ok_since >= self.recover_hold:  # up: short ramp into the exact stand pose
                self.ramp = _Ramp(self.last_targets or dict(obs.joint_pos), [stand], [0.5], t)
                self.mode = Mode.STANDING_UP
                return self._out(self.ramp(t)[0])
        else:
            self._recover_ok_since = None
        if t - self._recover_t0 > self.recover_timeout:  # e.g. on its back: give up, spare the servos
            self.mode, self.last_targets = Mode.FALLEN, None
            return Output(None, torque=False)
        x = self.recovery_obs.build(obs)
        action = np.asarray(self.recovery_policy(x))
        return self._out(self.recovery_obs.targets(action))

    def _out(self, targets: dict[str, float], torque: bool | None = None) -> Output:
        self.last_targets = targets
        return Output(targets, torque)
