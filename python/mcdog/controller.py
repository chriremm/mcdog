"""Mode state machine of the robot, independent of ROS so it can be unit tested.

    IDLE --stand--> STANDING_UP --(done)--> STAND --walk--> WALK
      ^                                      |  ^             |
      |                                      |  +----stand----+
      +-------- SITTING_DOWN <-----sit-------+-------sit------+
    any --stop--> IDLE (torque off)          WALK --tilt > max--> FALLEN (torque off)
    STAND --emote--> EMOTE --(done)--> STAND (keyframes, then back to the stand pose)
    STAND --pose--> POSE (joints follow pose targets, rate limited) --stand/sit/stop--> ...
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
                 max_tilt: float = math.radians(60), stand_time: float = 1.5, pose_rate: float = 1.5):
        self.cfg = cfg
        self.spec = spec
        self.policy = policy
        self.obs_builder = ObservationBuilder(spec) if spec else None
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

    # ---------------------------------------------------------------- requests
    def request(self, what: str) -> tuple[bool, str]:
        allowed = {
            "stand": (Mode.IDLE, Mode.WALK, Mode.STAND, Mode.EMOTE, Mode.POSE),
            "walk": (Mode.STAND,),
            "sit": (Mode.STAND, Mode.WALK, Mode.STANDING_UP, Mode.EMOTE, Mode.POSE),
            "stop": tuple(Mode),
        }
        if what not in allowed:
            return False, f"unknown request {what!r}"
        if self.mode not in allowed[what]:
            return False, f"cannot {what} while {self.mode.value}"
        if what == "walk" and self.policy is None:
            return False, "no policy loaded"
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
            self.obs_builder.last_action[:] = 0.0
            self.mode = Mode.WALK

        if self.mode == Mode.IDLE or self.mode == Mode.FALLEN:
            return Output(None)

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
        g = projected_gravity(obs.R_world_base)
        if g[2] > -math.cos(self.max_tilt):
            self.mode, self.last_targets = Mode.FALLEN, None
            return Output(None, torque=False)
        x = self.obs_builder.build(obs)
        action = np.asarray(self.policy(x))
        return self._out(self.obs_builder.targets(action))

    def _out(self, targets: dict[str, float], torque: bool | None = None) -> Output:
        self.last_targets = targets
        return Output(targets, torque)
