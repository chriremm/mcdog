"""What the web server talks to: the robot (ROS 2, see ros2/mcdog_web) or a dummy.

A backend only needs these few calls; everything else (protocol, deadman,
emote storage) lives in the server.
"""
from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

from ..config import RobotConfig
from ..controller import Controller
from ..emotes import Emote
from ..policy import RobotObservation
from .testing import gain_defaults


class Backend(ABC):
    @abstractmethod
    def set_velocity(self, vx: float, vy: float, wz: float) -> None:
        """Velocity command in m/s, m/s, rad/s (already clipped to the ranges)."""

    @abstractmethod
    def request(self, mode: str) -> tuple[bool, str]:
        """stand | walk | sit | recover | stop"""

    @abstractmethod
    def play_emote(self, emote: Emote) -> tuple[bool, str]:
        ...

    @abstractmethod
    def status(self) -> dict:
        """mode, battery voltage, max temperature, ... (JSON-serialisable)"""

    @abstractmethod
    def joint_positions(self) -> dict[str, float]:
        """Current joint angles in rad (for recording emote keyframes)."""

    def set_pose(self, targets: dict[str, float]) -> tuple[bool, str]:
        """Pose mode: joints follow ``targets`` (rad) from the stand pose (optional)."""
        return False, "posing is not supported by this backend"

    def joint_temperatures(self) -> dict[str, float]:
        """Servo temperature per joint in degC (optional, for the telemetry view)."""
        return {}

    def estop(self, on: bool) -> tuple[bool, str]:
        """Latched emergency stop (on) / release (off): torque off at the servo driver, every
        other request refused until released. Without one, falls back to a plain stop."""
        return self.request("stop") if on else (True, "no E-STOP on this backend")

    def estop_active(self) -> bool:
        return False

    def power_off(self) -> tuple[bool, str]:
        """Torque off, then shut the robot computer down (optional)."""
        return False, "power off is not supported by this backend"

    # test settings (web app Tests tab): main walking policy and PWM joint gains, all optional
    def deploy(self) -> str | None:
        """deploy.yaml of the walking policy in use ("" = none, None = unknown)."""
        return None

    def set_deploy(self, path: str) -> tuple[bool, str]:
        """Load another walking policy (only while idle)."""
        return False, "switching the policy is not supported by this backend"

    def gains(self) -> dict[str, float] | None:
        """PWM joint gains in use: {"kp": .., "kd": .., "backemf": ..}."""
        return None

    def set_gains(self, gains: dict[str, float]) -> tuple[bool, str]:
        """Set some of kp, kd, backemf at runtime (the servo driver checks the limits)."""
        return False, "setting gains is not supported by this backend"

    def imu(self) -> dict | None:
        """Base orientation from the IMU (optional, for the telemetry and 3D view):
        {"rpy": [roll, pitch, yaw] rad, "gyro": [x, y, z] rad/s, "gravity": [x, y, z], "age": s}."""
        return None

    def close(self) -> None:  # noqa: B027 - optional hook, not abstract
        """Release resources (optional)."""


class DummyBackend(Backend):
    """Runs the real mode state machine against a perfect, simulated robot: the joints
    follow the targets instantly. For developing the web app without hardware."""

    def __init__(self, cfg: RobotConfig, rate: float = 50.0):
        self.cfg = cfg
        self.ctrl = Controller(cfg, spec=None, policy=None)
        self.q = dict(cfg.pose("crouch"))
        self.cmd = np.zeros(3)
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self._stop = threading.Event()
        self.dt = 1.0 / rate
        self._estop = False
        self._deploy = ""
        self._gains = gain_defaults(cfg.raw)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self._stop.is_set():
            with self.lock:
                obs = RobotObservation(np.zeros(3), np.eye(3), dict(self.q), dict.fromkeys(self.q, 0.0), self.cmd)
                out = self.ctrl.step(time.monotonic() - self.t0, obs)
                if out.targets:
                    self.q.update(out.targets)
            time.sleep(self.dt)

    def set_velocity(self, vx, vy, wz):
        with self.lock:
            self.cmd = np.array([vx, vy, wz])

    def request(self, mode):
        with self.lock:
            if self._estop and mode != "stop":
                return False, "E-STOP active - release it first"
            if mode == "walk":  # no policy in the dummy: pretend walking is standing with a command
                return False, "dummy backend has no policy (walk not available)"
            return self.ctrl.request(mode)

    def estop(self, on):
        with self.lock:
            if on:
                self._estop = True
                self.ctrl.request("stop")
                return True, "E-STOP: torque off"
            was, self._estop = self._estop, False
            return True, "E-STOP released, torque stays off - Stand to continue" if was else "no E-STOP active"

    def estop_active(self):
        return self._estop

    def deploy(self):
        return self._deploy

    def set_deploy(self, path):
        with self.lock:
            if self.ctrl.mode.value != "idle":
                return False, f"switch the policy only while idle (mode {self.ctrl.mode.value})"
        self._deploy = path
        return True, f"policy {path} (dummy: not loaded)"

    def gains(self):
        return dict(self._gains)

    def set_gains(self, gains):
        for k, v in gains.items():   # the same limits as servo_bridge
            lo, hi = {"kp": (0.5, 12.0), "kd": (0.0, 2.5), "backemf": (0.0, 1.0)}[k]
            if not lo <= v <= hi:
                return False, f"pwm_{k} {v} outside [{lo}, {hi}]"
        self._gains.update(gains)
        return True, "gains set"

    def set_pose(self, targets):
        with self.lock:
            if self._estop:
                return False, "E-STOP active - release it first"
            return self.ctrl.request_pose(targets)

    def joint_temperatures(self):
        return dict.fromkeys(self.q, 31.0)

    def play_emote(self, emote):
        poses = emote.poses(self.cfg)
        with self.lock:
            if self._estop:
                return False, "E-STOP active - release it first"
            return self.ctrl.request_emote(emote.name, poses, [f.duration for f in emote.keyframes],
                                           [f.hold for f in emote.keyframes])

    def status(self):
        with self.lock:
            mode = self.ctrl.mode.value
            if self.ctrl.emote_name:
                mode = f"emote:{self.ctrl.emote_name}"
            return {"mode": mode, "voltage": 12.1, "max_temperature": 31.0, "backend": "dummy",
                    "command": [round(float(c), 3) for c in self.cmd]}

    def joint_positions(self):
        with self.lock:
            return dict(self.q)

    def close(self):
        self._stop.set()


def deg(d: dict[str, float]) -> dict[str, float]:
    return {k: round(math.degrees(v), 1) for k, v in d.items()}
