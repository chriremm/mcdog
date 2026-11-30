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
from ..odometry import Calibration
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

    # odometry (Go tab), optional
    def odometry(self) -> dict | None:
        """Estimated pose (mcdog.odometry.LegOdometry.state()): {"x", "y" m, "yaw" rad (unwrapped),
        "active", "source", "calibration": {"forward", "lateral", "yaw"}, "cmd": {...}, ...,
        "age": s since the last update}. None without odometry."""
        return None

    def reset_odometry(self) -> tuple[bool, str]:
        return False, "no odometry on this backend"

    def set_odometry_calibration(self, factors: dict[str, float]) -> tuple[bool, str]:
        return False, "no odometry on this backend"

    def close(self) -> None:  # noqa: B027 - optional hook, not abstract
        """Release resources (optional)."""


class DummyBackend(Backend):
    """Runs the real mode state machine against a perfect, simulated robot: the joints
    follow the targets instantly. For developing the web app without hardware.

    Walk is pretended (there is no policy): from Stand the body follows the velocity command with
    a lag of ``walk_lag`` s (``turn_lag`` for the turn rate; measured on mcdog 2026-11-26: it stops
    turning almost at once), the odometry reports that motion (times the calibration factors)."""

    def __init__(self, cfg: RobotConfig, rate: float = 50.0, walk_lag: float = 0.1, turn_lag: float = 0.03):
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
        self._walking = False
        self.walk_lag = walk_lag
        self.turn_lag = turn_lag
        self._v = np.zeros(3)
        self._odo = {"x": 0.0, "y": 0.0, "yaw": 0.0, "cmd_x": 0.0, "cmd_y": 0.0, "distance": 0.0}
        self._cal = Calibration()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self._stop.is_set():
            with self.lock:
                obs = RobotObservation(np.zeros(3), np.eye(3), dict(self.q), dict.fromkeys(self.q, 0.0), self.cmd)
                out = self.ctrl.step(time.monotonic() - self.t0, obs)
                if out.targets:
                    self.q.update(out.targets)
                if self._walking and self.ctrl.mode.value != "stand":
                    self._walking = False
                self._simulate_walk(self.dt)
            time.sleep(self.dt)

    def _simulate_walk(self, dt):
        cmd = self.cmd if self._walking else np.zeros(3)
        k = np.array([min(1.0, dt / self.walk_lag)] * 2 + [min(1.0, dt / self.turn_lag)])
        self._v += k * (cmd - self._v)
        if not self._walking:
            self._v[:] = 0.0
            return
        o, c = self._odo, self._cal
        d = np.array([self._v[0] * c.forward, self._v[1] * c.lateral]) * dt
        cy, sy = math.cos(o["yaw"]), math.sin(o["yaw"])
        o["x"] += cy * d[0] - sy * d[1]
        o["y"] += sy * d[0] + cy * d[1]
        o["cmd_x"] += (cy * cmd[0] - sy * cmd[1]) * dt
        o["cmd_y"] += (sy * cmd[0] + cy * cmd[1]) * dt
        o["distance"] += float(np.hypot(*d))
        o["yaw"] += self._v[2] * c.yaw * dt

    def set_velocity(self, vx, vy, wz):
        with self.lock:
            self.cmd = np.array([vx, vy, wz])

    def request(self, mode):
        with self.lock:
            if self._estop and mode != "stop":
                return False, "E-STOP active - release it first"
            if mode == "walk":  # no policy in the dummy: walking is pretended from Stand
                if self.ctrl.mode.value != "stand":
                    return False, f"cannot walk while {self.ctrl.mode.value}"
                self._walking = True
                return True, "walk (dummy: simulated, no legs move)"
            self._walking = False
            return self.ctrl.request(mode)

    def estop(self, on):
        with self.lock:
            if on:
                self._estop = True
                self._walking = False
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
            self._walking = False
            return self.ctrl.request_pose(targets)

    def joint_temperatures(self):
        return dict.fromkeys(self.q, 31.0)

    def play_emote(self, emote):
        poses = emote.poses(self.cfg)
        with self.lock:
            if self._estop:
                return False, "E-STOP active - release it first"
            self._walking = False
            return self.ctrl.request_emote(emote.name, poses, [f.duration for f in emote.keyframes],
                                           [f.hold for f in emote.keyframes])

    def status(self):
        with self.lock:
            mode = self.ctrl.mode.value
            if self.ctrl.emote_name:
                mode = f"emote:{self.ctrl.emote_name}"
            elif self._walking:
                mode = "walk"
            return {"mode": mode, "voltage": 12.1, "max_temperature": 31.0, "backend": "dummy",
                    "command": [round(float(c), 3) for c in self.cmd]}

    def joint_positions(self):
        with self.lock:
            return dict(self.q)

    def odometry(self):
        with self.lock:
            o = self._odo
            v = self._v
            return {"x": round(o["x"], 4), "y": round(o["y"], 4), "yaw": round(o["yaw"], 5),
                    "distance": round(o["distance"], 3), "vx": round(float(v[0]), 3), "vy": round(float(v[1]), 3),
                    "wz": round(float(v[2]), 3), "cmd": {"x": round(o["cmd_x"], 4), "y": round(o["cmd_y"], 4)},
                    "active": self._walking, "imu": True, "stance": ["LF", "RH"] if self._walking else [],
                    "clearance": 0.0, "source": "dummy", "yaw_source": "dummy",
                    "calibration": self._cal.to_dict(), "age": 0.0}

    def reset_odometry(self):
        with self.lock:
            self._odo = dict.fromkeys(self._odo, 0.0)
        return True, "odometry reset: the robot is at x 0, y 0, heading 0"

    def set_odometry_calibration(self, factors):
        try:
            with self.lock:
                self._cal = self._cal.updated(factors)
        except ValueError as e:
            return False, str(e)
        return True, "calibration " + ", ".join(f"{k} {v:g}" for k, v in self._cal.to_dict().items())

    def close(self):
        self._stop.set()


def deg(d: dict[str, float]) -> dict[str, float]:
    return {k: round(math.degrees(v), 1) for k, v in d.items()}
