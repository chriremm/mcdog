"""Closed-loop moves on the odometry: "1 m forward", "0.3 m left", "turn 90 deg", and lists of them.

    runner = GoalRunner(ranges=web_ranges)
    runner.start([Step.move(1.0, 0.0), Step.turn(math.radians(90))], pose, t)
    while runner.active:
        vx, vy, wz = runner.update(pose, t)        # -> /cmd_vel, ~20 Hz

``pose`` is the odometry: {"x", "y", "yaw"} in m / rad (yaw wrapped or not: the runner unwraps it
itself, so 360 deg turns work).

move (dx, dy) in the robot frame at the start of the step: drives towards that point with a
speed profile (accelerate, cruise at ``v_max``, brake with ``accel`` so it can stop at the target,
never below ``v_min`` while not there: the policy only steps in place for very small commands),
keeps the heading of the start (``heading_gain``). Done when the remaining distance along the
direction is below ``pos_tol`` (also when it overshot: no walking back and forth).
turn (angle): the same profile on the heading, the position of the start is held (``hold_gain``).

After every step the command is zero for ``settle`` s. If the robot is then still short of the
target by more than the tolerance, it goes again slowly (at ``v_min`` / ``w_min``, at most
``corrections`` times; never back after an overshoot). Then the result is taken: what the
odometry says the robot did (``estimated``), to compare with a tape measure.
Aborted: no progress for ``stall_time`` s, or longer than the expected time * ``timeout_factor``
+ ``timeout_extra``. The caller aborts on STOP, joystick, mode changes or stale odometry.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from mcdog.odometry import rot2, wrap


@dataclass
class GoalParams:
    v_max: float = 0.15          # m/s cruise speed
    v_min: float = 0.04          # m/s, slowest command while not there
    w_max: float = 0.6           # rad/s
    w_min: float = 0.15          # rad/s
    accel: float = 0.3           # m/s^2, also the braking that sets the approach
    w_accel: float = 1.0         # rad/s^2
    pos_tol: float = 0.02        # m
    yaw_tol: float = math.radians(2.0)
    heading_gain: float = 1.5    # 1/s, keeps the start heading while moving
    hold_gain: float = 1.0       # 1/s, keeps the start position while turning
    hold_max: float = 0.05       # m/s
    lag: float = 0.1             # s the robot keeps going after a zero command (moves): the approach
                                 # and the stop look ahead by measured speed * lag (no overshoot)
    w_lag: float = 0.03          # s, the same for turns (the robot stops turning almost at once)
    corrections: float = 2       # after settling: still short by more than the tolerance -> go again
                                 # slowly, at most this many times
    settle: float = 1.0          # s standing still (zero command) before the result is read
    stall_time: float = 4.0      # s without 1 cm / 2 deg of progress -> abort
    timeout_factor: float = 2.5
    timeout_extra: float = 5.0   # s

    @classmethod
    def from_dict(cls, d: dict | None) -> GoalParams:
        p = cls()
        for k, v in (d or {}).items():
            if k in p.__dataclass_fields__:
                setattr(p, k, float(v))
        return p


@dataclass
class Step:
    kind: str                    # move | turn
    x: float = 0.0               # m, move: in the robot frame at the start of the step
    y: float = 0.0
    angle: float = 0.0           # rad, turn: + = left (counter-clockwise)

    @classmethod
    def move(cls, x: float, y: float = 0.0) -> Step:
        return cls("move", x=float(x), y=float(y))

    @classmethod
    def turn(cls, angle: float) -> Step:
        return cls("turn", angle=float(angle))

    @classmethod
    def parse(cls, d) -> Step:
        """{"move": [x, y]} | {"move": x} | {"turn": deg} | {"kind": .., "x": .., "y": .., "deg": ..}"""
        if not isinstance(d, dict):
            raise ValueError(f"step {d!r}: expected an object")
        if "move" in d:
            m = d["move"]
            x, y = (m, 0.0) if isinstance(m, (int, float)) else (m[0], m[1] if len(m) > 1 else 0.0)
            s = cls.move(float(x), float(y))
        elif "turn" in d:
            s = cls.turn(math.radians(float(d["turn"])))
        elif d.get("kind") == "move":
            s = cls.move(float(d.get("x", 0.0)), float(d.get("y", 0.0)))
        elif d.get("kind") == "turn":
            s = cls.turn(math.radians(float(d.get("deg", 0.0))))
        else:
            raise ValueError(f"step {d!r}: use {{\"move\": [x, y]}} or {{\"turn\": deg}}")
        if not all(math.isfinite(v) for v in (s.x, s.y, s.angle)):
            raise ValueError("step values must be finite")
        if s.kind == "move" and (math.hypot(s.x, s.y) < 0.005 or math.hypot(s.x, s.y) > 10.0):
            raise ValueError("move between 0.005 and 10 m")
        if s.kind == "turn" and not (math.radians(0.5) <= abs(s.angle) <= math.radians(3 * 360)):
            raise ValueError("turn between 0.5 and 1080 deg")
        return s

    @property
    def axis(self) -> str:
        """Which calibration factor this step measures."""
        if self.kind == "turn":
            return "yaw"
        return "forward" if abs(self.x) >= abs(self.y) else "lateral"

    @property
    def target(self) -> float:
        """m (move) or deg (turn), signed for turns."""
        return math.hypot(self.x, self.y) if self.kind == "move" else math.degrees(self.angle)

    def label(self) -> str:
        if self.kind == "turn":
            return f"turn {'left' if self.angle > 0 else 'right'} {abs(math.degrees(self.angle)):.0f}°"
        parts = []
        if abs(self.x) > 1e-6:
            parts.append(f"{abs(self.x):.2f} m {'forward' if self.x > 0 else 'backward'}")
        if abs(self.y) > 1e-6:
            parts.append(f"{abs(self.y):.2f} m {'left' if self.y > 0 else 'right'}")
        return " + ".join(parts)

    def to_dict(self) -> dict:
        return {k: round(v, 5) if isinstance(v, float) else v for k, v in asdict(self).items()}


def clip_vector(v: np.ndarray, ranges: dict) -> np.ndarray:
    """Scale (vx, vy) uniformly into the command ranges, so the direction stays."""
    f = 1.0
    for i, key in enumerate(("lin_vel_x", "lin_vel_y")):
        lo, hi = ranges[key]
        lim = hi if v[i] > 0 else -lo
        if abs(v[i]) > 1e-9 and lim > 0:
            f = min(f, lim / abs(v[i]))
    return v * f


@dataclass
class _Active:
    step: Step
    index: int
    t0: float
    x0: np.ndarray
    yaw0: float
    deadline: float
    phase: str = "run"           # run | settle
    t_settle: float = 0.0
    best: float = math.inf
    t_best: float = 0.0
    speed: float = 0.0
    remaining: float | None = None   # m / rad, for the status
    rem_prev: float | None = None
    v_meas: float = 0.0          # how fast the remaining distance shrinks (odometry), low-pass
    cmd0: np.ndarray = field(default_factory=lambda: np.zeros(2))
    corrections: int = 0         # slow passes after settling


class GoalRunner:
    def __init__(self, params: GoalParams | None = None, ranges: dict | None = None):
        self.p = params or GoalParams()
        self.ranges = ranges or {"lin_vel_x": [-0.3, 0.4], "lin_vel_y": [-0.2, 0.2], "ang_vel_z": [-0.8, 0.8]}
        self.steps: list[Step] = []
        self.cur: _Active | None = None
        self.results: list[dict] = []    # finished steps of the current run
        self.state = "idle"              # idle | running | done | aborted | cancelled
        self.reason = ""
        self.label = ""
        self._yaw_prev: float | None = None
        self._yaw = 0.0
        self._t_last: float | None = None
        self.started = 0.0

    # --------------------------------------------------------------- control
    @property
    def active(self) -> bool:
        return self.state == "running"

    def unwrapped_yaw(self, pose: dict) -> float:
        y = float(pose["yaw"])
        if self._yaw_prev is None:
            self._yaw = y
        else:
            self._yaw += wrap(y - self._yaw_prev)
        self._yaw_prev = y
        return self._yaw

    def start(self, steps: list[Step], pose: dict, t: float, label: str = "", params: GoalParams | None = None):
        if not steps:
            return False, "no steps"
        if params is not None:
            self.p = params
        self.steps = list(steps)
        self.results = []
        self.state, self.reason = "running", ""
        self.label = label or ", ".join(s.label() for s in steps)
        self._yaw_prev = None
        self._t_last = None
        self.started = time.time()
        self._begin(0, pose, t)
        return True, f"go: {self.label}"

    def _begin(self, i: int, pose: dict, t: float) -> None:
        s = self.steps[i]
        yaw = self.unwrapped_yaw(pose)
        if s.kind == "move":
            expected = math.hypot(s.x, s.y) / self.p.v_max
        else:
            expected = abs(s.angle) / self.p.w_max
        cmd = pose.get("cmd") or {}
        self.cur = _Active(s, i, t, np.array([pose["x"], pose["y"]], float), yaw,
                           t + expected * self.p.timeout_factor + self.p.timeout_extra, t_best=t,
                           cmd0=np.array([cmd.get("x", 0.0), cmd.get("y", 0.0)], float))

    def cancel(self, reason: str = "stopped", pose: dict | None = None) -> bool:
        """Stop where it is (the caller sends zero). True if something was running."""
        if self.state != "running":
            return False
        self._finish_step("cancelled", reason, pose)
        self.state, self.reason = "cancelled", reason
        return True

    def abort(self, reason: str, pose: dict | None = None) -> bool:
        if self.state != "running":
            return False
        self._finish_step("aborted", reason, pose)
        self.state, self.reason = "aborted", reason
        return True

    def update(self, pose: dict, t: float) -> tuple[float, float, float]:
        """Velocity command (vx, vy, wz) for this moment; zero when nothing runs."""
        if self.state != "running" or self.cur is None:
            return 0.0, 0.0, 0.0
        dt = 0.05 if self._t_last is None else max(0.0, min(0.2, t - self._t_last))
        self._t_last = t
        a = self.cur
        yaw = self.unwrapped_yaw(pose)
        r = np.array([pose["x"], pose["y"]], float)
        if a.phase == "settle":
            if t - a.t_settle >= self.p.settle:
                short = self._remaining(a, r, yaw)
                tol = self.p.pos_tol if a.step.kind == "move" else self.p.yaw_tol
                if short > tol and a.corrections < int(self.p.corrections) and t < a.deadline:
                    a.corrections += 1          # still short: once more, slowly
                    a.phase, a.speed, a.v_meas, a.rem_prev = "run", 0.0, 0.0, None
                    a.best, a.t_best = math.inf, t
                    return 0.0, 0.0, 0.0
                self._finish_step("done", "", pose)
                if a.index + 1 < len(self.steps):
                    self._begin(a.index + 1, pose, t)
                else:
                    self.state = "done"
            return 0.0, 0.0, 0.0
        if t > a.deadline:
            self.abort(f"timeout after {t - a.t0:.0f} s", pose)
            return 0.0, 0.0, 0.0
        s = a.step
        if s.kind == "move":
            d = np.array([s.x, s.y])
            remaining = self._remaining(a, r, yaw)
            ahead = self._ahead(a, remaining, dt, self.p.lag)
            tol = self.p.pos_tol
            if ahead <= 0.25 * tol:
                return self._settle(t)
            vmax = self.p.v_max if a.corrections == 0 else self.p.v_min
            v = self._profile(a, ahead, vmax, self.p.v_min, self.p.accel, dt)
            target = a.x0 + rot2(a.yaw0) @ d
            e_body = rot2(-yaw) @ (target - r)              # towards the target, body frame
            n = float(np.linalg.norm(e_body))
            vxy = clip_vector(v * e_body / max(n, 1e-9), self.ranges)
            wz = self._clip_w(self.p.heading_gain * (a.yaw0 - yaw), 0.5 * self.p.w_max)
        else:
            sign = 1.0 if s.angle > 0 else -1.0
            remaining = self._remaining(a, r, yaw)
            ahead = self._ahead(a, remaining, dt, self.p.w_lag)
            tol = self.p.yaw_tol
            if ahead <= 0.25 * tol:
                return self._settle(t)
            wmax = self.p.w_max if a.corrections == 0 else self.p.w_min
            w = self._profile(a, ahead, wmax, self.p.w_min, self.p.w_accel, dt)
            wz = self._clip_w(sign * w, self.p.w_max)
            hold = rot2(-yaw) @ (a.x0 - r) * self.p.hold_gain
            n = float(np.linalg.norm(hold))
            if n > self.p.hold_max:
                hold *= self.p.hold_max / n
            vxy = clip_vector(hold, self.ranges)
        progress_unit = 0.01 if s.kind == "move" else math.radians(2.0)
        if remaining < a.best - progress_unit:
            a.best, a.t_best = remaining, t
        elif t - a.t_best > self.p.stall_time:
            self.abort(f"no progress for {self.p.stall_time:.0f} s (stuck, or the odometry does not see the steps)",
                       pose)
            return 0.0, 0.0, 0.0
        return float(vxy[0]), float(vxy[1]), float(wz)

    def _remaining(self, a: _Active, r: np.ndarray, yaw: float) -> float:
        """m (move, along the direction) or rad (turn) still to go; negative after an overshoot."""
        s = a.step
        if s.kind == "move":
            d = np.array([s.x, s.y])
            dist = float(np.linalg.norm(d))
            e0 = rot2(-a.yaw0) @ (r - a.x0)                 # done so far, start frame
            return dist - float(e0 @ (d / dist))
        sign = 1.0 if s.angle > 0 else -1.0
        return sign * (a.yaw0 + s.angle - yaw)

    def _ahead(self, a: _Active, remaining: float, dt: float, lag: float) -> float:
        """Remaining distance once the robot has come to a stop: remaining - speed * lag."""
        if a.rem_prev is not None and dt > 0:
            k = min(1.0, dt / 0.15)
            a.v_meas += k * ((a.rem_prev - remaining) / dt - a.v_meas)
        a.rem_prev = remaining
        a.remaining = remaining
        return remaining - max(0.0, a.v_meas) * lag

    def _profile(self, a: _Active, remaining: float, vmax: float, vmin: float, acc: float, dt: float) -> float:
        v = min(vmax, math.sqrt(2.0 * acc * max(remaining, 0.0)), a.speed + acc * dt)
        a.speed = max(v, vmin)
        return a.speed

    def _clip_w(self, w: float, lim: float) -> float:
        lo, hi = self.ranges["ang_vel_z"]
        return max(lo, -lim, min(hi, lim, w))

    def _settle(self, t: float):
        self.cur.phase, self.cur.t_settle = "settle", t
        return 0.0, 0.0, 0.0

    def _finish_step(self, result: str, reason: str, pose: dict | None) -> None:
        a = self.cur
        if a is None:
            return
        res = {"step": a.step.to_dict(), "label": a.step.label(), "axis": a.step.axis, "index": a.index,
               "target": round(a.step.target, 4), "result": result, "reason": reason,
               "duration": round((self._t_last or a.t0) - a.t0, 2), "corrections": a.corrections}
        if pose is not None:
            res.update(self.measure(a, pose))
        self.results.append(res)
        self.cur = None if result != "done" else a

    def measure(self, a: _Active, pose: dict) -> dict:
        """What the odometry says this step did, in the start frame of the step."""
        yaw = self.unwrapped_yaw(pose)
        r = np.array([pose["x"], pose["y"]], float)
        e = rot2(-a.yaw0) @ (r - a.x0)
        cmd = pose.get("cmd") or {}
        c = rot2(-a.yaw0) @ (np.array([cmd.get("x", 0.0), cmd.get("y", 0.0)], float) - a.cmd0)
        s = a.step
        out = {"dx": round(float(e[0]), 4), "dy": round(float(e[1]), 4),
               "dyaw_deg": round(math.degrees(yaw - a.yaw0), 2)}
        if s.kind == "move":
            u = np.array([s.x, s.y]) / math.hypot(s.x, s.y)
            out["estimated"] = round(float(e @ u), 4)                       # m along the direction
            out["cross"] = round(float(u[0] * e[1] - u[1] * e[0]), 4)       # m to the left of it
            out["cmd_estimated"] = round(float(c @ u), 4)
        else:
            out["estimated"] = out["dyaw_deg"]                              # deg, signed
            out["drift"] = round(float(np.linalg.norm(e)), 4)
        return out

    def status(self) -> dict:
        out = {"state": self.state, "reason": self.reason, "label": self.label, "steps": len(self.steps),
               "results": list(self.results), "started": self.started}
        a = self.cur
        if self.state == "running" and a is not None:
            rem = a.remaining
            if rem is not None and a.step.kind == "turn":
                rem = math.degrees(rem)
            out.update(index=a.index, step=a.step.label(), phase=a.phase, kind=a.step.kind,
                       remaining=None if rem is None else round(rem, 3))
        return out
