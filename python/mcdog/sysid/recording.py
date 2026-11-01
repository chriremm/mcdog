"""Run an excitation on one joint of the real (or virtual) robot and store the data.

CSV format: first line ``# {json metadata}``, then the header
``t,q_cmd,q,dq,tau,voltage,temperature`` (s, rad, rad, rad/s, N*m, V, degC).
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..servo.robot import Robot
from . import signals

COLUMNS = ("t", "q_cmd", "q", "dq", "tau", "voltage", "temperature")
TEMPERATURE_WINDOW = 9  # samples; the servo reports glitches (up to 150 degC at ~30 degC) in bursts of up to 3


def median_filter(x: np.ndarray, n: int = TEMPERATURE_WINDOW) -> np.ndarray:
    """Running median over ``n`` samples (centred, shorter at the ends): removes isolated outliers."""
    x = np.asarray(x, dtype=float)
    h = n // 2
    return np.array([np.median(x[max(0, i - h): i + h + 1]) for i in range(len(x))])


@dataclass
class Recording:
    t: np.ndarray
    q_cmd: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    voltage: np.ndarray
    temperature: np.ndarray
    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = np.column_stack([getattr(self, c) for c in COLUMNS])
        with path.open("w") as fh:
            fh.write("# " + json.dumps(self.meta) + "\n")
            fh.write(",".join(COLUMNS) + "\n")
            np.savetxt(fh, data, delimiter=",", fmt="%.6g")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Recording:
        lines = Path(path).read_text().splitlines()
        meta = {}
        if lines and lines[0].startswith("#"):
            meta = json.loads(lines[0][1:])
            lines = lines[1:]
        header = lines[0].strip().split(",")
        data = np.loadtxt(lines[1:], delimiter=",", ndmin=2)
        cols = {name: data[:, i] for i, name in enumerate(header)}
        n = len(data)
        return cls(*[cols.get(c, np.zeros(n)) for c in COLUMNS], meta=meta)

    @property
    def temperature_filtered(self) -> np.ndarray:
        """Temperature without the single-sample glitches of Present_Temperature."""
        return median_filter(self.temperature)

    @property
    def rate(self) -> float:
        return (len(self.t) - 1) / max(self.t[-1] - self.t[0], 1e-9)


def record(robot: Robot, joint: str, signal: str, duration: float, rate: float = 200.0,
           q0: float | None = None, torque_limit: float = 1.0, settle: float = 1.0,
           **signal_params) -> Recording:
    """Hold ``q0`` (default: current position), play ``signal`` around it, record.

    The command is sent and the state read in the same loop iteration, so the
    measured delay includes the bus round trip, like on the running robot.
    """
    cfg = robot.cfg
    j = cfg.joint(joint)
    t_sig, offset = signals.generate(signal, duration, rate, **signal_params)
    robot.set_torque_limit(torque_limit, [joint])
    robot.set_profile(0, 0, [joint])
    robot.torque(True, [joint])
    if q0 is None:
        q0 = float(robot.read_state([j]).position[0])
    robot.move_to({joint: q0}, duration=settle)
    peak = float(np.abs(offset).max())
    if q0 + offset.min() < j.lower or q0 + offset.max() > j.upper:
        raise ValueError(f"{joint}: q0 {q0:.2f} +- {peak:.2f} rad leaves the joint limits "
                         f"[{j.lower:.2f}, {j.upper:.2f}]")

    rows = []
    temps: deque[float] = deque(maxlen=TEMPERATURE_WINDOW)
    stopped = None
    t0 = time.monotonic()
    for ts, off in zip(t_sig, offset):
        while time.monotonic() - t0 < ts:  # keep the sample grid
            time.sleep(0.0002)
        q_cmd = q0 + off
        robot.command({joint: q_cmd})
        s = robot.read_state([j])
        rows.append((time.monotonic() - t0, q_cmd, s.position[0], s.velocity[0], s.effort[0],
                     s.voltage[0], s.temperature[0]))
        temps.append(s.temperature[0])
        # median, so one glitched reading does not abort the recording
        if len(temps) == temps.maxlen and np.median(temps) >= cfg.safety["max_temperature"]:
            stopped = f"temperature {np.median(temps):.0f} C at t = {rows[-1][0]:.2f} s"
            break
    robot.move_to({joint: q0}, duration=0.5)
    robot.torque(False, [joint])
    a = np.array(rows)
    meta = {"joint": joint, "id": j.id, "signal": signal, "duration": duration, "rate": rate, "q0": q0,
            "torque_limit": torque_limit, "params": signal_params, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if stopped:
        meta["stopped"] = stopped
    return Recording(*a.T, meta=meta)
