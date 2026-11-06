"""Run an Isaac Lab policy on the real robot.

``sim/isaaclab/scripts/play.py --export`` writes ``policy.onnx`` and
``deploy.yaml`` next to each other. ``deploy.yaml`` describes the observation
vector term by term, the joint order of the policy, the default pose and the
action scale, so the robot side never has to guess. Only the observation
terms listed in :data:`SUPPORTED_TERMS` can be produced from the sensors on
the robot (IMU + joint encoders + velocity command).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

SUPPORTED_TERMS = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions")


# ----------------------------------------------------------------------------- math
def quat_to_matrix(q_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(q_wxyz, dtype=float) / np.linalg.norm(q_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rpy_to_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def projected_gravity(R_world_base: np.ndarray) -> np.ndarray:
    """Gravity direction (unit vector) expressed in the base frame, like Isaac Lab."""
    return R_world_base.T @ np.array([0.0, 0.0, -1.0])


# ----------------------------------------------------------------------------- spec
@dataclass
class ObsTerm:
    name: str
    dim: int
    scale: float = 1.0
    clip: tuple[float, float] | None = None


@dataclass
class DeploySpec:
    joint_names: list[str]          # policy joint order (Isaac Lab articulation order)
    default_joint_pos: np.ndarray   # rad, same order
    action_scale: float
    obs_terms: list[ObsTerm]
    control_dt: float
    action_clip: float | None = None
    action_filter: float = 0.0      # low-pass on the joint targets: weight of the previous target
    stiffness: float | None = None
    damping: float | None = None

    @classmethod
    def load(cls, path: str | Path) -> DeploySpec:
        d = yaml.safe_load(Path(path).read_text())
        terms = [ObsTerm(t["name"], int(t["dim"]), float(t.get("scale") or 1.0),
                         tuple(t["clip"]) if t.get("clip") else None) for t in d["observations"]]
        for t in terms:
            if t.name not in SUPPORTED_TERMS:
                raise ValueError(f"observation term {t.name!r} cannot be computed on the robot "
                                 f"(supported: {SUPPORTED_TERMS})")
        return cls(
            joint_names=list(d["joint_names"]),
            default_joint_pos=np.array(d["default_joint_pos"], dtype=np.float32),
            action_scale=float(d["action_scale"]),
            obs_terms=terms,
            control_dt=float(d["control_dt"]),
            action_clip=d.get("action_clip"),
            action_filter=float(d.get("action_filter") or 0.0),
            stiffness=d.get("stiffness"),
            damping=d.get("damping"),
        )

    @property
    def uses_imu(self) -> bool:
        return any(t.name in ("base_ang_vel", "projected_gravity") for t in self.obs_terms)

    @property
    def obs_dim(self) -> int:
        return sum(t.dim for t in self.obs_terms)


@dataclass
class RobotObservation:
    """Sensor snapshot, already in the base frame where it matters."""

    ang_vel_base: np.ndarray        # rad/s (3)
    R_world_base: np.ndarray        # 3x3 orientation of base_link
    joint_pos: dict[str, float]     # rad, URDF convention
    joint_vel: dict[str, float]     # rad/s
    command: np.ndarray             # vx, vy, wz (3)


class ObservationBuilder:
    def __init__(self, spec: DeploySpec):
        self.spec = spec
        self.last_action = np.zeros(len(spec.joint_names), dtype=np.float32)
        self.filtered = np.array(spec.default_joint_pos, dtype=np.float32)

    def reset(self) -> None:
        """Start of a walk: no previous action, filter state at the default pose (as in training)."""
        self.last_action = np.zeros(len(self.spec.joint_names), dtype=np.float32)
        self.filtered = np.array(self.spec.default_joint_pos, dtype=np.float32)

    def build(self, o: RobotObservation) -> np.ndarray:
        s = self.spec
        parts = []
        for t in s.obs_terms:
            if t.name == "base_ang_vel":
                v = o.ang_vel_base
            elif t.name == "projected_gravity":
                v = projected_gravity(o.R_world_base)
            elif t.name == "velocity_commands":
                v = o.command
            elif t.name == "joint_pos":
                v = np.array([o.joint_pos[n] for n in s.joint_names]) - s.default_joint_pos
            elif t.name == "joint_vel":
                v = np.array([o.joint_vel[n] for n in s.joint_names])
            else:  # actions
                v = self.last_action
            v = np.asarray(v, dtype=np.float32) * t.scale
            if t.clip:
                v = np.clip(v, *t.clip)
            if v.shape != (t.dim,):
                raise ValueError(f"term {t.name}: shape {v.shape}, expected ({t.dim},)")
            parts.append(v)
        return np.concatenate(parts).astype(np.float32)

    def targets(self, action: np.ndarray) -> dict[str, float]:
        """Policy output -> joint position targets (rad) and remember the action."""
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if self.spec.action_clip:
            a = np.clip(a, -self.spec.action_clip, self.spec.action_clip)
        self.last_action = a
        q = self.spec.default_joint_pos + self.spec.action_scale * a
        if self.spec.action_filter > 0.0:  # same low-pass as in training (actions.CalibratedJointPositionAction)
            alpha = self.spec.action_filter
            self.filtered = (alpha * self.filtered + (1.0 - alpha) * q).astype(np.float32)
            q = self.filtered
        return dict(zip(self.spec.joint_names, q.tolist()))


class OnnxPolicy:
    def __init__(self, path: str | Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: obs.reshape(1, -1).astype(np.float32)})
        return out[0].reshape(-1)
