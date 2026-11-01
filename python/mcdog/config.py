"""Load ``config/robot.yaml``, the per-robot calibration and URDF joint limits."""
from __future__ import annotations

import datetime as _dt
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import yaml

JOINT_TYPES = ("HAA", "HFE", "KFE")
LEGS = ("LF", "RF", "LH", "RH")


def repo_root() -> Path:
    """Repository root: $MCDOG_ROOT, else the checkout this package lives in."""
    env = os.environ.get("MCDOG_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "robot.yaml").is_file():
            return parent
    return Path.cwd()


def default_config_path() -> Path:
    return Path(os.environ.get("MCDOG_CONFIG", repo_root() / "config" / "robot.yaml"))


def default_calibration_path() -> Path:
    return Path(os.environ.get("MCDOG_CALIBRATION", repo_root() / "config" / "calibration.yaml"))


@dataclass
class JointConfig:
    name: str
    id: int
    sign: int
    lower: float = -3.14
    upper: float = 3.14
    homing_offset: int = 0
    zero_tick: int = 2048
    calibrated: bool = False

    @property
    def leg(self) -> str:
        return self.name.split("_")[0]

    @property
    def kind(self) -> str:
        return self.name.split("_")[1]


@dataclass
class RobotConfig:
    raw: dict
    path: Path
    joints: list[JointConfig]
    calibration_path: Path | None = None
    urdf_path: Path | None = None
    poses: dict[str, dict[str, float]] = field(default_factory=dict)

    # convenience accessors ----------------------------------------------------
    @property
    def bus(self) -> dict:
        return self.raw["bus"]

    @property
    def servo(self) -> dict:
        return self.raw["servo"]

    @property
    def safety(self) -> dict:
        return self.raw["safety"]

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def ids(self) -> list[int]:
        return [j.id for j in self.joints]

    def joint(self, name_or_id: str | int) -> JointConfig:
        for j in self.joints:
            if j.name == name_or_id or j.id == name_or_id:
                return j
        raise KeyError(f"no joint {name_or_id!r} in {self.path}")

    def pose(self, name: str) -> dict[str, float]:
        try:
            return self.poses[name]
        except KeyError:
            raise KeyError(f"unknown pose {name!r}, known: {sorted(self.poses)}") from None

    @property
    def is_calibrated(self) -> bool:
        return all(j.calibrated for j in self.joints)

    def restrict(self, ids) -> None:
        """Keep only the joints whose servo ids are in ``ids`` (e.g. one assembled leg)."""
        ids = set(ids)
        self.joints = [j for j in self.joints if j.id in ids]
        names = set(self.joint_names)
        self.poses = {k: {n: v for n, v in p.items() if n in names} for k, p in self.poses.items()}


def expand_pose(spec: dict, joint_names: list[str]) -> dict[str, float]:
    """``{HAA: 0, HFE: 0.7, LF_KFE: -1.3}`` -> one value per joint (full names win)."""
    out = {}
    for name in joint_names:
        kind = name.split("_")[1]
        if name in spec:
            out[name] = float(spec[name])
        elif kind in spec:
            out[name] = float(spec[kind])
        else:
            raise KeyError(f"pose does not define {name}")
    return out


def urdf_joint_limits(urdf_path: Path) -> dict[str, tuple[float, float]]:
    root = ET.parse(urdf_path).getroot()
    out = {}
    for j in root.iter("joint"):
        lim = j.find("limit")
        if j.get("type") in ("revolute", "prismatic") and lim is not None:
            out[j.get("name")] = (float(lim.get("lower", 0)), float(lim.get("upper", 0)))
    return out


def load_config(path: str | Path | None = None, calibration: str | Path | None = None) -> RobotConfig:
    path = Path(path) if path else default_config_path()
    raw = yaml.safe_load(path.read_text())
    root = repo_root()
    joints = [JointConfig(name=j["name"], id=int(j["id"]), sign=int(j["sign"])) for j in raw["joints"]]
    names = [j.name for j in joints]
    if len(set(names)) != len(names) or len({j.id for j in joints}) != len(joints):
        raise ValueError(f"{path}: joint names and ids must be unique")

    urdf = root / raw["description"]["urdf"]
    if urdf.is_file():
        limits = urdf_joint_limits(urdf)
        for j in joints:
            if j.name in limits:
                j.lower, j.upper = limits[j.name]
    else:
        urdf = None

    cal_path = Path(calibration) if calibration else default_calibration_path()
    if cal_path.is_file():
        cal = yaml.safe_load(cal_path.read_text()) or {}
        for j in joints:
            c = (cal.get("joints") or {}).get(j.name)
            if c is None:
                continue
            if int(c.get("id", j.id)) != j.id:
                raise ValueError(f"{cal_path}: {j.name} has id {c['id']} but robot.yaml says {j.id}")
            j.sign = int(c.get("sign", j.sign))
            j.homing_offset = int(c.get("homing_offset", 0))
            j.zero_tick = int(c.get("zero_tick", raw["servo"]["center_tick"]))
            j.calibrated = True
    else:
        for j in joints:
            j.zero_tick = int(raw["servo"]["center_tick"])

    poses = {k: expand_pose(v, names) for k, v in (raw.get("poses") or {}).items()}
    return RobotConfig(raw=raw, path=path, joints=joints, calibration_path=cal_path, urdf_path=urdf, poses=poses)


def save_calibration(cfg: RobotConfig, path: str | Path | None = None) -> Path:
    """Write the calibration of ``cfg.joints``; joints already in the file but not in
    ``cfg`` (e.g. other legs when only one leg is connected) are kept."""
    path = Path(path or cfg.calibration_path or default_calibration_path())
    joints = {}
    if path.is_file():
        joints = (yaml.safe_load(path.read_text()) or {}).get("joints") or {}
    for j in cfg.joints:
        if j.calibrated:
            joints[j.name] = {"id": j.id, "sign": j.sign, "homing_offset": j.homing_offset, "zero_tick": j.zero_tick}
    order = [n for n in (jj["name"] for jj in cfg.raw["joints"]) if n in joints]
    data = {
        "calibrated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "robot": cfg.raw.get("robot", "mcdog"),
        "joints": {n: joints[n] for n in order},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Written by `mcdog-servo calibrate`. Belongs to ONE physical robot.\n"
    path.write_text(header + yaml.safe_dump(data, sort_keys=False))
    return path
