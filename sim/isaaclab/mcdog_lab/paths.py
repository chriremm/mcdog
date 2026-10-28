"""Locate the repository, read config/robot.yaml and prepare the URDF for Isaac Sim.

No Isaac imports here, so this module also works in plain Python.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import yaml


def repo_root() -> Path:
    env = os.environ.get("MCDOG_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "robot.yaml").is_file():
            return parent
    raise FileNotFoundError("cannot find the mcdog repository root, set MCDOG_ROOT")


@lru_cache
def robot_config() -> dict:
    path = Path(os.environ.get("MCDOG_CONFIG", repo_root() / "config" / "robot.yaml"))
    return yaml.safe_load(path.read_text())


def expand_pose(spec: dict, joint_names: list[str]) -> dict[str, float]:
    return {n: float(spec.get(n, spec.get(n.split("_")[1]))) for n in joint_names}


def joint_names() -> list[str]:
    return [j["name"] for j in robot_config()["joints"]]


def isaac_urdf_path() -> Path:
    """Copy of the description URDF that Isaac's importer can read on its own:
    package:// mesh paths made absolute, link without inertia (imu_link) and
    <gazebo> tags removed. Rewritten when the source is newer."""
    cfg = robot_config()
    root = repo_root()
    src = root / cfg["description"]["urdf"]
    pkg_dir = src.parent.parent
    cache = Path(os.environ.get("MCDOG_CACHE", Path.home() / ".cache" / "mcdog"))
    dst = cache / "mcdog_isaac.urdf"
    if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    robot = ET.parse(src).getroot()
    prefix = f"package://{cfg['description']['package']}/"
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        if fn.startswith(prefix):
            mesh.set("filename", str(pkg_dir / fn[len(prefix):]))
    for g in robot.findall("gazebo"):
        robot.remove(g)
    massless = {link.get("name") for link in robot.findall("link") if link.find("inertial") is None}
    for link in list(robot.findall("link")):
        if link.get("name") in massless:
            robot.remove(link)
    for j in list(robot.findall("joint")):
        if j.find("child").get("link") in massless:
            robot.remove(j)
    cache.mkdir(parents=True, exist_ok=True)
    dst.write_text(ET.tostring(robot, encoding="unicode"))
    return dst
