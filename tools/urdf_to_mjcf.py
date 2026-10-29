#!/usr/bin/env python3
"""Convert the robot description URDF into a MuJoCo model with actuated joints.

    python tools/urdf_to_mjcf.py                      # -> sim/mujoco/mcdog.xml
    python -m mujoco.viewer --mjcf sim/mujoco/scene.xml

Writes a standalone MJCF (no MuJoCo URDF import), so visual and collision
geometry stay separate:
  * free-floating base, one hinge per actuated joint (axis, range from the URDF)
  * a position actuator per joint: kp = actuator.stiffness, force limited to the
    servo stall torque; joint damping, armature and friction from config/robot.yaml
  * visual meshes (group 2, no contacts), collision boxes / foot spheres (group 3)
  * IMU site with gyro, accelerometer and orientation sensors at imu_link
  * keyframe "stand" (stand pose from config/robot.yaml, feet on the ground)
The scene (floor, light) is sim/mujoco/scene.xml, which includes mcdog.xml.
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_urdf import fmt, get_inertial, origin_tf, vec  # noqa: E402

OUT_DIR = ROOT / "sim" / "mujoco"


def mat_to_quat(R) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def axis_angle(axis, angle) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def pose_attrs(T) -> dict:
    out = {}
    if np.linalg.norm(T[:3, 3]) > 0:
        out["pos"] = fmt(T[:3, 3])
    if not np.allclose(T[:3, :3], np.eye(3)):
        out["quat"] = fmt(mat_to_quat(T[:3, :3]))
    return out


def stand_pose(cfg) -> dict[str, float]:
    spec = cfg["poses"]["stand"]
    return {j["name"]: float(spec.get(j["name"], spec.get(j["name"].split("_")[1]))) for j in cfg["joints"]}


def foot_height(robot, children, q: dict[str, float], foot_r: float) -> float:
    """Lowest foot sphere bottom relative to base_link at pose q."""
    lowest = 0.0

    def walk(link, T):
        nonlocal lowest
        for j in children.get(link, []):
            Tj = T @ origin_tf(j)
            if j.get("type") == "revolute":
                R = np.eye(4)
                R[:3, :3] = axis_angle(vec(j.find("axis").get("xyz")), q.get(j.get("name"), 0.0))
                Tj = Tj @ R
            child = j.find("child").get("link")
            if child.endswith("_foot"):
                lowest = min(lowest, Tj[2, 3] - foot_r)
            walk(child, Tj)

    walk("base_link", np.eye(4))
    return -lowest


def convert(urdf_path: Path, config_path: Path, out_dir: Path = OUT_DIR) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    act, servo = cfg["actuator"], cfg["servo"]
    robot = ET.parse(urdf_path).getroot()
    links = {link.get("name"): link for link in robot.iter("link")}
    children: dict[str, list] = {}
    for j in robot.iter("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    pkg_dir = urdf_path.resolve().parent.parent
    prefix = f"package://{cfg['description']['package']}/"
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_rel = os.path.relpath(pkg_dir / "meshes", out_dir)

    mj = ET.Element("mujoco", model=cfg["robot"])
    ET.SubElement(mj, "compiler", angle="radian", meshdir=mesh_rel, autolimits="true")
    ET.SubElement(mj, "option", timestep="0.002", integrator="implicitfast")
    default = ET.SubElement(mj, "default")
    d_robot = ET.SubElement(default, "default", {"class": "mcdog"})
    ET.SubElement(d_robot, "joint", damping=f"{act['damping']:g}", armature=f"{act['armature']:g}",
                  frictionloss=f"{act['friction']:g}")
    ET.SubElement(d_robot, "position", kp=f"{act['stiffness']:g}",
                  forcerange=f"{-servo['stall_torque']:g} {servo['stall_torque']:g}")
    vis = ET.SubElement(d_robot, "default", {"class": "visual"})
    ET.SubElement(vis, "geom", type="mesh", contype="0", conaffinity="0", group="2", density="0",
                  rgba="0.75 0.75 0.78 1")
    col = ET.SubElement(d_robot, "default", {"class": "collision"})
    ET.SubElement(col, "geom", group="3", rgba="0.9 0.4 0.2 0.4", density="0")
    foot = ET.SubElement(d_robot, "default", {"class": "foot"})
    ET.SubElement(foot, "geom", group="3", rgba="0.1 0.1 0.1 1", density="0",
                  friction="0.9 0.005 0.0001", condim="3")

    asset = ET.SubElement(mj, "asset")
    worldbody = ET.SubElement(mj, "worldbody")
    meshes_done: set[str] = set()

    def add_geoms(body, link):
        name = link.get("name")
        for k, v in enumerate(link.findall("visual")):
            mesh = v.find("geometry/mesh")
            if mesh is None:
                continue
            fn = mesh.get("filename")
            file = fn[len(prefix):].split("/", 1)[-1] if fn.startswith(prefix) else fn
            mname = Path(file).stem
            if mname not in meshes_done:
                ET.SubElement(asset, "mesh", name=mname, file=Path(file).name,
                              scale=fmt(vec(mesh.get("scale"), "1 1 1")))
                meshes_done.add(mname)
            ET.SubElement(body, "geom", {"class": "visual", "mesh": mname, "name": f"{name}_visual{k}",
                                         **pose_attrs(origin_tf(v))})
        for k, c in enumerate(link.findall("collision")):
            g = c.find("geometry")
            cls = "foot" if name.endswith("_foot") else "collision"
            attrs = {"class": cls, "name": f"{name}_collision{k}", **pose_attrs(origin_tf(c))}
            if g.find("box") is not None:
                attrs.update(type="box", size=fmt(vec(g.find("box").get("size")) / 2))
            elif g.find("sphere") is not None:
                attrs.update(type="sphere", size=g.find("sphere").get("radius"))
            elif g.find("cylinder") is not None:
                cy = g.find("cylinder")
                attrs.update(type="cylinder", size=f"{cy.get('radius')} {float(cy.get('length'))/2:g}")
            else:
                continue
            ET.SubElement(body, "geom", attrs)

    def add_inertial(body, link):
        inert = get_inertial(link)
        if inert is None:
            return
        m, com, I = inert
        ET.SubElement(body, "inertial", pos=fmt(com), mass=f"{m:.6g}",
                      fullinertia=fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))

    imu = cfg.get("imu", {})
    imu_frame = imu.get("frame", "imu_link")

    def build(parent_body, link_name):
        for j in children.get(link_name, []):
            child = j.find("child").get("link")
            T = origin_tf(j)
            if child == imu_frame:
                ET.SubElement(parent_body, "site", name="imu", size="0.005", **pose_attrs(T))
                continue
            body = ET.SubElement(parent_body, "body", name=child, **pose_attrs(T))
            if j.get("type") == "revolute":
                lim = j.find("limit")
                ET.SubElement(body, "joint", {"class": "mcdog", "name": j.get("name"), "type": "hinge",
                                              "axis": fmt(vec(j.find("axis").get("xyz"))),
                                              "range": f"{lim.get('lower')} {lim.get('upper')}"})
            add_inertial(body, links[child])
            add_geoms(body, links[child])
            build(body, child)

    base = ET.SubElement(worldbody, "body", {"name": "base_link", "childclass": "mcdog"})
    ET.SubElement(base, "freejoint", name="root")
    add_inertial(base, links["base_link"])
    add_geoms(base, links["base_link"])
    build(base, "base_link")

    actuator = ET.SubElement(mj, "actuator")
    joints = [j["name"] for j in cfg["joints"]]
    for name in joints:
        ET.SubElement(actuator, "position", {"class": "mcdog", "name": name, "joint": name})

    sensor = ET.SubElement(mj, "sensor")
    ET.SubElement(sensor, "gyro", name="imu_gyro", site="imu")
    ET.SubElement(sensor, "accelerometer", name="imu_acc", site="imu")
    ET.SubElement(sensor, "framequat", name="imu_quat", objtype="site", objname="imu")

    q = stand_pose(cfg)
    foot_r = 0.01
    for c in robot.iter("sphere"):
        foot_r = float(c.get("radius"))
    h = foot_height(robot, children, q, foot_r) + 0.002
    key = ET.SubElement(mj, "keyframe")
    ET.SubElement(key, "key", name="stand", qpos=f"0 0 {h:.4f} 1 0 0 0 " + fmt([q[n] for n in joints]),
                  ctrl=fmt([q[n] for n in joints]))

    ET.indent(mj, space="  ")
    out = out_dir / "mcdog.xml"
    out.write_text("<!-- Generated by tools/urdf_to_mjcf.py from the robot description. Do not edit. -->\n"
                   + ET.tostring(mj, encoding="unicode") + "\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robot.yaml")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    urdf = a.urdf or ROOT / cfg["description"]["urdf"]
    print(f"wrote {convert(urdf, a.config, a.out_dir)}")


if __name__ == "__main__":
    main()

