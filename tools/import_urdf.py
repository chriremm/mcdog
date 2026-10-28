#!/usr/bin/env python3
"""Import a URDF (SolidWorks exporter, Onshape, the parametric generator, ...)
into ros2/mcdog_description and check it against the mcdog conventions.

    python tools/import_urdf.py model/export/mcdog/urdf/mcdog.urdf \
        --rename model/export/rename.yaml \
        --collisions-from model/generator/urdf/quadruped.urdf

What it does
  1. renames links/joints (optional YAML map ``{links: {old: new}, joints: {old: new}}``)
  2. copies every referenced mesh to ros2/mcdog_description/meshes/ and rewrites
     the paths to package://mcdog_description/meshes/<file>
  3. optionally replaces the collision geometry with the one of another URDF
     (CAD exports use the full visual mesh as collision -> slow and unstable)
  4. sets effort / velocity limits from config/robot.yaml, fills missing
     position limits from a limits JSON (model/generator/build/limits.json)
  5. adds imu_link at the pose given in config/robot.yaml
  6. validates names, joint types, axes, frames, masses, inertias and symmetry
  7. writes ros2/mcdog_description/urdf/mcdog.urdf (+ a report next to it)

Exit code 1 if a check fails (use --force to write anyway).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
LEGS = ("LF", "RF", "LH", "RH")
LEG_SIGN = {"LF": (1, 1), "RF": (1, -1), "LH": (-1, 1), "RH": (-1, -1)}
SEGMENTS = ("hip", "thigh", "shank", "foot")
JOINT_AXIS = {"HAA": np.array([1.0, 0, 0]), "HFE": np.array([0, 1.0, 0]), "KFE": np.array([0, 1.0, 0])}
JOINT_CHAIN = {"HAA": ("base_link", "hip"), "HFE": ("hip", "thigh"), "KFE": ("thigh", "shank")}


class Report:
    def __init__(self):
        self.lines: list[str] = []
        self.errors = 0
        self.warnings = 0

    def ok(self, msg):
        self.lines.append(f"  ok    {msg}")

    def warn(self, msg):
        self.warnings += 1
        self.lines.append(f"  WARN  {msg}")

    def error(self, msg):
        self.errors += 1
        self.lines.append(f"  ERROR {msg}")

    def info(self, msg):
        self.lines.append(msg)

    def text(self):
        return "\n".join(self.lines + [f"\n{self.errors} error(s), {self.warnings} warning(s)"])


# ----------------------------------------------------------------------------- geometry
def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def origin_tf(el):
    T = np.eye(4)
    o = el.find("origin") if el is not None else None
    if o is not None:
        T[:3, :3] = rpy_matrix([float(v) for v in o.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def forward_kinematics(robot):
    """Link frames in the root frame at q = 0."""
    joints = list(robot.iter("joint"))
    child_of = {j.find("child").get("link"): j for j in joints}
    T = {}

    def get(link):
        if link in T:
            return T[link]
        j = child_of.get(link)
        T[link] = np.eye(4) if j is None else get(j.find("parent").get("link")) @ origin_tf(j)
        return T[link]

    for link in robot.iter("link"):
        get(link.get("name"))
    return T


# ----------------------------------------------------------------------------- steps
def rename(robot, mapping, rep):
    links = mapping.get("links") or {}
    joints = mapping.get("joints") or {}
    for link in robot.iter("link"):
        if link.get("name") in links:
            link.set("name", links[link.get("name")])
    for j in robot.iter("joint"):
        if j.get("name") in joints:
            j.set("name", joints[j.get("name")])
        for tag in ("parent", "child"):
            e = j.find(tag)
            if e is not None and e.get("link") in links:
                e.set("link", links[e.get("link")])
    for g in robot.iter("gazebo"):
        if g.get("reference") in links:
            g.set("reference", links[g.get("reference")])
    if links or joints:
        rep.ok(f"renamed {len(links)} link(s), {len(joints)} joint(s)")


def resolve_mesh(filename: str, src_urdf: Path, mesh_dirs: list[Path]) -> Path | None:
    cands = []
    if filename.startswith("package://"):
        pkg_rel = filename[len("package://"):]
        rel = pkg_rel.split("/", 1)[1] if "/" in pkg_rel else pkg_rel
        cands += [src_urdf.parent.parent / rel, src_urdf.parent / rel]
    elif filename.startswith("file://"):
        cands.append(Path(filename[len("file://"):]))
    else:
        cands.append(src_urdf.parent / filename)
    name = Path(filename).name
    cands += [d / name for d in mesh_dirs]
    for c in cands:
        if c.is_file():
            return c
    return None


def import_meshes(robot, src_urdf, out_meshes, package, mesh_dirs, rep):
    out_meshes.mkdir(parents=True, exist_ok=True)
    n = 0
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        src = resolve_mesh(fn, src_urdf, mesh_dirs)
        if src is None:
            rep.error(f"mesh not found: {fn}")
            continue
        dst = out_meshes / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        mesh.set("filename", f"package://{package}/meshes/{src.name}")
        n += 1
    rep.ok(f"{n} mesh reference(s) -> package://{package}/meshes/")


def replace_collisions(robot, other_path: Path, rep):
    other = ET.parse(other_path).getroot()
    by_name = {link.get("name"): link for link in other.iter("link")}
    replaced = 0
    for link in robot.iter("link"):
        src = by_name.get(link.get("name"))
        if src is None:
            continue
        for c in link.findall("collision"):
            link.remove(c)
        for c in src.findall("collision"):
            link.append(c)
        replaced += 1
    rep.ok(f"collision geometry of {replaced} link(s) taken from {other_path.name}")


def set_limits(robot, cfg, limits_json, rep):
    stall = float(cfg["servo"]["stall_torque"])
    vel = float(cfg["servo"]["max_velocity"])
    fric = float(cfg.get("actuator", {}).get("friction", 0.0))
    lim_file = json.loads(Path(limits_json).read_text()) if limits_json else {}
    for j in robot.iter("joint"):
        if j.get("type") not in ("revolute", "continuous"):
            continue
        lim = j.find("limit")
        if lim is None:
            lim = ET.SubElement(j, "limit")
        lo, hi = float(lim.get("lower", 0)), float(lim.get("upper", 0))
        if hi <= lo and j.get("name") in lim_file:
            lo, hi = lim_file[j.get("name")]
            rep.ok(f"{j.get('name')}: position limits from {limits_json}")
        lim.set("lower", f"{lo:.4f}")
        lim.set("upper", f"{hi:.4f}")
        lim.set("effort", f"{stall:.3f}")
        lim.set("velocity", f"{vel:.3f}")
        if j.find("dynamics") is None:
            ET.SubElement(j, "dynamics", damping="0.0", friction=f"{fric:g}")
    rep.ok(f"effort {stall} Nm / velocity {vel} rad/s on all revolute joints (config/robot.yaml)")


def add_imu(robot, cfg, rep):
    imu = cfg.get("imu")
    if not imu:
        return
    name = imu.get("frame", "imu_link")
    for link in robot.findall("link"):
        if link.get("name") == name:
            return
    for j in list(robot.findall("joint")):
        if j.find("child").get("link") == name:
            robot.remove(j)
    ET.SubElement(robot, "link", name=name)
    j = ET.SubElement(robot, "joint", name=f"{name}_joint", type="fixed")
    ET.SubElement(j, "parent", link=cfg["description"]["base_link"])
    ET.SubElement(j, "child", link=name)
    ET.SubElement(j, "origin", xyz=" ".join(f"{v:g}" for v in imu["xyz"]),
                  rpy=" ".join(f"{v:g}" for v in imu["rpy"]))
    rep.ok(f"added {name} at xyz {imu['xyz']} rpy {imu['rpy']}")


# ----------------------------------------------------------------------------- checks
def validate(robot, cfg, rep):
    links = {link.get("name"): link for link in robot.iter("link")}
    joints = {j.get("name"): j for j in robot.iter("joint")}
    base = cfg["description"]["base_link"]

    # names + structure
    missing = [n for n in [base] + [f"{leg}_{s}" for leg in LEGS for s in SEGMENTS] if n not in links]
    if missing:
        rep.error(f"missing links: {missing}  (use --rename)")
    expected_joints = [j["name"] for j in cfg["joints"]]
    missing_j = [n for n in expected_joints if n not in joints]
    if missing_j:
        rep.error(f"missing joints: {missing_j}  (use --rename)")
    if missing or missing_j:
        return
    rep.ok("all 17 links and 12 actuated joints present")

    T = forward_kinematics(robot)
    for leg in LEGS:
        for kind, (parent, child) in JOINT_CHAIN.items():
            j = joints[f"{leg}_{kind}"]
            p_exp = parent if parent == base else f"{leg}_{parent}"
            if j.get("type") != "revolute":
                rep.error(f"{j.get('name')}: type {j.get('type')}, expected revolute")
            if j.find("parent").get("link") != p_exp or j.find("child").get("link") != f"{leg}_{child}":
                rep.error(f"{j.get('name')}: connects {j.find('parent').get('link')} -> "
                          f"{j.find('child').get('link')}, expected {p_exp} -> {leg}_{child}")
            axis = np.array([float(v) for v in (j.find("axis").get("xyz") if j.find("axis") is not None
                                                 else "1 0 0").split()])
            axis_world = T[j.find("parent").get("link")][:3, :3] @ origin_tf(j)[:3, :3] @ axis
            axis_world /= np.linalg.norm(axis_world)
            if axis_world @ JOINT_AXIS[kind] < 0.999:
                rep.error(f"{j.get('name')}: axis {np.round(axis_world, 3)} in {base}, expected "
                          f"{JOINT_AXIS[kind]} (same axis on every leg, see docs/conventions.md)")
            lim = j.find("limit")
            lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            if not lo < 0 < hi:
                rep.error(f"{j.get('name')}: limits [{lo:.2f}, {hi:.2f}] must contain the zero pose")
        foot_parent = [j for j in joints.values() if j.find("child").get("link") == f"{leg}_foot"]
        if not foot_parent or foot_parent[0].get("type") != "fixed":
            rep.error(f"{leg}_foot must hang on a fixed joint")

    # frames: rotation of child frames should stay parallel to base (warn only)
    for name in [f"{leg}_{s}" for leg in LEGS for s in SEGMENTS]:
        if not np.allclose(T[name][:3, :3], np.eye(3), atol=1e-6):
            rep.warn(f"{name}: frame not parallel to {base} at q=0 (allowed, but breaks the "
                     "'all rpy = 0' convention of the generator)")

    # zero pose: feet below hips, symmetric
    for leg in LEGS:
        hip, foot = T[f"{leg}_hip"][:3, 3], T[f"{leg}_foot"][:3, 3]
        if foot[2] > hip[2] - 0.1:
            rep.error(f"{leg}_foot is not >= 0.1 m below the hip at q=0 (legs must point straight down)")
        sx, sy = LEG_SIGN[leg]
        if np.sign(hip[0]) != sx or np.sign(hip[1]) != sy:
            rep.error(f"{leg}_hip at {np.round(hip, 3)} is on the wrong side (+x forward, +y left)")
    ref = {s: T[f"LF_{s}"][:3, 3] for s in SEGMENTS}
    worst = 0.0
    for leg in LEGS[1:]:
        sx, sy = LEG_SIGN[leg]
        for s in SEGMENTS:
            worst = max(worst, float(np.abs(T[f"{leg}_{s}"][:3, 3] - ref[s] * [sx, sy, 1]).max()))
    (rep.ok if worst < 0.002 else rep.warn)(f"leg frame symmetry: max deviation {worst*1e3:.2f} mm")

    # masses + inertias
    total = 0.0
    masses = {}
    for name, link in links.items():
        inert = link.find("inertial")
        if inert is None:
            if name in [f"{leg}_{s}" for leg in LEGS for s in SEGMENTS] + [base]:
                rep.error(f"{name}: no <inertial>")
            continue
        m = float(inert.find("mass").get("value"))
        masses[name] = m
        total += m
        i = inert.find("inertia")
        Ii = np.array([[float(i.get("ixx")), float(i.get("ixy")), float(i.get("ixz"))],
                       [float(i.get("ixy")), float(i.get("iyy")), float(i.get("iyz"))],
                       [float(i.get("ixz")), float(i.get("iyz")), float(i.get("izz"))]])
        ev = np.linalg.eigvalsh(Ii)
        if m <= 0 or ev.min() <= 0:
            rep.error(f"{name}: mass {m} / inertia eigenvalues {ev} must be > 0")
        elif ev[0] + ev[1] < ev[2] * (1 - 1e-6):
            rep.error(f"{name}: inertia violates the triangle inequality {ev} (wrong units? kg*m^2!)")
    (rep.ok if 1.0 <= total <= 4.0 else rep.warn)(f"total mass {total:.3f} kg")
    for s in SEGMENTS:
        ms = [masses.get(f"{leg}_{s}", 0) for leg in LEGS]
        spread = (max(ms) - min(ms)) / max(max(ms), 1e-9)
        if spread > 0.1:
            rep.warn(f"{s} masses differ by {spread*100:.0f} % between legs: {np.round(ms, 4)}")

    # collisions
    for leg in LEGS:
        foot = links[f"{leg}_foot"]
        if not any(c.find("geometry/sphere") is not None for c in foot.findall("collision")):
            rep.warn(f"{leg}_foot has no sphere collision - contact in sim is best with a sphere")
    mesh_coll = [n for n, link in links.items() if any(c.find("geometry/mesh") is not None
                                                       for c in link.findall("collision"))]
    if mesh_coll:
        rep.warn(f"mesh collision geometry on {len(mesh_coll)} link(s) - slow/unstable in RL, "
                 "pass --collisions-from model/generator/urdf/quadruped.urdf")


# ----------------------------------------------------------------------------- main
def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urdf", type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robot.yaml")
    ap.add_argument("--rename", type=Path)
    ap.add_argument("--collisions-from", type=Path)
    ap.add_argument("--limits", type=Path, help="JSON {joint: [lower, upper]} for joints without limits")
    ap.add_argument("--mesh-dir", type=Path, action="append", default=[], help="extra mesh search dir")
    ap.add_argument("--out", type=Path, help="default: <description package>/urdf/mcdog.urdf")
    ap.add_argument("--check-only", action="store_true", help="only validate, write nothing")
    ap.add_argument("--force", action="store_true", help="write even if checks fail")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text())
    out = a.out or ROOT / cfg["description"]["urdf"]
    pkg = cfg["description"]["package"]
    rep = Report()
    rep.info(f"import {_rel(a.urdf)}")
    robot = ET.parse(a.urdf).getroot()
    robot.set("name", cfg["robot"])

    if a.rename:
        rename(robot, yaml.safe_load(a.rename.read_text()) or {}, rep)
    if not a.check_only:
        import_meshes(robot, a.urdf.resolve(), out.parent.parent / "meshes", pkg, a.mesh_dir, rep)
    if a.collisions_from:
        replace_collisions(robot, a.collisions_from, rep)
    set_limits(robot, cfg, a.limits, rep)
    add_imu(robot, cfg, rep)
    validate(robot, cfg, rep)
    print(rep.text())

    if a.check_only:
        sys.exit(1 if rep.errors else 0)
    if rep.errors and not a.force:
        sys.exit("not written - fix the errors or pass --force")
    ET.indent(robot, space="  ")
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    header = (f'<?xml version="1.0"?>\n<!-- Imported by tools/import_urdf.py from {_rel(a.urdf)} on {stamp}.\n'
              f"     Do not edit by hand: change the source and re-import. Conventions: docs/conventions.md -->\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + ET.tostring(robot, encoding="unicode") + "\n")
    out.with_suffix(".report.txt").write_text(rep.text() + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
