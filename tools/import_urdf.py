#!/usr/bin/env python3
"""Turn the raw CAD export (model/export/) into the robot description
(ros2/mcdog_description) and check it against the mcdog conventions.

    python tools/import_urdf.py                 # import, check, write URDF + MuJoCo model
    python tools/import_urdf.py --check-only    # import and check, write nothing
    python tools/import_urdf.py --validate ros2/mcdog_description/urdf/mcdog.urdf

Every step is configured in model/import.yaml (the "recipe"):
  1. rename links "<leg>_<part>" -> "<LEG>_<segment>", joints after their child link
  2. fixes: flip joint axes exported with the wrong sign, fixed -> revolute
  3. joint limits (recipe values where the export has none), effort / velocity
     from config/robot.yaml
  4. masses: per-link corrections, lumped extra parts, optional total
  5. feet: a small fixed <LEG>_foot link with a sphere collision at the ball center
  6. collisions: simple boxes from the mesh bounding boxes (or keep the meshes)
  7. imu_link from config/robot.yaml
  8. copy the meshes, write ros2/mcdog_description/urdf/mcdog.urdf + report,
     and the MuJoCo model sim/mujoco/mcdog.xml (tools/urdf_to_mjcf.py)

Exit code 1 if a check fails (--force writes anyway).
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
LEGS = ("LF", "RF", "LH", "RH")
LEG_SIGN = {"LF": (1, 1), "RF": (1, -1), "LH": (-1, 1), "RH": (-1, -1)}
SEGMENTS = ("hip", "thigh", "shank", "foot")
JOINT_OF_SEGMENT = {"hip": "HAA", "thigh": "HFE", "shank": "KFE"}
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
    child_of = {j.find("child").get("link"): j for j in robot.iter("joint")}
    T = {}

    def get(link):
        if link not in T:
            j = child_of.get(link)
            T[link] = np.eye(4) if j is None else get(j.find("parent").get("link")) @ origin_tf(j)
        return T[link]

    for link in robot.iter("link"):
        get(link.get("name"))
    return T


def vec(s: str | None, default="0 0 0") -> np.ndarray:
    return np.array([float(v) for v in (s or default).split()])


def fmt(v) -> str:
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def read_stl(path: Path) -> np.ndarray:
    """Vertices (N, 3) of a binary or ASCII STL."""
    data = path.read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n)
            return rec["v"].reshape(-1, 3).astype(float)
    pts = [line.split()[1:4] for line in data.decode(errors="ignore").splitlines()
           if line.strip().startswith("vertex")]
    return np.array(pts, dtype=float).reshape(-1, 3)


# ----------------------------------------------------------------------------- inertial helpers
def get_inertial(link):
    inert = link.find("inertial")
    if inert is None:
        return None
    m = float(inert.find("mass").get("value"))
    T = origin_tf(inert)
    i = inert.find("inertia")
    I_local = np.array([[float(i.get("ixx")), float(i.get("ixy")), float(i.get("ixz"))],
                        [float(i.get("ixy")), float(i.get("iyy")), float(i.get("iyz"))],
                        [float(i.get("ixz")), float(i.get("iyz")), float(i.get("izz"))]])
    R = T[:3, :3]
    return m, T[:3, 3], R @ I_local @ R.T   # inertia about the COM, in link axes


def set_inertial(link, m, com, I):
    inert = link.find("inertial")
    if inert is None:
        inert = ET.SubElement(link, "inertial")
    for child in list(inert):
        inert.remove(child)
    ET.SubElement(inert, "origin", xyz=fmt(com), rpy="0 0 0")
    ET.SubElement(inert, "mass", value=f"{m:.6g}")
    ET.SubElement(inert, "inertia", ixx=f"{I[0,0]:.6e}", ixy=f"{I[0,1]:.6e}", ixz=f"{I[0,2]:.6e}",
                  iyy=f"{I[1,1]:.6e}", iyz=f"{I[1,2]:.6e}", izz=f"{I[2,2]:.6e}")


def combine(parts):
    """[(m, com, I_com)] -> total (m, com, I_com) via the parallel axis theorem."""
    m = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / m
    I = np.zeros((3, 3))
    for mi, ci, Ii in parts:
        d = ci - com
        I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, I


def box_inertia(m, size):
    x, y, z = size
    return np.diag([m * (y * y + z * z), m * (x * x + z * z), m * (x * x + y * y)]) / 12.0


# ----------------------------------------------------------------------------- steps
def rename(robot, spec, rep):
    legs = {k.lower(): v for k, v in (spec.get("legs") or {}).items()}
    parts = {k.lower(): v for k, v in (spec.get("parts") or {}).items()}
    base_names = {n.lower() for n in spec.get("base") or ["base_link"]}
    explicit = spec.get("explicit") or {}
    mapping = {}
    for link in robot.iter("link"):
        old = link.get("name")
        new = explicit.get(old)
        if new is None and old.lower() in base_names:
            new = "base_link"
        if new is None and "_" in old:
            prefix, suffix = old.lower().split("_", 1)
            if prefix in legs and suffix in parts:
                new = f"{legs[prefix]}_{parts[suffix]}"
        if new and new != old:
            mapping[old] = new
            link.set("name", new)
    if len(set(mapping.values())) != len(mapping):
        rep.error(f"rename maps several links to the same name: {mapping}")
    for j in robot.iter("joint"):
        for tag in ("parent", "child"):
            e = j.find(tag)
            if e is not None and e.get("link") in mapping:
                e.set("link", mapping[e.get("link")])
    for g in robot.iter("gazebo"):
        if g.get("reference") in mapping:
            g.set("reference", mapping[g.get("reference")])
    # joints are named after their child link
    renamed_j = 0
    for j in robot.iter("joint"):
        child = j.find("child").get("link")
        leg, _, seg = child.partition("_")
        if leg in LEGS and seg in JOINT_OF_SEGMENT:
            new = f"{leg}_{JOINT_OF_SEGMENT[seg]}"
        elif leg in LEGS and seg == "foot":
            new = f"{leg}_foot_fixed"
        else:
            continue
        if j.get("name") != new:
            j.set("name", new)
            renamed_j += 1
    unmapped = [link.get("name") for link in robot.iter("link")
                if link.get("name") != "base_link" and link.get("name").split("_")[0] not in LEGS]
    rep.ok(f"renamed {len(mapping)} link(s) and {renamed_j} joint(s)")
    if unmapped:
        rep.warn(f"links not matched by the rename rules (left as is): {unmapped}")


def apply_fixes(robot, fixes, rep):
    T = forward_kinematics(robot)
    flipped, converted = [], []
    for j in robot.iter("joint"):
        name = j.get("name")
        kind = name.split("_")[-1]
        if kind not in JOINT_AXIS:
            continue
        if j.get("type") == "fixed" and fixes.get("fixed_to_revolute", True):
            j.set("type", "revolute")
            R = (T[j.find("parent").get("link")] @ origin_tf(j))[:3, :3]
            ax = j.find("axis") if j.find("axis") is not None else ET.SubElement(j, "axis")
            ax.set("xyz", fmt(R.T @ JOINT_AXIS[kind]))
            converted.append(name)
            continue
        ax = j.find("axis")
        if ax is None or not fixes.get("flip_axes", True):
            continue
        a = vec(ax.get("xyz"), "1 0 0")
        a_world = (T[j.find("parent").get("link")] @ origin_tf(j))[:3, :3] @ a
        if np.linalg.norm(a_world) > 0 and a_world @ JOINT_AXIS[kind] / np.linalg.norm(a_world) < -0.99:
            ax.set("xyz", fmt(-a))
            lim = j.find("limit")
            if lim is not None:
                lo, hi = float(lim.get("lower", 0)), float(lim.get("upper", 0))
                lim.set("lower", f"{-hi:.6g}")
                lim.set("upper", f"{-lo:.6g}")
            flipped.append(name)
    if flipped:
        rep.ok(f"flipped axis (+ mirrored limits) of {len(flipped)} joint(s): {', '.join(flipped)}")
    if converted:
        rep.warn(f"exported as fixed, converted to revolute: {', '.join(converted)} - fix this in the exporter")


def set_limits(robot, cfg, spec, rep):
    stall = float(cfg["servo"]["stall_torque"])
    vel = float(cfg["servo"]["max_velocity"])
    fric = float(cfg.get("actuator", {}).get("friction", 0.0))
    values = (spec or {}).get("values") or {}
    override = (spec or {}).get("override")  # true / false, or a list of joint names
    from_recipe = []
    for j in robot.iter("joint"):
        if j.get("type") not in ("revolute", "continuous"):
            continue
        lim = j.find("limit")
        if lim is None:
            lim = ET.SubElement(j, "limit")
        lo, hi = float(lim.get("lower", 0)), float(lim.get("upper", 0))
        forced = j.get("name") in override if isinstance(override, list) else bool(override)
        if (forced or hi <= lo) and j.get("name") in values:
            lo, hi = values[j.get("name")]
            from_recipe.append(j.get("name"))
        lim.set("lower", f"{lo:.4f}")
        lim.set("upper", f"{hi:.4f}")
        lim.set("effort", f"{stall:.3f}")
        lim.set("velocity", f"{vel:.3f}")
        dyn = j.find("dynamics")
        if dyn is None:
            dyn = ET.SubElement(j, "dynamics")
        dyn.set("damping", "0.0")
        dyn.set("friction", f"{fric:g}")
    rep.ok(f"position limits: {len(from_recipe)} joint(s) from the recipe, the rest from the export")
    rep.ok(f"effort {stall} Nm / velocity {vel} rad/s / friction {fric} Nm (config/robot.yaml)")


def adjust_masses(robot, spec, rep):
    spec = spec or {}
    links = {link.get("name"): link for link in robot.iter("link")}
    for key, mass in (spec.get("links") or {}).items():
        targets = [key] if key in links else [f"{leg}_{key}" for leg in LEGS if f"{leg}_{key}" in links]
        if not targets:
            rep.error(f"masses.links: no link {key!r}")
        for name in targets:
            m, com, I = get_inertial(links[name])
            set_inertial(links[name], float(mass), com, I * float(mass) / m)
        if targets:
            rep.ok(f"mass of {', '.join(targets)} set to {float(mass):.3f} kg")
    for e in spec.get("extra") or []:
        link = links.get(e["link"])
        if link is None:
            rep.error(f"masses.extra {e.get('name')}: no link {e['link']!r}")
            continue
        cur = get_inertial(link)
        part = (float(e["mass"]), np.array(e.get("xyz", [0, 0, 0]), float),
                box_inertia(float(e["mass"]), e.get("size", [0.01, 0.01, 0.01])))
        set_inertial(link, *combine([cur, part] if cur else [part]))
        rep.ok(f"added {e.get('name', 'extra')} {float(e['mass']):.3f} kg to {e['link']}")
    total = spec.get("total")
    if total:
        current = sum(get_inertial(link)[0] for link in links.values() if link.find("inertial") is not None)
        k = float(total) / current
        for link in links.values():
            if link.find("inertial") is not None:
                m, com, I = get_inertial(link)
                set_inertial(link, m * k, com, I * k)
        rep.ok(f"all masses scaled by {k:.3f} to a total of {float(total):.3f} kg")


def add_feet(robot, spec, rep):
    if not spec:
        return
    links = {link.get("name") for link in robot.iter("link")}
    added = []
    for leg in LEGS:
        if f"{leg}_foot" in links or f"{leg}_shank" not in links:
            continue
        foot = ET.SubElement(robot, "link", name=f"{leg}_foot")
        r = float(spec.get("radius", 0.01))
        m = float(spec.get("mass", 0.002))
        set_inertial(foot, m, np.zeros(3), np.eye(3) * 0.4 * m * r * r)
        j = ET.SubElement(robot, "joint", name=f"{leg}_foot_fixed", type="fixed")
        ET.SubElement(j, "parent", link=f"{leg}_shank")
        ET.SubElement(j, "child", link=f"{leg}_foot")
        ET.SubElement(j, "origin", xyz=fmt(spec.get("xyz", [0, 0, 0])), rpy="0 0 0")
        added.append(leg)
    if added:
        rep.ok(f"added foot contact links ({', '.join(added)}) at {spec.get('xyz')} in the shank, "
               f"r = {float(spec.get('radius', 0.01))*1e3:.0f} mm")


def _mesh_vertices(link, src_urdf, mesh_dirs):
    """All visual mesh vertices of a link in link coordinates (or None)."""
    pts = []
    for vis in link.findall("visual"):
        mesh = vis.find("geometry/mesh")
        if mesh is None:
            continue
        path = resolve_mesh(mesh.get("filename"), src_urdf, mesh_dirs)
        if path is None:
            continue
        v = read_stl(path)
        if not len(v):
            continue
        v = v * vec(mesh.get("scale"), "1 1 1")
        T = origin_tf(vis)
        pts.append(v @ T[:3, :3].T + T[:3, 3])
    return np.vstack(pts) if pts else None


def make_collisions(robot, spec, feet, src_urdf, mesh_dirs, rep):
    spec = spec or {}
    mode = spec.get("mode", "boxes")
    if mode == "keep":
        rep.ok("collision geometry kept as exported")
        return
    scale = float(spec.get("box_scale", 0.9))
    # the shank box ends this far above the foot ball center: the real shank tapers toward the
    # ball, a full-width box would touch the ground with its corner when the shank is tilted
    shank_clearance = float(spec.get("shank_clearance", 0.5 * float((feet or {}).get("radius", 0.01))))
    foot_r = float((feet or {}).get("radius", 0.01))
    foot_z = float(((feet or {}).get("xyz") or [0, 0, 0])[2])
    n = 0
    for link in robot.iter("link"):
        name = link.get("name")
        if name.endswith("_foot"):
            for c in link.findall("collision"):
                link.remove(c)
            col = ET.SubElement(link, "collision", name=f"{name}_sphere")
            ET.SubElement(col, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(col, "geometry"), "sphere", radius=f"{foot_r:g}")
            continue
        if mode == "mesh":
            continue
        v = _mesh_vertices(link, src_urdf, mesh_dirs)
        if v is None:
            continue
        if name.endswith("_shank") and feet:
            v = v[v[:, 2] > foot_z + shank_clearance]   # the foot ball gets its own sphere
        if not len(v):
            continue
        lo, hi = v.min(0), v.max(0)
        for c in link.findall("collision"):
            link.remove(c)
        col = ET.SubElement(link, "collision", name=f"{name}_box")
        ET.SubElement(col, "origin", xyz=fmt((lo + hi) / 2), rpy="0 0 0")
        ET.SubElement(ET.SubElement(col, "geometry"), "box", size=fmt((hi - lo) * scale))
        n += 1
    rep.ok(f"collisions: {n} box(es) from the mesh bounding boxes (x{scale}), sphere per foot"
           if mode == "boxes" else "collisions: CAD meshes kept, sphere per foot")


def resolve_mesh(filename: str, src_urdf: Path, mesh_dirs: list[Path]) -> Path | None:
    cands = []
    if filename.startswith("package://"):
        rel = filename[len("package://"):].split("/", 1)[-1]
        cands += [src_urdf.parent.parent / rel, src_urdf.parent / rel]
    elif filename.startswith("file://"):
        cands.append(Path(filename[len("file://"):]))
    else:
        cands.append(src_urdf.parent / filename)
    cands += [d / Path(filename).name for d in mesh_dirs]
    return next((c for c in cands if c.is_file()), None)


def import_meshes(robot, src_urdf, out_meshes, package, mesh_dirs, rep, write):
    used = []
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        src = resolve_mesh(fn, src_urdf, mesh_dirs)
        if src is None:
            rep.error(f"mesh not found: {fn}")
            continue
        if src.stat().st_size <= 84:
            rep.warn(f"mesh {src.name} is empty")
        used.append(src)
        mesh.set("filename", f"package://{package}/meshes/{src.name}")
    if write:
        out_meshes.mkdir(parents=True, exist_ok=True)
        keep = {s.name for s in used}
        for old in out_meshes.iterdir():   # no stale meshes from an earlier model
            if old.is_file() and old.name not in keep:
                old.unlink()
        for src in used:
            dst = out_meshes / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
    rep.ok(f"{len(used)} mesh reference(s) -> package://{package}/meshes/")


def add_imu(robot, cfg, rep):
    imu = cfg.get("imu")
    if not imu:
        return
    name = imu.get("frame", "imu_link")
    if any(link.get("name") == name for link in robot.findall("link")):
        return
    ET.SubElement(robot, "link", name=name)
    j = ET.SubElement(robot, "joint", name=f"{name}_joint", type="fixed")
    ET.SubElement(j, "parent", link=cfg["description"]["base_link"])
    ET.SubElement(j, "child", link=name)
    ET.SubElement(j, "origin", xyz=fmt(imu["xyz"]), rpy=fmt(imu["rpy"]))
    rep.ok(f"added {name} at xyz {imu['xyz']} rpy {imu['rpy']}")


# ----------------------------------------------------------------------------- checks
def validate(robot, cfg, rep):
    links = {link.get("name"): link for link in robot.iter("link")}
    joints = {j.get("name"): j for j in robot.iter("joint")}
    base = cfg["description"]["base_link"]

    missing = [n for n in [base] + [f"{leg}_{s}" for leg in LEGS for s in SEGMENTS] if n not in links]
    if missing:
        rep.error(f"missing links: {missing}  (check rename/feet in model/import.yaml)")
    missing_j = [j["name"] for j in cfg["joints"] if j["name"] not in joints]
    if missing_j:
        rep.error(f"missing joints: {missing_j}  (check rename in model/import.yaml)")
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
            axis = vec(j.find("axis").get("xyz") if j.find("axis") is not None else None, "1 0 0")
            axis_world = (T[j.find("parent").get("link")] @ origin_tf(j))[:3, :3] @ axis
            axis_world /= max(np.linalg.norm(axis_world), 1e-12)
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

    for name in [f"{leg}_{s}" for leg in LEGS for s in SEGMENTS]:
        R = T[name][:3, :3]
        if not np.allclose(R, np.eye(3), atol=1e-3):
            ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            rep.warn(f"{name}: frame rotated {ang:.2f} deg against {base} at q=0 (should be parallel)")

    for leg in LEGS:
        hip, foot = T[f"{leg}_hip"][:3, 3], T[f"{leg}_foot"][:3, 3]
        if foot[2] > hip[2] - 0.1:
            rep.error(f"{leg}_foot is not >= 0.1 m below the hip at q=0 (legs must point straight down)")
        sx, sy = LEG_SIGN[leg]
        if np.sign(hip[0]) != sx or np.sign(hip[1]) != sy:
            rep.error(f"{leg}_hip at {np.round(hip, 3)} is on the wrong side (+x forward, +y left)")
    ref = {s: T[f"LF_{s}"][:3, 3] for s in SEGMENTS}
    worst, worst_at = 0.0, ""
    for leg in LEGS[1:]:
        sx, sy = LEG_SIGN[leg]
        for s in SEGMENTS:
            d = float(np.abs(T[f"{leg}_{s}"][:3, 3] - ref[s] * [sx, sy, 1]).max())
            if d > worst:
                worst, worst_at = d, f"{leg}_{s}"
    (rep.ok if worst < 0.002 else rep.warn)(
        f"leg frame symmetry: max deviation {worst*1e3:.2f} mm{f' ({worst_at})' if worst >= 0.002 else ''}")

    total, masses = 0.0, {}
    for name, link in links.items():
        if link.find("inertial") is None:
            if name in [f"{leg}_{s}" for leg in LEGS for s in SEGMENTS] + [base]:
                rep.error(f"{name}: no <inertial>")
            continue
        m, _, I = get_inertial(link)
        masses[name] = m
        total += m
        ev = np.linalg.eigvalsh(I)
        if m <= 0 or ev.min() <= 0:
            rep.error(f"{name}: mass {m} / inertia eigenvalues {ev} must be > 0")
        elif ev[0] + ev[1] < ev[2] * (1 - 1e-3):
            rep.error(f"{name}: inertia violates the triangle inequality {ev} (wrong units? kg*m^2!)")
    (rep.ok if 1.0 <= total <= 4.0 else rep.warn)(f"total mass {total:.3f} kg")
    rep.info("        " + "  ".join(f"{s} {np.mean([masses.get(f'{leg}_{s}', 0) for leg in LEGS])*1e3:.0f} g"
                                   for s in SEGMENTS) + f"  base_link {masses.get(base, 0)*1e3:.0f} g")
    for s in SEGMENTS:
        ms = [masses.get(f"{leg}_{s}", 0) for leg in LEGS]
        if (max(ms) - min(ms)) / max(max(ms), 1e-9) > 0.1:
            rep.warn(f"{s} masses differ by more than 10 % between legs: {np.round(ms, 4)}")

    for leg in LEGS:
        if not any(c.find("geometry/sphere") is not None for c in links[f"{leg}_foot"].findall("collision")):
            rep.warn(f"{leg}_foot has no sphere collision")
    mesh_coll = [n for n, link in links.items()
                 if any(c.find("geometry/mesh") is not None for c in link.findall("collision"))]
    if mesh_coll:
        rep.warn(f"mesh collision geometry on {len(mesh_coll)} link(s) - slow in RL (collisions.mode: boxes)")


# ----------------------------------------------------------------------------- main
def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def run_import(recipe_path: Path, cfg: dict, rep: Report, write: bool, out: Path):
    recipe = yaml.safe_load(recipe_path.read_text()) or {}
    src = (recipe_path.parent / recipe["source"]).resolve()
    rep.info(f"import {_rel(src)} with {_rel(recipe_path)}")
    robot = ET.parse(src).getroot()
    robot.set("name", cfg["robot"])
    mesh_dirs = [src.parent.parent / "meshes"]

    rename(robot, recipe.get("rename") or {}, rep)
    apply_fixes(robot, recipe.get("fixes") or {}, rep)
    set_limits(robot, cfg, recipe.get("joint_limits"), rep)
    adjust_masses(robot, recipe.get("masses"), rep)
    add_feet(robot, recipe.get("feet"), rep)
    make_collisions(robot, recipe.get("collisions"), recipe.get("feet"), src, mesh_dirs, rep)
    import_meshes(robot, src, out.parent.parent / "meshes", cfg["description"]["package"], mesh_dirs, rep, write)
    add_imu(robot, cfg, rep)
    return robot, src


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", type=Path, default=ROOT / "model" / "import.yaml")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "robot.yaml")
    ap.add_argument("--out", type=Path, help="default: description.urdf from config/robot.yaml")
    ap.add_argument("--validate", type=Path, metavar="URDF", help="only check an existing URDF")
    ap.add_argument("--check-only", action="store_true", help="import and check, write nothing")
    ap.add_argument("--no-mujoco", action="store_true", help="do not write sim/mujoco/mcdog.xml")
    ap.add_argument("--force", action="store_true", help="write even if checks fail")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text())
    out = a.out or ROOT / cfg["description"]["urdf"]
    rep = Report()
    if a.validate:
        rep.info(f"validate {_rel(a.validate)}")
        robot = ET.parse(a.validate).getroot()
        validate(robot, cfg, rep)
        print(rep.text())
        sys.exit(1 if rep.errors else 0)

    robot, src = run_import(a.recipe, cfg, rep, write=False, out=out)
    validate(robot, cfg, rep)
    print(rep.text())
    if a.check_only:
        sys.exit(1 if rep.errors else 0)
    if rep.errors and not a.force:
        sys.exit("not written - fix the errors (model/import.yaml or the CAD export) or pass --force")

    # second pass with writing enabled (copies meshes), same result as the checked one
    rep_w = Report()
    robot, src = run_import(a.recipe, cfg, rep_w, write=True, out=out)
    ET.indent(robot, space="  ")
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    header = (f'<?xml version="1.0"?>\n<!-- Generated by tools/import_urdf.py from {_rel(src)} '
              f"with model/import.yaml on {stamp}.\n"
              "     Do not edit by hand: change the CAD export or the recipe and re-import. -->\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + ET.tostring(robot, encoding="unicode") + "\n")
    out.with_suffix(".report.txt").write_text(rep.text() + "\n")
    print(f"wrote {_rel(out)}")
    if not a.no_mujoco:
        sys.path.insert(0, str(ROOT / "tools"))
        import urdf_to_mjcf

        print(f"wrote {_rel(urdf_to_mjcf.convert(out, a.config))}")


if __name__ == "__main__":
    main()
