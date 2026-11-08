#!/usr/bin/env python3
"""Wireframe assets for the website (site/): feature edges of the robot's meshes + its kinematics.

    python tools/site_assets.py                    # -> site/assets/mcdog_model.json + mcdog_edges.bin
    python tools/site_assets.py --angle 25         # more lines (smaller = more edges)

For every link with a mesh in the URDF the edges where the surface bends by more than
``--angle`` degrees (plus open boundaries) are kept: the outline / X-ray look, a fraction of the
triangles. Coordinates are in the link frame (visual origin applied), quantized to int16 per
link (bounding box / 65535, a few micrometres). The JSON holds the kinematic tree (joints with
origin xyz / rpy, axis, parent, child) so the page can pose the robot from joint angles; the
gait comes from sim/isaaclab/scripts/record_motion.py (site/assets/gait.json).
"""
from __future__ import annotations

import argparse
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "ros2/mcdog_description/urdf/mcdog.urdf"
MESHES = ROOT / "ros2/mcdog_description/meshes"


def read_stl(path: Path) -> np.ndarray:
    """Triangles (n, 3, 3) from a binary or ASCII STL."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * n:
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n, offset=84)
        return rec["v"].reshape(-1, 3, 3).astype(np.float64)
    verts = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines()
             if ln.strip().startswith("vertex")]
    return np.array(verts, dtype=np.float64).reshape(-1, 3, 3)


def feature_edges(tris: np.ndarray, angle_deg: float, weld: float = 1e-5) -> np.ndarray:
    """Segments (m, 2, 3): edges between faces bending more than angle_deg, and boundary edges."""
    v = tris.reshape(-1, 3)
    keys = np.round(v / weld).astype(np.int64)
    uniq, idx = np.unique(keys, axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    pos = np.zeros((len(uniq), 3))
    np.add.at(pos, idx.ravel(), v)
    pos /= np.bincount(idx.ravel(), minlength=len(uniq))[:, None]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(n, axis=1)
    ok = area > 1e-14                                      # drop degenerate triangles
    idx, n = idx[ok], n[ok] / area[ok, None]
    e = np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]])
    face = np.tile(np.arange(len(idx)), 3)
    e.sort(axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, face = e[order], face[order]
    same = np.all(e[1:] == e[:-1], axis=1)
    starts = np.flatnonzero(np.concatenate([[True], ~same]))
    counts = np.diff(np.append(starts, len(e)))
    keep = []
    cos_t = np.cos(np.radians(angle_deg))
    for s, c in zip(starts, counts):
        if c == 1:
            keep.append(s)                                   # open boundary
        elif c == 2 and np.dot(n[face[s]], n[face[s + 1]]) < cos_t:
            keep.append(s)                                   # crease
        elif c > 2:
            keep.append(s)                                   # non-manifold: draw it
    seg = pos[e[keep]]
    length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    return seg[length > 2e-4]                              # sub-0.2 mm slivers add nothing


def rpy_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def vec(s: str | None, default=(0.0, 0.0, 0.0)) -> list[float]:
    return [float(x) for x in s.split()] if s else list(default)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", type=Path, default=URDF)
    ap.add_argument("--angle", type=float, default=30.0, help="crease angle in degrees")
    ap.add_argument("--out", type=Path, default=ROOT / "site/assets")
    a = ap.parse_args()

    robot = ET.parse(a.urdf).getroot()
    a.out.mkdir(parents=True, exist_ok=True)
    blob, links, total = bytearray(), {}, 0
    for link in robot.iter("link"):
        name = link.get("name")
        mesh = link.find("visual/geometry/mesh")
        if mesh is None:
            links[name] = None
            continue
        org = link.find("visual/origin")
        xyz = vec(org.get("xyz") if org is not None else None)
        rpy = vec(org.get("rpy") if org is not None else None)
        scale = vec(mesh.get("scale"), (1.0, 1.0, 1.0))
        tris = read_stl(MESHES / Path(mesh.get("filename")).name) * np.array(scale)
        seg = feature_edges(tris, a.angle) @ rpy_matrix(rpy).T + np.array(xyz)
        pts = seg.reshape(-1, 3)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        center, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
        q = np.clip(np.round((pts - center) / half * 32767), -32767, 32767).astype("<i2")
        links[name] = {"offset": len(blob), "segments": len(seg),
                       "center": [round(v, 6) for v in center], "half": [round(v, 6) for v in half]}
        blob += q.tobytes()
        total += len(seg)
        print(f"  {name:12s} {len(tris):7d} triangles -> {len(seg):6d} edges")
    joints = []
    for j in robot.iter("joint"):
        org = j.find("origin")
        axis = j.find("axis")
        lim = j.find("limit")
        joints.append({"name": j.get("name"), "type": j.get("type"),
                       "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                       "xyz": vec(org.get("xyz") if org is not None else None),
                       "rpy": vec(org.get("rpy") if org is not None else None),
                       "axis": vec(axis.get("xyz") if axis is not None else None, (1.0, 0.0, 0.0)),
                       "limit": [float(lim.get("lower", 0)), float(lim.get("upper", 0))] if lim is not None else None})
    (a.out / "mcdog_edges.bin").write_bytes(bytes(blob))
    model = {"robot": robot.get("name"), "root": "base_link", "angle_deg": a.angle,
             "edges": "mcdog_edges.bin", "links": links, "joints": joints}
    (a.out / "mcdog_model.json").write_text(json.dumps(model, separators=(",", ":")))
    print(f"wrote {a.out / 'mcdog_edges.bin'}: {total} edges, {len(blob) / 1e6:.2f} MB "
          f"(+ mcdog_model.json, {len(joints)} joints)")


if __name__ == "__main__":
    main()
