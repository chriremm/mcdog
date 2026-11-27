#!/usr/bin/env python3
"""Solid 3D model of the robot for the web app (robot3d.js): the URDF meshes, decimated, with
crease-aware normals (smooth over round parts, sharp at edges), plus the kinematic tree.

    python tools/app_mesh.py                 # -> python/mcdog/web/static/robot/mcdog_mesh.{json,bin}
    python tools/app_mesh.py --keep 0.3      # more triangles (bigger file, rounder parts)

Per link with a mesh: int16 vertex positions in the link frame (bounding box / 65535), int8
normals, uint16 (or uint32) triangle indices. The JSON holds the links' offsets and the joints
(origin xyz / rpy, axis, parent, child), the same tree as tools/site_assets.py writes for the
website. Run again after a new CAD import (tools/import_urdf.py). Needs fast-simplification.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_assets import MESHES, ROOT, URDF, quantize, read_stl, rpy_matrix, vec, weld  # noqa: E402


def solid_mesh(tris: np.ndarray, keep: float, crease_deg: float):
    """Decimated mesh with a normal per corner (averaged over the faces around the vertex that bend
    less than crease_deg from this one), welded again by (position, normal): (points, normals, faces)."""
    import fast_simplification

    pts, faces = weld(tris)
    if keep < 1.0 and len(faces) > 2000:
        pts, faces = fast_simplification.simplify(pts.astype(np.float32), faces.astype(np.int32),
                                                  target_reduction=1.0 - keep)
        pts = pts.astype(np.float64)
    t = pts[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1)
    ok = area > 1e-14
    faces, n, area = faces[ok], n[ok] / area[ok, None], area[ok]
    cv, cf = faces.ravel(), np.repeat(np.arange(len(faces)), 3)
    o = np.argsort(cv, kind="stable")
    cv, cf = cv[o], cf[o]
    starts = np.flatnonzero(np.concatenate([[True], cv[1:] != cv[:-1]]))
    cnt = np.diff(np.append(starts, len(cv)))
    grp = np.repeat(np.arange(len(starts)), cnt)
    reps = cnt[grp]
    i = np.repeat(np.arange(len(cv)), reps)
    first = np.repeat(np.cumsum(reps) - reps, reps)
    j = starts[grp[i]] + (np.arange(len(i)) - first)
    w = np.where(np.einsum("ij,ij->i", n[cf[i]], n[cf[j]]) > np.cos(np.radians(crease_deg)), area[cf[j]], 0.0)
    acc = np.zeros((len(cv), 3))
    np.add.at(acc, i, n[cf[j]] * w[:, None])
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    cn = np.zeros((len(faces), 3, 3))
    corner = np.tile(np.arange(3), len(faces))[o]
    cn[cf, corner] = acc
    # weld corners with the same vertex and (nearly) the same normal
    q = np.round(cn.reshape(-1, 3) * 64).astype(np.int64)
    key = np.concatenate([faces.reshape(-1, 1), q], axis=1)
    uniq, idx = np.unique(key, axis=0, return_inverse=True)
    nrm = np.zeros((len(uniq), 3))
    np.add.at(nrm, idx.ravel(), cn.reshape(-1, 3))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return pts[uniq[:, 0]], nrm, idx.reshape(-1, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", type=Path, default=URDF)
    ap.add_argument("--keep", type=float, default=0.3, help="share of triangles kept")
    ap.add_argument("--crease", type=float, default=35.0, help="crease angle in degrees")
    ap.add_argument("--out", type=Path, default=ROOT / "python/mcdog/web/static/robot")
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
        xyz = np.array(vec(org.get("xyz") if org is not None else None))
        R = rpy_matrix(vec(org.get("rpy") if org is not None else None))
        tris = read_stl(MESHES / Path(mesh.get("filename")).name) * np.array(vec(mesh.get("scale"), (1.0, 1.0, 1.0)))
        pts, nrm, faces = solid_mesh(tris, a.keep, a.crease)
        pts, nrm = pts @ R.T + xyz, nrm @ R.T
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        center, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
        info = {"vertices": len(pts), "triangles": len(faces),
                "center": [round(float(v), 6) for v in center], "half": [round(float(v), 6) for v in half]}
        info["pos"] = len(blob)
        blob += quantize(pts, center, half).tobytes()
        info["nrm"] = len(blob)
        # normals of the normalized (int16) shape: n * half; the mesh scale (half) brings them back
        nq = nrm * half
        nq /= np.maximum(np.linalg.norm(nq, axis=1, keepdims=True), 1e-12)
        blob += np.clip(np.round(nq * 127), -127, 127).astype(np.int8).tobytes()
        while len(blob) % 4:
            blob += b"\0"                                    # aligned index views
        info["idx"] = len(blob)
        info["wide"] = len(pts) > 65535
        blob += faces.astype("<u4" if info["wide"] else "<u2").tobytes()
        while len(blob) % 4:
            blob += b"\0"
        links[name] = info
        total += len(faces)
        print(f"  {name:12s} {len(tris):7d} -> {len(faces):6d} triangles, {len(pts):6d} vertices")
    joints = []
    for j in robot.iter("joint"):
        org, axis, lim = j.find("origin"), j.find("axis"), j.find("limit")
        joints.append({"name": j.get("name"), "type": j.get("type"),
                       "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                       "xyz": vec(org.get("xyz") if org is not None else None),
                       "rpy": vec(org.get("rpy") if org is not None else None),
                       "axis": vec(axis.get("xyz") if axis is not None else None, (1.0, 0.0, 0.0)),
                       "limit": [float(lim.get("lower", 0)), float(lim.get("upper", 0))] if lim is not None else None})
    (a.out / "mcdog_mesh.bin").write_bytes(bytes(blob))
    (a.out / "mcdog_mesh.json").write_text(json.dumps(
        {"robot": robot.get("name"), "root": "base_link", "data": "mcdog_mesh.bin", "links": links, "joints": joints},
        separators=(",", ":")))
    print(f"wrote {a.out / 'mcdog_mesh.bin'}: {total} triangles, {len(blob) / 1e6:.2f} MB (+ mcdog_mesh.json)")


if __name__ == "__main__":
    main()
