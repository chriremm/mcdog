"""Shaded previews of the CAD output (STL) with matplotlib. python render.py"""
import struct, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import model as M
import params as P


def read_stl(path):
    data = open(path, "rb").read()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, l.split()[1:4])) for l in data.decode().splitlines() if l.strip().startswith("vertex")]
        return np.array(v).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    a = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(float)


def shade(tri, base, light=np.array([0.4, -0.5, 0.8])):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    k = 0.35 + 0.65 * np.clip(np.abs(n @ (light / np.linalg.norm(light))), 0, 1)
    return np.clip(np.outer(k, base), 0, 1)


def draw(ax, tri, color, alpha=1.0):
    ax.add_collection3d(Poly3DCollection(tri, facecolors=shade(tri, np.array(color)), edgecolor="none", alpha=alpha))


def setup(ax, pts, el, az, title):
    lo, hi = pts.min(0), pts.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(el, az); ax.set_axis_off(); ax.set_title(title, fontsize=9)


COL = {"PLA": (0.20, 0.45, 0.80), "SERVO": (0.12, 0.12, 0.12), "TPU": (0.25, 0.25, 0.25)}


def parts_sheet(out="build/parts.png"):
    names = ["body_tray", "body_fork_front", "hip_block_LF", "cover_HAA_LF",
             "thigh_half_horn", "thigh_half_idler", "shank", "cover_servo"]
    fig = plt.figure(figsize=(16, 8))
    for i, n in enumerate(names):
        tri = read_stl(f"cad_out/parts/{n}.stl")
        ax = fig.add_subplot(2, 4, i + 1, projection="3d")
        draw(ax, tri, COL["TPU" if "TPU" in n else "PLA"])
        setup(ax, tri.reshape(-1, 3), 25, -55, n)
    plt.tight_layout(); plt.savefig(out, dpi=100); plt.close(fig)


def assembly(q, out, title):
    links, joints = M.build()
    T = M.fk(joints, q)
    fig = plt.figure(figsize=(16, 5.2))
    views = ((22, -58, "iso"), (0, -90, "side"), (90, -90, "top"), (0, 0, "front"))
    allp = []
    meshes = []
    for name in links:
        tri = read_stl(f"cad_out/meshes/{name}.stl") / 1000.0
        Tn = T[name]
        tri = tri @ Tn[:3, :3].T + Tn[:3, 3]
        col = COL["TPU"] if name.endswith("foot") else COL["PLA"]
        meshes.append((tri, col, 0.55 if name == "base_link" else 1.0))
        allp.append(tri.reshape(-1, 3))
    allp = np.vstack(allp)
    for k, (el, az, t) in enumerate(views):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        for tri, col, a in meshes:
            draw(ax, tri, col, a)
        for j in joints:
            if j.type != "revolute":
                continue
            o = T[j.child][:3, 3]
            a = T[j.child][:3, :3] @ np.array(j.axis) * 0.04
            ax.plot(*np.stack([o - a, o + a]).T, color="orange", lw=1.2)
        setup(ax, allp, el, az, t)
    fig.suptitle(title + "  (orange = joint axes)", fontsize=10)
    plt.tight_layout(); plt.savefig(out, dpi=100); plt.close(fig)


if __name__ == "__main__":
    parts_sheet()
    assembly(M.pose({"HAA": 0, "HFE": 0, "KFE": 0}), "build/assembly_zero.png", "Zero configuration")
    assembly(M.pose(P.STAND), "build/assembly_stand.png", "Stand pose")
    print("ok")
