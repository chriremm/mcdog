"""Exact interference check (OpenCascade booleans) at the zero pose:
printed parts vs real vendor servos, for one leg + body. python tools_interference.py"""
import itertools, numpy as np
import cad, model as M
from build123d import Pos

links, joints, parts, per_link, servos = cad.build_all()
T = M.fk(joints, {})
items = []
for ln in ["base_link", "LF_hip", "LF_thigh", "LF_shank", "LF_foot"]:
    off = Pos(*(T[ln][:3, 3] * 1000))
    for i, s in enumerate(per_link[ln]):
        for j, so in enumerate(s.solids()):
            items.append((f"{ln}:print{i}.{j}", off * so))
    for i, s in enumerate(servos[ln]):
        items.append((f"{ln}:servo{i}", off * s))


def disjoint(a, b):
    return (a.min.X > b.max.X or b.min.X > a.max.X or a.min.Y > b.max.Y or b.min.Y > a.max.Y
            or a.min.Z > b.max.Z or b.min.Z > a.max.Z)


bad = []
for (a, sa), (b, sb) in itertools.combinations(items, 2):
    if a.split(":")[0] == b.split(":")[0] and "print" in a and "print" in b:
        continue                               # same link printed parts: designed to touch
    if "servo" in a and "servo" in b:
        continue                               # vendor model internals
    if disjoint(sa.bounding_box(), sb.bounding_box()):
        continue
    try:
        r = sa & sb
        v = r.volume if r is not None else 0.0     # empty intersection -> None
    except Exception:
        v = -1
    if v > 0.5 or v < 0:
        bad.append((round(v, 2), a, b))
for x in sorted(bad, reverse=True):
    print(x)
print("overlapping pairs (>0.5 mm3):", len(bad))
