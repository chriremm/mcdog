"""Kinematic skeleton of the robot for the 3D preview in the web app.

Read from the robot description URDF: for every leg the chain of joint origins and
axes (HAA -> HFE -> KFE -> foot) and the body box. The browser computes the forward
kinematics itself, so the preview works for any pose, also ones not sent to the robot.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

LEGS = ("LF", "RF", "LH", "RH")


def _vec(s: str | None, default: str = "0 0 0") -> list[float]:
    return [float(v) for v in (s or default).split()]


def skeleton(urdf_path: Path) -> dict:
    root = ET.parse(urdf_path).getroot()
    joints = {j.find("child").get("link"): j for j in root.iter("joint")}
    legs = {}
    for leg in LEGS:
        chain = []
        for seg in ("hip", "thigh", "shank", "foot"):
            j = joints.get(f"{leg}_{seg}")
            if j is None:
                break
            o = j.find("origin")
            ax = j.find("axis")
            chain.append({
                "joint": j.get("name"),
                "type": j.get("type"),
                "xyz": _vec(o.get("xyz") if o is not None else None),
                "rpy": _vec(o.get("rpy") if o is not None else None),
                "axis": _vec(ax.get("xyz") if ax is not None else None, "1 0 0"),
            })
        legs[leg] = chain
    body = {"center": [0.0, 0.0, 0.02], "size": [0.2, 0.1, 0.04]}
    for link in root.iter("link"):
        if link.get("name") == "base_link":
            for c in link.findall("collision"):
                box = c.find("geometry/box")
                if box is not None:
                    o = c.find("origin")
                    body = {"center": _vec(o.get("xyz") if o is not None else None), "size": _vec(box.get("size"))}
                    break
    return {"legs": legs, "body": body}
