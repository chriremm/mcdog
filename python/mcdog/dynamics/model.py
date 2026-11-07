"""Rigid-body model of mcdog read from the URDF (the single source of the mechanics).

The robot is a floating-base tree (S7 p5-6): the base ``base_link`` plus four legs with three
revolute joints each (HAA about +x, HFE and KFE about +y, docs/conventions.md) and a fixed
foot. Generalized coordinates and velocities as in the lecture (S7 p6, p20):

    q = (I_r_IB, xi_IB, q_j)      in R^3 x SO(3) x R^12   (n_q = 19, quaternion (w, x, y, z))
    u = (I_v_B, B_omega_IB, q_j_dot)                      (n_u = 18)

``I`` is the world frame, ``B`` = ``base_link``. This is exactly MuJoCo's layout of a free joint
(``qpos``: position, quaternion; ``qvel``: world linear velocity, body angular velocity), only
the joint order differs: here the canonical order of ``config/robot.yaml`` (LF, RF, LH, RH x HAA,
HFE, KFE), MuJoCo uses the body order of the MJCF. Map by name (``mujoco_index``).

The servo's reflected rotor inertia (``armature``, ~0.048 kg m^2 for the 345:1 gearbox) is not
part of the URDF links but dominates the joint-space inertia. It is added to the diagonal of
``M`` (as MuJoCo does) unless ``armature=0`` is asked for.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from mcdog.config import JOINT_TYPES, LEGS, repo_root
from mcdog.dynamics.rotations import rpy_to_rotmat

G_ACC = np.array([0.0, 0.0, -9.81])   # I_g_acc, as in MuJoCo and Isaac Lab


@dataclass
class Body:
    """One link. Frame k sits on the joint axis (URDF child frame)."""
    name: str
    parent: int                 # index of the parent body, -1 for the base
    joint: str | None           # joint to the parent
    joint_type: str             # "floating" (base), "revolute" or "fixed"
    p_r_pk: np.ndarray          # origin of frame k in the parent frame
    C_pk0: np.ndarray           # rotation parent -> k at q = 0 (URDF rpy)
    k_n: np.ndarray             # joint axis in frame k (unit vector, zero if not revolute)
    q_index: int | None         # index in q_j (canonical joint order), None if not actuated
    mass: float
    k_r_ks: np.ndarray          # centre of mass in frame k
    k_Theta_s: np.ndarray       # inertia about the CoM, in frame k
    limits: tuple[float, float] = (-np.pi, np.pi)
    effort: float = 0.0
    chain: list[int] = field(default_factory=list)   # revolute bodies from the base to this body


@dataclass
class Leg:
    name: str                   # LF, RF, LH, RH
    joints: list[int]           # indices in q_j of HAA, HFE, KFE
    bodies: list[int]           # hip, thigh, shank (bodies driven by HAA, HFE, KFE)
    foot: int                   # foot body


@dataclass
class RobotModel:
    bodies: list[Body]
    joint_names: list[str]
    legs: dict[str, Leg]
    armature: np.ndarray        # per joint, kg m^2
    g_acc: np.ndarray = field(default_factory=lambda: G_ACC.copy())

    @property
    def n_j(self) -> int:
        return len(self.joint_names)

    @property
    def n_u(self) -> int:
        return 6 + self.n_j

    @property
    def n_q(self) -> int:
        return 7 + self.n_j

    @property
    def total_mass(self) -> float:
        return float(sum(b.mass for b in self.bodies))

    def body(self, name: str) -> int:
        for i, b in enumerate(self.bodies):
            if b.name == name:
                return i
        raise KeyError(name)

    @property
    def S(self) -> np.ndarray:
        """Selection matrix ``S = [0_{nj x 6}  I_{nj}]``, ``u_j = S u`` (S7 p20)."""
        return np.hstack([np.zeros((self.n_j, 6)), np.eye(self.n_j)])

    def joint_limits(self) -> np.ndarray:
        lim = np.zeros((self.n_j, 2))
        for b in self.bodies:
            if b.q_index is not None:
                lim[b.q_index] = b.limits
        return lim

    def q_from_joints(self, q_j, I_r_IB=(0.0, 0.0, 0.0), xi_IB=(1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
        return np.concatenate([np.asarray(I_r_IB, float), np.asarray(xi_IB, float), np.asarray(q_j, float)])

    def pose(self, name: str, config: dict | None = None) -> np.ndarray:
        """Named pose of ``config/robot.yaml -> poses`` as q_j (canonical order)."""
        poses = (config or _load_yaml())["poses"][name]
        return np.array([float(poses.get(j, poses.get(j.split("_")[1], 0.0))) for j in self.joint_names])

    def mujoco_index(self, mj_model) -> tuple[np.ndarray, np.ndarray]:
        """Index arrays ``(qpos_idx, qvel_idx)`` with ``q = qpos[qpos_idx]``, ``u = qvel[qvel_idx]``."""
        import mujoco
        qpos_idx, qvel_idx = list(range(7)), list(range(6))
        for name in self.joint_names:
            jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qpos_idx.append(int(mj_model.jnt_qposadr[jid]))
            qvel_idx.append(int(mj_model.jnt_dofadr[jid]))
        return np.array(qpos_idx), np.array(qvel_idx)


def _load_yaml(path: Path | None = None) -> dict:
    path = path or repo_root() / "config" / "robot.yaml"
    return yaml.safe_load(Path(path).read_text())


def _vec(text: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.array(default, float)


def load_model(urdf: str | Path | None = None, config: str | Path | None = None,
               armature: float | np.ndarray | None = None) -> RobotModel:
    """Build the model from the URDF. Joint order and armature default to ``config/robot.yaml``."""
    cfg = _load_yaml(Path(config) if config else None)
    urdf = Path(urdf) if urdf else repo_root() / cfg["description"]["urdf"]
    root = ET.parse(urdf).getroot()
    base_name = cfg["description"].get("base_link", "base_link")
    joint_names = [j["name"] for j in cfg["joints"]]
    if armature is None:
        armature = float(cfg.get("actuator", {}).get("armature", 0.0))
    armature = np.broadcast_to(np.asarray(armature, float), (len(joint_names),)).copy()

    inertial = {}
    for link in root.findall("link"):
        el = link.find("inertial")
        if el is None:
            inertial[link.get("name")] = (0.0, np.zeros(3), np.zeros((3, 3)))
            continue
        org = el.find("origin")
        xyz = _vec(org.get("xyz") if org is not None else None)
        C = rpy_to_rotmat(_vec(org.get("rpy") if org is not None else None))
        a = el.find("inertia").attrib
        Th = np.array([[float(a["ixx"]), float(a["ixy"]), float(a["ixz"])],
                       [float(a["ixy"]), float(a["iyy"]), float(a["iyz"])],
                       [float(a["ixz"]), float(a["iyz"]), float(a["izz"])]])
        inertial[link.get("name")] = (float(el.find("mass").get("value")), xyz, C @ Th @ C.T)

    joints_by_parent: dict[str, list[ET.Element]] = {}
    for j in root.findall("joint"):
        joints_by_parent.setdefault(j.find("parent").get("link"), []).append(j)

    m0, r0, Th0 = inertial[base_name]
    bodies = [Body(base_name, -1, None, "floating", np.zeros(3), np.eye(3), np.zeros(3), None, m0, r0, Th0)]
    queue = [0]
    while queue:                                    # breadth first: parents before children
        k = queue.pop(0)
        for j in joints_by_parent.get(bodies[k].name, []):
            child = j.find("child").get("link")
            org = j.find("origin")
            jtype = j.get("type")
            if jtype not in ("revolute", "continuous", "fixed"):
                raise ValueError(f"joint {j.get('name')}: type {jtype} not supported")
            revolute = jtype != "fixed"
            n = _vec(j.find("axis").get("xyz")) if revolute and j.find("axis") is not None else np.zeros(3)
            if revolute:
                n = n / np.linalg.norm(n)
            lim = j.find("limit")
            name = j.get("name")
            m, r, Th = inertial[child]
            body = Body(child, k, name, "revolute" if revolute else "fixed",
                        _vec(org.get("xyz") if org is not None else None),
                        rpy_to_rotmat(_vec(org.get("rpy") if org is not None else None)),
                        n, joint_names.index(name) if revolute else None, m, r, Th,
                        (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else (-np.pi, np.pi),
                        float(lim.get("effort", 0.0)) if lim is not None else 0.0)
            if revolute and name not in joint_names:
                raise ValueError(f"joint {name} is not in config/robot.yaml -> joints")
            body.chain = list(bodies[k].chain) + ([len(bodies)] if revolute else [])
            bodies.append(body)
            queue.append(len(bodies) - 1)

    legs = {}
    for leg in LEGS:
        jidx = [joint_names.index(f"{leg}_{t}") for t in JOINT_TYPES]
        bidx = [next(i for i, b in enumerate(bodies) if b.q_index == ji) for ji in jidx]
        foot = next(i for i, b in enumerate(bodies) if b.name == f"{leg}_foot")
        legs[leg] = Leg(leg, jidx, bidx, foot)
    return RobotModel(bodies, joint_names, legs, armature)
