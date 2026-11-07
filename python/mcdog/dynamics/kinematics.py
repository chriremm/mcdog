"""Kinematics of mcdog in the lecture notation (S3, S4, S7.1-S7.2).

Floating base (whole robot, frame I):
    forward_kinematics(model, q)                 C_Ik, I_r_Ik, I_n_k for every body (S1 p14-15, S3 p15)
    point_jacobian(model, fk, k, k_r_kP)         I_J_P, I_J_R (3 x n_u) of a point on body k (S3 p25-26, S7 p7)
    point_jacobian_dot(...)                      their time derivatives (needed for J_dot u in every controller)
    contact_jacobian(model, q, feet)             J_c = stacked foot Jacobians (S7 p9, p13)
    com_position / com_jacobian                  whole-body centre of mass
    E_fb(q), integrate(model, q, u, dt)          u = E_fb q_dot (S7 p6)

Single leg, base frame B (the robot body fixed, e.g. on the stand):
    leg_fk, leg_jacobian, leg_ik                 closed form (S3 p15, S3 p25, S4 p10)
    leg_ik_numeric                               iterative IK with the damped pseudo-inverse (S4 p39)
    analytical_jacobian_rotation                 J_A,R = E_R^-1 J_R (S3 p19, p22)

Every Jacobian here is *geometric* (maps u to linear/angular velocity). For a point foot the
position part is also the analytical Jacobian of the Cartesian coordinates (E_P = I).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcdog.dynamics.model import RobotModel
from mcdog.dynamics.rotations import (
    C_x,
    E_euler_zyx,
    H_quat_body,
    quat_from_rotvec,
    quat_mult,
    quat_to_rotmat,
    skew,
)


@dataclass
class FK:
    """Pose of every body frame k in I, and the joint axes in I (zero for non-revolute bodies)."""
    C_Ik: np.ndarray     # (n_b, 3, 3)
    I_r_Ik: np.ndarray   # (n_b, 3)  origin of frame k
    I_n_k: np.ndarray    # (n_b, 3)  joint axis of body k


@dataclass
class Velocities:
    I_omega_k: np.ndarray   # (n_b, 3) angular velocity of body k
    I_v_k: np.ndarray       # (n_b, 3) velocity of the origin of frame k


def forward_kinematics(model: RobotModel, q) -> FK:
    """``T_Ik = T_IB T_B1 ... T_(k-1)k`` with ``T_(p)k = [C_pk0 C_axis(q_k), p_r_pk; 0 1]``."""
    q = np.asarray(q, float)
    nb = len(model.bodies)
    C = np.zeros((nb, 3, 3))
    r = np.zeros((nb, 3))
    n = np.zeros((nb, 3))
    C[0] = quat_to_rotmat(q[3:7] / np.linalg.norm(q[3:7]))
    r[0] = q[:3]
    for k in range(1, nb):
        b = model.bodies[k]
        p = b.parent
        C_pk = b.C_pk0
        if b.joint_type == "revolute":
            C_pk = C_pk @ _axis_rotation(b.k_n, q[7 + b.q_index])
        C[k] = C[p] @ C_pk
        r[k] = r[p] + C[p] @ b.p_r_pk
        if b.joint_type == "revolute":
            n[k] = C[k] @ b.k_n
    return FK(C, r, n)


def _axis_rotation(n, angle) -> np.ndarray:
    nx = skew(n)
    return np.eye(3) + np.sin(angle) * nx + (1 - np.cos(angle)) * nx @ nx


def body_velocities(model: RobotModel, fk: FK, u) -> Velocities:
    """Rigid body formulation (S3 p24): ``omega_k = omega_p + n_k q_k_dot``, ``v_k = v_p + omega_p x r_pk``."""
    u = np.asarray(u, float)
    nb = len(model.bodies)
    w = np.zeros((nb, 3))
    v = np.zeros((nb, 3))
    w[0] = fk.C_Ik[0] @ u[3:6]
    v[0] = u[:3]
    for k in range(1, nb):
        b = model.bodies[k]
        p = b.parent
        v[k] = v[p] + np.cross(w[p], fk.I_r_Ik[k] - fk.I_r_Ik[p])   # the joint origin is fixed in the parent
        w[k] = w[p] + (fk.I_n_k[k] * u[6 + b.q_index] if b.joint_type == "revolute" else 0.0)
    return Velocities(w, v)


def point_position(fk: FK, k: int, k_r_kP=(0.0, 0.0, 0.0)) -> np.ndarray:
    return fk.I_r_Ik[k] + fk.C_Ik[k] @ np.asarray(k_r_kP, float)


def point_jacobian(model: RobotModel, fk: FK, k: int, k_r_kP=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Geometric Jacobian of point P on body k, ``I_v_P = I_J_P u``, ``I_omega_k = I_J_R u``.

    Floating base (S7 p7): ``I_J_P = [I_3, -C_IB [B_r_BP]x, C_IB B_J_P,qj]`` and the joint
    columns of a revolute joint j (S3 p25-26): ``J_P,j = n_j x (r_P - r_j)``, ``J_R,j = n_j``.
    """
    I_r_P = point_position(fk, k, k_r_kP)
    J_P = np.zeros((3, model.n_u))
    J_R = np.zeros((3, model.n_u))
    C_IB = fk.C_Ik[0]
    J_P[:, :3] = np.eye(3)
    J_P[:, 3:6] = -skew(I_r_P - fk.I_r_Ik[0]) @ C_IB      # = -C_IB [B_r_BP]x
    J_R[:, 3:6] = C_IB
    for j in model.bodies[k].chain:
        col = 6 + model.bodies[j].q_index
        n = fk.I_n_k[j]
        J_P[:, col] = np.cross(n, I_r_P - fk.I_r_Ik[j])
        J_R[:, col] = n
    return J_P, J_R


def point_jacobian_dot(model: RobotModel, fk: FK, vel: Velocities, k: int,
                       k_r_kP=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Time derivatives ``dJ_P/dt``, ``dJ_R/dt`` along the motion ``u`` (``ddt`` of every column).

    ``d/dt n_j = omega_p(j) x n_j`` (the axis is fixed in the parent), ``d/dt r_j = v_j``,
    ``d/dt C_IB = [I_omega_B]x C_IB``.
    """
    I_r_P = point_position(fk, k, k_r_kP)
    I_v_P = vel.I_v_k[k] + np.cross(vel.I_omega_k[k], I_r_P - fk.I_r_Ik[k])
    dJ_P = np.zeros((3, model.n_u))
    dJ_R = np.zeros((3, model.n_u))
    C_IB = fk.C_Ik[0]
    wB = skew(vel.I_omega_k[0])
    dJ_P[:, 3:6] = -skew(I_v_P - vel.I_v_k[0]) @ C_IB - skew(I_r_P - fk.I_r_Ik[0]) @ wB @ C_IB
    dJ_R[:, 3:6] = wB @ C_IB
    for j in model.bodies[k].chain:
        col = 6 + model.bodies[j].q_index
        n = fk.I_n_k[j]
        n_dot = np.cross(vel.I_omega_k[model.bodies[j].parent], n)
        dJ_P[:, col] = np.cross(n_dot, I_r_P - fk.I_r_Ik[j]) + np.cross(n, I_v_P - vel.I_v_k[j])
        dJ_R[:, col] = n_dot
    return dJ_P, dJ_R


# ---------------------------------------------------------------- contacts (S7 p9-18)

def foot_bodies(model: RobotModel, feet=None) -> list[int]:
    feet = list(model.legs) if feet is None else list(feet)
    return [model.legs[f].foot for f in feet]


def foot_positions(model: RobotModel, q, feet=None, fk: FK | None = None) -> np.ndarray:
    fk = fk or forward_kinematics(model, q)
    return np.array([fk.I_r_Ik[k] for k in foot_bodies(model, feet)])


def contact_jacobian(model: RobotModel, q, feet=None, fk: FK | None = None) -> np.ndarray:
    """``J_c`` (3 n_c x n_u): stacked position Jacobians of the foot centres in contact (point feet)."""
    fk = fk or forward_kinematics(model, q)
    rows = [point_jacobian(model, fk, k)[0] for k in foot_bodies(model, feet)]
    return np.vstack(rows) if rows else np.zeros((0, model.n_u))


def contact_jacobian_dot_u(model: RobotModel, q, u, feet=None) -> np.ndarray:
    """``J_c_dot u``: the foot acceleration that happens anyway at ``u_dot = 0``."""
    fk = forward_kinematics(model, q)
    vel = body_velocities(model, fk, u)
    return np.concatenate([point_jacobian_dot(model, fk, vel, k)[0] @ u for k in foot_bodies(model, feet)])


def contact_rank_analysis(model: RobotModel, q, feet) -> dict:
    """Rank analysis of ``J_c = [J_c,b | J_c,j]`` (S7 p13-18)."""
    J_c = contact_jacobian(model, q, feet)
    r = np.linalg.matrix_rank(J_c) if len(J_c) else 0
    rb = np.linalg.matrix_rank(J_c[:, :6]) if len(J_c) else 0
    return {"rank_Jc": r, "rank_Jcb": rb, "internal": r - rb, "free_base_dofs": 6 - rb,
            "admissible_dofs": model.n_u - r}


# ---------------------------------------------------------------- centre of mass

def com_position(model: RobotModel, q, fk: FK | None = None) -> np.ndarray:
    fk = fk or forward_kinematics(model, q)
    m = np.array([b.mass for b in model.bodies])
    r = np.array([point_position(fk, k, b.k_r_ks) for k, b in enumerate(model.bodies)])
    return m @ r / m.sum()


def com_jacobian(model: RobotModel, q, fk: FK | None = None) -> np.ndarray:
    fk = fk or forward_kinematics(model, q)
    J = np.zeros((3, model.n_u))
    for k, b in enumerate(model.bodies):
        if b.mass > 0:
            J += b.mass * point_jacobian(model, fk, k, b.k_r_ks)[0]
    return J / model.total_mass


# ---------------------------------------------------------------- generalized velocities (S7 p6)

def E_fb(q) -> np.ndarray:
    """``u = E_fb q_dot`` with ``E_fb = blkdiag(I_3, E_chiR, I_nj)``, ``E_chiR = 2 Hbar(xi)`` (body omega)."""
    q = np.asarray(q, float)
    nj = len(q) - 7
    E = np.zeros((6 + nj, 7 + nj))
    E[:3, :3] = np.eye(3)
    E[3:6, 3:7] = 2.0 * H_quat_body(q[3:7])
    E[6:, 7:] = np.eye(nj)
    return E


def integrate(q, u, dt: float) -> np.ndarray:
    """``q(t + dt)`` for constant ``u``: ``C_IB <- C_IB exp([B_omega dt]x)``, the rest Euler."""
    q = np.asarray(q, float)
    u = np.asarray(u, float)
    out = q.copy()
    out[:3] += u[:3] * dt
    xi = quat_mult(q[3:7], quat_from_rotvec(u[3:6] * dt))
    out[3:7] = xi / np.linalg.norm(xi)
    out[7:] += u[6:] * dt
    return out


def difference(q1, q0) -> np.ndarray:
    """``u * dt`` that takes ``q0`` to ``q1`` (inverse of ``integrate``, for finite differences)."""
    from mcdog.dynamics.rotations import quat_conj, rotmat_to_rotvec
    d = np.zeros(len(q0) - 1)
    d[:3] = q1[:3] - q0[:3]
    d[3:6] = rotmat_to_rotvec(quat_to_rotmat(quat_mult(quat_conj(q0[3:7]), q1[3:7])))
    d[6:] = q1[7:] - q0[7:]
    return d


# ---------------------------------------------------------------- single leg in the base frame

@dataclass
class LegGeometry:
    """Leg dimensions from the URDF, see docs/kinematics-dynamics.md (all in base_link at q = 0).

    ``B_r_BH``  HAA joint (hip) in the base frame
    ``d_y``     lateral offset HAA -> HFE (+ left, - right)
    ``d_z``     vertical offset HAA -> HFE (HFE is ``d_z`` below the HAA axis)
    ``l_1``     thigh, HFE -> KFE;  ``l_2`` shank, KFE -> foot centre
    """
    B_r_BH: np.ndarray
    d_y: float
    d_z: float
    l_1: float
    l_2: float


def leg_geometry(model: RobotModel, leg: str) -> LegGeometry:
    L = model.legs[leg]
    hip, thigh, shank = (model.bodies[i] for i in L.bodies)
    foot = model.bodies[L.foot]
    for b in (hip, thigh, shank, foot):
        if not np.allclose(b.C_pk0, np.eye(3)):
            raise ValueError(f"{b.name}: closed-form leg kinematics needs rpy = 0 (docs/conventions.md)")
    e_x, e_y = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    axes_ok = np.allclose(hip.k_n, e_x) and np.allclose(thigh.k_n, e_y) and np.allclose(shank.k_n, e_y)
    if not axes_ok:
        raise ValueError(f"{leg}: closed-form leg kinematics expects HAA about +x, HFE and KFE about +y")
    if abs(thigh.p_r_pk[0]) > 1e-9 or abs(shank.p_r_pk[0]) > 1e-9 or abs(shank.p_r_pk[1]) > 1e-9 \
            or np.linalg.norm(foot.p_r_pk[:2]) > 1e-9:
        raise ValueError(f"{leg}: unexpected x/y offsets in the leg, use leg_ik_numeric")
    return LegGeometry(hip.p_r_pk.copy(), float(thigh.p_r_pk[1]), float(-thigh.p_r_pk[2]),
                       float(-shank.p_r_pk[2]), float(-foot.p_r_pk[2]))


def leg_fk(geo: LegGeometry, q_leg) -> np.ndarray:
    """Foot centre in the base frame (S3 p15)::

        B_r_BF = B_r_BH + C_x(q1) [ (0, d_y, -d_z) + C_y(q2) ((0, 0, -l1) + C_y(q3) (0, 0, -l2)) ]
    """
    q1, q2, q3 = q_leg
    p = np.array([-geo.l_1 * np.sin(q2) - geo.l_2 * np.sin(q2 + q3), 0.0,
                  -geo.l_1 * np.cos(q2) - geo.l_2 * np.cos(q2 + q3)])
    return geo.B_r_BH + C_x(q1) @ (np.array([0.0, geo.d_y, -geo.d_z]) + p)


def leg_jacobian(geo: LegGeometry, q_leg) -> tuple[np.ndarray, np.ndarray]:
    """Geometric foot Jacobian in B, ``B_v_F = B_J_P q_leg_dot``, and ``B_J_R`` of the shank (S3 p25-26)."""
    q1, q2, q3 = q_leg
    s2, c2, s23, c23 = np.sin(q2), np.cos(q2), np.sin(q2 + q3), np.cos(q2 + q3)
    Cx = C_x(q1)
    v = np.array([-geo.l_1 * s2 - geo.l_2 * s23, geo.d_y, -geo.d_z - geo.l_1 * c2 - geo.l_2 * c23])
    J_P = np.zeros((3, 3))
    J_P[:, 0] = np.cross([1.0, 0.0, 0.0], Cx @ v)                       # n_HAA x (r_F - r_H)
    J_P[:, 1] = Cx @ np.array([-geo.l_1 * c2 - geo.l_2 * c23, 0.0, geo.l_1 * s2 + geo.l_2 * s23])
    J_P[:, 2] = Cx @ np.array([-geo.l_2 * c23, 0.0, geo.l_2 * s23])
    e_y = Cx @ np.array([0.0, 1.0, 0.0])
    J_R = np.column_stack([[1.0, 0.0, 0.0], e_y, e_y])
    return J_P, J_R


def leg_ik(geo: LegGeometry, B_r_BF, knee: int = -1, below: bool = True) -> np.ndarray:
    """Closed-form IK of one leg (S4 p10), foot centre in the base frame -> (q_HAA, q_HFE, q_KFE).

    ``knee = -1``: KFE < 0, knee behind the foot (the stand pose, docs/conventions.md).
    ``below = True``: the foot is below the HAA axis in the leg plane (``w < 0``, every standing and
    walking pose); ``False`` gives the other HAA solution (foot folded up above the hip).
    1. HAA: in the y-z plane the foot has distance ``sqrt(d_y^2 + w^2)`` from the HAA axis,
       ``w = -sqrt(y^2 + z^2 - d_y^2)`` (foot below the hip): ``q1 = atan2(z, y) - atan2(w, d_y)``.
    2. KFE: law of cosines in the sagittal leg plane, ``cos q3 = (x^2 + h^2 - l1^2 - l2^2) / (2 l1 l2)``.
    3. HFE: ``q2 = atan2(-x, -h) - atan2(l2 sin q3, l1 + l2 cos q3)``.
    Raises ``ValueError`` if the point is out of reach.
    """
    x, y, z = np.asarray(B_r_BF, float) - geo.B_r_BH
    rho2 = y * y + z * z - geo.d_y ** 2
    if rho2 < 0:
        raise ValueError("foot inside the hip offset, unreachable")
    w = -np.sqrt(rho2) if below else np.sqrt(rho2)
    q1 = np.arctan2(z, y) - np.arctan2(w, geo.d_y)
    q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
    h = w + geo.d_z                                    # foot below HFE in the rotated leg plane
    D = (x * x + h * h - geo.l_1 ** 2 - geo.l_2 ** 2) / (2 * geo.l_1 * geo.l_2)
    if abs(D) > 1 + 1e-9:
        raise ValueError(f"foot out of reach (|cos q3| = {abs(D):.3f})")
    q3 = knee * np.arccos(np.clip(D, -1.0, 1.0))
    q2 = np.arctan2(-x, -h) - np.arctan2(geo.l_2 * np.sin(q3), geo.l_1 + geo.l_2 * np.cos(q3))
    return np.array([q1, q2, q3])


def pseudo_inverse(A, lam: float = 0.0) -> np.ndarray:
    """(Damped) pseudo-inverse ``A^T (A A^T + lam^2 I)^-1`` (S4 p13, p24, ``pseudoInverseMat``)."""
    A = np.atleast_2d(A)
    m, n = A.shape
    if lam == 0.0:
        return np.linalg.pinv(A)
    if m > n:
        return np.linalg.solve(A.T @ A + lam ** 2 * np.eye(n), A.T)
    return A.T @ np.linalg.inv(A @ A.T + lam ** 2 * np.eye(m))


def leg_ik_numeric(geo: LegGeometry, B_r_BF, q0=(0.0, 0.7, -1.4), lam: float = 0.01, alpha: float = 1.0,
                   tol: float = 1e-10, max_it: int = 100) -> tuple[np.ndarray, int]:
    """Iterative IK (S4 p39): ``q <- q + alpha J^+ (r* - r(q))`` until ``|dr| < tol``."""
    q = np.array(q0, float)
    for it in range(max_it):
        dr = np.asarray(B_r_BF) - leg_fk(geo, q)
        if np.linalg.norm(dr) < tol:
            return q, it
        q = q + alpha * pseudo_inverse(leg_jacobian(geo, q)[0], lam) @ dr
    return q, max_it


def whole_body_ik(model: RobotModel, I_r_IB, C_IB, I_r_feet: dict, knee: int = -1) -> np.ndarray:
    """q_j that puts the feet at ``I_r_feet[leg]`` for a given base pose (each leg separately)."""
    q_j = np.zeros(model.n_j)
    for leg, r in I_r_feet.items():
        geo = leg_geometry(model, leg)
        q_j[model.legs[leg].joints] = leg_ik(geo, C_IB.T @ (np.asarray(r) - np.asarray(I_r_IB)), knee)
    return q_j


def analytical_jacobian_rotation(J_R, chi) -> np.ndarray:
    """``J_A,R = E_R(chi)^-1 J_R`` for ZYX Euler angles chi = (z, y, x) (S3 p19, p22)."""
    return np.linalg.solve(E_euler_zyx(chi), J_R)
