"""Floating-base equations of motion of mcdog (S5.3, S7.3).

    M(q) u_dot + b(q, u) + g(q) = S^T tau + J_c^T F_c          (S7 p20)

``F_c`` is the contact force acting **on the robot** (ground reaction, +z when standing). The
terms come from the projected Newton-Euler equations (S5 p23), the same loop as exercise 2a's
``generate_eom.m``, here numeric instead of symbolic:

    M = sum_k  J_S,k^T m_k J_S,k + J_R,k^T Theta_k J_R,k
    b = sum_k  J_S,k^T m_k J_S,k_dot u + J_R,k^T (Theta_k J_R,k_dot u + Omega_k x Theta_k Omega_k)
    g = sum_k -J_S,k^T m_k I_g_acc

plus the reflected rotor inertia (``model.armature``) on the joint diagonal of ``M``.

Contacts (S7 p25): ``Lambda_c = (J_c M^-1 J_c^T)^-1``, ``N_c = I - M^-1 J_c^T Lambda_c J_c``, the
constraint-consistent dynamics ``N_c^T (M u_dot + b + g) = N_c^T S^T tau``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcdog.dynamics.kinematics import (
    body_velocities,
    contact_jacobian,
    contact_jacobian_dot_u,
    forward_kinematics,
    point_jacobian,
    point_jacobian_dot,
    point_position,
)
from mcdog.dynamics.model import RobotModel


@dataclass
class EoM:
    M: np.ndarray   # (n_u, n_u)
    b: np.ndarray   # (n_u,)  Coriolis and centrifugal
    g: np.ndarray   # (n_u,)  gravity

    @property
    def h(self) -> np.ndarray:
        """``b + g`` (MuJoCo's ``qfrc_bias``)."""
        return self.b + self.g


def eom(model: RobotModel, q, u=None, armature: bool = True) -> EoM:
    """``M(q)``, ``b(q, u)``, ``g(q)`` by projected Newton-Euler (S5 p23)."""
    u = np.zeros(model.n_u) if u is None else np.asarray(u, float)
    fk = forward_kinematics(model, q)
    vel = body_velocities(model, fk, u)
    n = model.n_u
    M = np.zeros((n, n))
    b = np.zeros(n)
    g = np.zeros(n)
    for k, body in enumerate(model.bodies):
        if body.mass <= 0.0:
            continue
        J_S, J_R = point_jacobian(model, fk, k, body.k_r_ks)
        dJ_S, dJ_R = point_jacobian_dot(model, fk, vel, k, body.k_r_ks)
        C = fk.C_Ik[k]
        I_Theta = C @ body.k_Theta_s @ C.T                   # Theta is constant only in frame k
        Omega = vel.I_omega_k[k]
        M += J_S.T @ (body.mass * J_S) + J_R.T @ I_Theta @ J_R
        b += J_S.T @ (body.mass * (dJ_S @ u)) + J_R.T @ (I_Theta @ (dJ_R @ u) + np.cross(Omega, I_Theta @ Omega))
        g -= J_S.T @ (body.mass * model.g_acc)
    if armature:
        M[6:, 6:] += np.diag(model.armature)
    return EoM(M, b, g)


def mass_matrix(model: RobotModel, q, armature: bool = True) -> np.ndarray:
    return eom(model, q, None, armature).M


def energy(model: RobotModel, q, u, armature: bool = True) -> tuple[float, float]:
    """Kinetic ``T = 1/2 u^T M u`` and potential ``U = -sum m_k r_S,k^T g_acc`` energy (S5 p27, ex. 2a)."""
    u = np.asarray(u, float)
    T = 0.5 * u @ mass_matrix(model, q, armature) @ u
    fk = forward_kinematics(model, q)
    U = -sum(b.mass * point_position(fk, k, b.k_r_ks) @ model.g_acc for k, b in enumerate(model.bodies))
    return float(T), float(U)


def momentum(model: RobotModel, q, u, about=None) -> tuple[np.ndarray, np.ndarray]:
    """Linear momentum ``p = sum m v_S`` and angular momentum about ``about`` (default: origin of I)."""
    fk = forward_kinematics(model, q)
    vel = body_velocities(model, fk, u)
    about = np.zeros(3) if about is None else np.asarray(about)
    p = np.zeros(3)
    L = np.zeros(3)
    for k, b in enumerate(model.bodies):
        r_S = point_position(fk, k, b.k_r_ks)
        v_S = vel.I_v_k[k] + np.cross(vel.I_omega_k[k], r_S - fk.I_r_Ik[k])
        C = fk.C_Ik[k]
        p += b.mass * v_S
        L += b.mass * np.cross(r_S - about, v_S) + C @ b.k_Theta_s @ C.T @ vel.I_omega_k[k]
    return p, L


def forward_dynamics(model: RobotModel, q, u, tau, F_ext=None, J_ext=None, armature: bool = True) -> np.ndarray:
    """``u_dot = M^-1 (S^T tau + J^T F - b - g)`` without contacts (or with known external forces)."""
    e = eom(model, q, u, armature)
    rhs = model.S.T @ np.asarray(tau, float) - e.b - e.g
    if F_ext is not None:
        rhs = rhs + J_ext.T @ F_ext
    return np.linalg.solve(e.M, rhs)


# ---------------------------------------------------------------- contacts (S7.3, S7.4)

@dataclass
class ContactDynamics:
    J_c: np.ndarray        # (3 n_c, n_u)
    dJc_u: np.ndarray      # (3 n_c,)  J_c_dot u
    Lambda_c: np.ndarray   # (3 n_c, 3 n_c)  contact-space inertia
    N_c: np.ndarray        # (n_u, n_u)  dynamically consistent null-space projector, J_c N_c = 0


def contact_dynamics(model: RobotModel, q, u, feet, M: np.ndarray, rcond: float = 1e-10) -> ContactDynamics:
    """``Lambda_c = (J_c M^-1 J_c^T)^-1``, ``N_c = I - M^-1 J_c^T Lambda_c J_c`` (S7 p25).

    With 4 point feet on the ground ``J_c`` has rank 12 (S7 p17-18), ``Lambda_c`` is invertible.
    A pseudo-inverse is used so that redundant contacts do not fail.
    """
    J_c = contact_jacobian(model, q, feet)
    dJc_u = contact_jacobian_dot_u(model, q, u, feet)
    Minv_JcT = np.linalg.solve(M, J_c.T)
    Lambda_c = np.linalg.pinv(J_c @ Minv_JcT, rcond=rcond)
    N_c = np.eye(model.n_u) - Minv_JcT @ Lambda_c @ J_c
    return ContactDynamics(J_c, dJc_u, Lambda_c, N_c)


def contact_forces(e: EoM, c: ContactDynamics, S, tau) -> np.ndarray:
    """Contact force on the robot for closed hard contacts (``J_c u_dot + J_c_dot u = 0``, S7 p25)::

        F_c = -Lambda_c (J_c M^-1 (S^T tau - b - g) + J_c_dot u)

    (the slide's force is the one the robot *exerts*, i.e. the negative of this one).
    """
    rhs = S.T @ np.asarray(tau, float) - e.b - e.g
    return -c.Lambda_c @ (c.J_c @ np.linalg.solve(e.M, rhs) + c.dJc_u)


def forward_dynamics_contact(model: RobotModel, q, u, tau, feet,
                             armature: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``u_dot`` and ``F_c`` with the given feet held fixed (no unilateral/friction check)."""
    e = eom(model, q, u, armature)
    c = contact_dynamics(model, q, u, feet, e.M)
    F_c = contact_forces(e, c, model.S, tau)
    u_dot = np.linalg.solve(e.M, model.S.T @ tau + c.J_c.T @ F_c - e.b - e.g)
    return u_dot, F_c


def impact(c: ContactDynamics, u_minus) -> tuple[np.ndarray, np.ndarray, float]:
    """Perfectly inelastic touchdown (S7 p29): ``u+ = N_c u-``, impulse, energy loss (``<= 0``)."""
    r_dot = c.J_c @ u_minus
    impulse = -c.Lambda_c @ r_dot              # acting on the robot
    E_loss = -0.5 * r_dot @ c.Lambda_c @ r_dot
    return c.N_c @ u_minus, impulse, float(E_loss)


def joint_space_inertia_at_foot(model: RobotModel, q, leg: str, armature: bool = True) -> np.ndarray:
    """``Lambda = (J M^-1 J^T)^-1`` (3 x 3) of one foot with the base fixed: the 'foot mass' (S6 p20)."""
    fk = forward_kinematics(model, q)
    J = point_jacobian(model, fk, model.legs[leg].foot)[0][:, 6:]
    M = mass_matrix(model, q, armature)[6:, 6:]
    return np.linalg.inv(J @ np.linalg.solve(M, J.T))


__all__ = [
    "EoM", "eom", "mass_matrix", "energy", "momentum", "forward_dynamics",
    "ContactDynamics", "contact_dynamics", "contact_forces", "forward_dynamics_contact", "impact",
    "joint_space_inertia_at_foot",
]
