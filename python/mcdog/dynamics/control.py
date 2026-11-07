"""The controllers of the lecture (S4.3, S6, S7.5) as reference implementations for mcdog.

Names follow the decision tree of the midterm-2 cheatsheet (C0-C9). Every function is one
control step: measured state in, joint torque (or acceleration) out. Mapping the torque to the
servo is ``mcdog.dynamics.actuator``; docs/kinematics-dynamics.md says which of these the
STS3215 can actually run.

    C0 joint_pd                         S6 p12   tau = kp e + kd e_dot
    C1 pd_gravity                       S6 p12   + g(q)
    C2 joint_inverse_dynamics           S6 p13   tau = M (qdd* + kp e + kd e_dot) + b + g
    C3 task_space_inverse_dynamics      S6 p14, p21   qdd* = J^+ (w_dot* - J_dot q_dot)
    C4 operational_space                S6 p20-21, p35   tau = J^T (Lambda w_dot* + mu + p) + N^T tau_0
    C5 hybrid_force_motion              S6 p27-28   selection matrices S_M, S_F
    C6 (null space, in C4 and C7)       S6 p35, S4 p27
    C7 prioritized_accelerations        S6 p14   q_dd = sum N_i qdd_i
    C8 hierarchical_lsq                 S6 p37-38, S7 p35-37   x = (u_dot, F_c, tau)
    C9 constraint_consistent_id         S7 p34   tau* = (N_c^T S^T)^+ N_c^T (M u_dot* + b + g) + N(.) tau_0
       stand_wbc                        S7 p35   C8 for the standing robot (base pose task)
       kinematic_trajectory_control     S4 p45   q_dot = J^+ (r_dot* + K (r* - r))
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcdog.dynamics.dynamics import contact_dynamics, eom
from mcdog.dynamics.kinematics import (
    body_velocities,
    contact_jacobian,
    contact_jacobian_dot_u,
    forward_kinematics,
    pseudo_inverse,
)
from mcdog.dynamics.model import RobotModel
from mcdog.dynamics.rotations import orientation_error


def pinv_tol(A, tol: float = 1e-9) -> np.ndarray:
    """Pseudo-inverse that drops singular values below the *absolute* ``tol`` (MATLAB ``pinv(A, tol)``).

    Needed for null-space projections: once the redundancy is used up, ``A N`` is pure numerical
    noise (~1e-16) and a relative threshold would invert that noise (cheatsheet, S6 p38).
    """
    U, s, Vt = np.linalg.svd(np.atleast_2d(A), full_matrices=False)
    keep = s > tol
    return (Vt[keep].T / s[keep]) @ U[:, keep].T


# ---------------------------------------------------------------- joint space (S6.2)


def joint_pd(q, qd, q_des, kp, kd, qd_des=0.0) -> np.ndarray:
    """C0, joint impedance (S6 p12). Static error ``e = g / kp`` under gravity."""
    return kp * (np.asarray(q_des) - q) + kd * (np.asarray(qd_des) - qd)


def pd_gravity(q, qd, q_des, kp, kd, g_hat, qd_des=0.0) -> np.ndarray:
    """C1, impedance + gravity compensation (S6 p12): no static error with an exact ``g_hat``."""
    return joint_pd(q, qd, q_des, kp, kd, qd_des) + g_hat


def joint_inverse_dynamics(M, h, q, qd, q_des, kp, kd, qd_des=0.0, qdd_des=0.0) -> np.ndarray:
    """C2, computed torque (S6 p13): every joint a unit-mass spring-damper, ``omega_n = sqrt(kp)``."""
    qdd_star = qdd_des + kp * (np.asarray(q_des) - q) + kd * (np.asarray(qd_des) - qd)
    return M @ qdd_star + h


# ---------------------------------------------------------------- task space (S6.2, S6.3)

def task_space_inverse_dynamics(M, h, J, dJ_qd, dw_star, lam: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """C3, path 1: ``qdd* = J^+ (w_dot* - J_dot q_dot)``, ``tau = M qdd* + b + g``."""
    qdd = pseudo_inverse(J, lam) @ (dw_star - dJ_qd)
    return qdd, M @ qdd + h


def task_dynamics(M, b, g, J, dJ_qd) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """End-effector dynamics ``Lambda w_dot + mu + p = F`` (S6 p20)."""
    JMinv = np.linalg.solve(M.T, J.T).T                     # J M^-1
    Lambda = np.linalg.inv(JMinv @ J.T)
    return Lambda, Lambda @ (JMinv @ b - dJ_qd), Lambda @ (JMinv @ g)


def operational_space(M, b, g, J, dJ_qd, dw_star, tau0=None) -> np.ndarray:
    """C4 (+ C6), path 2: ``tau = J^T (Lambda w_dot* + mu + p) + (I - J^T Lambda J M^-1) tau_0`` (S6 p35)."""
    Lambda, mu, p = task_dynamics(M, b, g, J, dJ_qd)
    tau = J.T @ (Lambda @ dw_star + mu + p)
    if tau0 is not None:
        JMinv = np.linalg.solve(M.T, J.T).T
        tau = tau + (np.eye(M.shape[0]) - J.T @ Lambda @ JMinv) @ tau0
    return tau


def hybrid_force_motion(M, b, g, J, dJ_qd, dw_star, F_c, S_M) -> np.ndarray:
    """C5 (S6 p27-28): ``tau = J^T (Lambda S_M w_dot* + S_F F_c + mu + p)``, ``S_F = I - S_M``.

    ``F_c`` is the force the robot exerts on the environment.
    """
    Lambda, mu, p = task_dynamics(M, b, g, J, dJ_qd)
    S_F = np.eye(len(dw_star)) - S_M
    return J.T @ (Lambda @ S_M @ dw_star + S_F @ F_c + mu + p)


def task_pd(chi_err, w_des, w, kp, kd, dw_ff=0.0) -> np.ndarray:
    """``w_dot* = w_dot_ff + kp chi_err + kd (w* - w)`` (S6 p21)."""
    return dw_ff + kp * chi_err + kd * (np.asarray(w_des) - w)


def prioritized_accelerations(tasks, n: int, tol: float = 1e-9) -> np.ndarray:
    """C7 (S6 p14): ``qdd_i = (J_i N_i)^+ (w_dot_i* - J_dot_i q_dot - J_i qdd_(<i))``.

    ``tasks`` = [(J_i, J_dot_i q_dot, w_dot_i*), ...], highest priority first.
    """
    qdd = np.zeros(n)
    N = np.eye(n)
    for J, dJ_qd, dw in tasks:
        JN = J @ N
        pJN = pinv_tol(JN, tol)
        qdd = qdd + N @ pJN @ (dw - dJ_qd - J @ qdd)
        N = N @ (np.eye(n) - pJN @ JN)
    return qdd


def hierarchical_lsq(As, bs, tol: float = 1e-9) -> np.ndarray:
    """C8 (S6 p37-38): solve ``A_1 x = b_1`` exactly, then each next task in the remaining null space."""
    nx = As[0].shape[1]
    x = np.zeros(nx)
    N = np.eye(nx)
    for A, b in zip(As, bs):
        AN = A @ N
        pAN = pinv_tol(AN, tol)
        x = x + N @ pAN @ (b - A @ x)
        N = N @ (np.eye(nx) - pAN @ AN)
    return x


# ---------------------------------------------------------------- floating base (S7.5)

def constraint_consistent_id(M, h, N_c, S, u_dot_star, tau0=None, tol: float = 1e-9) -> np.ndarray:
    """C9 (S7 p34): ``tau* = (N_c^T S^T)^+ N_c^T (M u_dot* + b + g) + N(N_c^T S^T) tau_0``.

    The null-space term changes only the internal contact forces, not the motion.
    """
    A = N_c.T @ S.T
    pA = pinv_tol(A, tol)
    tau = pA @ (N_c.T @ (M @ u_dot_star + h))
    if tau0 is not None:
        tau = tau + (np.eye(S.shape[0]) - pA @ A) @ tau0
    return tau


def static_torques(model: RobotModel, q, feet=None) -> tuple[np.ndarray, np.ndarray]:
    """Standing still: ``S^T tau + J_c^T F_c = g`` with minimal ``|tau|`` (C8 with u = u_dot = 0)."""
    feet = list(model.legs) if feet is None else list(feet)
    g = eom(model, q).g
    J_c = contact_jacobian(model, q, feet)
    nc, nj = J_c.shape[0], model.n_j
    A_eom = np.hstack([J_c.T, model.S.T])
    x = hierarchical_lsq([A_eom, np.hstack([np.zeros((nj, nc)), np.eye(nj)])], [g, np.zeros(nj)])
    return x[nc:], x[:nc]


@dataclass
class StandGains:
    kp_pos: float = 100.0      # 1/s^2, base position
    kd_pos: float = 20.0       # 1/s
    kp_rot: float = 100.0
    kd_rot: float = 20.0
    kp_joint: float = 0.0      # posture task (lowest priority before min torque), 0 = off
    kd_joint: float = 0.0


def friction_cone_ok(F_c, mu: float = 0.6, f_min: float = 0.0) -> np.ndarray:
    """Per foot: ``F_n >= f_min`` and ``|F_t| <= mu F_n`` (flat ground, z up)."""
    F = np.asarray(F_c).reshape(-1, 3)
    return (F[:, 2] >= f_min) & (np.hypot(F[:, 0], F[:, 1]) <= mu * F[:, 2])


def stand_wbc(model: RobotModel, q, u, I_r_IB_des, C_IB_des, feet=None, gains: StandGains | None = None,
              q_j_des=None, I_v_B_des=None, I_a_B_ff=None) -> dict:
    """Whole-body inverse dynamics for standing (S7 p35-37) as a prioritized least-squares problem.

    Unknowns ``x = (u_dot, F_c, tau)``, ``F_c`` acting on the robot. Priorities:
      1. equations of motion   ``M u_dot - J_c^T F_c - S^T tau = -b - g``
      2. feet do not move      ``J_c u_dot = -J_c_dot u``
      3. base pose (PD)        ``u_dot_base = (I_a_B*, B_psi*)``
      4. posture (optional)    ``u_dot_j = kp (q_j* - q_j) - kd q_j_dot``
      5. minimal contact force tangential component, 6. minimal torque
    No inequalities (no QP solver in the dependencies): check ``friction_cone_ok`` on the result.
    """
    gains = gains or StandGains()
    feet = list(model.legs) if feet is None else list(feet)
    e = eom(model, q, u)
    J_c = contact_jacobian(model, q, feet)
    dJc_u = contact_jacobian_dot_u(model, q, u, feet)
    nu, nj, nc = model.n_u, model.n_j, J_c.shape[0]
    fk = forward_kinematics(model, q)
    C_IB = fk.C_Ik[0]
    I_omega = C_IB @ u[3:6]
    v_des = np.zeros(3) if I_v_B_des is None else np.asarray(I_v_B_des)
    a_ff = np.zeros(3) if I_a_B_ff is None else np.asarray(I_a_B_ff)
    a_star = a_ff + gains.kp_pos * (np.asarray(I_r_IB_des) - q[:3]) + gains.kd_pos * (v_des - u[:3])
    dw_star = gains.kp_rot * orientation_error(C_IB_des, C_IB) - gains.kd_rot * I_omega
    Z = np.zeros
    As = [np.hstack([e.M, -J_c.T, -model.S.T]),
          np.hstack([J_c, Z((nc, nc)), Z((nc, nj))]),
          np.hstack([np.eye(6, nu), Z((6, nc)), Z((6, nj))])]
    bs = [-e.b - e.g, -dJc_u, np.concatenate([a_star, C_IB.T @ dw_star])]
    if gains.kp_joint or gains.kd_joint:
        qj_des = model.pose("stand") if q_j_des is None else np.asarray(q_j_des)
        As.append(np.hstack([Z((nj, 6)), np.eye(nj), Z((nj, nc)), Z((nj, nj))]))
        bs.append(gains.kp_joint * (qj_des - q[7:]) - gains.kd_joint * u[6:])
    tang = np.zeros((nc // 3 * 2, nc))
    for i in range(nc // 3):
        tang[2 * i, 3 * i], tang[2 * i + 1, 3 * i + 1] = 1.0, 1.0
    As += [np.hstack([Z((len(tang), nu)), tang, Z((len(tang), nj))]), np.hstack([Z((nj, nu + nc)), np.eye(nj)])]
    bs += [np.zeros(len(tang)), np.zeros(nj)]
    x = hierarchical_lsq(As, bs)
    return {"u_dot": x[:nu], "F_c": x[nu:nu + nc], "tau": x[nu + nc:], "a_star": a_star, "dw_star": dw_star}


def stand_constraint_consistent(model: RobotModel, q, u, u_dot_star, feet=None, tau0=None) -> np.ndarray:
    """C9 for the standing robot: torque for the desired ``u_dot*`` with the feet as hard contacts."""
    e = eom(model, q, u)
    c = contact_dynamics(model, q, u, feet, e.M)
    return constraint_consistent_id(e.M, e.h, c.N_c, model.S, u_dot_star, tau0)


# ---------------------------------------------------------------- kinematic control (S4.3)

def kinematic_trajectory_control(J, r, r_des, r_dot_des, kp: float, lam: float = 0.01) -> np.ndarray:
    """``q_dot* = J^+ (r_dot* + kp (r* - r))`` (S4 p45): what the position-mode servos can execute."""
    return pseudo_inverse(J, lam) @ (np.asarray(r_dot_des) + kp * (np.asarray(r_des) - r))


def base_velocity_world(model: RobotModel, q, u) -> tuple[np.ndarray, np.ndarray]:
    """``(I_v_B, I_omega_B)`` from ``u``."""
    fk = forward_kinematics(model, q)
    vel = body_velocities(model, fk, u)
    return vel.I_v_k[0], vel.I_omega_k[0]
