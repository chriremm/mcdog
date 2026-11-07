"""Rotations in the notation of the ETH Robot Dynamics lecture (slides S1, S2).

- ``C_AB`` maps coordinates from frame B to frame A: ``A_r = C_AB @ B_r`` (passive rotation, S1 p11-12).
- Elementary rotations ``C_x``, ``C_y``, ``C_z`` (S1 p13).
- Unit quaternions ``xi = (xi_0, xi_1, xi_2, xi_3) = (w, x, y, z)``, Hamilton convention (S2 p16-17, p21-22),
  the same order as MuJoCo's ``qpos`` and ``mcdog.policy``.
- Euler angles ZYX ``chi = (z, y, x)``: ``C = C_z(z) C_y(y) C_x(x)`` (S2 p14).
- Rotation vector ``phi = theta * n`` (S2 p15), used as the orientation error (S4 p35-36).
- Mappings from parameter derivatives to angular velocity, ``omega = E(chi) chi_dot`` (S2 p31-32, p35).
"""
from __future__ import annotations

import numpy as np


def skew(v) -> np.ndarray:
    """Skew-symmetric matrix ``[v]x`` with ``[v]x @ a = v x a``."""
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def C_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def C_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def C_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_to_rotmat(rpy) -> np.ndarray:
    """URDF ``rpy`` (fixed axes x, y, z) = ``C_z(yaw) C_y(pitch) C_x(roll)``."""
    r, p, y = rpy
    return C_z(y) @ C_y(p) @ C_x(r)


# ---------------------------------------------------------------- Euler angles ZYX (S2 p14, p32)

def euler_zyx_to_rotmat(chi) -> np.ndarray:
    z, y, x = chi
    return C_z(z) @ C_y(y) @ C_x(x)


def rotmat_to_euler_zyx(C) -> np.ndarray:
    """``chi = (z, y, x)``, singular at ``y = +-pi/2`` (gimbal lock, S2 p33)."""
    return np.array([np.arctan2(C[1, 0], C[0, 0]),
                     np.arctan2(-C[2, 0], np.hypot(C[2, 1], C[2, 2])),
                     np.arctan2(C[2, 1], C[2, 2])])


def E_euler_zyx(chi) -> np.ndarray:
    """``I_omega = E(chi) chi_dot`` for ZYX Euler angles (S2 p32), singular for ``cos(y) = 0``."""
    z, y, _ = chi
    cz, sz, cy, sy = np.cos(z), np.sin(z), np.cos(y), np.sin(y)
    return np.array([[0.0, -sz, cy * cz],
                     [0.0, cz, cy * sz],
                     [1.0, 0.0, -sy]])


# ---------------------------------------------------------------- unit quaternions (S2 p16-17, p21-23, p35)

def quat_to_rotmat(xi) -> np.ndarray:
    w, x, y, z = xi
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]])


def rotmat_to_quat(C) -> np.ndarray:
    """Shepperd's method: robust also at 180 deg, where the simple trace formula fails (S4 p4)."""
    tr = np.trace(C)
    candidates = [tr, C[0, 0], C[1, 1], C[2, 2]]
    i = int(np.argmax(candidates))
    if i == 0:
        w = 0.5 * np.sqrt(1.0 + tr)
        xi = np.array([w, (C[2, 1] - C[1, 2]) / (4 * w), (C[0, 2] - C[2, 0]) / (4 * w), (C[1, 0] - C[0, 1]) / (4 * w)])
    elif i == 1:
        x = 0.5 * np.sqrt(1.0 + 2 * C[0, 0] - tr)
        xi = np.array([(C[2, 1] - C[1, 2]) / (4 * x), x, (C[0, 1] + C[1, 0]) / (4 * x), (C[0, 2] + C[2, 0]) / (4 * x)])
    elif i == 2:
        y = 0.5 * np.sqrt(1.0 + 2 * C[1, 1] - tr)
        xi = np.array([(C[0, 2] - C[2, 0]) / (4 * y), (C[0, 1] + C[1, 0]) / (4 * y), y, (C[1, 2] + C[2, 1]) / (4 * y)])
    else:
        z = 0.5 * np.sqrt(1.0 + 2 * C[2, 2] - tr)
        xi = np.array([(C[1, 0] - C[0, 1]) / (4 * z), (C[0, 2] + C[2, 0]) / (4 * z), (C[1, 2] + C[2, 1]) / (4 * z), z])
    return xi if xi[0] >= 0 else -xi


def quat_mult(xi_a, xi_b) -> np.ndarray:
    """``xi_AC = xi_AB (x) xi_BC`` (like ``C_AC = C_AB C_BC``)."""
    a0, av = xi_a[0], np.asarray(xi_a[1:])
    b0, bv = xi_b[0], np.asarray(xi_b[1:])
    return np.concatenate([[a0 * b0 - av @ bv], a0 * bv + b0 * av + np.cross(av, bv)])


def quat_conj(xi) -> np.ndarray:
    return np.array([xi[0], -xi[1], -xi[2], -xi[3]])


def H_quat(xi) -> np.ndarray:
    """``I_omega = 2 H(xi) xi_dot`` (angular velocity in the fixed frame A of ``xi_AB``, S2 p35)."""
    w, v = xi[0], np.asarray(xi[1:])
    return np.hstack([-v[:, None], w * np.eye(3) + skew(v)])


def H_quat_body(xi) -> np.ndarray:
    """``B_omega = 2 Hbar(xi) xi_dot`` (angular velocity in the moving frame B)."""
    w, v = xi[0], np.asarray(xi[1:])
    return np.hstack([-v[:, None], w * np.eye(3) - skew(v)])


def quat_from_rotvec(phi) -> np.ndarray:
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return np.concatenate([[1.0], 0.5 * np.asarray(phi)])
    return np.concatenate([[np.cos(th / 2)], np.sin(th / 2) * np.asarray(phi) / th])


# ---------------------------------------------------------------- rotation vector (S2 p15, S4 p35-38)

def rotvec_to_rotmat(phi) -> np.ndarray:
    """Rodrigues: ``C = I + sin(th) [n]x + (1 - cos(th)) [n]x^2``."""
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return np.eye(3) + skew(phi)
    n = skew(np.asarray(phi) / th)
    return np.eye(3) + np.sin(th) * n + (1 - np.cos(th)) * n @ n


def rotmat_to_rotvec(C) -> np.ndarray:
    """Rotation vector of ``C``, also near 0 and 180 deg (via the quaternion)."""
    xi = rotmat_to_quat(C)
    s = np.linalg.norm(xi[1:])
    if s < 1e-12:
        return 2.0 * xi[1:]
    return 2.0 * np.arctan2(s, xi[0]) * xi[1:] / s


def orientation_error(C_des, C) -> np.ndarray:
    """``Delta phi = rotVec(C_des C^T)`` in the frame both are expressed in (S4 p35-36, ``rotMatToRotVec``)."""
    return rotmat_to_rotvec(C_des @ C.T)
