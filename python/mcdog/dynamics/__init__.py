"""Kinematics and dynamics model of mcdog in the notation of the ETH Robot Dynamics lecture.

See docs/kinematics-dynamics.md. Quick start::

    from mcdog.dynamics import load_model, eom, forward_kinematics
    model = load_model()                       # URDF + config/robot.yaml (joint order, armature)
    q = model.q_from_joints(model.pose("stand"), I_r_IB=(0, 0, 0.16))
    e = eom(model, q, u)                       # e.M, e.b, e.g  (M u_dot + b + g = S^T tau + J_c^T F_c)
"""
from mcdog.dynamics.dynamics import (
    ContactDynamics,
    EoM,
    contact_dynamics,
    contact_forces,
    energy,
    eom,
    forward_dynamics,
    forward_dynamics_contact,
    impact,
    mass_matrix,
    momentum,
)
from mcdog.dynamics.kinematics import (
    E_fb,
    body_velocities,
    com_jacobian,
    com_position,
    contact_jacobian,
    contact_jacobian_dot_u,
    foot_positions,
    forward_kinematics,
    integrate,
    leg_fk,
    leg_geometry,
    leg_ik,
    leg_ik_numeric,
    leg_jacobian,
    point_jacobian,
    point_jacobian_dot,
    whole_body_ik,
)
from mcdog.dynamics.model import RobotModel, load_model

__all__ = [
    "RobotModel", "load_model",
    "forward_kinematics", "body_velocities", "point_jacobian", "point_jacobian_dot", "contact_jacobian",
    "contact_jacobian_dot_u", "foot_positions", "com_position", "com_jacobian", "E_fb", "integrate",
    "leg_geometry", "leg_fk", "leg_jacobian", "leg_ik", "leg_ik_numeric", "whole_body_ik",
    "EoM", "eom", "mass_matrix", "energy", "momentum", "forward_dynamics",
    "ContactDynamics", "contact_dynamics", "contact_forces", "forward_dynamics_contact", "impact",
]
