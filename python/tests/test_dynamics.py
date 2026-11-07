"""Kinematics and dynamics model (mcdog.dynamics) against MuJoCo, finite differences and physics."""
import numpy as np
import pytest

from mcdog.config import load_config
from mcdog.dynamics import (
    contact_dynamics,
    contact_forces,
    energy,
    eom,
    foot_positions,
    forward_dynamics,
    forward_dynamics_contact,
    forward_kinematics,
    impact,
    integrate,
    leg_fk,
    leg_geometry,
    leg_ik,
    leg_ik_numeric,
    leg_jacobian,
    load_model,
    momentum,
    point_jacobian,
    point_jacobian_dot,
    whole_body_ik,
)
from mcdog.dynamics import control as ctl
from mcdog.dynamics.actuator import ServoMotorModel, max_kp_for_margin, pd_loop_margins
from mcdog.dynamics.kinematics import (
    E_fb,
    analytical_jacobian_rotation,
    body_velocities,
    com_jacobian,
    com_position,
    contact_rank_analysis,
    difference,
)
from mcdog.dynamics.rotations import (
    E_euler_zyx,
    H_quat_body,
    euler_zyx_to_rotmat,
    quat_mult,
    quat_to_rotmat,
    rotmat_to_euler_zyx,
    rotmat_to_quat,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
)

try:
    import mujoco
except ImportError:                                                      # extra "sim" not installed
    mujoco = None
needs_mujoco = pytest.mark.skipif(mujoco is None, reason="mujoco not installed")

RNG = np.random.default_rng(42)


@pytest.fixture(scope="module")
def model():
    return load_model()


def random_quat(rng=RNG):
    xi = rng.normal(size=4)
    return xi / np.linalg.norm(xi) * np.sign(xi[0])


def random_state(model, rng=RNG, scale=0.6):
    q_j = rng.uniform(-scale, scale, model.n_j)
    q = model.q_from_joints(q_j, rng.normal(size=3) * 0.2, random_quat(rng))
    return q, rng.normal(size=model.n_u)


def stand_state(model):
    q = model.q_from_joints(model.pose("stand"))
    q[2] = -foot_positions(model, q)[:, 2].min() + 0.01          # foot spheres (r = 1 cm) touch z = 0
    return q


# ---------------------------------------------------------------- rotations (S2)

def test_quaternion_rotation_matrix_roundtrip():
    for _ in range(20):
        xi = random_quat()
        np.testing.assert_allclose(rotmat_to_quat(quat_to_rotmat(xi)), xi, atol=1e-12)
        C = quat_to_rotmat(xi)
        np.testing.assert_allclose(C @ C.T, np.eye(3), atol=1e-12)
    # 180 deg about x: the trace formula fails here, Shepperd does not (S4 p4)
    C = np.diag([1.0, -1.0, -1.0])
    np.testing.assert_allclose(quat_to_rotmat(rotmat_to_quat(C)), C, atol=1e-12)
    a, b = random_quat(), random_quat()
    np.testing.assert_allclose(quat_to_rotmat(quat_mult(a, b)), quat_to_rotmat(a) @ quat_to_rotmat(b), atol=1e-12)


def test_rotation_vector_and_euler():
    for _ in range(20):
        phi = RNG.normal(size=3)
        phi *= min(1.0, 3.0 / np.linalg.norm(phi))
        np.testing.assert_allclose(rotmat_to_rotvec(rotvec_to_rotmat(phi)), phi, atol=1e-9)
        chi = RNG.uniform([-3, -1.4, -3], [3, 1.4, 3])
        np.testing.assert_allclose(rotmat_to_euler_zyx(euler_zyx_to_rotmat(chi)), chi, atol=1e-12)


def test_angular_velocity_mappings_by_finite_differences():
    h = 1e-6
    chi, chi_dot = np.array([0.3, -0.4, 0.8]), np.array([0.2, -0.5, 0.9])
    C0, C1 = euler_zyx_to_rotmat(chi - h * chi_dot), euler_zyx_to_rotmat(chi + h * chi_dot)
    I_omega = rotmat_to_rotvec(C1 @ C0.T) / (2 * h)                        # [omega]x = C_dot C^T
    np.testing.assert_allclose(E_euler_zyx(chi) @ chi_dot, I_omega, atol=1e-7)
    xi, xi_dot = random_quat(), RNG.normal(size=4)
    xi_dot -= xi * (xi @ xi_dot)                                            # tangent to |xi| = 1
    C0, C1 = quat_to_rotmat(xi - h * xi_dot), quat_to_rotmat(xi + h * xi_dot)
    B_omega = rotmat_to_rotvec(C0.T @ C1) / (2 * h)
    np.testing.assert_allclose(2 * H_quat_body(xi) @ xi_dot, B_omega, atol=1e-6)


# ---------------------------------------------------------------- model

def test_model_matches_the_urdf(model):
    assert model.n_j == 12 and model.n_u == 18 and model.n_q == 19
    assert model.total_mass == pytest.approx(1.553, abs=0.002)              # weighed: 1.553 kg
    assert model.joint_names[:3] == ["LF_HAA", "LF_HFE", "LF_KFE"]
    assert model.armature == pytest.approx(np.full(12, 0.01))      # robot.yaml actuator.armature (PWM v3 fit)
    np.testing.assert_allclose(model.S @ np.arange(18), np.arange(6, 18))


# ---------------------------------------------------------------- kinematics vs MuJoCo

@pytest.fixture(scope="module")
def mj(model):
    from mcdog.config import repo_root
    m = mujoco.MjModel.from_xml_path(str(repo_root() / "sim" / "mujoco" / "mcdog.xml"))
    return m, mujoco.MjData(m), *model.mujoco_index(m)


def _set(mj, q, u):
    m, d, qi, vi = mj
    d.qpos[qi] = q
    d.qvel[vi] = u
    mujoco.mj_forward(m, d)


@needs_mujoco
def test_forward_kinematics_against_mujoco(model, mj):
    m, d, qi, vi = mj
    for _ in range(5):
        q, u = random_state(model)
        _set(mj, q, u)
        fk = forward_kinematics(model, q)
        for k, b in enumerate(model.bodies):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.name)
            if bid < 0:                                       # imu_link is a site in the MJCF
                continue
            np.testing.assert_allclose(fk.I_r_Ik[k], d.xpos[bid], atol=1e-9)
            np.testing.assert_allclose(fk.C_Ik[k], d.xmat[bid].reshape(3, 3), atol=1e-9)
        np.testing.assert_allclose(com_position(model, q), d.subtree_com[1], atol=1e-6)


@needs_mujoco
def test_point_jacobians_against_mujoco(model, mj):
    m, d, qi, vi = mj
    q, u = random_state(model)
    _set(mj, q, u)
    fk = forward_kinematics(model, q)
    for k, b in enumerate(model.bodies):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.name)
        if bid < 0 or b.mass == 0:
            continue
        J_P, J_R = point_jacobian(model, fk, k, b.k_r_ks)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, fk.I_r_Ik[k] + fk.C_Ik[k] @ b.k_r_ks, bid)
        np.testing.assert_allclose(J_P, jp[:, vi], atol=1e-9)
        np.testing.assert_allclose(J_R, jr[:, vi], atol=1e-9)
    np.testing.assert_allclose(com_jacobian(model, q), _mj_com_jac(m, d)[:, vi], atol=1e-6)


def _mj_com_jac(m, d):
    jac = np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, d, jac, 1)
    return jac


def test_jacobians_by_finite_differences(model):
    """``I_v_P = J_P u`` and ``J_dot`` = d/dt J along the motion (central differences)."""
    q, u = random_state(model)
    fk = forward_kinematics(model, q)
    vel = body_velocities(model, fk, u)
    h = 1e-6
    fkp, fkm = forward_kinematics(model, integrate(q, u, h)), forward_kinematics(model, integrate(q, u, -h))
    for leg in model.legs.values():
        k = leg.foot
        J_P, J_R = point_jacobian(model, fk, k)
        np.testing.assert_allclose(J_P @ u, (fkp.I_r_Ik[k] - fkm.I_r_Ik[k]) / (2 * h), atol=1e-7)
        I_omega = rotmat_to_rotvec(fkp.C_Ik[k] @ fkm.C_Ik[k].T) / (2 * h)
        np.testing.assert_allclose(J_R @ u, I_omega, atol=1e-7)
        dJ_P, dJ_R = point_jacobian_dot(model, fk, vel, k)
        dJ_P_fd = (point_jacobian(model, fkp, k)[0] - point_jacobian(model, fkm, k)[0]) / (2 * h)
        dJ_R_fd = (point_jacobian(model, fkp, k)[1] - point_jacobian(model, fkm, k)[1]) / (2 * h)
        np.testing.assert_allclose(dJ_P, dJ_P_fd, atol=1e-6)
        np.testing.assert_allclose(dJ_R, dJ_R_fd, atol=1e-6)


def test_E_fb_maps_q_dot_to_u(model):
    q, u = random_state(model)
    h = 1e-6
    q_dot = (integrate(q, u, h) - integrate(q, u, -h)) / (2 * h)
    np.testing.assert_allclose(E_fb(q) @ q_dot, u, atol=1e-7)
    np.testing.assert_allclose(difference(integrate(q, u, 0.01), q) / 0.01, u, atol=1e-9)


# ---------------------------------------------------------------- single leg: closed form

def test_leg_fk_and_jacobian_closed_form(model):
    q = model.q_from_joints(RNG.uniform(-0.7, 0.7, 12))
    fk = forward_kinematics(model, q)
    for name, leg in model.legs.items():
        geo = leg_geometry(model, name)
        q_leg = q[7:][leg.joints]
        np.testing.assert_allclose(leg_fk(geo, q_leg), fk.I_r_Ik[leg.foot], atol=1e-12)
        J_P, J_R = leg_jacobian(geo, q_leg)
        J_full, J_R_full = point_jacobian(model, fk, leg.foot)
        np.testing.assert_allclose(J_P, J_full[:, 6:][:, leg.joints], atol=1e-12)
        np.testing.assert_allclose(J_R, J_R_full[:, 6:][:, leg.joints], atol=1e-12)
        h = 1e-6
        J_fd = np.column_stack([(leg_fk(geo, q_leg + h * e) - leg_fk(geo, q_leg - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(J_P, J_fd, atol=1e-8)


def test_leg_ik_roundtrip(model):
    for name in model.legs:
        geo = leg_geometry(model, name)
        for _ in range(100):
            q_leg = RNG.uniform([-0.7, -1.4, -2.9], [0.7, 1.4, -0.05])
            # two HAA solutions: the foot below or above the HAA axis in the leg plane
            below = -geo.l_1 * np.cos(q_leg[1]) - geo.l_2 * np.cos(q_leg[1] + q_leg[2]) - geo.d_z < 0
            np.testing.assert_allclose(leg_ik(geo, leg_fk(geo, q_leg), below=below), q_leg, atol=1e-9)
        q_num, it = leg_ik_numeric(geo, leg_fk(geo, [0.1, 0.5, -1.2]), q0=[0.0, 0.7, -1.4], lam=0.0)
        np.testing.assert_allclose(q_num, [0.1, 0.5, -1.2], atol=1e-8)
        assert it < 20
    with pytest.raises(ValueError):
        leg_ik(leg_geometry(model, "LF"), [0.1, 0.1, -0.5])                 # too far away


def test_whole_body_ik_puts_the_feet_where_asked(model):
    q = stand_state(model)
    feet = dict(zip(model.legs, foot_positions(model, q)))
    C_IB = rotvec_to_rotmat([0.05, -0.08, 0.1])
    r_IB = q[:3] + [0.01, -0.01, -0.02]
    q2 = model.q_from_joints(whole_body_ik(model, r_IB, C_IB, feet), r_IB, rotmat_to_quat(C_IB))
    np.testing.assert_allclose(foot_positions(model, q2), np.array(list(feet.values())), atol=1e-9)


def test_analytical_rotation_jacobian(model):
    """``chi_dot = J_A,R q_dot`` for the shank orientation in ZYX Euler angles (S3 p22)."""
    q = model.q_from_joints(RNG.uniform(-0.5, 0.5, 12))
    leg = model.legs["RH"]
    k = leg.bodies[2]
    fk = forward_kinematics(model, q)
    J_R = point_jacobian(model, fk, k)[1]
    chi = rotmat_to_euler_zyx(fk.C_Ik[k])
    u = np.zeros(18)
    u[6:][leg.joints] = [0.3, -0.2, 0.5]
    h = 1e-6
    chi_dot = (rotmat_to_euler_zyx(forward_kinematics(model, integrate(q, u, h)).C_Ik[k])
               - rotmat_to_euler_zyx(forward_kinematics(model, integrate(q, u, -h)).C_Ik[k])) / (2 * h)
    np.testing.assert_allclose(analytical_jacobian_rotation(J_R, chi) @ u, chi_dot, atol=1e-7)


# ---------------------------------------------------------------- equations of motion

def test_mass_matrix_symmetric_positive_definite(model):
    for _ in range(5):
        q, _ = random_state(model)
        for arm in (True, False):
            M = eom(model, q, armature=arm).M
            np.testing.assert_allclose(M, M.T, atol=1e-14)
            assert np.linalg.eigvalsh(M).min() > 0
        np.testing.assert_allclose(eom(model, q).M[:3, :3], model.total_mass * np.eye(3), atol=1e-12)


@needs_mujoco
def test_eom_against_mujoco(model, mj):
    """``M`` vs ``mj_fullM`` (incl. armature), ``b + g`` vs ``qfrc_bias``, ``g`` at ``u = 0``."""
    m, d, qi, vi = mj
    for _ in range(5):
        q, u = random_state(model)
        _set(mj, q, u)
        M_mj = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M_mj)
        e = eom(model, q, u)
        np.testing.assert_allclose(e.M, M_mj[np.ix_(vi, vi)], atol=2e-6)     # MJCF rounds to 6 digits
        np.testing.assert_allclose(e.h, d.qfrc_bias[vi], atol=2e-5)
        _set(mj, q, np.zeros(model.n_u))
        np.testing.assert_allclose(e.g, d.qfrc_bias[vi], atol=2e-5)


def test_b_is_quadratic_in_u(model):
    q, u = random_state(model)
    assert np.allclose(eom(model, q, np.zeros(18)).b, 0)
    np.testing.assert_allclose(eom(model, q, 2 * u).b, 4 * eom(model, q, u).b, rtol=1e-10, atol=1e-12)


def test_gravity_is_the_gradient_of_the_potential_energy(model):
    q, _ = random_state(model)
    g = eom(model, q).g
    h = 1e-6
    grad = np.array([(energy(model, integrate(q, h * e, 1.0), np.zeros(18))[1]
                      - energy(model, integrate(q, -h * e, 1.0), np.zeros(18))[1]) / (2 * h) for e in np.eye(18)])
    np.testing.assert_allclose(g, grad, atol=1e-7)


def _rk4(model, q, u, tau, dt):
    f = lambda q_, u_: forward_dynamics(model, q_, u_, tau)          # noqa: E731
    k1u = f(q, u)
    k2u = f(integrate(q, u, dt / 2), u + dt / 2 * k1u)
    u2 = u + dt / 2 * k1u
    k3u = f(integrate(q, u2, dt / 2), u + dt / 2 * k2u)
    u3 = u + dt / 2 * k2u
    k4u = f(integrate(q, u + dt * k3u, dt), u + dt * k3u)
    u_new = u + dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
    v_mean = (u + 2 * u2 + 2 * u3 + (u + dt * k3u)) / 6
    return integrate(q, v_mean, dt), u_new


def test_energy_is_conserved_in_free_flight(model):
    """No torque, no contact, no damping: ``H = T + U`` constant (exercise 2a)."""
    q, u = random_state(model, scale=0.4)
    u *= 0.5
    H0 = sum(energy(model, q, u))
    for _ in range(100):                                                 # 0.2 s
        q, u = _rk4(model, q, u, np.zeros(12), 0.002)
    assert abs(sum(energy(model, q, u)) - H0) < 1e-5 * max(1.0, abs(H0))


def test_momentum_is_conserved_without_gravity(model):
    model0 = load_model()
    model0.g_acc = np.zeros(3)
    q, u = random_state(model0, scale=0.4)
    p0, L0 = momentum(model0, q, u)
    tau = RNG.normal(size=12) * 0.1                                      # internal torques
    for _ in range(50):
        q, u = _rk4(model0, q, u, tau, 0.002)
    p1, L1 = momentum(model0, q, u)
    np.testing.assert_allclose(p1, p0, atol=1e-6)   # RK4 drift ~2e-7 with armature 0.01 (was 0.048: < 1e-8)
    np.testing.assert_allclose(L1, L0, atol=1e-6)


@needs_mujoco
def test_full_eom_with_contacts_in_mujoco(model):
    """In a MuJoCo simulation with ground contact, at every step:
    ``M u_dot + b + g = S^T tau + tau_passive + sum_i J_P(contact_i)^T F_i``."""
    from mcdog.dynamics.mjsim import TorqueSim
    sim = TorqueSim(model, frictionloss=0.0)
    sim.m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    q0 = stand_state(model)
    q0[2] += 0.02
    sim.set_state(q0)
    m, d = sim.m, sim.d
    vi = np.concatenate([np.arange(6), sim.uj_idx])
    checked = 0
    for i in range(300):
        d.ctrl[sim.act_idx] = 0.3 * np.sin(np.arange(12) + 0.01 * i)
        mujoco.mj_step(m, d)
        if i % 10:
            continue
        mujoco.mj_forward(m, d)                  # qacc and contacts of the current state
        if d.ncon == 0:
            continue
        q, u = sim.state()
        e = eom(model, q, u)
        lhs = e.M @ d.qacc[vi] + e.h
        F_sum = np.zeros(18)
        fk = forward_kinematics(model, q)
        for c in range(d.ncon):
            con = d.contact[c]
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, c, f6)
            F_world = con.frame.reshape(3, 3).T @ f6[:3]                 # force of geom1 on geom2
            body = m.geom_bodyid[con.geom2 if m.geom_bodyid[con.geom1] == 0 else con.geom1]
            k = model.body(m.body(body).name)
            sign = 1.0 if m.geom_bodyid[con.geom2] == body else -1.0
            J_P = point_jacobian(model, fk, k, fk.C_Ik[k].T @ (con.pos - fk.I_r_Ik[k]))[0]
            F_sum += J_P.T @ (sign * F_world)
        rhs = np.concatenate([np.zeros(6), d.actuator_force[sim.act_idx]]) + d.qfrc_passive[vi] + F_sum
        np.testing.assert_allclose(lhs, rhs, atol=1e-4)
        checked += 1
    assert checked > 5


# ---------------------------------------------------------------- contacts (S7)

def test_contact_rank_analysis_matches_the_lecture(model):
    """S7 p17-18, quadruped with point feet: 0..4 feet in contact."""
    q = stand_state(model)
    expected = [(0, 0, 6), (3, 3, 3), (6, 5, 1), (9, 6, 0), (12, 6, 0)]
    for n, (r, rb, free) in enumerate(expected):
        res = contact_rank_analysis(model, q, list(model.legs)[:n])
        assert (res["rank_Jc"], res["rank_Jcb"], res["free_base_dofs"]) == (r, rb, free)


def test_contact_projector_properties(model):
    q, u = random_state(model)
    e = eom(model, q, u)
    c = contact_dynamics(model, q, u, ["LF", "RH", "LH"], e.M)
    np.testing.assert_allclose(c.J_c @ c.N_c, 0, atol=1e-10)
    np.testing.assert_allclose(c.N_c @ c.N_c, c.N_c, atol=1e-10)
    np.testing.assert_allclose(c.N_c.T @ c.J_c.T, 0, atol=1e-10)


def test_constrained_dynamics_keeps_the_feet_fixed(model):
    q = stand_state(model)
    u = RNG.normal(size=18) * 0.1
    e = eom(model, q, u)
    c0 = contact_dynamics(model, q, u, None, e.M)
    u = c0.N_c @ u                                                       # admissible velocity
    tau = RNG.normal(size=12) * 0.2
    u_dot, F_c = forward_dynamics_contact(model, q, u, tau, None)
    c = contact_dynamics(model, q, u, None, e.M)
    np.testing.assert_allclose(c.J_c @ u_dot + c.dJc_u, 0, atol=1e-9)
    # projected EoM without F_c (S7 p25)
    e = eom(model, q, u)
    np.testing.assert_allclose(c.N_c.T @ (e.M @ u_dot + e.h), c.N_c.T @ model.S.T @ tau, atol=1e-9)


def test_static_stand_torques_hold_the_robot(model):
    q = stand_state(model)
    tau, F_c = ctl.static_torques(model, q)
    assert F_c[2::3].sum() == pytest.approx(model.total_mass * 9.81, rel=1e-9)
    u_dot, F = forward_dynamics_contact(model, q, np.zeros(18), tau, None)
    np.testing.assert_allclose(u_dot, 0, atol=1e-9)
    np.testing.assert_allclose(F, F_c, atol=1e-6)
    assert ctl.friction_cone_ok(F_c, mu=0.3).all()
    assert np.abs(tau).max() < 0.3                                       # knee ~0.2 N m, 7 % of stall


def test_constraint_consistent_inverse_dynamics(model):
    """``tau*`` (S7 p34) produces the desired admissible acceleration; ``tau_0`` changes only F_c."""
    q = stand_state(model)
    u = np.zeros(18)
    e = eom(model, q, u)
    c = contact_dynamics(model, q, u, None, e.M)
    u_dot_star = c.N_c @ RNG.normal(size=18)                             # J_c u_dot* = 0 (J_c_dot u = 0 at u = 0)
    tau = ctl.constraint_consistent_id(e.M, e.h, c.N_c, model.S, u_dot_star)
    u_dot, F1 = forward_dynamics_contact(model, q, u, tau, None)
    np.testing.assert_allclose(u_dot, u_dot_star, atol=1e-8)
    tau2 = ctl.constraint_consistent_id(e.M, e.h, c.N_c, model.S, u_dot_star, tau0=RNG.normal(size=12))
    u_dot2, F2 = forward_dynamics_contact(model, q, u, tau2, None)
    np.testing.assert_allclose(u_dot2, u_dot_star, atol=1e-8)            # same motion ...
    assert np.abs(F2 - F1).max() > 1e-3                                  # ... other internal forces
    np.testing.assert_allclose(F2[2::3].sum(), F1[2::3].sum(), atol=1e-8)
    F_c = contact_forces(e, c, model.S, tau)
    np.testing.assert_allclose(F_c, F1, atol=1e-9)


def test_impact_loses_energy(model):
    q = stand_state(model)
    u = np.zeros(18)
    u[2] = -0.3                                                          # falls with 0.3 m/s
    e = eom(model, q, u)
    c = contact_dynamics(model, q, u, None, e.M)
    u_plus, impulse, E_loss = impact(c, u)
    np.testing.assert_allclose(c.J_c @ u_plus, 0, atol=1e-12)
    assert E_loss < 0
    T_minus, T_plus = 0.5 * u @ e.M @ u, 0.5 * u_plus @ e.M @ u_plus
    assert T_plus - T_minus == pytest.approx(E_loss, rel=1e-9)


# ---------------------------------------------------------------- controllers (S6, S7)

def test_hierarchical_lsq_priorities():
    A1, b1 = np.array([[1.0, 1.0, 0.0]]), np.array([1.0])
    A2, b2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([2.0, 2.0])     # conflicts with task 1
    x = ctl.hierarchical_lsq([A1, A2], [b1, b2])
    np.testing.assert_allclose(A1 @ x, b1)
    np.testing.assert_allclose(x, [0.5, 0.5, 0.0])


def _leg_fixed_base(model, q):
    e = eom(model, q, np.zeros(18))
    leg = model.legs["LF"]
    idx = 6 + np.array(leg.joints)
    fk = forward_kinematics(model, q)
    J = point_jacobian(model, fk, leg.foot)[0][:, idx]
    return e.M[np.ix_(idx, idx)], e.b[idx], e.g[idx], J, idx


def test_task_space_paths_give_the_same_foot_acceleration(model):
    q = model.q_from_joints(model.pose("stand"))
    M, b, g, J, _ = _leg_fixed_base(model, q)
    dJ_qd = np.zeros(3)
    dw = np.array([0.5, -0.2, 1.0])
    qdd1, tau1 = ctl.task_space_inverse_dynamics(M, b + g, J, dJ_qd, dw)
    tau2 = ctl.operational_space(M, b, g, J, dJ_qd, dw)
    for tau in (tau1, tau2):
        np.testing.assert_allclose(J @ np.linalg.solve(M, tau - b - g), dw, atol=1e-10)
    np.testing.assert_allclose(tau1, tau2, atol=1e-10)                   # 3 joints, 3 tasks: unique


def test_nullspace_torque_does_not_change_the_task(model):
    q = model.q_from_joints(model.pose("stand"))
    M, b, g, J, _ = _leg_fixed_base(model, q)
    J1 = J[2:3]                                                          # only the foot height: 2 redundant DoF
    dw = np.array([1.0])
    tau = ctl.operational_space(M, b, g, J1, np.zeros(1), dw, tau0=RNG.normal(size=3))
    np.testing.assert_allclose(J1 @ np.linalg.solve(M, tau - b - g), dw, atol=1e-10)
    qdd = ctl.prioritized_accelerations([(J1, np.zeros(1), dw), (J[:2], np.zeros(2), np.array([3.0, 3.0]))], 3)
    np.testing.assert_allclose(J1 @ qdd, dw, atol=1e-10)


def test_hybrid_force_motion_applies_the_force(model):
    """C5: push the foot down with 2 N (force in z), move it in x/y (S6 p27-28)."""
    q = model.q_from_joints(model.pose("stand"))
    M, b, g, J, _ = _leg_fixed_base(model, q)
    S_M = np.diag([1.0, 1.0, 0.0])
    tau = ctl.hybrid_force_motion(M, b, g, J, np.zeros(3), np.array([0.3, 0.0, 9.9]), np.array([0, 0, -2.0]), S_M)
    # with the foot blocked in z, the static z force the leg exerts is the commanded one
    Lambda, mu, p = ctl.task_dynamics(M, b, g, J, np.zeros(3))
    F = np.linalg.solve(J.T, tau)
    np.testing.assert_allclose(F - p - Lambda @ S_M @ [0.3, 0, 9.9], [0, 0, -2.0], atol=1e-10)


@needs_mujoco
def test_stand_wbc_in_mujoco(model):
    """C8 / S7 p35 in closed loop on MuJoCo (torque actuators, 250 Hz, 10 ms delay): base height step."""
    from mcdog.dynamics.mjsim import TorqueSim
    q0 = stand_state(model)
    sim = TorqueSim(model, rate=250, delay=0.01)
    # the WBC has no joint friction model; with the PWM-fitted 0.08 N*m (robot.yaml, 2026-11-07) the
    # base stops ~4 mm short of the step. This test checks the WBC itself: friction off here
    sim.m.dof_frictionloss[sim.uj_idx] = 0.0
    sim.set_state(q0)
    target = q0[:3] + [0.0, 0.0, -0.015]
    kd_mjcf = float(load_config().raw["actuator"]["damping"])            # MJCF joint damping (robot.yaml)

    def controller(t, q, u):
        out = ctl.stand_wbc(model, q, u, target, np.eye(3))
        assert ctl.friction_cone_ok(out["F_c"], mu=0.5).all()
        return out["tau"] + kd_mjcf * u[6:]                              # compensate the joint damping of the MJCF

    log = sim.run(controller, 1.0, log_every=25)
    q_end = log["q"][-1]
    assert q_end[2] == pytest.approx(target[2], abs=3e-3)                # soft MuJoCo contact sinks ~1-2 mm
    assert np.abs(q_end[4:7]).max() < 5e-3                               # base stays level
    assert np.abs(log["tau"]).max() < 1.0


@needs_mujoco
def test_pd_gravity_holds_a_hanging_leg(model):
    """C1 on the stand (fixed base): no static error, C0 sags by g / kp."""
    from mcdog.dynamics.mjsim import TorqueSim
    q_des = np.tile([0.3, 0.9, -1.2], 4)
    errs = {}
    for name, use_g in (("pd", False), ("pd+g", True)):
        sim = TorqueSim(model, fixed_base=True, rate=250, frictionloss=0.0)
        sim.set_state(model.q_from_joints(q_des, (0, 0, 0.4)))

        def controller(t, q, u, use_g=use_g):
            g_j = eom(model, q).g[6:] if use_g else 0.0
            return ctl.pd_gravity(q[7:], u[6:], q_des, 3.64, 0.0, g_j)
        log = sim.run(controller, 2.0, log_every=50)
        errs[name] = np.abs(log["q"][-1][7:] - q_des).max()
    assert errs["pd+g"] < 1e-3
    assert errs["pd"] > 5 * errs["pd+g"]


# ---------------------------------------------------------------- actuator

def test_servo_motor_model_roundtrip():
    act = ServoMotorModel()
    tau, qd = np.array([0.5, -1.0, 0.2]), np.array([1.0, 0.5, -2.0])
    np.testing.assert_allclose(act.torque(act.duty(tau, qd), qd), tau, atol=1e-12)
    np.testing.assert_allclose(act.torque(act.duty(tau, qd, v_supply=11.1), qd, v_supply=11.1), tau, atol=1e-12)
    assert act.back_emf_damping == pytest.approx(0.653, abs=0.01)
    assert act.duty(10.0, 0.0) == pytest.approx(0.9)
    with pytest.raises(ValueError):
        act.torque_from_current(0.5, 1.0)
    act.k_tau, act.current_offset = 1.1, 0.05
    np.testing.assert_allclose(act.torque_from_current([0.55, 0.55, 0.01], [1, -1, 1]), [0.55, -0.55, 0.0])


def test_pd_loop_margins_shrink_with_delay():
    J = 0.05
    fast = max_kp_for_margin(0.64, J, 0.008)
    slow = max_kp_for_margin(0.64, J, 0.05)
    assert fast > 3 * slow
    # the identified position-mode model (kp 3.64, 50 ms) is stable, but with little margin
    assert 20 < pd_loop_margins(3.64, 0.64, J, 0.05)["phase_margin_deg"] < 45


def test_against_pinocchio_if_available(model):
    pin = pytest.importorskip("pinocchio")
    from mcdog.config import repo_root
    pm = pin.buildModelFromUrdf(str(repo_root() / "ros2" / "mcdog_description" / "urdf" / "mcdog.urdf"),
                                pin.JointModelFreeFlyer())
    pd = pm.createData()
    idx = [pm.getJointId(n) for n in model.joint_names]
    q, u = random_state(model)
    qp = np.zeros(pm.nq)
    qp[:3], qp[3:6], qp[6] = q[:3], q[4:7], q[3]                         # pinocchio quaternion: (x, y, z, w)
    vp = np.zeros(pm.nv)
    vp[:3] = quat_to_rotmat(q[3:7]).T @ u[:3]                            # pinocchio: base twist in the body frame
    vp[3:6] = u[3:6]
    for i, j in enumerate(idx):
        qp[pm.joints[j].idx_q] = q[7 + i]
        vp[pm.joints[j].idx_v] = u[6 + i]
    M_pin = pin.crba(pm, pd, qp)
    M_pin = np.triu(M_pin) + np.triu(M_pin, 1).T
    perm = list(range(6)) + [pm.joints[j].idx_v for j in idx]
    M_ours = eom(model, q, u, armature=False).M
    np.testing.assert_allclose(M_ours[6:, 6:], M_pin[np.ix_(perm, perm)][6:, 6:], atol=1e-9)


def test_identify_pwm_actuator_on_synthetic_data(model):
    """A hanging RH_KFE driven by a multisine duty on the DC-motor model: the fit recovers it."""
    from mcdog.dynamics.actuator import identify_pwm_actuator, link_torques
    true = ServoMotorModel(stall_torque=3.2, no_load_speed=5.2, friction=0.02)
    J_a, dt, k = 0.03, 0.002, model.joint_names.index("RH_KFE")
    q_j = np.tile([0.0, 0.6, -1.2], 4)
    qd_j = np.zeros(12)
    t = np.arange(0, 3.0, dt)
    duty = 0.15 * np.sin(2 * np.pi * 1.3 * t) + 0.1 * np.sin(2 * np.pi * 3.7 * t + 1) + 0.05 * np.sin(2 * np.pi * 7 * t)
    Q, QD, QDD = [], [], []
    for i in range(len(t)):
        e = eom(model, model.q_from_joints(q_j), np.concatenate([np.zeros(6), qd_j]), armature=False)
        tau = true.torque(duty[i], qd_j[k]) - true.friction * np.tanh(qd_j[k] / 0.02)
        qdd = (tau - e.h[6 + k]) / (e.M[6 + k, 6 + k] + J_a)            # only this joint moves
        Q.append(q_j.copy())
        QD.append(qd_j.copy())
        a = np.zeros(12)
        a[k] = qdd
        QDD.append(a)
        qd_j = qd_j + a * dt
        q_j = q_j + qd_j * dt
    tau_link = link_torques(model, np.array(Q), np.array(QD), np.array(QDD))[:, k]
    fit = identify_pwm_actuator(tau_link, np.array(QD)[:, k], np.array(QDD)[:, k], duty)
    assert fit["stall_torque"] == pytest.approx(3.2, rel=1e-3)
    assert fit["no_load_speed"] == pytest.approx(5.2, rel=1e-3)
    assert fit["armature"] == pytest.approx(J_a, rel=1e-3)
    assert fit["friction"] == pytest.approx(0.02, rel=1e-2)
