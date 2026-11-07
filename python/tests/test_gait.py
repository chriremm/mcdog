"""Kinematic crawl gait (mcdog.dynamics.gait): planning checks and a MuJoCo run (simulation only)."""
import numpy as np
import pytest

from mcdog.dynamics import foot_positions, load_model
from mcdog.dynamics.gait import CrawlParams, com_target, goal_offsets, plan_crawl, sample, support_margin

try:
    import mujoco
except ImportError:
    mujoco = None


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def traj(model):
    return plan_crawl(model, cycles=1)


def test_support_margin_and_com_target():
    square = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    assert support_margin(square, [0.0, 0.0]) == pytest.approx(1.0)
    assert support_margin(square, [2.0, 0.0]) == pytest.approx(-1.0)
    tri = square[:3]
    c = com_target(tri, [0.5, -0.5], 0.2)                         # starts outside the triangle
    assert support_margin(tri, c) == pytest.approx(0.2, abs=1e-6)


def test_the_planned_com_stays_inside_the_support(model, traj):
    air = ~traj.contact.all(axis=1)
    assert air.any()
    assert traj.margin()[air].min() > 0.015                        # 20 mm planned, the swing leg moves the CoM
    assert (traj.contact.sum(axis=1) >= 3).all()                   # never more than one foot in the air


def test_ik_puts_the_feet_where_planned(model, traj):
    for i in range(0, len(traj.t), 7):
        q = model.q_from_joints(traj.q_j[i], traj.I_r_IB[i])
        np.testing.assert_allclose(foot_positions(model, q), traj.feet[i], atol=1e-9)


def test_stance_feet_do_not_move_and_swing_is_a_half_circle(model, traj):
    p = CrawlParams()
    for k in range(4):
        z = traj.feet[:, k, 2]
        stance = traj.contact[:, k]
        assert np.allclose(z[stance], p.foot_radius)
        moved = np.diff(traj.feet[:, k], axis=0)
        both = stance[1:] & stance[:-1]
        assert np.abs(moved[both]).max() < 1e-12                   # a foot on the ground never slides
        assert z.max() == pytest.approx(p.foot_radius + p.step_length / 2, abs=1e-3)
    np.testing.assert_allclose(traj.feet[-1, :, 0] - traj.feet[0, :, 0], p.step_length, atol=1e-12)


def test_goal_offsets_are_the_static_torques(model, traj):
    off = goal_offsets(model, traj, kp=4.4)
    assert np.abs(off).max() < 0.15                                # < 0.66 N m / 4.4
    np.testing.assert_allclose(sample(traj, traj.t[3], off), traj.q_j[3] + off[3])


@pytest.mark.skipif(mujoco is None, reason="mujoco not installed")
def test_crawl_walks_forward_in_mujoco(model, traj):
    from mcdog.dynamics.mjsim import TorqueSim
    from mcdog.dynamics.rotations import quat_to_rotmat
    sim = TorqueSim(model, rate=50, delay=0.02, torque_actuators=False)   # MJCF position actuators
    sim.set_state(model.q_from_joints(traj.q_j[0], traj.I_r_IB[0]))
    sim.d.ctrl[sim.act_idx] = traj.q_j[0]
    off = goal_offsets(model, traj, kp=float(sim.m.actuator_gainprm[0, 0]))
    log = sim.run(lambda t, q, u: sample(traj, t, off), traj.t[-1] + 0.5, log_every=25)
    q = log["q"]
    planned = traj.I_r_IB[-1, 0] - traj.I_r_IB[0, 0]
    assert q[-1, 0] - q[0, 0] == pytest.approx(planned, abs=0.01)
    assert abs(q[-1, 1] - q[0, 1]) < 0.015
    assert q[:, 2].min() > 0.14
    tilt = max(np.degrees(np.arccos(np.clip(quat_to_rotmat(x[3:7])[2, 2], -1, 1))) for x in q)
    assert tilt < 4.0
