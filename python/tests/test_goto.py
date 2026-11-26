"""Closed-loop moves on the odometry against a simulated robot (lag, deadband, it does less than asked)."""
import math

import numpy as np
import pytest

from mcdog.goto import GoalParams, GoalRunner, Step, clip_vector
from mcdog.odometry import rot2, wrap


class Plant:
    """Walks with a first-order lag (``tau_w`` for turning: mcdog stops turning almost at once),
    ignores tiny commands, does ``gain`` of what it is told."""

    def __init__(self, tau=0.1, deadband=0.02, gain=0.85, drift=0.0, tau_w=0.03):
        self.tau, self.deadband, self.gain, self.drift = tau, deadband, gain, drift
        self.k_tau = np.array([tau, tau, tau_w])
        self.v = np.zeros(3)
        self.x = np.zeros(2)
        self.yaw = 0.0

    def step(self, cmd, dt):
        c = np.array(cmd, float)
        c[np.abs(c) < self.deadband] = 0.0
        self.v += np.minimum(1.0, dt / self.k_tau) * (c * self.gain - self.v)
        self.x += rot2(self.yaw) @ (self.v[:2] + np.array([0.0, self.drift * abs(self.v[2])])) * dt
        self.yaw += self.v[2] * dt

    def pose(self):   # the odometry reports a wrapped yaw, like a quaternion would
        return {"x": float(self.x[0]), "y": float(self.x[1]), "yaw": wrap(self.yaw)}


def drive(runner, plant, seconds=60.0, dt=0.05):
    t = 0.0
    cmds = []
    while runner.active and t < seconds:
        cmd = runner.update(plant.pose(), t)
        cmds.append(cmd)
        plant.step(cmd, dt)
        t += dt
    return t, cmds


def test_move_one_meter_forward():
    plant, r = Plant(), GoalRunner()
    r.start([Step.move(1.0)], plant.pose(), 0.0)
    t, cmds = drive(r, plant)
    assert r.state == "done" and len(r.results) == 1
    res = r.results[0]
    assert res["result"] == "done" and res["axis"] == "forward"
    assert abs(plant.x[0] - 1.0) < 0.04 and abs(plant.x[1]) < 0.02
    assert res["estimated"] == pytest.approx(plant.x[0], abs=1e-3)
    assert max(c[0] for c in cmds) <= 0.15 + 1e-9 and t < 20


def test_backward_and_sideways_respect_the_ranges():
    plant = Plant()
    r = GoalRunner(GoalParams(v_max=0.5))
    r.start([Step.move(-0.5, 0.3)], plant.pose(), 0.0)
    _, cmds = drive(r, plant)
    assert r.state == "done"
    assert abs(plant.x[0] + 0.5) < 0.04 and abs(plant.x[1] - 0.3) < 0.04
    assert min(c[0] for c in cmds) >= -0.3 - 1e-9 and max(abs(c[1]) for c in cmds) <= 0.2 + 1e-9


@pytest.mark.parametrize("deg", [90, -180, 360])
def test_turns_including_a_full_circle(deg):
    plant = Plant(drift=0.05)               # it walks sideways a bit while turning
    r = GoalRunner()
    r.start([Step.turn(math.radians(deg))], plant.pose(), 0.0)
    drive(r, plant)
    assert r.state == "done"
    assert math.degrees(plant.yaw) == pytest.approx(deg, abs=4)
    assert r.results[0]["estimated"] == pytest.approx(math.degrees(plant.yaw), abs=0.1)
    assert np.linalg.norm(plant.x) < 0.05   # position held


def test_square_sequence():
    plant, r = Plant(), GoalRunner()
    steps = [Step.move(0.5), Step.turn(math.radians(90))] * 4
    r.start(steps, plant.pose(), 0.0)
    drive(r, plant, seconds=200)
    assert r.state == "done" and len(r.results) == 8
    assert np.linalg.norm(plant.x) < 0.1 and abs(wrap(plant.yaw)) < math.radians(8)


def test_stall_and_timeout_abort():
    plant, r = Plant(gain=0.0), GoalRunner()           # a robot that does not move
    r.start([Step.move(1.0)], plant.pose(), 0.0)
    drive(r, plant)
    assert r.state == "aborted" and "no progress" in r.reason
    r = GoalRunner(GoalParams(stall_time=100, timeout_extra=0))
    plant = Plant(gain=0.1)
    r.start([Step.move(1.0)], plant.pose(), 0.0)
    drive(r, plant, seconds=100)
    assert r.state == "aborted" and "timeout" in r.reason


def test_cancel_keeps_a_result():
    plant, r = Plant(), GoalRunner()
    r.start([Step.move(1.0)], plant.pose(), 0.0)
    for k in range(40):
        plant.step(r.update(plant.pose(), k * 0.05), 0.05)
    assert r.cancel("STOP", plant.pose()) and r.state == "cancelled"
    assert r.update(plant.pose(), 3.0) == (0.0, 0.0, 0.0)
    assert r.results[0]["result"] == "cancelled" and 0 < r.results[0]["estimated"] < 1.0


def test_parse_steps():
    assert Step.parse({"move": 1}).x == 1 and Step.parse({"move": [0, -0.3]}).axis == "lateral"
    assert Step.parse({"turn": -90}).angle == pytest.approx(-math.pi / 2)
    assert Step.parse({"turn": 360}).label() == "turn left 360°"
    assert Step.parse({"move": [-0.5, 0]}).label() == "0.50 m backward"
    for bad in ({"move": 0}, {"turn": 5000}, {"fly": 1}, 3, {"move": [float("nan"), 0]}):
        with pytest.raises((ValueError, TypeError)):
            Step.parse(bad)


def test_clip_vector_keeps_the_direction():
    v = clip_vector(np.array([0.8, 0.4]), {"lin_vel_x": [-0.3, 0.4], "lin_vel_y": [-0.2, 0.2]})
    assert v == pytest.approx([0.4, 0.2])


def test_short_after_settling_goes_again_slowly():
    """Real mcdog with lag 0.25: it stopped ~10 deg short of every 90 deg turn. The slow pass fixes that."""
    plant = Plant()
    r = GoalRunner(GoalParams(w_lag=0.25, lag=0.3))
    r.start([Step.turn(math.radians(90)), Step.move(1.0)], plant.pose(), 0.0)
    drive(r, plant)
    assert r.state == "done"
    turn, move = r.results
    assert turn["corrections"] >= 1 and move["corrections"] >= 1
    assert turn["estimated"] == pytest.approx(90, abs=2.5)
    assert move["estimated"] == pytest.approx(1.0, abs=0.025)


def test_no_correction_after_an_overshoot():
    plant = Plant(tau=0.6, tau_w=0.6)            # coasts much further than the runner expects
    r = GoalRunner(GoalParams(w_lag=0.0, lag=0.0))
    r.start([Step.turn(math.radians(90))], plant.pose(), 0.0)
    drive(r, plant)
    assert r.state == "done" and r.results[0]["corrections"] == 0 and r.results[0]["estimated"] > 90
