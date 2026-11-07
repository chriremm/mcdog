"""PWM controller v2: target extrapolation, back-EMF + friction feedforward, deadband, the
combined duty write + state read, and closed loop on virtual servos (docs/sim2real.md)."""
import time

import numpy as np
import pytest

from mcdog.config import load_config
from mcdog.servo import Robot, ServoBus
from mcdog.servo.pwm import PwmController, PwmGains, TargetFilter, duty_for_torque, pd_duty
from mcdog.servo.robot import MODE_PWM
from mcdog.servo.virtual import VirtualSerial, VirtualServo


def test_duty_for_torque_inverts_the_motor_model():
    g = PwmGains(stall=2.94, v_max=4.4)
    tau, qd = np.array([0.5, -1.0, 0.0]), np.array([1.0, 0.0, -2.0])
    d = duty_for_torque(tau, qd, g)
    assert np.allclose(g.stall * (d - qd / g.v_max), tau)          # tau = stall * (duty - qd / v_max)
    df = duty_for_torque(tau, qd, g, friction=0.05)
    assert df[0] > d[0] and df[2] < d[2] and np.isclose(df[1], d[1])  # friction pushes along the motion


def test_target_filter_extrapolates_and_holds():
    f = TargetFilter(1, period=0.02)
    f.reset(np.array([0.0]))
    f.update(np.array([0.0]), 1.00)
    f.update(np.array([0.02]), 1.02)                                 # 1 rad/s
    q, v = f.target(1.03)
    assert v[0] == pytest.approx(1.0) and q[0] == pytest.approx(0.03)
    q, v = f.target(1.10)                                            # no new command for > 1.5 periods
    assert v[0] == 0.0 and q[0] == pytest.approx(0.02)


def test_controller_at_rest_has_no_friction_and_a_deadband():
    g = PwmGains(friction={"KFE": 0.05}, deadband=0.004, ff_velocity=1.0)
    c = PwmController(g, ["LF_KFE"])
    assert c.duty(np.array([0.003]), np.zeros(1), np.zeros(1), np.zeros(1), 0.0)[0] == 0.0   # inside deadband
    d_move = c.duty(np.zeros(1), np.array([1.0]), np.zeros(1), np.array([1.0]), 0.01)[0]
    assert d_move == pytest.approx(1.0 / 4.4 + 0.05 * np.tanh(10), abs=1e-6)   # feedforward only, no error


def _robot(tmp_path, ids):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    cfg.restrict(ids)
    servos = [VirtualServo(i) for i in ids]
    robot = Robot(cfg, ServoBus(VirtualSerial(servos), timeout=0.01))
    robot.set_operating_mode(MODE_PWM)
    robot.torque_pwm(True)
    return cfg, robot, servos


def test_duty_written_with_the_state_read(tmp_path):
    cfg, robot, servos = _robot(tmp_path, [1, 2])
    s = robot.read_state(duty={cfg.joints[0].name: 0.3, cfg.joints[1].name: -0.2})
    assert len(s.position) == 2
    assert [abs(x.get("GOAL_PWM")) for x in servos] == [300, 200]


def test_feedforward_reduces_the_lag_on_a_ramp(tmp_path):
    lags = {}
    for ffv in (0.0, 1.0):
        cfg, robot, servos = _robot(tmp_path, [3])
        name = cfg.joints[0].name
        g = PwmGains.from_config({"pwm": {"ff_velocity": ffv, "deadband": 0.0}}, robot.stall, 4.4)
        g.v_max = servos[0].max_speed * 2 * np.pi / 4096          # the virtual servo's speed at duty 1
        c, f = PwmController(g, [name]), TargetFilter(1)
        s = robot.read_state()
        f.reset(s.position)
        q0, t0, errs = s.position[0], time.monotonic(), []
        while time.monotonic() - t0 < 0.6:
            t = time.monotonic()
            f.update(np.array([q0 + 0.5 * (t - t0)]), t)            # 0.5 rad/s ramp at 50 Hz-ish
            q_t, v_t = f.target(t)
            s = robot.read_state(duty={name: float(c.duty(q_t, v_t, s.position, s.velocity, t)[0])})
            if t - t0 > 0.3:
                errs.append(abs(q_t[0] - s.position[0]))
            time.sleep(0.005)
        lags[ffv] = float(np.mean(errs))
    assert lags[1.0] < 0.5 * lags[0.0]


def test_no_extrapolation_gives_the_v1_pd():
    g = PwmGains(ff_velocity=0.0)
    f = TargetFilter(1, 0.02, extrapolate=False)
    f.update([0.0], 0.0)
    f.update([0.1], 0.02)
    q_t, v_t = f.target(0.03)
    assert q_t[0] == 0.1 and v_t[0] == 0.0
    c = PwmController(g, ["RH_KFE"])
    np.testing.assert_allclose(c.duty(q_t, v_t, np.array([0.05]), np.array([0.3]), 0.03),
                               pd_duty(g, q_t, np.array([0.05]), np.array([0.3])))


def test_backemf_compensation_makes_the_motor_a_torque_source():
    """With backemf 1 the motor model's torque is the PD torque at any speed (as in the simulation)."""
    g = PwmGains(ff_velocity=0.0, backemf=1.0)
    c = PwmController(g, ["RH_KFE"])
    q_t, q, qd = np.array([0.2]), np.array([0.1]), np.array([1.5])
    d = c.duty(q_t, np.zeros(1), q, qd, 0.0)
    tau_motor = g.stall * (d - qd / g.v_max)
    np.testing.assert_allclose(tau_motor, g.kp * 0.1 - g.kd * 1.5)
