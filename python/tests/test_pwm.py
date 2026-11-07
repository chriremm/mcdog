"""PWM drive mode (OPERATING_MODE 2) against the virtual servos."""
import time

import numpy as np

from mcdog.config import load_config
from mcdog.servo import Robot, ServoBus
from mcdog.servo.protocol import decode_sm, encode_sm
from mcdog.servo.pwm import PwmGains, pd_duty
from mcdog.servo.robot import MODE_POSITION, MODE_PWM
from mcdog.servo.virtual import VirtualSerial, VirtualServo


def _robot(tmp_path):
    cfg = load_config(calibration=tmp_path / "none.yaml")
    servos = []
    for k, j in enumerate(cfg.joints):
        s = VirtualServo(j.id, shaft_tick=1500 + 150 * k)
        s.set("HOMING_OFFSET", -900 + 200 * k)  # like the real robot: different offsets per servo
        servos.append(s)
    return cfg, Robot(cfg, ServoBus(VirtualSerial(servos), timeout=0.01)), servos


def test_duty_register_sign_magnitude():
    assert encode_sm(-300, 10, 2) == (300 | 0x400).to_bytes(2, "little")
    assert decode_sm((300 | 0x400).to_bytes(2, "little"), 10) == -300


def test_pwm_mode_reads_the_same_angles_as_position_mode(tmp_path):
    cfg, robot, servos = _robot(tmp_path)
    q_pos = robot.read_state().position
    robot.set_operating_mode(MODE_PWM)
    assert all(s.get("OPERATING_MODE") == 2 for s in servos)
    np.testing.assert_allclose(robot.read_state().position, q_pos, atol=1e-9)
    robot.set_operating_mode(MODE_POSITION)
    assert robot.pwm_offsets is None and all(s.get("OPERATING_MODE") == 0 for s in servos)
    np.testing.assert_allclose(robot.read_state().position, q_pos, atol=1e-9)


def test_positive_duty_moves_towards_positive_angles(tmp_path):
    cfg, robot, servos = _robot(tmp_path)
    robot.set_operating_mode(MODE_PWM)
    q0 = robot.read_state().position
    robot.torque_pwm(True)
    robot.write_duty({j.name: 0.3 for j in cfg.joints})
    time.sleep(0.05)
    for s in servos:
        s.step()
    robot.torque_pwm(False)
    assert np.all(robot.read_state().position - q0 > 0.01)


def test_pd_reaches_target_and_clips(tmp_path):
    cfg, robot, servos = _robot(tmp_path)
    robot.set_operating_mode(MODE_PWM)
    names = [j.name for j in cfg.joints]
    g = PwmGains(kp=8.0, kd=0.3, max_duty=0.9, stall=2.94)
    s = robot.read_state()
    target = s.position + 0.2
    robot.torque_pwm(True)
    t_end = time.monotonic() + 1.5
    while time.monotonic() < t_end:
        s = robot.read_state()
        robot.write_duty(dict(zip(names, pd_duty(g, target, s.position, s.velocity).tolist())))
        time.sleep(0.004)
    robot.torque_pwm(False)
    np.testing.assert_allclose(robot.read_state().position, target, atol=0.03)
    big = pd_duty(g, np.array([10.0]), np.array([0.0]), np.array([0.0]))
    assert big[0] == g.max_duty


def test_tools_reset_servos_left_in_pwm_mode():
    from mcdog.servo.robot import reset_to_position_mode

    servos = [VirtualServo(i) for i in (1, 2, 3)]
    for s in servos[:2]:
        s.set("OPERATING_MODE", MODE_PWM)
        s.set("TORQUE_ENABLE", 1)
        s.set("GOAL_PWM", 300)
    bus = ServoBus(VirtualSerial(servos), timeout=0.01)
    assert reset_to_position_mode(bus, [1, 2, 3]) == [1, 2]
    assert all(s.get("OPERATING_MODE") == 0 and s.get("TORQUE_ENABLE") == 0 for s in servos)
    assert servos[0].get("GOAL_PWM") == 0 and reset_to_position_mode(bus, [1, 2, 3]) == []
